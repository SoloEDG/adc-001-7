import { allocateShards, seedShards, type NodeSlot } from './domain.ts'
import {
  RunLog,
  SnapshotConsistencyError,
  SnapshotCoordinator,
  TrainingRun,
  buildMigrationPlan,
  recoverAndValidate,
  summarizeState,
  topologyVersion,
  trainingStateView,
  validateCapacity,
  type CheckpointManifest,
  type RunRecord,
} from './snapshot.ts'

export interface Lab {
  training: TrainingRun
  coordinator: SnapshotCoordinator
  log: RunLog
  committed: CheckpointManifest
  sourceTopologyVersion: string
}

export function targetSlots(nodes: number, partitioned: boolean): NodeSlot[] {
  const slots = allocateShards(nodes)
  if (partitioned) return slots
  return slots.map((slot) => ({ ...slot, shards: seedShards.map((shard) => shard.id), capacity: 384 }))
}

function recordFor(
  lab: Lab,
  scenario: string,
  nodes: number,
  partitioned: boolean,
  extra: { failedPhases?: string[]; cancelledSnapshots?: string[]; notes?: string[]; withRecovery?: boolean },
): RunRecord {
  const slots = targetSlots(nodes, partitioned)
  const plan = buildMigrationPlan(lab.coordinator, slots, lab.sourceTopologyVersion, topologyVersion(nodes, partitioned))
  const capacity = validateCapacity(slots)
  const withRecovery = extra.withRecovery ?? true
  const recovery = withRecovery ? recoverAndValidate(lab.training, lab.committed) : null
  return lab.log.append({
    scenario,
    frozenStep: lab.committed.globalStep,
    sourceTopologyVersion: plan.sourceTopologyVersion,
    targetTopologyVersion: plan.targetTopologyVersion,
    inputCheckpointDigest: plan.inputCheckpointDigest,
    confirmedShards: plan.confirmedShards,
    failedPhases: extra.failedPhases ?? [],
    cancelledSnapshots: extra.cancelledSnapshots ?? plan.excludedSnapshots.filter((item) => item.status === 'cancelled').map((item) => item.id),
    capacity,
    stateSummary: summarizeState(),
    recovery: recovery ? { ok: recovery.ok, step: recovery.step, checked: recovery.checked, matched: recovery.matched } : null,
    notes: extra.notes ?? [],
  })
}

export function createLab(nodes = 4, partitioned = true): Lab {
  const training = new TrainingRun('run-0248', 48200)
  const coordinator = new SnapshotCoordinator(training)
  const log = new RunLog()
  const lab: Lab = {
    training,
    coordinator,
    log,
    committed: null as unknown as CheckpointManifest,
    sourceTopologyVersion: topologyVersion(nodes, partitioned),
  }
  // Baseline: a clean snapshot commits at the frozen step before any drill.
  const baseline = coordinator.begin()
  baseline.captureParams()
  baseline.captureOptimizer()
  for (const shard of seedShards) baseline.writeShard(shard.id)
  lab.committed = baseline.seal()
  recordFor(lab, '基线快照提交', nodes, partitioned, { notes: ['参数、优化器状态与全局步在同一逻辑时点冻结'] })
  return lab
}

// Scenario A — the training step advances while the snapshot is being built.
// Every captured part must still reference the frozen step; a probe that tries
// to mix live state is rejected and its snapshot can never seal.
export function runStepDriftScenario(lab: Lab, nodes: number, partitioned: boolean): RunRecord {
  const builder = lab.coordinator.begin()
  const frozenStep = builder.frozenStep
  builder.captureParams()
  lab.training.advance(3) // training keeps moving: 48,200 -> 48,203
  builder.captureOptimizer()
  for (const shard of seedShards) builder.writeShard(shard.id)
  lab.committed = builder.seal()

  // Guard probe: a sibling snapshot that attempts to read live (newer) state.
  const probe = lab.coordinator.begin()
  probe.captureParams()
  lab.training.advance(2)
  let guardNote = 'guard did not fire'
  try {
    probe.writeShardAt('S0', lab.training.step)
  } catch (error) {
    if (error instanceof SnapshotConsistencyError) guardNote = `已拒绝混入 step ${lab.training.step} 的新状态（冻结于 ${probe.frozenStep}）`
  }
  const failedPhases = probe.failedPhases.map((failure) => `${probe.id}:${failure.phase} — ${failure.reason}`)
  return recordFor(lab, '生成中途训练步变化', nodes, partitioned, {
    failedPhases,
    notes: [
      `快照生成期间训练步 ${frozenStep} → ${lab.training.step}，清单仍冻结于 step ${frozenStep}`,
      guardNote,
      `探针快照 ${probe.id} 状态=${probe.status}，未进入迁移计划`,
    ],
  })
}

// Scenario B — the snapshot is cancelled mid-generation. It must not enter
// the migration plan; the plan keeps using the last committed checkpoint.
export function runCancelScenario(lab: Lab, nodes: number, partitioned: boolean): RunRecord {
  const builder = lab.coordinator.begin()
  const frozenStep = builder.frozenStep
  builder.captureParams()
  builder.writeShard('S0')
  builder.writeShard('S1')
  builder.cancel('operator abort during write-shards')
  const failedPhases = builder.failedPhases.map((failure) => `${builder.id}:${failure.phase} — ${failure.reason}`)
  return recordFor(lab, '取消快照', nodes, partitioned, {
    failedPhases,
    cancelledSnapshots: [builder.id],
    notes: [
      `快照 ${builder.id} 在 write-shards 阶段被取消（冻结步 ${frozenStep}）`,
      '已取消快照不得进入迁移计划，迁移继续使用最近已提交检查点',
    ],
  })
}

// Re-validation after parameters (node count / sharding mode) change.
export function revalidateAfterParamChange(lab: Lab, nodes: number, partitioned: boolean): RunRecord {
  return recordFor(lab, '参数变更重新验证', nodes, partitioned, {
    notes: [`目标拓扑重算为 ${topologyVersion(nodes, partitioned)}，容量、状态摘要与恢复结论已重新验证`],
  })
}

export function labViews(lab: Lab) {
  return {
    state: trainingStateView(lab.training, lab.committed),
    recovery: recoverAndValidate(lab.training, lab.committed),
    summary: summarizeState(),
  }
}
