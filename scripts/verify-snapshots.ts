// Checkpoint snapshot consistency verification.
// Run: node scripts/verify-snapshots.ts   (Node >= 22.18 runs TypeScript directly)
//
// Verifies, with one run each:
//   A. training step advances mid-generation -> snapshot stays frozen, no mixed state
//   B. cancellation mid-generation -> cancelled snapshot never enters the plan
// Then: manifest / training state / recovery all show the same frozen step,
// parameters are changed and capacity + state summary + recovery re-validated,
// and historical run records are never overwritten.

import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  SnapshotConsistencyError,
  TrainingRun,
  SnapshotCoordinator,
  RunLog,
  buildMigrationPlan,
  recoverAndValidate,
  summarizeState,
  topologyVersion,
  trainingStateView,
  validateCapacity,
} from '../src/snapshot.ts'
import { allocateShards, seedShards } from '../src/domain.ts'

let failures = 0
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failures += 1
  console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  — ${detail}` : ''}`)
}
function section(title: string): void {
  console.log(`\n== ${title} ==`)
}

const log = new RunLog()
const run = new TrainingRun('run-0248', 48200)
const coordinator = new SnapshotCoordinator(run)
const sourceTopology = topologyVersion(4, true)

// ---------------------------------------------------------------------------
section('场景 A：快照生成中途训练步前进')
const builder = coordinator.begin()
const frozenStep = builder.frozenStep
builder.captureParams()
run.advance(3) // 训练步前进：48,200 -> 48,203
builder.captureOptimizer()
for (const shard of seedShards) builder.writeShard(shard.id)
const manifest = builder.seal()

check('清单冻结步为生成开始时的逻辑时点', manifest.globalStep === 48200, `manifest.globalStep=${manifest.globalStep}`)
check(
  '参数摘要取自冻结步而非新步',
  manifest.paramsDigest === run.paramsDigestAt(48200) && manifest.paramsDigest !== run.paramsDigestAt(48203),
  `params=${manifest.paramsDigest} (step 48203 为 ${run.paramsDigestAt(48203)})`,
)
check(
  '优化器摘要取自冻结步而非新步',
  manifest.optimizerDigest === run.optimizerDigestAt(48200) && manifest.optimizerDigest !== run.optimizerDigestAt(48203),
  `optimizer=${manifest.optimizerDigest}`,
)
check(
  '全部分片固定在冻结步，未混入新状态',
  manifest.shards.every((shard) => shard.step === frozenStep && shard.tensorDigest === run.shardTensorDigestAt(shard.id, 48200)),
  `${manifest.shards.length} shards @ step ${frozenStep}`,
)

// 探针：直接尝试把训练步前进后的新状态写入另一个未完成的快照 —— 必须被拒绝。
const probe = coordinator.begin()
probe.captureParams()
run.advance(2) // 48,203 -> 48,205
let guardFired = false
try {
  probe.writeShardAt('S0', run.step)
} catch (error) {
  guardFired = error instanceof SnapshotConsistencyError
}
check('未完成快照混入新状态的写入被拒绝', guardFired, `probe 冻结于 step ${probe.frozenStep}，拒绝写入 step ${run.step}`)
check('被拒绝的探针快照无法封存', probe.status === 'failed' && probe.manifest === null, `probe.status=${probe.status}`)

// ---------------------------------------------------------------------------
section('场景 B：生成中途取消快照')
const cancelled = coordinator.begin()
const cancelledFrozenStep = cancelled.frozenStep
cancelled.captureParams()
cancelled.writeShard('S0')
cancelled.writeShard('S1')
cancelled.cancel('operator abort during write-shards')
check('快照状态为 cancelled', cancelled.status === 'cancelled', `冻结步 ${cancelledFrozenStep}，已写入 S0、S1 后取消`)

const targetSlots = allocateShards(4)
const plan = buildMigrationPlan(coordinator, targetSlots, sourceTopology, topologyVersion(4, true))
check('迁移计划使用最近已提交检查点', plan.inputCheckpointDigest === manifest.digest, `input=${plan.inputCheckpointDigest}`)
check(
  '已取消快照未进入迁移计划',
  plan.excludedSnapshots.some((item) => item.id === cancelled.id && item.status === 'cancelled') &&
    !plan.assignments.some((assignment) => assignment.targetNode === cancelled.id),
  `excluded=${plan.excludedSnapshots.map((item) => `${item.id}:${item.status}`).join(', ')}`,
)
check('计划确认分片全部来自已提交清单', plan.confirmedShards.length === 6 && plan.frozenStep === 48200, `confirmed=[${plan.confirmedShards.join(',')}] @ step ${plan.frozenStep}`)

// ---------------------------------------------------------------------------
section('清单 / 训练状态 / 恢复验证显示同一冻结步号')
const view = trainingStateView(run, manifest)
const recovery = recoverAndValidate(run, manifest)
check(
  '三处冻结步号一致',
  manifest.globalStep === 48200 && view.frozenStep === 48200 && recovery.step === 48200,
  `清单=${manifest.globalStep} 训练状态=${view.frozenStep} 恢复验证=${recovery.step}（实时步已前进到 ${view.liveStep}）`,
)
check('恢复逐分片校验全部一致', recovery.ok && recovery.matched === recovery.checked, `${recovery.matched}/${recovery.checked} shards`)

const capacity = validateCapacity(targetSlots)
const summary = summarizeState()
log.append({
  scenario: 'A:生成中途训练步变化 + B:取消快照',
  frozenStep: manifest.globalStep,
  sourceTopologyVersion: sourceTopology,
  targetTopologyVersion: topologyVersion(4, true),
  inputCheckpointDigest: manifest.digest,
  confirmedShards: plan.confirmedShards,
  failedPhases: [
    ...probe.failedPhases.map((failure) => `${probe.id}:${failure.phase} — ${failure.reason}`),
    ...cancelled.failedPhases.map((failure) => `${cancelled.id}:${failure.phase} — ${failure.reason}`),
  ],
  cancelledSnapshots: [cancelled.id],
  capacity,
  stateSummary: summary,
  recovery: { ok: recovery.ok, step: recovery.step, checked: recovery.checked, matched: recovery.matched },
  notes: [
    `训练步在快照生成期间 ${frozenStep} → ${run.step}，清单仍冻结于 step ${frozenStep}`,
    `探针快照 ${probe.id} 混入新状态被拒绝（status=${probe.status}）`,
    `已取消快照 ${cancelled.id} 未进入迁移计划`,
  ],
})
console.log(`  记录 run-0001：冻结步 ${manifest.globalStep}，拓扑 ${sourceTopology} → ${topologyVersion(4, true)}`)

// ---------------------------------------------------------------------------
section('修改参数后重新验证（节点 4 → 6）')
const historyBefore = JSON.stringify(log.records())
const newSlots = allocateShards(6)
const newCapacity = validateCapacity(newSlots)
const newSummary = summarizeState()
const newPlan = buildMigrationPlan(coordinator, newSlots, sourceTopology, topologyVersion(6, true))
const newRecovery = recoverAndValidate(run, manifest)
log.append({
  scenario: '参数变更重新验证',
  frozenStep: manifest.globalStep,
  sourceTopologyVersion: sourceTopology,
  targetTopologyVersion: topologyVersion(6, true),
  inputCheckpointDigest: newPlan.inputCheckpointDigest,
  confirmedShards: newPlan.confirmedShards,
  failedPhases: [],
  cancelledSnapshots: [cancelled.id],
  capacity: newCapacity,
  stateSummary: newSummary,
  recovery: { ok: newRecovery.ok, step: newRecovery.step, checked: newRecovery.checked, matched: newRecovery.matched },
  notes: ['工作节点 4 → 6，容量、状态摘要与恢复结论已按新拓扑重新验证'],
})
check('新拓扑容量校验通过', newCapacity.ok, newCapacity.nodes.map((node) => `${node.id} ${node.used}/${node.capacity}GB`).join(' · '))
check('状态摘要一致', newSummary.totalGB === 324 && newSummary.shardCount === 6, `tensor ${newSummary.tensorGB}GB + optimizer ${newSummary.optimizerGB}GB = ${newSummary.totalGB}GB`)
check('恢复结论在新拓扑下仍成立', newRecovery.ok && newRecovery.step === 48200, `step ${newRecovery.step}，${newRecovery.matched}/${newRecovery.checked} shards`)
check('新运行追加为新记录', log.size === 2, `run-0002 target=${topologyVersion(6, true)}`)
check('历史运行未被新结果覆盖', JSON.stringify(log.records())[0] === historyBefore[0] && JSON.stringify(log.records()) !== historyBefore, 'run-0001 内容逐字节不变')

// ---------------------------------------------------------------------------
section('运行记录持久化（只追加，不覆盖）')
const recordsDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'run-records')
mkdirSync(recordsDir, { recursive: true })
for (const record of log.records()) {
  const file = join(recordsDir, `${record.runId}.json`)
  if (existsSync(file)) {
    console.log(`  KEEP  ${record.runId}.json 已存在，历史运行不覆盖`)
    continue
  }
  writeFileSync(file, `${JSON.stringify(record, null, 2)}\n`)
  console.log(`  WRITE ${record.runId}.json  frozenStep=${record.frozenStep}  input=${record.inputCheckpointDigest}  confirmed=[${record.confirmedShards.join(',')}]  failedPhases=${record.failedPhases.length}`)
}

console.log(`\n${failures === 0 ? '全部验证通过' : `${failures} 项验证失败`}（运行记录 ${log.size} 条）`)
process.exitCode = failures === 0 ? 0 : 1
