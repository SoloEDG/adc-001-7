import { seedShards, type NodeSlot } from './domain.ts'

// ---------------------------------------------------------------------------
// Deterministic hashing (FNV-1a, 32-bit) — digests are pure functions of the
// logical step, so state from different steps can never silently compare equal.
// ---------------------------------------------------------------------------
export function fnv1a(input: string): string {
  let hash = 0x811c9dc5
  for (let index = 0; index < input.length; index += 1) {
    hash ^= input.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193)
  }
  return (hash >>> 0).toString(16).padStart(8, '0')
}

// ---------------------------------------------------------------------------
// TrainingRun — the live training process. Its global step keeps advancing
// while snapshots are being generated.
// ---------------------------------------------------------------------------
export class TrainingRun {
  readonly runId: string
  step: number

  constructor(runId: string, startStep: number) {
    this.runId = runId
    this.step = startStep
  }

  advance(count = 1): number {
    this.step += count
    return this.step
  }

  paramsDigestAt(step: number): string {
    return fnv1a(`${this.runId}|params|${step}`)
  }

  optimizerDigestAt(step: number): string {
    return fnv1a(`${this.runId}|optimizer|${step}`)
  }

  shardTensorDigestAt(shardId: string, step: number): string {
    return fnv1a(`${this.runId}|tensor|${shardId}|${step}`)
  }

  shardOptimizerDigestAt(shardId: string, step: number): string {
    return fnv1a(`${this.runId}|opt|${shardId}|${step}`)
  }
}

// ---------------------------------------------------------------------------
// Snapshot builder — freezes a logical point in time and refuses to mix state
// from any other step into the snapshot.
// ---------------------------------------------------------------------------
export type SnapshotPhase = 'freeze' | 'capture-params' | 'capture-optimizer' | 'write-shards' | 'seal'
export type SnapshotStatus = 'building' | 'committed' | 'cancelled' | 'failed'

export interface PhaseFailure {
  phase: SnapshotPhase
  reason: string
}

export class SnapshotConsistencyError extends Error {
  readonly phase: SnapshotPhase

  constructor(phase: SnapshotPhase, message: string) {
    super(message)
    this.name = 'SnapshotConsistencyError'
    this.phase = phase
  }
}

export interface ShardCapture {
  id: string
  bytes: number
  optimizerBytes: number
  tensorDigest: string
  optimizerDigest: string
  step: number
}

export interface CheckpointManifest {
  id: string
  globalStep: number
  paramsDigest: string
  optimizerDigest: string
  shards: ShardCapture[]
  digest: string
  status: 'committed'
}

export class SnapshotBuilder {
  readonly id: string
  readonly run: TrainingRun
  readonly frozenStep: number
  status: SnapshotStatus = 'building'
  readonly failedPhases: PhaseFailure[] = []
  readonly completedPhases: SnapshotPhase[] = ['freeze']
  readonly shardCaptures: ShardCapture[] = []
  manifest: CheckpointManifest | null = null
  private paramsDigest: string | null = null
  private optimizerDigest: string | null = null
  private currentPhase: SnapshotPhase = 'capture-params'

  constructor(run: TrainingRun, id: string) {
    this.run = run
    this.id = id
    // The logical point in time is frozen here: params, optimizer state and
    // global step captured later must all reference exactly this step.
    this.frozenStep = run.step
  }

  private ensureBuilding(phase: SnapshotPhase): void {
    if (this.status !== 'building') {
      throw new SnapshotConsistencyError(phase, `snapshot ${this.id} is ${this.status}, phase ${phase} rejected`)
    }
  }

  captureParams(): string {
    const phase: SnapshotPhase = 'capture-params'
    this.ensureBuilding(phase)
    this.paramsDigest = this.run.paramsDigestAt(this.frozenStep)
    this.completedPhases.push(phase)
    this.currentPhase = 'capture-optimizer'
    return this.paramsDigest
  }

  captureOptimizer(): string {
    const phase: SnapshotPhase = 'capture-optimizer'
    this.ensureBuilding(phase)
    this.optimizerDigest = this.run.optimizerDigestAt(this.frozenStep)
    this.completedPhases.push(phase)
    this.currentPhase = 'write-shards'
    return this.optimizerDigest
  }

  writeShard(shardId: string): ShardCapture {
    return this.writeShardAt(shardId, this.frozenStep)
  }

  writeShardAt(shardId: string, step: number): ShardCapture {
    const phase: SnapshotPhase = 'write-shards'
    this.ensureBuilding(phase)
    if (step !== this.frozenStep) {
      // Fail closed: a snapshot that tried to mix newer state can never seal.
      const reason = `refused to mix state from step ${step} into snapshot frozen at step ${this.frozenStep}`
      this.failedPhases.push({ phase, reason })
      this.status = 'failed'
      throw new SnapshotConsistencyError(phase, reason)
    }
    const shard = seedShards.find((item) => item.id === shardId)
    if (!shard) {
      this.failedPhases.push({ phase, reason: `unknown shard ${shardId}` })
      this.status = 'failed'
      throw new SnapshotConsistencyError(phase, `unknown shard ${shardId}`)
    }
    const capture: ShardCapture = {
      id: shard.id,
      bytes: shard.bytes,
      optimizerBytes: shard.optimizerBytes,
      tensorDigest: this.run.shardTensorDigestAt(shardId, step),
      optimizerDigest: this.run.shardOptimizerDigestAt(shardId, step),
      step,
    }
    if (!this.shardCaptures.some((item) => item.id === shardId)) this.shardCaptures.push(capture)
    if (!this.completedPhases.includes(phase)) this.completedPhases.push(phase)
    return capture
  }

  cancel(reason = 'cancelled by operator'): void {
    if (this.status !== 'building') return
    this.status = 'cancelled'
    this.failedPhases.push({ phase: this.currentPhase, reason })
  }

  seal(): CheckpointManifest {
    const phase: SnapshotPhase = 'seal'
    this.ensureBuilding(phase)
    if (this.failedPhases.length > 0) {
      this.status = 'failed'
      throw new SnapshotConsistencyError(phase, `snapshot ${this.id} has failed phases and cannot seal`)
    }
    if (!this.paramsDigest || !this.optimizerDigest || this.shardCaptures.length === 0) {
      this.status = 'failed'
      throw new SnapshotConsistencyError(phase, `snapshot ${this.id} is incomplete`)
    }
    const paramsOk = this.paramsDigest === this.run.paramsDigestAt(this.frozenStep)
    const optimizerOk = this.optimizerDigest === this.run.optimizerDigestAt(this.frozenStep)
    const shardsOk = this.shardCaptures.every(
      (capture) =>
        capture.step === this.frozenStep &&
        capture.tensorDigest === this.run.shardTensorDigestAt(capture.id, this.frozenStep) &&
        capture.optimizerDigest === this.run.shardOptimizerDigestAt(capture.id, this.frozenStep),
    )
    if (!paramsOk || !optimizerOk || !shardsOk) {
      this.failedPhases.push({ phase, reason: 'consistency invariant violated at seal' })
      this.status = 'failed'
      throw new SnapshotConsistencyError(phase, `snapshot ${this.id} mixes state from different steps`)
    }
    const shards = [...this.shardCaptures].sort((a, b) => a.id.localeCompare(b.id))
    const manifest: CheckpointManifest = {
      id: `ckpt-${this.frozenStep}-${this.id}`,
      globalStep: this.frozenStep,
      paramsDigest: this.paramsDigest,
      optimizerDigest: this.optimizerDigest,
      shards,
      digest: '',
      status: 'committed',
    }
    manifest.digest = fnv1a(
      [
        manifest.id,
        String(manifest.globalStep),
        manifest.paramsDigest,
        manifest.optimizerDigest,
        ...shards.map((shard) => `${shard.id}:${shard.tensorDigest}:${shard.optimizerDigest}@${shard.step}`),
      ].join('|'),
    )
    this.manifest = manifest
    this.status = 'committed'
    this.completedPhases.push('seal')
    return manifest
  }
}

export class SnapshotCoordinator {
  readonly run: TrainingRun
  readonly snapshots: SnapshotBuilder[] = []
  private seq = 0

  constructor(run: TrainingRun) {
    this.run = run
  }

  begin(): SnapshotBuilder {
    this.seq += 1
    const builder = new SnapshotBuilder(this.run, `snap-${String(this.seq).padStart(3, '0')}`)
    this.snapshots.push(builder)
    return builder
  }

  latestCommitted(): CheckpointManifest | null {
    for (let index = this.snapshots.length - 1; index >= 0; index -= 1) {
      const manifest = this.snapshots[index].manifest
      if (this.snapshots[index].status === 'committed' && manifest) return manifest
    }
    return null
  }
}

// ---------------------------------------------------------------------------
// Migration plan — only committed snapshots enter; cancelled/failed/building
// snapshots are listed as excluded and contribute nothing.
// ---------------------------------------------------------------------------
export interface PlanAssignment {
  shardId: string
  targetNode: string
  bytes: number
  optimizerBytes: number
}

export interface MigrationPlan {
  inputCheckpointDigest: string
  frozenStep: number
  sourceTopologyVersion: string
  targetTopologyVersion: string
  assignments: PlanAssignment[]
  confirmedShards: string[]
  excludedSnapshots: { id: string; status: SnapshotStatus }[]
}

export function buildMigrationPlan(
  coordinator: SnapshotCoordinator,
  targetSlots: NodeSlot[],
  sourceTopologyVersion: string,
  targetTopologyVersion: string,
): MigrationPlan {
  const excludedSnapshots = coordinator.snapshots
    .filter((snapshot) => snapshot.status !== 'committed')
    .map((snapshot) => ({ id: snapshot.id, status: snapshot.status }))
  const manifest = coordinator.latestCommitted()
  if (!manifest) {
    return {
      inputCheckpointDigest: '',
      frozenStep: -1,
      sourceTopologyVersion,
      targetTopologyVersion,
      assignments: [],
      confirmedShards: [],
      excludedSnapshots,
    }
  }
  const assignments: PlanAssignment[] = []
  for (const slot of targetSlots) {
    for (const shardId of slot.shards) {
      const capture = manifest.shards.find((shard) => shard.id === shardId)
      if (capture) {
        assignments.push({ shardId, targetNode: slot.id, bytes: capture.bytes, optimizerBytes: capture.optimizerBytes })
      }
    }
  }
  return {
    inputCheckpointDigest: manifest.digest,
    frozenStep: manifest.globalStep,
    sourceTopologyVersion,
    targetTopologyVersion,
    assignments,
    confirmedShards: assignments.map((assignment) => assignment.shardId),
    excludedSnapshots,
  }
}

// ---------------------------------------------------------------------------
// Validation: capacity, state summary, recovery, training-state view.
// ---------------------------------------------------------------------------
export interface CapacityNode {
  id: string
  used: number
  capacity: number
  ok: boolean
}

export function validateCapacity(slots: NodeSlot[]): { ok: boolean; nodes: CapacityNode[] } {
  const nodes = slots.map((slot) => {
    const used = slot.shards.reduce((sum, shardId) => {
      const shard = seedShards.find((item) => item.id === shardId)
      return sum + (shard ? shard.bytes + shard.optimizerBytes : 0)
    }, 0)
    return { id: slot.id, used, capacity: slot.capacity, ok: used <= slot.capacity }
  })
  return { ok: nodes.every((node) => node.ok), nodes }
}

export interface StateSummary {
  tensorGB: number
  optimizerGB: number
  totalGB: number
  shardCount: number
}

export function summarizeState(): StateSummary {
  const tensorGB = seedShards.reduce((sum, shard) => sum + shard.bytes, 0)
  const optimizerGB = seedShards.reduce((sum, shard) => sum + shard.optimizerBytes, 0)
  return { tensorGB, optimizerGB, totalGB: tensorGB + optimizerGB, shardCount: seedShards.length }
}

export interface RecoveryRow {
  shardId: string
  expectedTensor: string
  actualTensor: string
  optimizerOk: boolean
  step: number
  ok: boolean
}

export interface RecoveryReport {
  ok: boolean
  step: number
  checked: number
  matched: number
  rows: RecoveryRow[]
}

export function recoverAndValidate(run: TrainingRun, manifest: CheckpointManifest): RecoveryReport {
  const rows = manifest.shards.map((capture) => {
    const actualTensor = run.shardTensorDigestAt(capture.id, manifest.globalStep)
    const actualOptimizer = run.shardOptimizerDigestAt(capture.id, manifest.globalStep)
    const ok = actualTensor === capture.tensorDigest && actualOptimizer === capture.optimizerDigest && capture.step === manifest.globalStep
    return {
      shardId: capture.id,
      expectedTensor: capture.tensorDigest,
      actualTensor,
      optimizerOk: actualOptimizer === capture.optimizerDigest,
      step: manifest.globalStep,
      ok,
    }
  })
  const matched = rows.filter((row) => row.ok).length
  return { ok: matched === rows.length && rows.length > 0, step: manifest.globalStep, checked: rows.length, matched, rows }
}

export interface TrainingStateView {
  runId: string
  liveStep: number
  frozenStep: number
  committedManifestDigest: string
}

export function trainingStateView(run: TrainingRun, manifest: CheckpointManifest | null): TrainingStateView {
  return {
    runId: run.runId,
    liveStep: run.step,
    frozenStep: manifest ? manifest.globalStep : -1,
    committedManifestDigest: manifest ? manifest.digest : '',
  }
}

export function topologyVersion(nodes: number, partitioned: boolean): string {
  return `topo-n${nodes}-${partitioned ? 'sharded' : 'replicated'}`
}

// ---------------------------------------------------------------------------
// Run records — append-only. Records are deep-frozen on append; the log
// exposes copies only, so historical runs can never be overwritten.
// ---------------------------------------------------------------------------
export interface RunRecord {
  runId: string
  scenario: string
  frozenStep: number
  sourceTopologyVersion: string
  targetTopologyVersion: string
  inputCheckpointDigest: string
  confirmedShards: string[]
  failedPhases: string[]
  cancelledSnapshots: string[]
  capacity: { ok: boolean; nodes: CapacityNode[] } | null
  stateSummary: StateSummary
  recovery: { ok: boolean; step: number; checked: number; matched: number } | null
  notes: string[]
}

function deepFreeze(value: unknown): void {
  if (value && typeof value === 'object') {
    for (const key of Object.keys(value)) deepFreeze((value as Record<string, unknown>)[key])
    Object.freeze(value)
  }
}

export class RunLog {
  private seq = 0
  private items: RunRecord[] = []

  append(record: Omit<RunRecord, 'runId'>): RunRecord {
    this.seq += 1
    const full = { ...structuredClone(record), runId: `run-${String(this.seq).padStart(4, '0')}` } as RunRecord
    deepFreeze(full)
    this.items.push(full)
    return structuredClone(full) as RunRecord
  }

  records(): RunRecord[] {
    return this.items.map((item) => structuredClone(item)) as RunRecord[]
  }

  get size(): number {
    return this.items.length
  }
}
