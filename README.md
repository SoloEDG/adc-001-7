# adc-001 Checkpoint Transfer Lab

Local run

```bash
npm ci
npm run dev
```

Container run

```bash
docker compose up --build
```

The workbench runs deterministic checkpoint migration scenarios in the browser. Tensor and optimizer digests are sample data.

## Snapshot consistency verification

```bash
npm run verify
```

`scripts/verify-snapshots.ts` runs the consistency drills once each and exits non-zero on failure:

- **生成中途训练步变化** — the training step advances (48,200 → 48,205) while the snapshot is being built; the manifest, params/optimizer digests and every shard stay frozen at the logical point in time, and a probe that tries to mix newer state is rejected (its snapshot can never seal).
- **取消快照** — a snapshot cancelled mid-generation is excluded from the migration plan, which keeps using the last committed checkpoint.
- The manifest, the training-state view and the recovery validation all report the same frozen step.
- After changing parameters (worker count), capacity, the state summary and the recovery conclusion are re-validated and appended as a new run.

Run records are append-only: in memory (`RunLog` deep-freezes each record) and on disk (`run-records/run-NNNN.json`, existing files are never overwritten). Each record keeps the source/target topology versions, the input checkpoint digest, confirmed shards and failed phases.
