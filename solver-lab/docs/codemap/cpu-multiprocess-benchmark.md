# CPU multiprocess benchmark

> Parent: [solver-lab codemap](../../codemap.md) | Related module: [slab-nn-export](./slab-nn-export.md)

## Architecture

The benchmark consumes only the existing `turn_train_forward_v2_gpu_canary256.json` scratch canary and writes all run artifacts below `data/scratch_cpu_multiprocess_v2_64_20260723_resume`. Three completed P1 runs are read as a baseline; P1 is never spawned by the continuation runner.

The PowerShell runner divides the first four canary batches into disjoint worker shards. Each worker reconstructs its assigned batches, solves the CPU v2 orbit-weight game, emits a binary shard plus JSON hashes, and updates a progress sidecar after each completed slot. The parent aggregates records by X hash, compares Y hashes with the P1 baseline, samples Windows system paging counters and worker process counters, and writes one JSON plus one log summary.

Each run has a 240-second hard timeout. Cleanup starts from the runner's own worker PIDs, verifies the worker executable identity, walks only their child process tree, and records the stopped IDs. Timeout or worker-output failure preserves progress and partial shards and produces `INCOMPLETE`.

## Modules

| File | Responsibility |
| --- | --- |
| `crates/slab-nn-export/src/bin/cpu_multiprocess_bench_worker.rs` | Scratch-only CPU shard worker; deterministic v2 sampler/solve, validation, binary/JSON output, per-slot progress. |
| `crates/slab-nn-export/scripts/cpu_multiprocess_benchmark.ps1` | P2/P4/P8 continuation runner; P1 baseline validation, shard scheduling, process-tree timeout cleanup, correctness/Y-hash aggregation, Windows resource counters, JSON/log output. |
| `data/scratch_cpu_multiprocess_v2_64_20260723_resume/` | Continuation-only raw runs and final summary artifacts. |

The benchmark is diagnostic only: `valid_dataset` remains false and no formal model, formal dataset, training job, or e3 solver is touched.
