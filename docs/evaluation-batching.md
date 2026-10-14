# Batched evaluation

MLX evaluation defaults to `--batch-size 8`. One loaded model handles up to eight independent boards at a time. Candidate scoring batches both board-specific prompt prefill and the legal JSON/EOS completions. The gameplay scheduler keeps up to eight games active and refills finished slots; each game retains its own seeded tile-spawn RNG. Raw diagnostic generation uses MLX-LM's `batch_generate` with greedy sampling, thinking disabled, and a 64-token cap.

Use `--batch-size 1` to retain the original sequential inference path. Keep the same batch size for base and adapted evaluations. Comparison and figure export reject reports with different batch sizes, and interpret older reports without this field as size 1. Batching changes floating-point operation shapes, so identical outputs across every possible board are not guaranteed.

## Local checks on October 11, 2026

The base Qwen3-1.7B checkpoint and the completed pilot adapter were checked separately on nine development boards from `data/sft-pilot/valid.records.jsonl`, including mixed legal-action sets. Batch size 8 produces one full batch and a final one-board batch. The checks used FP32 inference, cached system prefixes, exact JSON/EOS completion scoring, and warm-up calls before timing. Each path was measured once; model loading and warm-up were excluded.

| Checkpoint | Sequential scoring | Batched scoring | Scoring speedup | Sequential raw generation | Batched raw generation | Generation speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1.416 s | 0.653 s | 2.17× | 2.744 s | 0.706 s | 3.89× |
| Pilot adapter | 1.466 s | 0.649 s | 2.26× | 2.624 s | 0.675 s | 3.89× |

Both checkpoints matched all nine chosen actions and all nine raw decoded completions. All 33 legal-action scores per checkpoint were within the configured `1e-4` absolute tolerance; the largest difference was approximately `5.72e-5` for each checkpoint. These are small method-level checks, not estimates for a full 100-game/2,000-board run or evidence of gameplay improvement. Output lengths, prompt lengths, memory pressure, and batch occupancy affect throughput.

The local reports are stored under the ignored `runs/batching-checks/` directory as `base-batch8.json` and `pilot-batch8.json`. A real CLI board-only run also checked the default of eight and a final partial batch in `base-default-cli.json`. Nine real pilot-adapter games capped at 12 moves matched their sequential score, maximum tile, move count, status, and seed in `pilot-game-scheduler.json`; this checks scheduler integration without claiming complete-game equivalence. Unit tests compare complete seeded games using a deterministic policy, check slot refill and seed ordering, expose inference failures and invalid output counts, and verify candidate padding masks, tie ordering, and mutable cache isolation without requiring GPU dependencies.

## Reproduce the numerical check

Use fresh output paths:

```sh
uv run --project experiments/sft python -m experiments.evaluation.verify \
  --batch-only --boards data/sft-pilot/valid.records.jsonl \
  --board-limit 9 --raw-generation \
  --output runs/batching-checks/base-new.json

uv run --project experiments/sft python -m experiments.evaluation.verify \
  --batch-only --adapter-path runs/sft-pilot \
  --boards data/sft-pilot/valid.records.jsonl --board-limit 9 \
  --raw-generation --output runs/batching-checks/pilot-new.json
```

Run the commands sequentially. The verifier records numerical errors, exact-choice and raw-text matches, timings, warm-up counts, selected board identities, source hashes, and dependency versions. It exits nonzero when a comparison fails. Increase `--board-limit` for broader coverage; `--score-atol` changes the numerical tolerance but does not relax the exact-choice or raw-text checks.

## Run the full baseline

Batch size 8 applies without an extra flag:

```sh
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --limit 100 \
  --boards data/sft-pilot/valid.records.jsonl --board-limit 2000 \
  --raw-generation --output runs/baselines/pilot-base-batch8.json
```

For the SFT comparison, add `--adapter-path runs/sft-pilot` and use a separate output file. Existing running processes retain their imported sequential evaluator. Each game action's latency includes the full wall time of its shared batch call; it is not divided by the number of games. Final game records remain in seed-file order even though completed-game progress messages can arrive in a different order.
