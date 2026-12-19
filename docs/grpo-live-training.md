# Running live trajectory training

The live harness plays eight games with the current adapter, calculates their actual outcomes, applies one group update, then generates the next games with the resulting adapter. It does not prepare or query an action-value table. This is categorical GRPO over legal JSON actions, with a trajectory-level advantage; it is not the native TRL tool-call trainer.

Use [the implementation plan](grpo-live-training-plan.md) for the algorithm and [the tutorial comparison](grpo-openenv-comparison.md) for the design tradeoffs. The old frozen-package runner remains available for reproducing previous experiments.

## Environment and preflight

The CUDA configuration uses Linux, a BF16-capable NVIDIA GPU, and the project's pinned Unsloth environment. Apple Silicon also supports FP32 training through Transformers/PEFT on MPS using the separate `experiments/grpo_mps` environment; see the [Mac curriculum commands](grpo-external-curriculum.md#apple-silicon-mac). Existing model and adapter artifacts are required; no model download or cloud provisioning is performed by the runner. Stage the repository, fused SFT checkpoint, incoming adapter, source `run.json` provenance and the score-scale manifest onto persistent storage. Preserve the artifact directory relationships documented in the [previous transfer guide](grpo-iterative-training.md).

To start from pure SFT, set `incoming_adapter_path` to JSON `null`. The loader attaches a fresh rank-16 q/v LoRA with zero initial contribution, so the initial action policy matches the fused SFT checkpoint. No previous GRPO adapter or its provenance file is needed in this mode. The initialization choice is part of resume identity. The curriculum configuration uses this mode; older configurations that name an adapter continue to load it.

From the repository root on the target machine:

```sh
uv sync --project experiments/grpo --extra unsloth --locked
uv run --project experiments/grpo --extra unsloth --locked python -m experiments.grpo.live --config experiments/configs/grpo-live-unsloth.json --preflight-only
```

Preflight checks the original model/adapter lineage, score scale, training/evaluation seed separation, curriculum provenance and code identity. It does not establish that CUDA kernels work or that the training improves game scores.

Run the separate one-group integration smoke before the larger experiment:

```sh
uv run --project experiments/grpo --extra unsloth --locked python -m experiments.grpo.live --config experiments/configs/grpo-live-unsloth-smoke.json --smoke
```

This smoke plays eight complete games and attempts one update, with a 30-minute wall limit and small scoring/gradient microbatches. It retains real game horizons; it does not substitute a tiny move cap. A zero-spread group is reported and produces no optimizer step, so it cannot establish gradient flow by itself. The first target-machine smoke must inspect finite metrics, real adapter changes when gradients are nonzero, save/reload, memory use and recovery.

## Training and recovery

```sh
uv run --project experiments/grpo --extra unsloth --locked python -m experiments.grpo.live --config experiments/configs/grpo-live-unsloth.json
```

Resume the same run after an interruption:

```sh
uv run --project experiments/grpo --extra unsloth --locked python -m experiments.grpo.live --config experiments/configs/grpo-live-unsloth.json --resume
```

Do not run two processes against the same output directory. The run lock rejects this. Keep configuration and implementation identity unchanged when resuming. Budget exhaustion is a resumable stop, not a completed game or evidence that the experiment converged. A safety-capped group is quarantined and cannot contribute a truncated reward.

The default experiment allows up to 512 trajectory attempts and 64 processed groups, with a four-hour wall budget. Interrupted unfinished members consume new attempts when retried. These limits are bounds, not a throughput estimate. An optimizer step occurs only when a group has a nonzero policy gradient; reports distinguish processed groups from actual steps.

Each reporting block contains 64 trajectories: eight starting-board choices with eight branches each. The adapter can update after every eight games. Sixty-four independent starting boards with eight branches each would instead require 512 trajectories.

The runner commits adapter, optimizer, RNG state and the group cursor together. In-progress games resume under their original behavior checkpoint. A crash during an uncommitted update reloads the prior checkpoint and uses the recorded group again; a committed update must never be applied twice. Retain the complete output directory for recovery, not just the adapter subdirectory.

The output root's `commit.json` identifies the authoritative `checkpoint` directory. Its `adapter` subdirectory contains the saved LoRA. Prefer this committed pointer when exporting an adapter; `latest.json` is published before the final commit point and can be ahead after an interrupted write. Per-move collection files and a compact `budget.json` avoid rewriting growing trajectories or coverage reports at every step.

## Reward and board coverage

The default completed-trajectory reward is:

`actual_score_gain / 1164 + 0.50 * mean(corner_after_slide) + 0.80 * mean(empty_fraction_after_slide)`

Features are measured before the random tile spawn. The score excludes historical points at a curriculum start. Geometry bonuses use averages, so they do not grow automatically with game length. This changes the score objective intentionally; use raw game score and tile reach to judge results.

Sampling normalizes the model's complete JSON-plus-EOS likelihoods across legal actions. Training stores and recomputes those categorical probabilities, including their denominator. Evaluation uses the corresponding greedy legal candidate. This mode does not train unconstrained prose or count formatting failures as gameplay decisions.

Six groups per eight-group block start from fresh two-tile boards. Two choose stratified decision boards from recent learner games; an empty replay pool falls back to a fresh start and records why. All subsequent actions are generated anew. Coverage reports count decision boards throughout games, not just the eight starts, and distinguish exact tile sizes rather than combining all tiles above 512.

Optional `external_curriculum` points to a training-only JSON file with `schema_version: 1`, `solver: {name, version}` and `records`. Each record contains a nonnegative `seed`, the complete legal `actions` trace from a fresh game, and its resulting `board`, `score` and `moves`. The loader replays the trace to validate reachability, requires a nonterminal board with a tile of at least 512, hashes the source, and rejects evaluation seeds. This input replaces the last replay slot. No strong teacher or 1024+ source is bundled with this change.

## Reading results

Look at raw score alongside reward components, within-group reward spread, action entropy/KL, ratios and clipping, gradient norms, optimizer steps, unique decision boards, tile strata, attempts, environment moves, scored tokens and elapsed time. A zero-spread group gives no relative reward signal. Legal-action conditioning also makes one-action states uninformative for the policy gradient even though their moves remain part of the game.

Eight fixed development games are a small progress check after each 64 completed trajectories. They cannot establish a modest improvement statistically. Training snapshots and curriculum must never use their seeds or descendants, and final evaluation seeds remain reserved.

Local CPU checks verify mathematical and recovery contracts with synthetic policies and tiny models. They do not verify CUDA/Unsloth execution, GPU throughput or gameplay improvement. The target GPU smoke and the first full reporting block remain operational steps on the chosen machine.

Local verification on October 17, 2026: the lightweight full suite passed 233 tests with 22 optional tests/modules skipped. The Torch-capable environment passed 63 focused live and existing GRPO tests, including actual Qwen3/PEFT gradients, serial/batched scoring parity with the saved tokenizer, eight live groups through replay selection, and interrupted versus uninterrupted update equivalence. Mypy checked 88 source files successfully; Ruff and `git diff --check` passed. Both production and smoke configurations passed artifact preflight. The production loader keeps trainable LoRA in FP32 while the CUDA base uses BF16; its mixed-dtype Unsloth path still requires target-machine verification.

The [published A40 run](https://huggingface.co/tomorth212/qwen3-1.7b-2048-grpo-live) completed 512 trajectories in 64 updates. It used a 12-hour wall limit. The checked-in CUDA configuration defaults to four hours. Set `max_wall_hours` to 12 to match the overnight budget.
