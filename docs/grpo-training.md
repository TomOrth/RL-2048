# Fresh-game GRPO experiment

This guide collects new games through the local OpenEnv 2048 environment, freezes continuation-based action rewards, and trains two matched GRPO runs from the merged Qwen3-1.7B SFT checkpoint. One run adds the corner bonus; the other is score-only. The collector, reward table, and trainer are separate so the same fresh boards and frozen score scale drive both conditions.

## Model and runtime

The HF starting model is the merged checkpoint at `artifacts/models/qwen3-1.7b-sft-2048`, described by its metadata as an unquantized BF16 `Qwen3ForCausalLM` export with tokenizer, chat template, safetensors index, and weights. The saved SFT report does not establish numerical equivalence between this Transformers export and the MLX model. Preflight checks structure and provenance; it does not load weights or establish parity. Before interpreting results as behavior-preserving SFT continuation, compare HF and MLX decisions on the same boards using the evaluation commands below. The GRPO run creates a fresh PEFT LoRA adapter over the fused checkpoint; it does not reuse the MLX adapter files.

Training uses TRL 0.27.1 and supports one NVIDIA CUDA GPU on Linux x86_64. Unsloth is the preferred model-loading backend on that host; `backend: "trl"` selects the Transformers fallback. Install and run on the CUDA host, where PyTorch must resolve to a CUDA-enabled build:

```sh
# Preferred backend; Unsloth is Linux x86_64 only
uv sync --locked --project experiments/grpo --extra unsloth

# Fallback environment without Unsloth
uv sync --locked --project experiments/grpo
```

Unsloth must be imported before Transformers/TRL; the trainer preserves that order. The optional Unsloth dependency and platform constraints are recorded in [the GRPO environment](../experiments/grpo/pyproject.toml). See the [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide) and [TRL 0.27.1 GRPOTrainer documentation](https://huggingface.co/docs/trl/v0.27.1/en/grpo_trainer). This environment has not been installed or validated on macOS; use its separate CPU OpenEnv environment for collection smoke tests. There is no CUDA training path on the project Mac.

## 1. Collect new games

The collector starts fresh games through the official OpenEnv SDK wrapper over the repository's game engine. By default it uses the fused SFT HF policy; `greedy` and `random` are lightweight alternatives for smoke tests. It continues after reaching 2048, samples at most 32 boards per game across game stages, and records terminal, capped, and failed episodes in the manifest. Collection seeds are deterministically derived from the root seed and checked against the reserved development and final seed sets. Use a new output directory for each collection run.

On macOS, the isolated environment exercises the SDK-backed local collector without installing Torch or model dependencies:

```sh
uv sync --locked --project experiments/openenv
uv run --locked --project experiments/openenv python -m experiments.grpo.collect \
  --policy random --games 2 --boards-per-game 4 --max-moves 10000 \
  --seed 2048 --output data/grpo-openenv-smoke
```

For a separate server process, start `uv run --locked --project experiments/openenv python -m experiments.openenv.server --host 127.0.0.1 --port 8001`. The collector defaults to the local in-process environment; to exercise its synchronous OpenEnv client against that server, pass `--env-url http://127.0.0.1:8001` to the collection command. The random-policy command is a protocol and artifact smoke test, not training data for a model comparison.

On the CUDA host, collect the first HF-policy batch:

```sh
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.collect \
  --policy hf --games 8 --boards-per-game 32 --max-moves 10000 \
  --seed 2048 --output data/grpo-fresh
```

For a later round, use the latest candidate adapter and a new collection seed:

```sh
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.collect \
  --policy hf --adapter-path runs/grpo-corner/adapter \
  --games 8 --boards-per-game 32 --max-moves 10000 \
  --seed 4096 --output data/grpo-fresh-round-2
```

The collector writes `train.records.jsonl`, `trainingseeds.json`, and `manifest.json`. These are policy-generated decision states, not expert labels. The manifest carries source hashes, collection policy identity, per-game outcomes, and seed-isolation evidence. For successive rounds, recollect from the latest checkpoint with fresh training seeds. In this first experiment, keep the continuation scorer fixed at the original SFT checkpoint so the Q reward remains comparable across policy versions. Each matched comparison freezes its own calibration scale; recalibrating for another round creates a new experiment. The training configs still start fresh adapters from the fused SFT checkpoint; collecting with a later adapter does not automatically resume that adapter's training.

## 2. Freeze Q and reward data

Prepare one reward package from the fresh training records. The default selects 32 training prompts and up to eight distinct train boards for calibration; omit development records initially so the prompt and calibration pools use training games only. Each action's Q value is the expected total score gain from eight complete-game continuations of the fixed SFT policy. This uses whole-game return, with a 10,000-move safety cap; the CLI does not treat a cutoff as terminal. The scorer greedily ranks complete legal JSON actions including EOS. Its chosen action can differ from MLX until HF/MLX parity has been measured.

```sh
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.prepare \
  --train-records data/grpo-fresh/train.records.jsonl \
  --train-manifest data/grpo-fresh/manifest.json \
  --output data/grpo-rewards \
  --continuation-factory experiments.grpo.policy:HFContinuationPolicy \
  --continuation-kwargs '{"device":"cuda","dtype":"float32"}' \
  --continuation-id qwen3-1.7b-sft-frozen \
  --rollouts 8 --train-limit 32 --calibration-size 8 \
  --corner-weight 0.10
```

Reward preparation is the expensive part: cost scales with unique calibration/training boards, legal actions, rollout count, and game length. Start with these bounded defaults and inspect the printed progress and manifest before increasing them. Calibration estimates `C` from reliable paired differences in Q between legal actions and refuses to proceed unless it finds at least three gaps with absolute mean at least two paired standard errors. It freezes this same `C` across the score-only and score-plus-corner rewards. Use the same package for both runs; do not prepare a separate table for the control.

The corner feature is measured on the deterministic post-slide, pre-spawn board. The initial corner coefficient is 0.10. Optional follow-up variants can independently test snake-order weight 0.05 or emptiness weight 0.05; do not combine them automatically. The available flags are `--snake-weight` and `--emptiness-weight`. See [reward-design decisions](grpo-reward-design.md) for definitions and limitations.

Preparation writes `prompts.jsonl`, `reward_table.jsonl`, `calibration.jsonl`, and a provenance manifest with source, model, configuration, and output hashes. It rejects reused output directories. Train records must match the collection manifest's `train` split; if development records are added later, only their `valid` role is permitted and they may contribute to calibration, never training prompts. Keep the final seed set out of both collection and calibration.

## 3. Train matched conditions

The checked-in configs share the same starting model, collection-derived prompt set, frozen Q table and `C`, seed, group size, optimizer, sampling settings, LoRA shape, invalid-output penalty, and step count. They differ only in which reward field is optimized and in their output directory. Their `expected_prompt_source` requires `openenv_fresh_games`, so preflight rejects an older reward package prepared from SFT boards. GRPO samples eight unconstrained next-action completions for each board; malformed JSON and illegal directions receive a separate -1 protocol penalty. This is not constrained decoding.

```sh
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.train \
  --config experiments/configs/grpo-corner.json --preflight-only
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.train \
  --config experiments/configs/grpo-corner.json

uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.train \
  --config experiments/configs/grpo-score-only.json --preflight-only
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.train \
  --config experiments/configs/grpo-score-only.json
```

Preflight verifies paths, provenance, hashes, and row consistency while skipping heavyweight model imports. It does not prove that the model loads. A training run writes the adapter and config, completion audit records, and sampled-token likelihood diagnostics. The initial settings use eight generations per prompt, temperature 1/top-p 1, rank-16 Q/V LoRA, 500 steps, and no reward scaling (`beta=0`). These are starting settings, not tuned choices. Compare the completion logs for validity, diversity, and reward spread before interpreting optimization results.

This integration uses OpenEnv to collect fresh episodes, while TRL GRPO operates on a fixed dataset of next-action prompts and a prepared reward table. It does not run the whole game as an interactive episode for each GRPO rollout, nor does it use TRL's newer environment-factory/tool-calling path. The frozen SFT continuation is held constant initially to isolate the policy change. Fresh collection between rounds updates the prompt distribution but does not make the score scorer on-policy.

## 4. Evaluate

Compare the fused SFT baseline and both trained adapters on identical development games using the HF evaluation policy:

```sh
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.evaluation.run \
  --policy hf --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-sft-hf-development.json
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.evaluation.run \
  --policy hf --adapter-path runs/grpo-corner/adapter --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-grpo-corner-development.json
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.evaluation.run \
  --policy hf --adapter-path runs/grpo-score-only/adapter --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-grpo-score-only-development.json
```

Compare score distributions, lower-tail scores, tile-reach rates, failures, and caps; retain the SFT baseline. Select only on development seeds, and use the untouched final set once after selection. Identical starting seeds do not imply identical trajectories after policies choose different actions. The evaluation policy supports `--policy hf` over the fused checkpoint and optional `--adapter-path`. For direct HF/MLX action-agreement checks on identical validation boards:

```sh
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --adapter-path runs/sft-pilot --limit 0 --batch-size 1 \
  --boards data/sft-pilot/valid.records.jsonl --board-limit 100 \
  --output runs/baselines/qwen-sft-mlx-boards.json
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.evaluation.run \
  --policy hf --limit 0 --batch-size 1 \
  --boards data/sft-pilot/valid.records.jsonl --board-limit 100 \
  --output runs/baselines/qwen-sft-hf-boards.json
```

Decision agreement is not numerical logit parity. This document describes an initial experiment, not a measured GRPO result: local SDK smoke checks do not validate CUDA training, HF/MLX parity, or gameplay improvement. The weights remain hypotheses; corner retention alone is not success.

## Verification performed

OpenEnv 0.6.0 is pinned under its published package name, `openenv`, in both isolated environments. The CPU SDK environment was installed and exercised on the project Mac; the CUDA dependency lock also resolves with OpenEnv included.

All 148 backend and experiment tests passed with the SDK installed. Tests cover session isolation, exact JSON snapshot/RNG restoration, continuation beyond 2048, capped versus terminal games, strict actions, fresh seed protection, and collection-to-trainer provenance. Mypy and Ruff passed as well. Reproduce the full SDK checks from the repository root:

```sh
uv run --locked --project experiments/openenv python -m pytest -q
uv run mypy
uv run ruff check backend experiments examples
```

A separate localhost smoke used the real synchronous OpenEnv client against a running server. Two sessions were isolated and snapshot replay reproduced the same next board and score. Local and remote collection produced byte-identical records for two complete random-policy games. Eight sampled prompts then passed full-game reward preparation, calibration, and input validation with a greedy continuation baseline. This checks the pipeline; its baseline rewards are not the SFT reward calibration and no model training was performed.
