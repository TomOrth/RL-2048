# GRPO training

The primary Mac path uses upstream Hugging Face TRL `GRPOTrainer` on PyTorch MPS. It starts from the merged Qwen3-1.7B SFT checkpoint, collects fresh OpenEnv games, freezes one Q/reward package, and trains matched score-plus-corner and score-only adapters. The training algorithm is provided by TRL; repository code supplies configuration, rewards, and audit logging.

## Upstream TRL GRPO on Apple Silicon

The isolated `experiments/grpo_mps` environment pins TRL 0.27.1, Transformers 4.57.6, PyTorch 2.14.1, Accelerate 1.15.0, PEFT 0.21.2, and OpenEnv 0.6.0. It uses the Apple GPU through MPS, FP32 weights, ordinary PyTorch AdamW, and SDPA attention. vLLM, Liger, Torch compilation, and mixed precision are disabled. The trainer verifies that Accelerate selected MPS instead of silently using CPU. A real two-update run from the SFT export, PEFT adapter save/load, and the MPS evaluation CLI have been verified on the project M3 Max.

**Unsloth limitation:** Mac training support does not currently include GRPO. Its current [Apple Silicon implementation](https://github.com/unslothai/unsloth/blob/main/unsloth/__init__.py) replaces `GRPOTrainer` with a stub raising `NotImplementedError`; its MLX training backend supports SFT. Importing Unsloth on that path can replace TRL's trainer. The Mac GRPO environment therefore uses upstream TRL directly and rejects `backend: "unsloth"` with `device: "mps"`. The separate CUDA backend can still use Unsloth. This was checked against upstream source on October 14, 2026.

The starting policy is `artifacts/models/qwen3-1.7b-sft-2048`: your merged BF16 SFT export, loaded in FP32 for this experiment. A new rank-16 Q/V PEFT LoRA is trained over these frozen SFT weights. It does not retrain the base model or initialize from the unsupervised Qwen checkpoint. The exported tokenizer uses a Transformers 5 special-token field; the loader maps that field for Transformers 4 in memory, preserving token strings, IDs, templates, and checkpoint files.

Run these commands from the repository root, using new output paths:

```sh
uv sync --locked --project experiments/grpo_mps
uv run --locked --project experiments/grpo_mps python -m experiments.grpo.collect \
  --policy hf --device mps --games 16 --boards-per-game 4 --batch-size 8 \
  --exploration-game-fraction 0.25 --exploration-epsilon 0.10 \
  --max-moves 10000 --seed 2048 --output data/grpo-trl-mps-fresh

uv run --locked --project experiments/grpo_mps python -m experiments.grpo.prepare \
  --train-records data/grpo-trl-mps-fresh/train.records.jsonl \
  --train-manifest data/grpo-trl-mps-fresh/manifest.json \
  --output data/grpo-trl-mps-rewards \
  --continuation-factory experiments.grpo.policy:HFContinuationPolicy \
  --continuation-kwargs '{"device":"mps","dtype":"float32"}' \
  --continuation-id qwen3-1.7b-sft-trl-mps-frozen \
  --rollouts 8 --train-limit 32 --calibration-size 8 --corner-weight 0.10

uv run --locked --project experiments/grpo_mps python -m experiments.grpo.train \
  --config experiments/configs/grpo-trl-mps-corner.json --preflight-only
uv run --locked --project experiments/grpo_mps python -m experiments.grpo.train \
  --config experiments/configs/grpo-trl-mps-corner.json
uv run --locked --project experiments/grpo_mps python -m experiments.grpo.train \
  --config experiments/configs/grpo-trl-mps-score-only.json
```

Stage 2 displays a tqdm bar in interactive terminals automatically. The label identifies the calibration or training-reward phase and board number; the bar counts completed continuation results for that board and shows elapsed time and an approximate ETA after results start arriving. Its detail line shows the fixed first action, sample number, current game's moves (`m`), accumulated score gain (`s`), and cached-result count (`c`). Move updates keep the display active during a long first rollout. A game's length is unknown, so the safety cap is never shown as a percentage. Redirected output receives plain-text updates approximately every ten seconds between model calls and at each board's start and finish. `--no-progress` disables bars while retaining these logs. Cached calibration results advance the later training display without replaying games. Existing processes retain their loaded code and need a new run to show the display.

Collection now targets sixteen independent games with up to four boards per game. Twelve games use the normal SFT policy; four deterministically assigned games take a uniformly random legal move with probability 0.10 at each decision. Random choices use a separate per-decision stream and never consume the environment RNG. A random draw can choose the same direction as the base policy. Set `--exploration-game-fraction 0` for pure SFT collection. These mixture settings are starting heuristics, not measured optimal values.

`--batch-size` defaults to eight active games sharing one loaded model. Each game has its own local OpenEnv instance or remote WebSocket session. The scheduler batches their pending SFT decisions, replaces completed games, and writes records in seed order. Exploratory random actions bypass inference and retain independent RNG streams. Policies without a batch interface fall back to serial policy calls. Progress prints approximately every ten seconds between calls and whenever a game completes. Four retained boards per game still requires playing the episode through termination or its move cap.

HF scoring caches the fixed system prefix, prefills each board once, then scores all its legal JSON-plus-EOS candidates together. Candidate batches are bounded at 32, so larger requests are split into groups of at most eight boards. A bounded cache also reuses scores for repeated exact boards and legal lists. `--batch-size 1` disables batching across games while retaining prompt reuse and batched legal candidates. The collection manifest records policy-call counts and observed batch sizes under `collection.inference`. Batch tensor shapes can introduce small floating-point differences; action agreement is checked separately from score tolerance.

An already-running collector keeps its imported code. Start a new process to use these changes. Collection writes its artifacts after all games finish, so interrupting an older run loses its unsaved progress; avoid two processes targeting the same output directory.

Within each game, the collector balances early/middle/late stages, then empty-cell and maximum-tile ranges. Preparation selects up to 32 exact-distinct boards with at least two legal moves, prioritizing underrepresented games, then games with fewer remaining unique choices, and balancing occupancy/tile margins and stages. The empty-cell bands are 0–3, 4–7, 8–11, and 12–15; maximum-tile bands are ≤32, 64–128, 256–512, and ≥1024. Calibration uses the same coverage heuristic on its permitted train/development pool. Selection uses no rewards or model preferences. Failed-episode records and positions with fewer than two legal moves are excluded; incomplete budgets are reported rather than filled with duplicates. This balances available coverage heuristically and cannot create missing strata.

The collection manifest records the exact exploratory games, per-game random-action counts, and board-selection diagnostics. Preparation records available/selected coverage, duplicate and exclusion counts, any shortfall, and the selected record IDs under `training_selection`. Both reward conditions keep using this one frozen package, so sampling does not vary between the matched runs.

Both configs use the same SFT weights, frozen prompts/Q/C, seed, and optimizer. Only the selected reward field and run name/output differ. The group size is eight sampled unconstrained JSON/text completions per board, temperature 1, top-p 1, top-k disabled, beta 0, and no reward scaling. TRL sums gameplay reward and the separate -1 penalty for malformed/illegal output before computing group-centered advantages. Training uses a microbatch of one with eight gradient-accumulation steps and two iterations per sampled group. `max_steps: 500` counts optimizer updates. Generation still processes eight completions together; lowering the training microbatch does not make generation serial. Complete-game reward preparation is the expensive stage; its progress, safety caps, paired Q calibration, and data isolation are described below.

For a short check, add `--max-steps 2 --output runs/grpo-trl-mps-check` to a training command. Preflight validates artifact provenance without loading the model. A real run records the actual trainer class/device/dtype, TRL metrics, raw completions, exact sampled-token behavior log probabilities, adapter parameter change, and an exact saved-tensor check in `run.json`. Adapters are written under the run's `adapter/` directory. Output directories must be new.

Evaluate the frozen SFT baseline and both adapters with the same MPS policy and development seeds:

```sh
uv run --locked --project experiments/grpo_mps python -m experiments.evaluation.run \
  --policy hf --device mps --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-sft-trl-mps-development.json
uv run --locked --project experiments/grpo_mps python -m experiments.evaluation.run \
  --policy hf --device mps --adapter-path runs/grpo-trl-mps-corner/adapter \
  --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-grpo-trl-mps-corner-development.json
uv run --locked --project experiments/grpo_mps python -m experiments.evaluation.run \
  --policy hf --device mps --adapter-path runs/grpo-trl-mps-score-only/adapter \
  --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-grpo-trl-mps-score-only-development.json
```

The evaluation policy ranks complete legal JSON+EOS actions. Training samples unconstrained text, so validity must be checked separately in completion logs. BF16 fusion and a different runtime can change behavior from the original MLX adapter; retain the fused SFT/MPS baseline for this comparison. Select checkpoints on development seeds and use the reserved final set once afterward. No gameplay improvement is established by a training smoke check.

## Earlier MLX prototype

This custom categorical-action trainer remains available as an earlier implementation. It is not the recommended path for this experiment; the commands above use the upstream TRL trainer.

The MLX trainer optimizes a categorical distribution over the board's legal directions. For each prompt, it scores every legal complete JSON action including EOS once with the same action-scoring definition used by policy evaluation. It divides those summed action log likelihoods by the action temperature, applies a softmax, and draws eight same-board group samples. The sampled action's categorical log probability enters a clipped sequence-level GRPO ratio, and gradients pass through the normalized scores for all legal actions. Each sampled group is held fixed across two optimizer iterations by default: the first ratio is one, and later iterations use the original behavior probabilities so clipping can take effect. This is not token-level GRPO over unconstrained text generation: every sample is a legal direction, so there is no malformed-output repair or invalid-format reward component.

The source policy is the existing Qwen3-1.7B SFT model plus `runs/sft-pilot`. The new MLX LoRA remains trainable, using the SFT adapter's rank-16 Q/V setup on the final 16 layers. The candidate and control must start from the same SFT adapter, use the same prompt set, Q estimates, frozen calibration scale, categorical decoder, and optimizer settings. Their only intended difference is whether the corner feature contributes to the reward. Evaluation uses the repository's normal MLX policy and the saved adapter directory.

This objective differs from the CUDA/TRL path below, which samples text tokens and applies token-level GRPO to parsed next-action completions. Compare MLX candidate and control runs with each other using the same MLX candidate-ranking policy. Do not treat cross-backend results as a controlled comparison.

One model-backed Metal smoke has completed two sampled groups and four optimizer updates, and its adapter passed reload verification. This validates a very short training path only; it does not establish long-run training behavior or gameplay improvement.

### Collect fresh training boards

Use the `mlx` collection policy for the Mac experiment. The collector plays new full games through the local OpenEnv environment, continues after reaching 2048, and records seed isolation and episode outcomes. Use fresh root seeds for later collection rounds. The separate [native MLX environment](../experiments/grpo_mlx/pyproject.toml) pins MLX 0.32.2, MLX-LM 0.32.0, and OpenEnv 0.6.0 without Torch or CUDA.

```sh
uv sync --locked --project experiments/grpo_mlx
uv run --locked --project experiments/grpo_mlx python -m experiments.grpo.collect \
  --policy mlx --model-path artifacts/models/qwen3-1.7b \
  --adapter-path runs/sft-pilot --games 8 --boards-per-game 32 \
  --max-moves 10000 --seed 2048 --output data/grpo-mlx-fresh
```

For another round, collect under the latest MLX adapter with a new root seed and output directory. Collection under an adapter does not resume that adapter in training unless it is explicitly selected as the training warm start.

### Freeze one reward package and train both conditions

Prepare the reward table with `experiments.grpo.mlx_policy:MLXContinuationPolicy` and the original SFT policy fixed as the continuation. Use one package with the same calibrated score scale for both conditions. The initial reward is expected future score gain plus a 0.10 corner feature for the candidate; the control reads score-only from the same table. Optional follow-up runs may independently add snake or emptiness at 0.05.

```sh
uv run --locked --project experiments/grpo_mlx python -m experiments.grpo.prepare \
  --train-records data/grpo-mlx-fresh/train.records.jsonl \
  --train-manifest data/grpo-mlx-fresh/manifest.json \
  --output data/grpo-mlx-rewards \
  --continuation-factory experiments.grpo.mlx_policy:MLXContinuationPolicy \
  --continuation-kwargs '{"model_path":"artifacts/models/qwen3-1.7b","adapter_path":"runs/sft-pilot","dtype":"float32"}' \
  --continuation-id qwen3-1.7b-sft-mlx-frozen \
  --rollouts 8 --train-limit 32 --calibration-size 8 --corner-weight 0.10
```

As in the CUDA alternative, reward preparation uses complete-game score returns with a safety cap, records pre-spawn board features, and freezes one calibration scale. Cost grows with the number of selected boards, legal actions, rollout count, and episode length. Prepare once and point both matched configs at `data/grpo-mlx-rewards`.

The MLX configs inherit the SFT adapter's trainable rank-16 Q/V LoRA on the last 16 layers. They save adapters that load through `--policy mlx --adapter-path`; keep each run's output directory separate.

```sh
uv run --locked --project experiments/grpo_mlx python -m experiments.grpo.mlx_train \
  --config experiments/configs/grpo-mlx-corner.json --preflight-only
uv run --locked --project experiments/grpo_mlx python -m experiments.grpo.mlx_train \
  --config experiments/configs/grpo-mlx-corner.json
uv run --locked --project experiments/grpo_mlx python -m experiments.grpo.mlx_train \
  --config experiments/configs/grpo-mlx-score-only.json --preflight-only
uv run --locked --project experiments/grpo_mlx python -m experiments.grpo.mlx_train \
  --config experiments/configs/grpo-mlx-score-only.json
```

`--max-steps 1` is available as an explicit short training override for smoke checks; one step samples one board group and performs two optimizer iterations under the checked-in config. The full configs use 500 sampled groups. Preflight validates model/adapter and reward provenance without loading MLX weights. A separate two-group Metal smoke confirmed finite gradients and a nonzero SFT-LoRA update. The saved adapter also passed reload and weight/config preservation checks.

### Evaluate

Evaluate the SFT baseline, MLX score-plus-corner adapter, and MLX score-only adapter on the same development seeds and with the same MLX candidate-ranking decoder. Report game-score distributions, lower-tail scores, tile reach rates, failures, and move caps. Use only development games to select a checkpoint, then evaluate the untouched final seeds once. The SFT adapter must remain in the comparison; retaining a corner is not itself evidence of better gameplay.

```sh
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --model-path artifacts/models/qwen3-1.7b \
  --adapter-path runs/sft-pilot --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-sft-mlx-development.json
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --model-path artifacts/models/qwen3-1.7b \
  --adapter-path runs/grpo-mlx-corner --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-grpo-mlx-corner-development.json
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --model-path artifacts/models/qwen3-1.7b \
  --adapter-path runs/grpo-mlx-score-only --limit 100 --batch-size 1 \
  --output runs/baselines/qwen-grpo-mlx-score-only-development.json
```

## CUDA/TRL alternative

This separate path collects new games through the local OpenEnv 2048 environment, freezes continuation-based action rewards, and trains two matched TRL GRPO runs from the merged Qwen3-1.7B SFT checkpoint. One run adds the corner bonus; the other is score-only. The collector, reward table, and trainer are separate so the same fresh boards and frozen score scale drive both conditions.

## Model and runtime

The HF starting model is the merged checkpoint at `artifacts/models/qwen3-1.7b-sft-2048`, described by its metadata as an unquantized BF16 `Qwen3ForCausalLM` export with tokenizer, chat template, safetensors index, and weights. The saved SFT report does not establish numerical equivalence between this Transformers export and the MLX model. Preflight checks structure and provenance; it does not load weights or establish parity. Before interpreting results as behavior-preserving SFT continuation, compare HF and MLX decisions on the same boards using the evaluation commands below. This GRPO run creates a fresh PEFT LoRA adapter over the fused checkpoint; it does not reuse the MLX adapter files.

Training uses TRL 0.27.1 and supports one NVIDIA CUDA GPU on Linux x86_64. Unsloth is the preferred model-loading backend on that host; `backend: "trl"` selects the Transformers fallback. Install and run on the CUDA host, where PyTorch must resolve to a CUDA-enabled build:

```sh
# Preferred backend; Unsloth is Linux x86_64 only
uv sync --locked --project experiments/grpo --extra unsloth

# Fallback environment without Unsloth
uv sync --locked --project experiments/grpo
```

Unsloth must be imported before Transformers/TRL; the trainer preserves that order. The optional Unsloth dependency and platform constraints are recorded in [the GRPO environment](../experiments/grpo/pyproject.toml). See the [Unsloth RL guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide) and [TRL 0.27.1 GRPOTrainer documentation](https://huggingface.co/docs/trl/v0.27.1/en/grpo_trainer). This environment has not been installed or validated on macOS; use its separate CPU OpenEnv environment for collection smoke tests. There is no CUDA training path on the project Mac.

## 1. Collect new games

The collector starts fresh games through the official OpenEnv SDK wrapper over the repository's game engine. By default it uses the fused SFT HF policy; `greedy` and `random` are lightweight alternatives for smoke tests. It continues after reaching 2048 and defaults to sixteen games, at most four informative boards per game, and exploration in one quarter of games. Terminal, capped, and failed outcomes remain explicit in the manifest. Pass `--exploration-game-fraction 0` to disable exploration. Collection seeds are deterministically derived from the root seed and checked against the reserved development and final seed sets. Use a new output directory for each collection run.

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

Prepare one reward package from the fresh training records. The default selects up to 32 distinct multi-action training prompts, balancing game and board-difficulty coverage, and up to eight distinct boards for calibration; omit development records initially so the prompt and calibration pools use training games only. Each action's Q value is the expected total score gain from eight complete-game continuations of the fixed SFT policy. This uses whole-game return, with a 10,000-move safety cap; the CLI does not treat a cutoff as terminal. The scorer greedily ranks complete legal JSON actions including EOS. Its chosen action can differ from MLX until HF/MLX parity has been measured.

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

Decision agreement is not numerical logit parity. No CUDA training run, HF/MLX parity result, or gameplay improvement is established here. The native MLX update smoke is an integration check, not a measured gameplay result. Reward weights remain hypotheses; corner retention alone is not success.

## Verification performed

HF batching was checked against uncached full-sequence inference on the actual fused SFT checkpoint in FP32 on MPS. Eight fixed boards with thirty legal candidates took 4.88–4.93 seconds for the full-forward reference and 0.510–0.516 seconds with batched prefix caching after warm-up. Maximum absolute score error was 3.2e-5 and every greedy action matched. Cached single-board calls took 1.02–1.19 seconds for the same eight boards. Board-result memoization was cleared before every timed pass.

An end-to-end collection check used eight real-SFT OpenEnv games capped at twelve moves, including two exploratory games with three random legal actions. The original full-forward scorer took 64.70 seconds; the cached batch-eight scorer took 6.98 seconds, a 9.27× speedup excluding model loading. Both made the same 93 model decisions; policy calls fell from 93 to 12. Selected records were byte-identical and every episode field except elapsed time matched. These are short capped checks rather than complete-game throughput measurements. Five additional greedy-policy games checked independent remote sessions through the official synchronous OpenEnv WebSocket client; records and outcomes matched local sessions exactly. Reports are under `runs/grpo-hf-batching-verification/`: `scoring.json`, `collection.json`, and `remote.json`.

The current TRL/MPS environment passed 193 backend and experiment tests, including an actual tiny-Qwen GRPO training/update, PEFT reload, and cached/batched scoring parity on Metal. Scheduler tests cover exploration, episode replacement, failure isolation, and session cleanup. Reward-progress tests verify unchanged samples, cache accounting, live move updates, and cleanup without false completion on failure or interruption. Four runtime checks for the earlier MLX prototype were skipped in this environment. Mypy and Ruff passed. Reproduce from the repository root:

```sh
RUN_TRL_MPS_RUNTIME_TESTS=1 uv run --locked --project experiments/grpo_mps python -m pytest -q
uv run mypy
uv run ruff check backend experiments examples
```

Stage 2 was also run through the real CLI in an interactive terminal and with `--no-progress`, using a fast greedy continuation for this display check. Both produced identical prompt, calibration, and reward-table hashes. The terminal showed calibration and reward bars, including reuse of calibration samples; plain-text output reported board starts, finishes, and cache counts. These diagnostic packages are under `data/grpo-progress-cli-compact-smoke/` and `data/grpo-progress-plain-smoke/`.

The diversity sampler was additionally checked on sixteen complete OpenEnv games with a fast greedy base policy: twelve base games and four exploratory games produced 64 candidates, including 65 uniform legal-action draws. Balanced preparation selected 32 unique boards, two per game, with a 24/8 base/exploratory split. Available maximum-tile bands received 11/11/10 selected boards, and observed game stages received 10/11/11. Full-terminal K=8 diagnostic rewards were prepared and accepted by both TRL conditions with identical prompt/table/manifest hashes. A separate real-SFT MPS check ran four capped twelve-move games, assigning two to exploration at epsilon 0.5 and recording thirteen random legal actions. These were sampler integration checks, not the production frozen-SFT reward experiment. The manifests are under `data/grpo-diverse-greedy-smoke-fresh/`, `data/grpo-diverse-greedy-smoke-rewards/`, and `data/grpo-diverse-mps-smoke-fresh/`.

A real-model pipeline smoke collected eight boards from twelve HF/MPS SFT moves through OpenEnv. The episode was explicitly capped. Diagnostic K=8 full-terminal Q preparation used a fast greedy continuation (C=1,447), rather than the production frozen SFT continuation. Upstream `trl.trainer.grpo_trainer.GRPOTrainer` completed two optimizer updates on `mps` in FP32. It sampled eight valid six-token JSON+EOS completions with nonzero reward spread and finite gradient norms of 0.0666–0.0672. The 112 LoRA tensors had a nonzero total L2 change of 0.00891. Saved PEFT tensors exactly matched the trained model; frozen SFT weights and checked metadata hashes were unchanged.

The saved real-model adapter loaded through `experiments.evaluation.run --policy hf --device mps` and completed candidate scoring plus greedy raw generation on all eight collected boards. All eight raw outputs were valid legal JSON. These boards carry collection-policy actions, not expert labels, and no full gameplay evaluation or improvement is established. Reports are under `runs/grpo-trl-mps-verified-smoke/`: `run.json`, `verification.json`, and `evaluation.json`. Full frozen-SFT reward preparation and the matched 500-update experiments have not been run.

OpenEnv 0.6.0 is pinned under the published package name `openenv`. Separate real-SDK localhost checks verified session isolation, exact JSON snapshot/RNG replay, and byte-identical local/remote collection records for two complete random-policy games. Unit tests also cover continuation beyond 2048, caps versus terminal games, strict actions, training-seed isolation, frozen Q calibration, and collection-to-trainer provenance.

The earlier MLX prototype independently passed its Metal scorer/gradient tests and a two-group/four-update real-model smoke. Its saved categorical log probabilities matched its in-memory policy after reload, and the original SFT adapter hashes were unchanged. Those results remain recorded under `runs/grpo-mlx-metal-smoke-v2/`; they validate the earlier implementation only. No CUDA training or cross-runtime equivalence is claimed.
