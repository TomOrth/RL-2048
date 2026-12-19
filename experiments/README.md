# Experiments

This directory contains the MLX SFT pipeline, a 2048 OpenEnv game environment, upstream TRL GRPO on Apple Silicon MPS, an optional CUDA/Unsloth path, an earlier MLX prototype, and shared-engine evaluation tools. See the [GRPO training guide](../docs/grpo-training.md) for fresh-game collection, the matched upstream TRL/MPS runs, and the CUDA alternative.

The [automated GRPO rounds guide](../docs/grpo-iterative-training.md) covers the new score + corner + emptiness runner: 64 fresh games and up to 64 distinct rewarded boards per round, incoming-adapter continuation, batched/cached returns, safe checkpoint recovery, CUDA/Unsloth and MPS profiles, and a four-update runtime smoke.

GRPO collection now supports a seeded mixture of normal and exploratory games. The recommended Mac run collects up to four boards from each of sixteen games, then freezes a deduplicated 32-board subset balanced across games and board difficulty. See the training guide for exploration flags and selection diagnostics.

HF collection defaults to `--batch-size 8`: independent OpenEnv games share one model, with cached system/board prefixes and batched legal JSON/EOS candidates. Finished games are replaced without changing seed ordering or exploration streams. `--batch-size 1` keeps candidate caching but uses one active game. New processes pick up these changes; an existing collector retains its loaded code. See the [GRPO guide](../docs/grpo-training.md) for progress logging, verification results, and the updated command.

See [the Qwen3-1.7B Mac SFT plan](../docs/sft-plan.md) for the proposed data import, LoRA pilot, evaluation, and serving workflow using `yethdev/2048-gameplay-dataset`. The [bounded sample audit](../docs/dataset-audit.md) documents the required board-orientation correction.

Run commands below from the repository root. The app environment stays separate from `experiments/sft/.venv`. Experiment modules explicitly import the existing backend engine through `experiments/__init__.py`; training and gameplay share `backend/app/prompts.py`.

## Environment and artifacts

```sh
uv sync --project experiments/sft --locked
uv run --project experiments/sft python -m experiments.sft.fetch model
uv run --project experiments/sft python -m experiments.sft.fetch samples
```

Python 3.13, MLX 0.32.2, and MLX-LM 0.32.0 are pinned; the committed uv lock pins transitive dependencies. Qwen3 weights are pinned by revision in each config and stored under ignored `artifacts/models/`. Model download is about 3.5 GB. Samples fetch exactly 2 MiB from each pinned source file, leaving an incomplete final game; they are only for pipeline smoke tests.

## Reproduce the smoke test

Use a new output directory for each preparation/run. Existing directories are rejected to preserve artifacts. The following assumes these paths do not already exist:

```sh
uv run --project experiments/sft python -m experiments.sft.prepare \
  --train-source data/source/samples/train.jsonl \
  --val-source data/source/samples/val.jsonl \
  --output data/sft-smoke --train-size 256 --valid-size 64 --test-size 64 \
  --per-game 256 --min-train-games 1 --development-game-id 5 --allow-truncated
uv run --project experiments/sft python -m experiments.sft.train --preflight-only
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --limit 0 --boards data/sft-smoke/valid.records.jsonl \
  --board-limit 24 --output runs/baselines/base-boards.json
uv run --project experiments/sft python -m experiments.sft.train
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --adapter-path runs/sft-smoke-v2 --limit 0 \
  --boards data/sft-smoke/valid.records.jsonl --board-limit 24 \
  --output runs/baselines/sft-boards.json
uv run --project experiments/sft python -m experiments.evaluation.verify \
  --adapter-path runs/sft-smoke-v2 --batch-size 8 --board-limit 8 \
  --output runs/sft-smoke-v2/reload-check.json
```

The reload verifier keeps the original loss-mask, cached/full-forward, and adapter-reload checks when `--adapter-path` is supplied. It also compares sequential `scores()` with `scores_batch()` on up to eight boards by default, selecting a bounded sample with at least two distinct legal-move sets. `--batch-size` sets the maximum boards per batch call (default `8`), `--board-limit` bounds the sample (default `8`), and `--score-atol` sets the absolute score tolerance (default `1e-4`). Exact greedy choices must match even when score deltas are within tolerance. A mismatch is written to the requested report and exits nonzero. Use `--batch-only` to skip the legacy checks; in that mode an adapter is optional, so the base model can be checked without an adapter path. Add `--raw-generation` to compare sequential and batched greedy decoded completions byte-for-byte; this makes two additional passes and can take longer. Each path is warmed once before reported timings, and the warm-up board counts are recorded. The report includes per-board score errors, match rates, elapsed times, boards per second, and observed speedup. These are bounded method-level measurements, not end-to-end serving throughput or a generalization result.

The gameplay/board runner also defaults to `--batch-size 8`. A policy uses batch methods when it implements the optional batch interface and the configured size exceeds one; otherwise evaluation stays sequential. Set the size to `1` to force sequential calls. The MLX batch scorer and sequential scorer both sum FP32 JSON completion and EOS log probabilities; batch padding is right-sided and excluded from scores, with independent cache copies per board/candidate. Small numerical differences can still arise from batched kernels, so the verifier checks the configured absolute tolerance and exact greedy choices separately. Batch raw generation uses greedy decoding (`temperature=0`, at most 64 tokens) and preserves input order; the verifier requires byte-for-byte output equality. Game spawn RNG streams remain independent of action batching. Gameplay latency reports the full wall time of a shared policy call for each participating game action, without dividing by batch size. An already-running evaluation process keeps its loaded evaluator and does not gain batching; start a new process to use the setting.

The smoke data contains only two training games, one development game, and two held-out games. Its development split override and incomplete-source flag are recorded in the manifest. It cannot establish generalization or replace the 10k pilot. Test records are prepared and tokenized but are not used for smoke checkpoint selection or action evaluation.

## Training progress and plots

Training commands show a tqdm bar in an interactive terminal, with completed minibatches, percentage, elapsed time, estimated time remaining, and batch rate. The latest losses appear beside it as `train` (training loss) and `val` (validation loss) at the configured report intervals. Target-token throughput appears in the accompanying reports. Validation has its own temporary bar. Progress counts minibatches, including when gradient accumulation is enabled; it reaches 100% when the training minibatches finish, before the final adapter save and plot export. ETA is approximate and includes time spent validating, plotting, and saving checkpoints.

Use `--no-progress` to disable the bars. Redirected/non-interactive output automatically retains plain-text loss and checkpoint reports without animated bars. Metrics logging and plot generation use the same callbacks as before. An already-running training process will keep its existing display; this applies to new runs.

## Training plots and publication exports

Training refreshes `runs/<run>/plots/training-loss.png` and `training-resources.png` at each validation check and every 100 completed minibatches, when a training report is available. At run completion it also exports SVG versions. Use `--plot-every 50` to change the interval or `--no-plots` to keep logging without rendering. Plotting runs on the CPU and adds some wall-clock overhead. These hooks were checked with callback tests and the saved smoke logs; the completed smoke training predates the plotting hooks.

Gameplay and expert-action agreement are measured after training. Export an overview using matched evaluation reports that include both board decisions and complete games (use both `--boards` and `--limit` when evaluating):

```sh
uv run --project experiments/sft python -m experiments.sft.plots \
  --run-dir runs/sft-smoke-v2 \
  --base runs/baselines/qwen3-base-smoke-fp32.json \
  --candidate runs/baselines/qwen3-sft-smoke-fp32.json \
  --output runs/sft-smoke-v2/plots
```

Omit `--base` and `--candidate` to export training-only figures. Exported PNGs are 1600 × 1000; SVGs remain editable. The exporter also writes `metrics.csv` and a portable `plot-input.json`, which can regenerate the figures using `--input` without model weights or ignored run files. Evaluation comparison rejects different board samples, settings, seed sets, duplicate seeds, and incomplete games.

The exporter saves the figures under the run directory. Curves explicitly distinguish training examples from separate validation examples, using solid blue and dashed orange lines. For up to ten games, `gameplay-comparison.png`/`.svg` shows paired score bars. Larger evaluations use a fixed-size summary: one scatter point per matched seed, an equal-score diagonal, counts of improved/worse/tied games, and average/median score bars. Every individual game remains available in `gameplay-details/page-01.png`/`.svg`, with ten games per page and a common score scale. These figures stay 1600 × 1000 instead of becoming a tall image with tiny labels.

`expert-agreement.png`/`.svg` independently compares how often the base and fine-tuned models choose the expert action on the same validation boards. It shows exact counts, percentages, and the change in percentage points. When both reports include raw generation, a second panel shows raw-action agreement, including invalid outputs as incorrect, with separate validity counts. Overviews retain an expert-agreement panel alongside loss and game scores. Run labels come from metadata. Standard run plots remain ignored with their run directory. A loss curve measures JSON/EOS prediction, not game success; memory measures peak MLX allocation, and throughput counts target tokens rather than full input sequences.

Training processes already running keep their imported renderer. After the run, apply the current styling without repeating training:

```sh
uv run --project experiments/sft python -m experiments.sft.plots --run-dir runs/sft-pilot
```

## Prepare the 10k pilot

```sh
uv run --project experiments/sft python -m experiments.sft.fetch dataset
uv run --project experiments/sft python -m experiments.sft.prepare \
  --train-source data/source/yethdev-2048/train.jsonl \
  --val-source data/source/yethdev-2048/val.jsonl --output data/sft-pilot
uv run --project experiments/sft python -m experiments.sft.train \
  --config experiments/configs/pilot.json --preflight-only
uv run --project experiments/sft python -m experiments.sft.train \
  --config experiments/configs/pilot.json
```

The full filtered source download is about 6.35 GB. The importer streams one game at a time, validates every provided move/transition, samples each game across three stages, and retains bounded candidate pools. It does not load the entire dataset into RAM. The 10k output requires at least 200 training games, holds source validation games for test, and assigns development games by a stable hash. Symmetry duplicates are quarantined with test > development > train priority; contradictory exact-board labels in the candidate pools are excluded and counted. Insufficient eligible data fails explicitly. The license is copied with generated data.

## Gameplay baselines and comparison

Evaluation runs gameplay first, then optional board checks. `--raw-generation` adds a separate greedy response (up to 64 tokens) to each board's candidate scoring. Interactive runs show a game progress bar with elapsed time, rate, and ETA, plus throttled live move/active-game details while games are running. Redirected output and `--no-progress` use sparse plain-text heartbeats and completion updates; per-game JSON stays on stdout. Board checks show their own progress afterward. The output JSON is saved after all requested checks finish. Run base and adapted MLX evaluations sequentially on one Mac to avoid competing for GPU resources.

`--batch-size` defaults to **8**. MLX processes up to eight boards together for both user-prompt prefill and legal-candidate scoring, retaining summed FP32 JSON/EOS log probabilities and excluding padding. Raw completions use MLX-LM's batched greedy generation with the same non-thinking template and 64-token cap. During gameplay, the scheduler keeps up to eight games active, advances each game one move at a time with its own tile-spawn RNG, and replaces finished games with remaining seeds. Completed games print immediately; their final report stays in seed-file order. The last batch can be smaller than eight.

Use `--batch-size 1` for the original sequential inference path. Random and greedy policies retain serial inference; random gameplay still uses a fresh selector RNG for every seed. Batching shares one loaded model rather than starting extra GPU worker processes. Batch size changes tensor shapes and can introduce small floating-point differences, so use the same batch size for base and adapter comparisons. Each game action records the full wall latency of its shared batch call, rather than dividing that latency by eight; throughput and per-action latency measure different things. Existing running processes keep their imported evaluator and must finish or be restarted to use batching. See [the bounded batching checks](../docs/evaluation-batching.md) for measured results and reproduction commands.

```sh
uv run python -m experiments.evaluation.run --policy random --limit 20 \
  --output runs/baselines/random-development.json
uv run python -m experiments.evaluation.run --policy greedy --limit 20 \
  --output runs/baselines/greedy-development.json
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --limit 20 --output runs/baselines/qwen-base-games.json
uv run --project experiments/sft python -m experiments.evaluation.run \
  --policy mlx --adapter-path runs/sft-pilot --limit 20 \
  --output runs/baselines/qwen-sft-games.json
uv run python -m experiments.evaluation.compare \
  --base runs/baselines/qwen-base-games.json \
  --candidate runs/baselines/qwen-sft-games.json --output runs/baselines/comparison.json
```

The MLX policy ranks complete legal JSON answers, including EOS, using summed conditional log probabilities. It caches the common system prefix and always uses non-thinking templates. Both base and adapted policies are evaluated in FP32 because BF16 cached/full forward paths showed rounding differences. Training retains BF16 base weights. The custom loss masks exactly the JSON/EOS tokens and excludes the first padding token; the installed trainer default includes that token. The reload verifier compares cached scores with full forward passes and confirms that the saved adapter changes scores. Random move selection has its own RNG and cannot alter tile spawning.

Development and final seed sets are separate and committed under `configs/`. Use final seeds only after checkpoint selection. Games report failures and move caps explicitly; paired comparison rejects incomplete games rather than hiding them. Comparison also requires matching batch sizes; reports from before batching are treated as batch size `1`. Add `--raw-generation` to board evaluation to report greedy 64-token JSON validity and action accuracy alongside candidate scoring. Current scope is offline evaluation; web API playback remains a later integration. The [GRPO training guide](../docs/grpo-training.md) covers fresh OpenEnv collection, frozen reward preparation, upstream TRL GRPO on Mac MPS, matched score-only/score-plus-corner runs, and the separate CUDA/Unsloth path.

Run all backend and experiment tests with `uv run pytest -q`. No GPU dependency is required for those unit tests; tokenizer preflight and real model checks run in the isolated MLX environment.

## Python interfaces and optional dependencies

Experiment modules use Google-style docstrings and typed interfaces for shared game boards, prepared decisions, evaluation results, policies, tokenizers, and metric callbacks. MLX and MLX-LM are imported only by training and model-backed evaluation paths; Transformers is loaded only for training preflight; Matplotlib is loaded only when plotting. This keeps random/greedy evaluation and the unit tests usable in the lightweight app environment. Tensor operations, model objects, and decoded JSON payloads are typed at their third-party or file boundaries, while internal records use explicit types.

Version prompts, rewards, configurations, dataset manifests, and evaluation seed sets. For each run, record the Git commit, model and adapter revisions, dataset version, random seeds, decoding constraints, thinking settings, and token limits. Use the same evaluation setup for the base, SFT, and SFT+GRPO models.

Generated `data/`, `datasets/`, `artifacts/`, `checkpoints/`, `runs/`, and model weight files are ignored by Git. Keep large artifacts in local or external storage and commit their manifests or locations alongside experiment configuration.

The [live trajectory training guide](../docs/grpo-live-training.md) describes the new primary GRPO experiment: play eight complete games with the current adapter, update from their actual score/corner/emptiness rewards, and generate the next group with the updated policy. It keeps compact JSON actions and supports resumable collection, update commits, learner-state replay and an explicit teacher curriculum input. CUDA/Unsloth execution requires the target-machine smoke; local checks alone do not establish GPU compatibility or gameplay improvement.
