# Qwen3-1.7B SFT on the M3 Max

Status: implementation started October 9, 2026. The importer, shared prompt, isolated MLX environment, training wrapper, and offline evaluation tools are implemented. A bounded-data smoke test is complete; the full 10k pilot has not started. Hardware: M3 Max with 64 GB unified memory. See [first smoke-test results](sft-smoke-results.md).

## Objective and first experiment

Teach Qwen/Qwen3-1.7B to choose useful legal 2048 moves from the current board. Success means better gameplay than the original model under the same inference policy, rather than lower training loss alone. Keep the SFT and later GRPO work in this repository, with separate training dependencies.

Use MLX-LM with unquantized, 16-bit base weights and LoRA. Prefer the original checkpoint's supported dtype, and record the actual loaded dtype. Quantization and full fine-tuning are follow-up experiments if measurements justify them. MLX-LM documents LoRA and QLoRA, and its source includes a Qwen3 implementation. [MLX-LM training guide](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md), [Qwen3 implementation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3.py).

The selected source is [yethdev/2048-gameplay-dataset](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset), revision `6361134aa2ee0fb1f9097a45775878734e21fa62`. Its card describes an N-Tuple expert policy, with 8,100 training games and 900 validation games, approximately 54 million moves overall. One JSONL row contains a whole game, not one move. Published filtering excludes losing/low-score games. These are source-reported totals; the viewer is incomplete. See [the sample audit](dataset-audit.md) for measured compatibility and file sizes.

The license includes explicit Yeth credit requirements. Preserve the license and copyright notices with derived data, and credit the dataset in experiment/model documentation. [Dataset license](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset/blob/main/LICENSE.txt).

## Data import and quality gates

Before training, complete the full-file audit of counts, labels, transitions, and split overlap. The source identifies an expert policy, but its reported scores do not independently establish optimality; SFT imitates the labels it receives.

Build an importer into a canonical record containing a 4x4 board of actual tile values, the direction label, legal moves recomputed by our engine, source record ID, and available episode/seed metadata. Preserve source observations separately from derived fields.

The source direction IDs are `0=up, 1=right, 2=down, 3=left`; do not use the engine's tuple order to interpret them. Although the card describes row-major cells, sampled transitions match a transposed interpretation: `canonical_board[r][c] = source_flat_board[4*c+r]`. Keep direction names unchanged with that conversion. This is an empirically verified import convention, pending validation across all selected records. Require zeros or positive powers of two; exclude terminal boards and illegal/no-op labels from action training. Verify slide/merge/reward/spawn behavior against `backend/app/engine.py`. Fail on inconsistent orientation instead of silently filtering a broken import. Report exclusions and conflicting board labels.

Deduplicate before training and measure label, max-tile, empty-cell, and game-stage distributions. Stream the JSONL games rather than loading nested trajectories through a large in-memory dataframe. Choose games reproducibly throughout the source and sample states across their early/middle/late stages, with a per-game cap. Do not take the first 10,000 moves, which would contain only a few trajectories.

Start with 10,000 training decisions spanning at least 200 games, plus approximately 2,000 development and 5,000 held-out decisions from disjoint games. Increase toward 50,000–100,000 training decisions only after the pilot improves gameplay. Sizes are targets after quality checks. Avoid blindly balancing directions or applying further score filtering. Because the source is already filtered, label accuracy evaluates imitation on that distribution; independent games must test robustness on less successful states too.

Keep the source's `val.jsonl` untouched as our held-out board-label test source. Reserve a stable hash-selected 10% of `train.jsonl` game IDs for our development set, and train on the remaining games. Emit our development data as `valid.jsonl`, matching MLX-LM's filename convention. Preserve all `game_id`/`move_number` metadata and split before sampling or augmentation. Prevent identical boards and rotated/reflected equivalents from crossing splits: retain game assignments, quarantine cross-split overlaps with a documented priority, and report counts. Do not combine `games.jsonl` with the filtered files, because it overlaps them. Fresh gameplay evaluation remains independent of these source splits.

No symmetry augmentation in the first pilot. Later augmentation must transform board, direction, and legal moves together, without crossing split boundaries or assuming an orientation-specific teacher is symmetric.

## Training example and shared prompt

Reuse the current `SYSTEM_PROMPT` and board renderer from `backend/app/llm/router.py`. During implementation, extract these into an importable prompt module without changing their text, so training, evaluation, and the app cannot drift. Model observations contain board and legal moves; exclude seed, future spawn, game ID, source label, and teacher metadata.

One example is one decision, without game-history turns:

```text
System: <the exact shared 2048 system prompt>
User:
Board (rows top to bottom; columns left to right; 0 means empty):
0 0 0 0
0 0 0 2
0 0 0 0
0 2 0 0
Legal moves: up, down, left, right
Assistant: {"direction":"up"}
```

This is sampled game 3, move 0, after orientation conversion. Write `train.jsonl`, `valid.jsonl`, and `test.jsonl` using the MLX-LM `messages` format. Keep provenance in a separate manifest/record file. Mask the prompt so supervised loss covers the assistant completion and its end token. [MLX-LM data and masking interface](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md).

Explicitly disable Qwen3 thinking with `enable_thinking=False` during inference. Qwen's tokenizer template uses an empty thinking block in the assistant prefix; this is template structure, not an explanation target. [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-1.7B), [tokenizer template](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/tokenizer_config.json).

Implement a small MLX training wrapper that applies the same template setting to the full training conversation and the prompt used to calculate its mask offset. The inspected stock `ChatDataset` does not pass arbitrary template kwargs, so a generic config entry alone cannot be assumed to disable thinking. Require a token-level check: inference prompt tokens must match the training prefix, and the unmasked suffix must contain the JSON action and end token. [MLX-LM dataset implementation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/datasets.py).

Measure complete token lengths before training. Start with a 1,024-token limit because the existing system prompt contains detailed game rules and strategy. Fail the preflight on overlength samples rather than truncating away the response. Shortening the prompt would be a separate, versioned experiment applied to every model.

## Proposed LoRA settings

These are starting hypotheses, not measured optima for this Mac or dataset.

| Setting | Initial value |
| --- | --- |
| Base model | Qwen/Qwen3-1.7B, pinned revision, unquantized |
| Method | LoRA; frozen base |
| Target modules | `self_attn.q_proj`, `self_attn.v_proj` in the final 16 blocks |
| Rank / dropout | 16 / 0.0 |
| MLX LoRA scale | 1.0, explicitly recorded |
| Optimizer / learning rate | Adam / 1e-4 |
| Microbatch / accumulation | 4 / 1 initially; benchmark batch 8 after smoke test |
| Sequence limit | 1,024 after token-length audit |
| Loss | Completion only |
| First pilot | Approximately one pass over the training subset |
| Validation and checkpoint interval | Every 250 iterations; every 50 in smoke test |
| Gradient checkpointing | Off initially; enable if memory measurements require it |

MLX uses `scale` directly as the LoRA update multiplier; do not copy a PEFT alpha value into it. Explicit target keys also avoid relying on changing library defaults. [LoRA implementation](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/lora.py), [module selection](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/utils.py).

In the inspected trainer, `iters` counts minibatches, while accumulation controls when optimizer updates occur. At batch 4 with 10,000 training rows, one pass is approximately 2,500 iterations; at batch 8 it is approximately 1,250. Record rows processed and optimizer updates separately if accumulation changes. Pin and verify this behavior in the installed version. [Trainer source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/tuner/trainer.py).

If the pilot is unstable, reduce the learning rate to 5e-5. If it underfits, examine labels and trainable modules before scaling data or trying all blocks/MLP targets. Extend to a second pass only if validation supports it. Keep base precision, prompt, and inference policy constant for comparisons.

## Evaluation design

Use the pure game engine for fast offline evaluation. The web app is the viewing/demo interface and shares those rules. Freeze separate development and final game-seed lists before model selection; never add evaluated states to this SFT dataset.

For the first local policy benchmark, score the complete legal JSON action candidates with MLX and select the highest conditional log probability. There are at most four candidates. Fix JSON serialization, completion/end-token scoring, tie order, and scoring rule for both base and SFT. Use summed completion log probabilities without length normalization as the initial rule, and record candidate token lengths. This supplies legal-output constraints while testing move selection. It is a distinct inference policy from a server's token-by-token schema decoder; label results accordingly.

Also measure unconstrained short JSON generation on held-out boards, with thinking disabled, a fixed 64-token output cap, and identical decoding settings. Record parse errors, illegal moves, truncation, and expert agreement; do not repair responses invisibly. Greedy decoding is a deliberate reproducibility choice for this action task and should be stated as such.

Compare random-legal, a simple greedy-merge policy, the original Qwen3 model, and SFT checkpoints. For imported move data, report held-out action agreement and action confusion by game stage; agreement measures imitation, not necessarily optimal play.

Use 20 development games for a smoke test, 100 for pilot comparison, and at least 300 untouched games for the final comparison if runtime permits. Evaluate the same seed list for every policy, with a fresh RNG per game. Once policies diverge, their boards/spawn locations differ; matching seeds do not imply identical future states.

Report mean and median score, score quantiles, max-tile distribution, proportions reaching 512/1024/2048, moves survived, inference latency, and games per hour. Primary improvement measure: paired score differences against base, with a bootstrap confidence interval resampling games. Candidate scoring guarantees legal output by construction; report unconstrained format/legal accuracy separately. Record games capped at a predeclared 10,000 moves, timeouts, and failures instead of treating them as normal game-over outcomes.

Select a checkpoint using development-board agreement and development gameplay, with validation loss as a diagnostic. Run final seeds only after selection. A positive final mean-score difference with a confidence interval above zero supports improvement for this setup. If inconclusive, report uncertainty rather than declaring success. Repeat the selected training configuration with additional seeds when time permits to assess training variability.

## Serving and portability

Start with direct MLX evaluation and an external controller submitting actions to the existing game API. This can display real gameplay without first solving server packaging.

The built-in connector sends strict `response_format: json_schema` requests with the legal-direction enum. OpenAI-style endpoints alone do not establish support for that feature. The inspected stock MLX-LM server source has no `response_format` handler; treat schema enforcement as unverified for the installed version. [MLX-LM server source](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py).

For built-in playback, either use a verified schema-capable serving backend (including the previously selected vLLM setup), or implement a small Chat Completions adapter around the same MLX legal-candidate policy. The adapter must validate the supported request schema and return the expected completion response. Benchmark a different serving decoder separately; repeat the base/SFT comparison under that decoder before combining results.

Save base revision, adapter config/weights, tokenizer/template settings, and a fused checkpoint. Before relying on later CUDA GRPO, fuse a smoke-test adapter and verify loading into Transformers plus action-probability/generation agreement within a documented tolerance. Do not assume MLX adapters are PEFT-compatible or that fusion alone establishes portability. This compatibility check can run locally on CPU without starting GRPO.

## Implementation order and deliverables

1. **Complete the source audit.** The bounded sample audit is complete; stream and validate every selected game, confirm counts, and audit overlap. Gate: the measured orientation correction holds throughout the imported data.
2. **Create the experiment environment and shared prompt module.** Pin Python and dependencies separately from the app; pin model revision. Gate: Qwen3 loads, template/mask checks pass, all examples fit, and base actions can be scored.
3. **Build the importer and evaluation harness.** Save validated canonical records, split manifests, development/final seeds, and random/greedy/base results. Gate: no prohibited split overlap; RNG and legal moves follow the shared engine.
4. **Run a 100–200-iteration smoke test.** Inspect finite loss, peak memory, adapter reload, action-probability changes, and approximate throughput. Gate: trained adapter demonstrably loads; checkpoint portability is checked.
5. **Run the 10k pilot and select a checkpoint.** Evaluate on development seeds, estimate complete-run time from measured throughput, and diagnose failures. Gate: evidence supports scaling, or a specific defect is identified.
6. **Scale data if justified and run final evaluation.** Deliver the selected adapter/fused model, reproducible run manifest, and base-versus-SFT report. Connect the selected policy to the web app for playback.

Proposed implementation locations:

```text
experiments/sft/             importer, preflight, MLX training wrapper
experiments/evaluation/      MLX policy, offline games, reports, API playback
experiments/configs/         smoke/pilot configs, prompt version, seed manifests
docs/sft-plan.md             this design
```

Generated data, runs, checkpoints, and weights remain in ignored artifact directories. Commit small manifests with source URL/revision/hash/license, counts and exclusions, split policy, Git commit, dependency versions, model revision/dtype, LoRA settings, RNG seeds, tokenizer/template hashes, decoding/scoring policy, iterations, elapsed time, and peak memory.

Planning included metadata inspection and two bounded dataset samples (4 MiB total). Implementation and smoke-test instructions are in [experiments/README.md](../experiments/README.md). Model weights and the isolated training environment are installed; smoke data is prepared. Full dataset import and the 10k pilot are subsequent runs, with web playback and CUDA portability remaining integration work.
