**Automated GRPO rounds: running and recovery**

The runner executes collection, reward preparation, training and evaluation in versioned rounds. The CUDA profile uses Unsloth for training and the HF legal-candidate scorer for other phases. It does not create cloud infrastructure or launch an evaluation/control prerequisite.

The default [CUDA configuration](../experiments/configs/grpo-iterative-unsloth.json) runs two rounds, collecting 64 fresh games and selecting at most 64 distinct boards per round. Each game retains up to eight candidates. The incoming adapter is `runs/grpo-trl-mps-corner/adapter`; later rounds inherit the preceding round's learned adapter for collection, continuations and training. Exact boards selected in earlier rounds are excluded. Tile coverage distinguishes 256 from 512 and reports unavailable strata.

Rewards use the deterministic post-slide/pre-spawn board:

`r = Q / 1164 + 0.50 * corner + 0.80 * empty_cells / 16`

The scale is inherited from the original manifest and held fixed. Each action gets eight complete-game continuations under the round's incoming policy; completed returns are cached durably and independent games are batched. There is no cutoff-as-terminal shortcut. Uncertainty and feature effects are reported using those samples, without a separate diagnostic rollout job or automatic filtering.

For a full 64-board round, 64 generated groups are optimized twice, giving 128 optimizer updates. The CUDA profile uses a microbatch of eight with accumulation one; the separate MPS profile uses one with accumulation eight. Both have eight generations and two iterations. The trainer checks that its actual batching/generation settings match configuration, instead of accepting silent backend overrides. Adapter weights continue between rounds; optimizer/scheduler state intentionally starts fresh for each new round.

**Files needed on the GPU machine**

- The current repository checkout, including new files and local modifications. Cloning an older HEAD alone does not include an uncommitted implementation.
- The fused SFT directory at `artifacts/models/qwen3-1.7b-sft-2048`.
- The complete incoming adapter directory and its sibling `runs/grpo-trl-mps-corner/run.json`. The run provenance permits validating the base model's weight hashes when moving an adapter whose saved base path names the Mac.
- `data/grpo-trl-mps-rewards/manifest.json` for inherited C. Copy the other files in that small reward package too if running the smoke below.

Keep model, source, checkpoint and cache files on persistent storage. Run from the repository root. Configuration paths resolve against that root, so moving the entire project to `/workspace/2048` does not require changing relative paths. The adapter loader normalizes its old absolute base path in a temporary copy only after checking the configured base against source provenance; original artifacts stay unchanged.

**CUDA/Unsloth commands**

Use the committed CUDA dependency lock, including the optional Unsloth environment. This is the existing Linux x86-64 project; confirm the Pod's driver supports the installed PyTorch CUDA runtime. Do not install an unrelated latest Unsloth/TRL stack over it.

```sh
uv sync --locked --project experiments/grpo --extra unsloth

uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.iterate \
  --config experiments/configs/grpo-iterative-unsloth.json --preflight-only

uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.smoke \
  --config experiments/configs/grpo-iterative-unsloth.json

uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.iterate \
  --config experiments/configs/grpo-iterative-unsloth.json
```

Preflight checks paths, adapter shape/provenance, inherited scale and cross-round/protected seed isolation without importing Torch or loading a model. It does not verify GPU runtime compatibility. The main run additionally hashes base weights before any costly phase. The four-update smoke reweights two existing boards without new continuation games, then verifies a nonzero update and exact adapter save. It is a runtime integration check, not reward validation or gameplay evidence. It writes to a separate `-smoke` directory; choose a new `--output` when repeating it.

Run the long command detached through the deployment environment, with console output logged on persistent storage. The runner also saves a separate log for every phase. A finished Python job does not automatically stop a Runpod Pod: the deployment wrapper must arrange GPU shutdown after saving artifacts and exit status. This implementation has not provisioned a Pod or configured that external shutdown policy.

**Resume and budgets**

```sh
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.iterate \
  --config experiments/configs/grpo-iterative-unsloth.json --resume
```

The default caps are 24 active wall hours and 4,096 attempted continuation games across the entire run. Interrupted attempts count; valid cache hits do not. Budget stops exit with code 75 and report `budget_stopped`, never `completed`. If more budget is needed, extend it explicitly without changing the scientific configuration:

```sh
uv run --locked --project experiments/grpo --extra unsloth python -m experiments.grpo.iterate \
  --config experiments/configs/grpo-iterative-unsloth.json --resume \
  --max-wall-hours 36 --max-rollout-attempts 4608
```

These override values are total allowances including previous work, not additional hours/rollouts. Cooperative stops account for active phase time. After a hard parent crash, unclosed phase time is charged conservatively, including time until resume, so an offline gap can require a larger wall budget. A worker inherits the run lock and prevents another launch while it is still active after a parent crash.

Recovery behavior:

- Collection saves every completed episode and retries only unfinished work. Identity checks bind seeds, configuration, policy/model/adapter, numerical profile and code.
- Preparation saves each finished return. Incomplete packages have no published final manifest; the same phase rebuilds them from valid cached work.
- Training restores the most recent **committed complete** checkpoint: adapter, optimizer, scheduler, RNG, GRPO microstep and reused sampled group/old log probabilities. Audit logs are truncated to that checkpoint's cursors. An interrupted run with no complete checkpoint explicitly restarts from its incoming adapter and clears its uncheckpointed audit rows.
- Evaluation saves completed games and board scores. Budget cancellation occurs before inference, preserving already-finished games without recording them as failures.
- Finished phases are content-checked on resume, including when the entire run was previously completed. Changed scientific configuration, model inputs or implementation requires a new output directory. Only budget extensions are exempt from the run identity.

Each new round uses the previous completed adapter and a new immutable package. An eight-game development report is informational; small changes do not automatically tune weights, roll back the policy or establish superiority. Final evaluation seeds remain unused.

**Outputs and interpretation**

Under `runs/grpo-iterative-unsloth/`, inspect `iteration.json` for status and phase logs under `round-001/`, `round-002/`. Each round contains:

- `collection/` with source records, seeds, manifest and episode checkpoints.
- `rollout-cache/` with completed samples; `rewards/` with the immutable prompt/reward package and uncertainty/component diagnostics.
- `training/adapter/`, committed trainer checkpoints, completion/behavior audits and `run.json` with exact saved-tensor verification.
- `evaluation/report.json` with canonical legal-candidate before/after diagnostics and the small development-game sample.
- `round-report.json` with selection shortfall, actual unique-board visitation, reward diagnostics, training evidence and evaluation.

The expected reward in the candidate report is normalized over canonical legal JSON+EOS candidates. It is explicitly distinct from the unconstrained text-generation distribution used in training. The unchanged eight-rollout budget remains a known limitation; this combined redesign does not isolate the causal benefit of corner versus emptiness versus expanded coverage.

**MPS fallback and verification scope**

For the separate local FP32/TRl profile, use `experiments/grpo_mps` and `experiments/configs/grpo-iterative-mps.json` with the same runner/smoke commands. Do not mix numerical profiles within an existing run or assume the prior FP32 Mac/CUDA reward parity extends to BF16/Unsloth.

The implementation has lightweight integration tests with the real game/collection/reward code, plus a tiny locally initialized Qwen3/PEFT CPU smoke. The real tiny GRPO test verifies bitwise-identical adapter tensors between uninterrupted training and stop/resume during a reused sampled group. CUDA/Unsloth execution and peak GPU memory still require the target-machine smoke above; neither GPU hardware nor the Unsloth runtime is available in the local verification environment.
