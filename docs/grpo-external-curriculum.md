# Teacher-generated starts for live GRPO

This experiment tests later-game curriculum starting directly from the original fused 1.7B SFT model. It retains the custom action interface, optimizer settings, score/corner/emptiness reward and 512-trajectory/64-group budget. A fresh zero-delta LoRA adapter supplies the trainable RL parameters; no earlier GRPO weights are loaded. It adds teacher starting boards and writes to a new run directory. The wall budget is twelve hours, matching the completed overnight deployment.

## Generate and validate

The CPU-only `experiments.grpo.teacher_curriculum` solver plays the canonical engine with a deterministic snake-position/empty-space/smoothness heuristic and depth-two expectimax. It enumerates legal moves and the true uniform-cell, 90% 2 / 10% 4 spawn distribution without reading the game's actual future RNG. Cached row moves are tested against the canonical engine. Actual games, scores and randomness still come from `Game2048`.

```sh
uv run python -m experiments.grpo.teacher_curriculum \
  --output data/grpo-teacher-curriculum-v1.json --games 16 --depth 2
```

The generated JSON is an ignored data artifact, not checked-in source. It contains the solver/source hash, seed and move histories, boards, historical scores and move counts. Development and final evaluation seeds are excluded. Every saved board is reconstructed by replaying its entire trace through the real engine before publication; historical scores and move counts must match exactly. Existing output files are rejected. Teacher games stop when they reach a playable 2048 board, naturally end, or reach their safety move cap; these are source trajectories, not a model evaluation benchmark.

Starts cover the first playable 512 board, the decision immediately before creating 1024, the first playable 1024 board, and corresponding before/after 2048 positions when reached. The before-1024 position already contains 512; it exposes the choice that creates the next tile. Records are interleaved by stage and source game so the first eight teacher selections do not all come from low-tile boards or one source game. The loader additionally rejects duplicate boards.

The October 18 prepared package contains 66 validated starts from 16 source games: 16 at 512, 16 just before creating 1024, 16 at 1024, nine just before creating 2048, and nine at 2048. All 16 source games reached 1024; nine reached the 2048 capture target. CPU generation took approximately 72 seconds, excluding final replay validation. The first eight records span all five stages and eight distinct source games. Ten focused teacher/loader checks passed, covering engine equivalence, deterministic decisions without future-RNG access, reachable traces, merge boundaries, stage/source interleaving, reserved-seed exclusion and tamper rejection. The actual production configuration also passed artifact and curriculum preflight. Training has not been started.

## Training

`experiments/configs/grpo-live-unsloth-curriculum.json` enables the generated file through `external_curriculum`. No change to the existing selection algorithm or reward function is necessary.

```sh
uv run --project experiments/grpo --extra unsloth --locked python -m experiments.grpo.live \
  --config experiments/configs/grpo-live-unsloth-curriculum.json --preflight-only

uv run --project experiments/grpo --extra unsloth --locked python -m experiments.grpo.live \
  --config experiments/configs/grpo-live-unsloth-curriculum.json
```

These commands use the CUDA/Unsloth environment and require the fused SFT model, scale manifest and generated curriculum. No incoming GRPO adapter is needed. Generating the teacher file uses CPU only and runs on the Mac. It does not start training or provision a pod. Stage the generated data file as well as the code/config onto the training machine.

### Apple Silicon Mac

Use the separate pinned MPS environment, without the Unsloth extra:

```sh
uv run --project experiments/grpo_mps --locked python -m experiments.grpo.live \
  --config experiments/configs/grpo-live-mps-curriculum.json --preflight-only

caffeinate -i uv run --project experiments/grpo_mps --locked python -m experiments.grpo.live_progress \
  --config experiments/configs/grpo-live-mps-curriculum.json
```

The Mac configuration uses the same original SFT model, fresh LoRA, teacher file, rewards, seeds and 512-trajectory/64-group target. It runs Transformers/PEFT on Metal in FP32, with one decision per gradient microbatch and at most eight candidates per scoring batch. Gradients still accumulate over the entire group before one optimizer step, so reducing the microbatch does not reduce the effective group size. Device and precision differences can change numerical results.

Outputs go to `runs/grpo-live-sft-curriculum-mps`. `caffeinate -i` prevents idle system sleep while the command runs; keep the laptop open and connected to power. The twelve-hour budget is a safety limit, not an estimate that all 512 trajectories will finish. Preflight checks artifacts and experiment identity; it does not load the GPU or benchmark training. MPS availability is checked when loading the policy. Checkpoints include the MPS RNG state. For an interrupted run, append `--resume` to the training command without changing its configuration or code. The wall and attempt budgets remain cumulative across resumes.

The `live_progress` launcher runs the existing trainer with a read-only tqdm viewer. Its first bar counts committed groups out of 64 and reports actual optimizer steps and completed trajectories out of 512. Its second line shows cumulative moves, games finished in the current group, observed maximum tile and elapsed time in the current phase. Collection has no fixed move total; update/saving and evaluation phases are inferred from saved files. Gradient microbatch percentages are not available. Monitoring does not change the training code or checkpoint identity, so it can resume a run originally launched with `experiments.grpo.live`.

To display an already running or stopped run in another terminal without launching training:

```sh
uv run --project experiments/grpo_mps --locked python -m experiments.grpo.live_progress \
  --run-dir runs/grpo-live-sft-curriculum-mps
```

Ctrl-C in this monitor-only command closes the viewer. Ctrl-C in the training launcher interrupts training normally. Closing the viewer after completion does not modify saved progress.

October 18 Mac verification: artifact preflight and 52 focused checks passed. A real 1.7B SFT model on MPS completed a synthetic eight-decision gradient update, changed 112 LoRA tensors, and restored identical action probabilities and MPS RNG state from its committed checkpoint. The check took 21 seconds including loading and used approximately 8.9 GB of Metal driver allocations. This checks execution and recovery; it does not measure full-game throughput or demonstrate improved gameplay. Details are saved in `runs/grpo-live-mps-validation/report.json`. No full curriculum training was started during this verification.

For each block of eight groups, six start fresh, one uses learner replay, and one starts from the teacher file. Each group has eight live learner continuations. A completed 512-trajectory run therefore has 384 fresh-start continuations, 64 learner-replay continuations and 64 teacher-start continuations, with eight selected teacher boards. These are branches, not 512 independent starting boards. All actions after each start are chosen by the learner, with fresh recorded training randomness; teacher moves are not imposed on the learner.

Reward score is gained after the chosen start, excluding the historical teacher score. Corner and emptiness still use the existing per-trajectory averages. Model/optimizer updates and checkpoints follow the same live harness. The original run and its downloaded adapter are preserved. This configuration sets `incoming_adapter_path: null`, starts from `artifacts/models/qwen3-1.7b-sft-2048`, and writes to `runs/grpo-live-sft-curriculum`. Fresh LoRA uses rank 16, alpha 16, q/v projection targets and zero dropout. Standard zero-B initialization preserves the SFT policy before its first RL update. The initialization choice and LoRA settings are included in preflight provenance and resume identity.

## Assessing the experiment

Fresh-game development evaluation is unchanged: no teacher boards are supplied to evaluation. Check whether the learner now visits 1024/2048 decision states, survives and gains score from teacher starts, and eventually improves full games starting from two tiles. Separate training results by `start.source`; scores from different starting positions cannot be pooled as full-game performance. Teacher-derived learner replay retains training ancestry and remains excluded from reserved evaluation seeds.

Exposure alone is not proof of a stronger policy. Some teacher states may be difficult for the learner, and success from a 1024 position does not establish it can reach that position from scratch. The before-merge starts and continued fresh-game training are intended to connect those abilities. Compared with the completed overnight run, this experiment changes both initialization and state coverage, so any performance difference cannot isolate the curriculum's effect. Model size and reward design are unchanged.
