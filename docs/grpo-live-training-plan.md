# Plan: live trajectory GRPO for the existing 2048 harness

October 17, 2026. Implemented and verified locally. See the [running and recovery guide](grpo-live-training.md). The target CUDA/Unsloth smoke and the first production reporting block remain pending; no cloud resource or production training run has been launched.

The training loop will become **play eight games with the current adapter → calculate rewards from those games → update the adapter → play eight new games**. The expensive frozen action-value package will leave the active training path. This supersedes the previous collect/prepare/train round design as the proposed primary experiment.

The useful lesson from the [Hugging Face tutorial](https://huggingface.co/docs/openenv/tutorials/rl-training-2048) is training on the learner's actual sequences of decisions and outcomes. We will adopt that behavior while keeping this project's compact board-to-JSON interface, existing game engine, checkpoint lineage, and resumability.

## 1. Architecture and retained components

Use a dedicated live runner with a batched trajectory collector and a small, explicit categorical GRPO/PPO update implementation. A game consists of many short board-to-action decisions; its training record contains all those decisions. The model does not receive an ever-growing conversation transcript. This permits complete-game feedback without making a whole game fit into a 2,048-token tool transcript.

This is a deliberate adaptation, not a claim to execute the tutorial's native `environment_factory` code. Current TRL's native environment API requires Transformers >=5.2; this project pins Transformers <5 and TRL 0.27.1. We can implement the live loop using ordinary differentiable model forwards and the existing Unsloth loader without requiring that API migration. Validate the pinned stack on the target GPU first; a dependency change remains possible if that validation finds a concrete blocker. See [TRL environment requirements](https://huggingface.co/docs/trl/main/en/grpo_trainer#environments).

| Existing component | Planned treatment |
| --- | --- |
| Fused Qwen3-1.7B SFT model and completed corner adapter | Continue these exact artifacts; preserve rank-16 Q/V LoRA |
| `experiments/openenv/game.py` and authoritative engine | Reuse legal moves, merge accounting, pre-spawn boards, snapshots and RNG restoration |
| `experiments/grpo/policy.py` and tokenization helpers | Reuse exact JSON-plus-EOS candidates and prompt encoding; add differentiable categorical scoring |
| `experiments/grpo/mlx_policy.py` / `mlx_train.py` | Use their existing categorical normalization and clipped-loss semantics as a reference for the PyTorch implementation |
| `experiments/grpo/train.py` | Extract shared loading, adapter validation and save verification; leave the old training mode runnable |
| `experiments/grpo/runtime.py` | Reuse atomic writes, locks and deadlines; extend budget accounting for live trajectories and moves |
| Existing evaluation and reserved seeds | Reuse engine and development-game evaluation with explicit decoder metadata |
| Collection/Q preparation and `rollout_cache.py` | Preserve historical tools; live training will not call them or read cached Q rewards |
| `iterate.py` | Preserve its old mode; share infrastructure with the new runner instead of disguising live training as frozen-package rounds |

Unsloth remains the requested CUDA model/LoRA optimization backend. Batched model scoring will be used during both collection and gradient computation. No vLLM synchronization, quantization, larger model, or native tool-call migration is needed for the first implementation. Their performance value can be assessed later. The custom update path is not automatically covered by Unsloth's advertised GRPOTrainer optimizations; measure memory and throughput rather than assume a speedup.

## 2. Live sampling and optimizer contract

For each generation group:

1. Choose one training start board and assign a group ID, source provenance and current policy version.
2. Start eight game branches on that exact board. Use independent, recorded policy-sampling RNG streams. Use a common recorded spawn-stream seed across siblings initially, while retaining a separate RNG instance for each game. Equal seeds do not guarantee identical spawns after boards diverge.
3. Batch the active games' current boards. Sample one legal action per game from the categorical policy below and step the real environment.
4. Continue every branch until actual game over. Persist transitions and completed games as they become available.
5. Compute eight trajectory rewards and their group-centered advantages. Accumulate the loss across all recorded decisions, then take one optimizer step.
6. Advance the policy version and generate the next group using the updated adapter. Clear any weight-dependent score caches after the step.

Parameters remain unchanged only while the eight sibling trajectories and their gradient accumulation are being completed. That provides a coherent behavior policy for one update. There is no reward table prepared under an older continuation policy and no reuse across later policy versions.

The action policy must match our existing deployment representation:

`z(a|s) = sum of model token log probabilities for the exact legal JSON action, including EOS`

`p(a|s) = softmax(z(a|s) / action_temperature) over all legal actions`

Collection samples this distribution at temperature 1.0. Greedy evaluation chooses its argmax, which matches the existing complete-candidate scoring rule. Also report sampled-policy evaluation on a small separate development stream when useful. Legal actions are supplied by the engine, so malformed responses are outside this policy's action space; there is no free-text invalid-output penalty in this mode.

Store the selected action's **normalized categorical** behavior log probability, not just its token likelihood. Recompute scores for every legal action with gradients during the update, including the normalization denominator. The existing inference scorer's `no_grad`, detached caches and Python floats cannot be used in that gradient path. This contract is essential to avoid an incorrect likelihood ratio.

Use a group-centered trajectory advantage `A_i = R_i - mean(R_group)`, initially without standard-deviation scaling. Apply it to each decision in that trajectory using the clipped action ratio `exp(log p_current - log p_behavior)`, with epsilon 0.2. Sum decision losses and divide by a fixed `group_size * 256` normalization constant. The constant controls gradient scale and is not a move limit. It avoids separately dividing each game's contribution by its variable length. Chunked backward passes must implement that same global objective, followed by one optimizer step.

Start with one update per collected group, learning rate 5e-6, beta 0 and max gradient norm 1.0. Log action entropy and policy KL; do not add entropy bonuses or reference-model costs initially. These are starting settings, not established optima. A zero-spread group produces no policy reward gradient and must be reported, not silently replaced.

This is trajectory-reward GRPO with categorical action ratios, not stock token-level TRL GRPO. It has coarse credit assignment: each move initially receives the same trajectory advantage. We accept that limitation for the first live version. Per-step return-to-go estimators or a critic require a separate, explicit follow-up design rather than being smuggled into this implementation.

## 3. Rewards from actual play

Keep all three requested components, but define them at trajectory level so their strength does not multiply by game length.

For a completed trajectory with T legal moves:

`R = (score_end - score_start) / 1164 + 0.50 * mean(corner_t) + 0.80 * mean(empty_fraction_t)`

Measure both geometry features on each deterministic post-slide, pre-spawn board, using the existing definitions: any maximum tile in any corner, and empty cells divided by 16. The score term uses actual merge increments. A curriculum start's historical score is excluded.

The averaged corner component lies in [0, 0.50]; emptiness lies in [0, 0.80], regardless of trajectory length. This encourages maintaining useful geometry during play and prevents a flat per-turn bonus from growing without bound. It is an intentional shaped objective, not policy-invariant potential shaping. It can still favor preserving geometry over a modest score gain, so unshaped game score remains the primary evaluation metric.

Keep the existing weights and C=1164 as provisional, explicitly versioned starting choices. They now apply to trajectory averages rather than a single counterfactual action, so the new experiment has a new reward schema and must not be presented as equivalent to the old one. Report raw score, both feature means and each weighted contribution separately, along with their variation within groups.

Do not add snake rewards, a forced fixed corner, no-op actions, or arbitrary repeated corner bonuses. Do not claim that potential-difference shaping would preserve these persistent preferences: with undiscounted complete games and zero terminal potential, its total contribution can cancel.

## 4. Game horizon, board coverage and the meaning of 64 games

Use complete games as the initial objective. Retain the explicit 10,000-move safety cap. A cap, interruption or hardware failure is not game over and must never become a terminal reward with a fictitious zero tail. Resume interrupted branches under their original behavior checkpoint. A group that actually reaches the safety cap is quarantined and stops training for inspection; do not select only its shorter siblings for an update.

Each decision has its own short prompt. A per-decision token/context overflow is an encoding failure, not permission to shorten the game. Gradient microbatches bound GPU memory without cutting the reward horizon.

Retain **64 completed live trajectories per reporting block**: eight groups of eight trajectories, with an update after every group. That gives eight distinct start-board choices per block, not 64 independent initial boards. Sixty-four distinct start boards with eight branches each would mean 512 trajectories; report this distinction explicitly.

Initially allocate six groups per block to fresh two-tile starts and two to stratified snapshots reached by recent learner play. If the snapshot pool is empty, use fresh starts and report the substitution. Snapshot selection uses board properties and source provenance, not cached reward rankings. Track unique trained decision boards across all moves, occupancy, game stage, and exact maximum-tile strata including 512, 1024 and 2048. This replaces the old 64-board optimization bottleneck: every sampled decision contributes to training.

Replay here means reusing a start state. Actions and outcomes are generated anew under the current adapter; old trajectories never become on-policy data merely because their board is reused. Training seeds and snapshot ancestors must exclude development and final evaluation seeds.

Provide a separately labeled external-curriculum input for reachable later-game boards. Our current repository does not contain a verified strong solver, so do not pretend this input already exists. If 1024+ exposure remains absent, generate and validate teacher trajectories on training-only seeds or import a verified training-only source, then replace one replay group per block with teacher starts. Record solver version, seed, legal move trace and source hash. The teacher supplies start boards, while the learner still supplies every optimized action and reward outcome. This is the explicit route to missing late-game coverage; live training alone cannot guarantee it.

## 5. Recovery, budgets and reports

Each transition records policy version, group/member IDs, source snapshot, board, legal actions, chosen action, normalized behavior log probability, merge delta, geometric features, and policy/spawn RNG state. Hash the model, tokenizer, adapter, reward schema, training code and configuration.

Commit the adapter, optimizer/scheduler, RNG state and runner cursor together after each optimizer update. Persist in-progress trajectory snapshots separately under the committed behavior checkpoint. Once all eight games finish, publish a checksummed group-ready record before starting its update. A crash during gradient accumulation discards those gradients and repeats the update from the committed checkpoint and recorded complete group. A crash after the atomic update commit must not apply that group again. Reusing an unupdated recorded group after a crash is recovery, not cross-version replay.

Budget trajectories started, trajectories completed, environment moves, candidate tokens scored, optimizer updates and wall time separately. Interrupted attempts consume the attempt budget. Evaluation has a separately logged share of the same wall-time limit. A deadline pauses and checkpoints work; it never declares a partial game successful. No automatic cloud provisioning or resource shutdown is part of this code change.

After each 64-trajectory block, publish training reward components, group spread, entropy/KL, ratio/clip statistics, gradient norms, adapter movement, actual state coverage, completion/cap rates, memory, and throughput. Run the existing eight reserved development games for a cheap progress signal; do not use them to claim a statistically established win or to repeatedly choose the best checkpoint. Retain the final committed checkpoint and identify intermediate evaluations explicitly.

Suggested first bounded experiment: up to 512 trajectory attempts / 64 group updates, with a configurable four-hour wall limit. Eight reporting blocks are a maximum, not a promise of completion within that time. First measure throughput on 64 trajectories, then revise the declared budget if necessary. The old 4,096-Q-continuation cap has a different meaning and must not be copied into this run.

## 6. Implementation sequence and acceptance checks

| Step | Deliverable and completion condition |
| --- | --- |
| 1. Scoring and loading | Extract shared CUDA/Unsloth loading. Add differentiable batched candidate normalization. Match existing greedy action rankings and verify exact categorical probabilities and nonzero LoRA gradients on a tiny local model. |
| 2. Trajectory collector | Add `experiments/grpo/live_rollouts.py` with eight batched branches, seeded sampling, complete-game rewards, per-move persistence and snapshot starts. Verify same-board grouping, score accounting, reward bounds and interrupted-game recovery. |
| 3. Live update | Add `live_train.py` with group advantages, clipped action loss, fixed global normalization and chunked backward. Test identical-policy ratios, sampled-action likelihoods, clipping, zero-spread groups and matching gradients across microbatch sizes. |
| 4. Runner and configuration | Add `live.py` and `grpo-live-unsloth.json`. Implement atomic group/update commits, budgets and reports. Test an uninterrupted versus resumed two-update run for matching policy versions, data use, optimizer state and adapter values in a deterministic CPU test. |
| 5. Target GPU smoke | On the selected NVIDIA machine, exercise the exact existing adapter through Unsloth collection, one real update, save/reload and resume. Confirm finite loss, changed LoRA tensors, bounded memory, normalized action distributions and policy-version isolation. Leave kernel-dependent numerical tolerances explicit. |
| 6. First live block | Complete 64 trajectories with eight policy updates and publish component/coverage/throughput reports plus the small development evaluation. Continue within the declared budget without requiring the declined historical baseline/control or a standalone Q-precision study. |
| 7. Coverage follow-up | Review the first block's tile strata. If late-game states remain missing, activate the explicitly sourced curriculum path; do not increase the same early-board workload and assume coverage will fix itself. |

The initial implementation is larger than toggling a reward callback: it changes rollout storage and the optimizer's unit of data. It is smaller in dependency scope than adopting a new native tool API and preserves the existing environment and model artifacts. Keep old tests passing, and add tests for these new behavioral contracts rather than duplicating their implementation.

Acceptance means rewards come exclusively from fresh learner trajectories, the adapter changes before the next group is generated, all eligible decisions are included, complete games retain their real horizons, and interruption recovery cannot replay an already committed update. Improved game score is the experimental question, not something an integration smoke can establish.
