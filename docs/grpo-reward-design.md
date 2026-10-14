# GRPO reward design: persistent project memory

Updated: October 10, 2026.

Status: agreed experiment direction and proposed reward specification. No GRPO implementation or reward-training experiment has been run for this note. Numerical weights below are starting hypotheses, not measured optima.

This is the current reward-design reference for future work in this repository. It supersedes the initial score-only-first recommendation in the [research report](/Users/thomasorth/2048/docs/2048-grpo-research.md), while preserving that report's evidence and caveats.

## Decision to preserve

The user wants to try **score plus corner placement in the first pass**, then consider snake ordering and emptiness. This is a reasonable sequence of experiments. The correction is that later features are **optional, separately evaluated additions**: do not automatically accumulate all three because they sound strategic.

Primary success criterion: better held-out final game score while continuing beyond 2048. Report tile reach rates and lower-tail scores separately. Corner, snake, and emptiness supply strategic guidance; none defines success on its own.

Keep score-only as a comparison condition, without requiring a separate score-only development phase before trying score plus corner.

## Proposed reward

For a valid legal direction a on board s, obtain the deterministic post-slide, pre-spawn board b using the authoritative engine's `slide()`:

\[
r(s,a)=\frac{\widehat Q_H(s,a)}{C}
       +\lambda_c c(b)+\lambda_s S(b)+\lambda_e e(b).
\]

Use this as the scalar reward for a **next-action completion**. It is a soft weighted objective: geometry can outweigh a sufficiently small estimated score difference. Do not describe it as preserving the exact expected-score objective or as a guarantee that every higher-score action wins.

### Score: expected future score gain

\[
\widehat Q_H(s,a)=\frac{1}{K}\sum_{k=1}^{K}
\left[\sum_{t=0}^{T_k-1}\Delta S_t^{(k)}
       +\widehat V(s_{T_k}^{(k)})\right],
\qquad T_k=\min(H,\text{moves until game over}).
\]

- Fix the first move to a, then continue with a recorded policy. The first move's merge score is included.
- For the initial experiment, use the old learner as the continuation policy when affordable. If a faster teacher/search policy is used, label the reward as its continuation estimate; it is not directly the learner's own future score.
- Delta S is the actual merge score increment from the engine. At true game over, V is zero. At a rollout cutoff, V estimates remaining score; treating a cutoff as terminal changes the objective.
- Fully terminated rollouts need no value model: summed increments equal final score minus starting score.
- Do not add terminal score gain to those same summed increments and call it another objective; that double-counts score gain.
- Select H and K using measured rollout cost and uncertainty in action differences. The existing research does not establish their optimal values for this model.

**Do not substitute immediate merge score alone** and assume the reward captures planning. It is a useful cheap baseline, but the corner term cannot replace the missing continuation information.

### Fixed score scale C

Estimate C from a fixed calibration set of training/development boards before a run. A concrete starting rule is the median positive absolute difference in Q estimates between unordered pairs of legal actions on each board, pooled across boards. Compare gaps with repeat-evaluation uncertainty before treating them as meaningful. Freeze C throughout the run and share it across matched reward conditions.

If no reliable positive gaps exist, the evaluator does not yet distinguish action quality; improve its precision or horizon instead of dividing by an arbitrarily tiny scale. Do not calibrate on held-out final evaluation games.

With this calibration, a reward gap of roughly 1 represents a typical action-score difference. A corner weight of 0.10 represents about one tenth of that calibrated gap, before any GRPO normalization. No log transform or clipping of score is proposed initially.

### Corner c(b)

\[
c(b)=\mathbf{1}\left[\max_{x\in\text{four corners}}b_x
                      =\max_{x\in\text{board}}b_x\right].
\]

Return zero on an empty board for defensive handling, although ordinary game boards are nonempty.

Reward **any corner** initially, with equal maxima handled by the same definition: at least one maximum-valued tile occupies a corner. This is symmetric under rotations/reflections and requires no hidden remembered anchor. It encourages corner placement but does not enforce keeping one particular corner across moves. With many tied low tiles, it can be uninformative; log feature variation by game stage.

Evaluate c on b before the new tile spawns. Keep it a bonus, not a legality constraint or a rule forbidding a direction. The learner must remain able to displace the maximum to survive.

### Snake S(b): optional second experiment

Use a bounded measure of descending order along a serpentine path. Define the canonical coordinate path as row 0 left-to-right, row 1 right-to-left, row 2 left-to-right, row 3 right-to-left. Let P contain its eight distinct rotation/reflection transforms.

For a path p, define x_i = log2(b[p_i]) for occupied cells and x_i = 0 for empty cells. Then:

\[
S_p(b)=1-\frac{\sum_{i=0}^{14}\max(0,x_{i+1}-x_i)}
                   {\sum_{i=0}^{15}x_i},
\qquad S(b)=\max_{p\in P}S_p(b).
\]

Return zero when the denominator is zero; clamp the result to [0,1] for numerical robustness. A descending sequence with empty cells at its tail receives 1. A gap followed by a tile or a rise toward a larger tile incurs a penalty. Max over all eight paths keeps the feature independent of board orientation.

This is a **proposed heuristic**, not the published nneonneo evaluator or a validated optimal snake metric. It measures geometric order, not actual merge accessibility. Early equal-valued boards can score highly. Its overlap with the corner feature can strengthen corner preference unintentionally, so inspect their joint variation and effective reward contributions.

Do not require a perfect snake or a fixed orientation. Keep this feature only if it improves held-out gameplay, including crowded recovery boards.

### Emptiness e(b): optional additional experiment

\[
e(b)=\frac{\#\{x:b_x=0\}}{16}.
\]

Use the same deterministic pre-spawn board b. It measures available space created or retained by the move. A legal move then consumes one empty cell through spawning, so subtracting 1/16 would merely add the same offset to every legal action on a fixed board.

This bounded feature is cheap and useful to test, but it partly overlaps immediate merge count. It does not capture whether equal tiles can meet, and more empty cells are not universally better in specialized endgames. Do not add a per-attempt survival reward or pay for no-ops.

There is no scientific requirement to postpone emptiness until after snake. It can also be tested directly on score plus corner to isolate its effect.

## Initial coefficients and experiment order

| Condition | lambda_c | lambda_s | lambda_e | Purpose |
| --- | --- | --- | --- | --- |
| Score-only control | 0 | 0 | 0 | Measure the value of strategic guidance. |
| First-pass candidate | 0.10 | 0 | 0 | Score plus corner. |
| Snake candidate | 0.10 | 0.05 | 0 | Add snake to the first-pass candidate. |
| Emptiness comparison | 0.10 | 0 | 0.05 | Isolate emptiness without assuming snake helps. |
| Combined candidate | 0.10 | 0.05 | 0.05 | Try both additions only if individual results justify it. |

The weights are concrete starting hypotheses relative to frozen C. For example, the initial corner bonus can outweigh a score gap smaller than 0.10 C. An emptiness coefficient of 0.05 gives a one-cell advantage 0.05/16 = 0.003125 normalized reward units.

Start with the score-only control and score-plus-corner candidate under matched conditions. If resources permit, test corner weights 0.05 and 0.20 separately; do not tune every weight simultaneously.

Then test snake. Retain it only if the gameplay comparison supports it. Test emptiness against the best supported prior condition and against score plus corner where useful. If snake hurts, the next condition is score plus corner plus emptiness, rather than carrying snake forward. The combined condition is not the automatic destination.

Do not anneal weights or change normalization within the first matched comparisons; those would introduce additional moving parts. A later experiment can reduce auxiliary weights after the model learns useful structure.

## GRPO and evaluator details to preserve

- Every group compares completions for the **same observed board**. Sample on-policy and record the actual behavior distribution and likelihoods.
- Cache one gameplay Q estimate per board/action within the group; copies of the same direction receive the same gameplay and geometric components. Handle any differing protocol penalties separately.
- Repeat continuation evaluation or use exact first-spawn expectation when practical. A single lucky spawn is not evidence of a good action. Shared random numbers do not imply identical tile positions after different actions.
- Keep the chosen reward aggregation and normalization fixed and explicit. Initially, sum the components above, then apply the chosen group advantage calculation. Do not silently normalize each component independently.
- A small auxiliary coefficient does **not** guarantee a small update under per-group standard-deviation scaling. If Q ties and corner varies, corner can supply the entire normalized task signal. Log how often this happens; epsilon can attenuate extremely small spreads. Current TRL supports group, batch, and no reward scaling, which should be compared as separate experiments if needed. [Official GRPOTrainer documentation](https://huggingface.co/docs/trl/main/en/grpo_trainer).
- Constrain outputs to valid legal actions for the first experiment if supported. No extra format bonus is needed when every output is guaranteed valid. If unconstrained generation is used, specify a separate validity rule rather than repairing invalid moves and crediting the repaired result.
- These are bonuses on a next-action evaluator. Do not accumulate corner/snake/emptiness occupancy bonuses across a whole episode without designing their horizon and credit assignment. This proposal is not potential-based shaping and does not claim policy invariance.

Strong 2048 solvers use structural features and search, which motivates trying strategic guidance. Their success does not validate these particular definitions or coefficients. [Primary solver implementation](https://github.com/nneonneo/2048-ai/blob/master/2048.cpp).

## Criteria for retaining a feature

Compare held-out final score, median/lower-tail score, tile reach rates, and failures/caps using the same predeclared game seeds and deployment decoder. Use confidence intervals across games and additional training seeds when affordable. Matching seeds do not make divergent policies visit identical future boards.

Record action diversity, zero-spread groups, Q uncertainty, each feature's within-board variation, and each component's contribution to action rankings. Include positions where breaking a corner or snake is necessary for recovery. An increase in corner retention or snake score alone is insufficient to keep a feature.

Keep the feature when it improves the intended gameplay outcome under the declared budget; remove it when it worsens that outcome; treat inconclusive results as unresolved. Select weights/checkpoints on development games and use untouched final games only after selection.

## Short memory summary

**First pass: expected future score plus a soft any-corner bonus. Preserve a score-only control. Next: test snake, then emptiness, with independent comparisons and rollback of unhelpful features. All weights are hypotheses. Evaluate success by held-out gameplay, not by how orderly the board looks.**
