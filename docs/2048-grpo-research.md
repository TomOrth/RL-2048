# Expert 2048 play and reward design for GRPO

Research date: October 10, 2026. Primary papers, original implementations, and official trainer documentation were searched and read. Two research agents independently investigated the topics, reviewed one another's findings, and the coordinating agent checked the key sources, equations, and repository alignment. Published findings are cited alongside the claims; proposed training and evaluation choices are explicitly identified as synthesis. This is a research report, not a completed training experiment.

Updated experiment direction: the user selected score plus corner as the first-pass candidate, retaining score-only as a comparison. The [persistent reward-design note](/Users/thomasorth/2048/docs/grpo-reward-design.md) contains the current formula, feature definitions, initial coefficient hypotheses, and optional snake/emptiness stages. It supersedes the original first-pilot recommendation below; the research findings remain applicable.

## Main findings

Strong 2048 play manages the board's future: working space, access to merges, stable placement of large tiles, and recovery from bad spawns. Corner and snake patterns are useful organizing heuristics, with exceptions. Immediate merge score alone misses much of that planning.

A good GRPO reward makes useful distinctions between candidates for the same observation. It should measure the intended outcome, have enough signal under the current policy, and be reliable enough that reward differences reflect decisions rather than evaluator errors or environment luck. Dense feedback is helpful only when its meaning is trustworthy.

For this repository, the revised first reward experiment combines an estimate of expected future score for a sampled legal action with a soft corner bonus, alongside a score-only control. Give duplicate directions the same gameplay estimate within a group, measure uncertainty, and use raw held-out game score to assess improvement. Snake and emptiness remain optional additions tested separately. These are proposed experiments, not established optimal settings.

## 1. Expert strategies for 2048

### The rules that matter for planning

The original game starts with two tiles. A board-changing move slides all tiles, merges equal tiles in traversal order, adds each resulting merged value to the score, and spawns a tile. A new tile is 2 with probability 0.9 and 4 with probability 0.1, uniformly placed among empty cells. A newly merged tile cannot merge again in that turn; a no-op does not spawn. The original game offers continuation after 2048. [Original game manager](https://github.com/gabrielecirulli/2048/blob/master/js/game_manager.js), [empty-cell selection](https://github.com/gabrielecirulli/2048/blob/master/js/grid.js).

For example, before the random spawn:

```text
[2, 2, 4, 0] --LEFT--> [4, 4, 0, 0]
```

An additional turn is needed to make 8. Planning a cascade means planning several turns and reassessing after each spawn.

Two useful deductions from the rules:

- If there are E empty cells before a legal move and m merges, the number after spawning is E + m - 1. A slide without a merge spends a free cell; one merge maintains free-cell count; multiple merges restore space.
- Merges conserve tile mass. The sum of tile values grows through spawning, so rewarding tile sum alone largely rewards accumulating incoming material rather than useful arrangement.

These identities explain why a good setup move can be worthwhile despite scoring zero, and why spending several nonmerging moves without a recovery plan can be dangerous.

### A practical decision hierarchy

The following is strategic synthesis from the mechanics and solver evidence, not a measured win-rate claim for a human policy.

1. **Preserve a playable continuation.** In a crowded board, look for accessible merges, space after the next spawn, and a credible repair route. A move that preserves a pretty pattern but leaves no continuation loses its purpose.
2. **Anchor the largest tile.** Pick a corner and normally keep the maximum there. Maintaining one orientation reduces the number of moving parts you must reason about.
3. **Order the anchor edge.** Keep the other large tiles descending away from the maximum, so their eventual partners can feed into them. Protect the edge from small blockers.
4. **Build smaller partners in the workspace.** Work on the tile that can join the next larger tile. Consider where the resulting tile will land, not only whether a merge is available.
5. **Keep maneuvering room.** Avoid consuming free cells for small score gains when the resulting board has worse merge access. Mobility and number of free cells are related but different: four legal directions need not mean a healthy board.
6. **Check the next few turns.** Before a disruptive swipe, identify how you intend to recover and whether a likely spawn can obstruct that route. Reevaluate after each observed spawn.

For a top-left anchor, an illustrative snake arrangement is:

```text
1024  512  256  128
   8   16   32   64
   4    2    0    0
   0    0    0    0
```

This is an organizing example. It supplies a descending large-tile path and workspace below it; it is not a requirement that every board resemble this exactly. In particular, equal partners must still be brought into the same slide line across multiple moves.

### Direction discipline without absolute prohibitions

Default to moves that reinforce the chosen anchor, but inspect the actual slide result. Repeating a fixed pair of directions stops working when the spawn pattern changes.

For a top-left anchor, LEFT and UP are natural defaults. RIGHT can leave the top row unchanged if it is full and has no possible horizontal merge. That shortcut fails when the row has a gap or can merge. DOWN can similarly leave a full, nonmergeable anchor column unchanged. A direction's safety depends on the board, not its name.

If you must move the maximum, compare the consequences of all legal actions and prefer one with a plausible repair sequence. A blind inverse swipe does not necessarily undo the damage: the intervening spawn may occupy the corner or change merge order. Temporary disorder can be a sensible price for survival.

### What strong algorithms actually support

The inspected nneonneo solver searches player choices and averages random spawn outcomes. Its evaluator rewards empty cells and merge opportunities, and penalizes row/column disorder using tile ranks. It uses cached states, precomputed row transitions, and depth/probability cutoffs. The current code has no standalone binary reward for the maximum occupying a corner. Its compact representation saturates the 32768 rank, which matters when adapting it for larger tiles. [Solver implementation](https://github.com/nneonneo/2048-ai/blob/master/2048.cpp).

Rodgers and Levine's 2014 study found domain-aware averaged depth-limited search stronger than their vanilla MCTS within their experimental budgets. They discussed snake monotonicity, but explicitly said the required experiments had not been run. They also observed that average score and frequency of high tiles could move differently. This supports separating the objectives; it does not establish a universally optimal snake policy or universal inferiority of MCTS. [An Investigation into 2048 AI Strategies](https://phil.rodgers.ai/papers/2048_CIG2014.pdf).

Szubert and Jaśkowski's work learns values of afterstates: boards after the player's deterministic slide and before the random spawn. Jaśkowski's later work combines learned n-tuple values, stage-dependent learning, and expectimax. Guei, Chen, and Wu study optimistic TD initialization to improve exploration. These provide strong alternatives and teacher candidates for an LLM experiment; their results do not establish that GRPO is the best algorithm for this game. [TD learning of n-tuple networks](https://mszubert.github.io/papers/Szubert_2014_CIG.pdf), [Mastering 2048](https://arxiv.org/html/1604.05085v3), [Optimistic Temporal Difference Learning](https://arxiv.org/abs/2111.11090).

The endgame-tablebase author's current README reports 1,200 no-undo games, with 86.1% reaching 32768 and 8.4% reaching 65536. The implementation combines search with precomputed endgame probabilities and describes phase-dependent formations, including temporary disorder. These are author-reported results, not independently reproduced benchmarks or proof of a global ranking. They show why a fixed geometric rule should not define expert play. [Endgame-tablebase project](https://github.com/game-difficulty/2048EndgameTablebase).

### Claims about always winning need care

Slizkov's computer-assisted analysis proves a lower bound of 0.99969486 for reaching 2048 under its specified starting convention. The probability analysis starts from an empty field with the computer's turn; the paper separately verifies guaranteed 256 reachability for all ordinary two-tile starting configurations. The 2048 bound is neither a human corner-strategy win rate nor an upper bound on the best possible policy. It does not settle whether standard 2048 can always be won. [Computational bounds for the 2048 game](https://arxiv.org/html/2303.07266v1).

For practical advice, use “strong organizing heuristic” rather than “guaranteed win.” For scientific comparison, specify the initialization, stopping rule, search budget, and target.

## 2. Qualities of good GRPO rewards

### What the group comparison means

Original GRPO samples several responses to the same prompt from the old policy and replaces a learned value critic with a group baseline. With outcome supervision, every generated token in response i receives the same normalized outcome advantage. It uses a clipped policy-ratio objective and a reference-policy KL term. Original GRPO also describes learned process rewards, with token advantages built from subsequent normalized step rewards. It is not restricted to binary or rule-based rewards. [DeepSeekMath, section 4.1](https://arxiv.org/html/2402.03300v3#S4.SS1).

For outcome rewards, the commonly implemented form is:

\[
A_i = \frac{r_i-\bar r}{s_r+\varepsilon},\qquad
\bar r=\frac{1}{G}\sum_{j=1}^{G}r_j.
\]

Here s_r is the group's reward standard deviation; implementations differ in estimator and numerical treatment. The original paper's printed equation has no epsilon. A practical implementation needs explicit treatment of zero spread.

Consequences from the equation:

- A positive raw reward can have negative advantage if it is below the group mean.
- If every reward is equal, the centered task signal is zero. KL or other regularization can still update the model when enabled.
- With nonzero spread and no epsilon, adding a shared constant or multiplying all group rewards by a positive constant leaves advantages unchanged. Epsilon makes scale invariance approximate near zero spread.
- Nonlinear transformations and changes to component weights can change the signal. Reward gaps matter, not just rank, although normalization removes the overall scale of a group's gaps.
- The reward program need not be differentiable. The policy update differentiates likelihoods; the evaluator can execute a game, parse JSON, or perform search.

### The important qualities

This table is design synthesis rather than a universal theorem or benchmarked recipe.

| Quality | Why it matters | 2048 application |
| --- | --- | --- |
| Objective alignment | A precise proxy can still optimize the wrong behavior. | Choose expected score, milestone probability, or another explicit objective. |
| Reliable verification | Incorrect reward rankings produce incorrect updates. | Use the authoritative engine; compute score rather than trusting model claims. |
| Within-group contrast | A group of ties supplies no task comparison. | Sample boards/actions the current model can meaningfully distinguish. |
| Signal attributable to decisions | Environment noise can masquerade as action quality. | Estimate expected continuation; measure repeated-rollout uncertainty. |
| Suitable horizon and credit | A setup move can pay off much later. | Use return-to-go or continuation estimates, not just the next merge. |
| Controlled tradeoffs | Secondary objectives can dominate the primary one. | Keep legality, geometry, and gameplay components separately observable. |
| Resistance to shortcuts | A policy optimizes exactly the computable incentive. | Reject no-op farming and avoid paying repeatedly for mere corner occupancy. |
| Affordable evaluation | Excessive evaluator cost restricts sampling and iteration. | Cache duplicate action estimates; use fast engine/search rollouts where appropriate. |
| Independent validation | Increasing the training reward need not improve the intended task. | Evaluate raw held-out gameplay, not just heuristic or teacher agreement. |

Strict positivity, a smooth reward function, and numerous components are not necessary qualities. Bounded rewards can be convenient for validity gates; sensible scales and finite numerical values matter more than any prescribed range.

### Sparse rewards: useful when attainable, inert when all samples tie

DeepSeek-R1-Zero used rule-based accuracy and format rewards. Its authors also discuss problems with neural reward hacking and defining/verifying process steps. That is evidence for a successful implementation choice and its limitations, not part of GRPO's definition or proof that process rewards never work. [DeepSeek-R1](https://arxiv.org/html/2501.12948v1#S2.SS2.SSS2).

For independent binary outcomes with success probability p, an informative group contains both a success and a failure. By subtracting the probabilities of all-success and all-failure groups:

\[
P(\text{mixed group})=1-p^G-(1-p)^G.
\]

For G = 8:

| Success probability | Probability of a mixed group |
| --- | --- |
| 1% | 7.7% |
| 5% | 33.7% |
| 50% | 99.2% |
| 95% | 33.7% |
| 99% | 7.7% |

This is a derivation under independent sampling, not an empirical training result. It explains why a very hard binary reward can produce little learning, and why an already-solved binary reward can saturate. Better starting policies, suitable curricula, and exploration can improve the chance of useful comparisons. Arbitrary reward noise creates distinctions without creating knowledge.

DAPO filters all-correct/all-incorrect groups and samples further to fill informative batches. It also changes loss aggregation and addresses truncation-induced reward noise. These are algorithm and sampling changes, with additional sampling cost; merely choosing a new reward does not reproduce DAPO. [DAPO, sections 3.2–3.4](https://arxiv.org/html/2503.14476v2#S3.SS2).

### Dense feedback should measure progress

Setlur and colleagues propose process rewards that measure change in future success probability under a complementary prover policy. Their reasoning-task evidence motivates rewarding progress toward the eventual objective rather than the superficial appearance of an intermediate step. It is not direct evidence that any particular 2048 geometry reward will work. [Rewarding Progress](https://arxiv.org/html/2410.08146v1).

For 2048, an accessible future merge, increased expected remaining score, and a path out of congestion are plausible progress signals. A larger tile immediately, a fuller snake, or more empty cells can each conflict with useful continuation. Dense does not mean accurate, and accurate outcomes do not automatically provide convenient credit assignment.

### Normalize with awareness of what changes

Dr. GRPO analyzes two biases in the original objective: per-response length normalization and per-group reward-standard-deviation scaling. Its proposed corrections replace the length denominator with a constant and remove group std scaling. The reported reasoning-task findings distinguish optimizer-induced length behavior from explicit length reward design; they do not determine the best setting for short 2048 JSON actions. [Understanding R1-Zero-Like Training](https://arxiv.org/html/2503.20783v2).

Current TRL documentation exposes group, batch, and no reward scaling, and distinct multi-reward aggregation modes. Its current default loss is DAPO-style, rather than the original GRPO loss. Pin the installed version and record settings; the name GRPOTrainer does not uniquely identify the estimator. [Official GRPOTrainer documentation](https://huggingface.co/docs/trl/main/en/grpo_trainer).

GDPO examines how summing heterogeneous rewards before group normalization can collapse distinct component combinations into identical advantages, and proposes component-wise normalization followed by aggregation and batch-wise advantage normalization. Its evidence covers tool calling, math, and coding. It offers an option to investigate, not a guarantee that normalizing every weak component improves a reward. [GDPO](https://arxiv.org/abs/2601.05242).

My recommendation for a pilot is to start with one gameplay objective, log every proposed secondary component, and add complexity only in controlled comparisons. A tiny geometry term can become the entire normalized signal on a group where gameplay rewards tie. Calling its weight “small” does not ensure a small effect on learning.

### Verifiable does not mean impossible to exploit

A 2026 rule-induction study finds that extensional checking can reward enumerating observed examples instead of discovering generalizable rules; isomorphic perturbation checking addresses the shortcut in the studied setting. Its relevance is that even deterministic verifiers can incompletely specify the task. [LLMs Gaming Verifiers](https://arxiv.org/abs/2604.15149).

For this game, verifier design is relatively favorable because rules and score are executable. Still, paying for surviving each API call can reward no-ops; paying for being in a corner each step can reward occupying a formation; and a narrowly trained teacher may miss recovery states. Evaluate actual transitions and returns, and check the behaviors implied by each bonus.

## 3. Applying both topics to this repository

### The objective and existing interfaces

The repository describes an LLM selecting a legal direction from the current board. Its engine continues beyond 2048, and the prompt asks for final score and large tiles. I recommend making expected final score the primary training/evaluation objective, with tile reach rates reported separately. If the actual goal is specifically probability of reaching 2048, choose that deliberately; it is a different optimization target.

The inspected engine already separates `slide()` (deterministic movement and merge score) from `play()` (movement plus random spawn). The local evaluator has random-legal and immediate-merge-greedy baselines, plus a legal-JSON candidate-scoring MLX policy. No GRPO trainer was found in the inspected experiment files. Repository references: [engine](/Users/thomasorth/2048/backend/app/engine.py), [policies](/Users/thomasorth/2048/experiments/evaluation/policies.py), [SFT/evaluation plan](/Users/thomasorth/2048/docs/sft-plan.md).

### Preferred first experiment: groups of decisions for one board

Proposed procedure:

1. Sample training boards with recorded provenance, including learner-generated recovery states and multiple game stages.
2. Sample G responses on-policy from the same board prompt using the actual training behavior distribution. Parse and canonicalize the selected directions.
3. Estimate an expected future score for each sampled distinct legal action. Reuse that estimate for all copies of that action in the group.
4. Form group advantages, log action diversity and evaluator uncertainty, and update the sampled policy likelihoods using the explicitly chosen loss/normalization.
5. Evaluate full games from untouched seeds using the intended deployment decoder.

For action a on board s, a candidate reward is:

\[
\widehat Q_H(s,a)=\frac{1}{K}\sum_{k=1}^{K}
\left[\sum_{t=0}^{H-1}\Delta S_t^{(k)}+\widehat V(s_H^{(k)})\right].
\]

The first move is a; subsequent moves follow a specified continuation policy, until H moves or actual termination. Delta S is the merge score. V estimates remaining score after the cutoff and is zero at true game termination. For a full terminated rollout, the sum is final score minus starting score.

A continuation under the old learner approximates its action value. A strong teacher continuation estimates action value under that teacher. The latter can be useful guidance, but it does not directly measure how the learner will play the remainder of the game. Record which is used and assess the resulting learner independently.

Starting values of G, K, and H should be selected using measured cost, action coverage, and reward uncertainty. There is no established universal optimum from the papers for this setup. More samples are useful only if they supply better decision coverage or a more accurate evaluator.

### Separate action quality from spawn luck

Under a fixed continuation policy, the same valid direction on the same board has the same distribution of game outcomes, regardless of whitespace or text formulation. Giving copies independent one-off rollouts can assign opposing advantages purely because one encountered luckier spawns. Sharing a board/action estimate within a group suppresses that spurious distinction; it does not eliminate estimator uncertainty. Apply any protocol/format penalties separately if the output contract distinguishes those responses.

Repeat rollouts and examine uncertainty in action differences. Sharing random numbers between action continuations can reduce comparison variance when it creates positive correlation; it is not guaranteed to do so. Different resulting boards have different empty-cell sets, so a shared seed does not produce identical physical tile locations. [Common-random-number theory](https://pubsonline.informs.org/doi/10.1287/mnsc.38.6.884).

For a deterministic afterstate with E empty cells, exact expectation over the first spawn is affordable: at most 2E successor boards, with probability 0.9/E for a 2 at each empty cell and 0.1/E for a 4. This eliminates sampling noise for that first transition, while later evaluation can still be approximate. An expectation over a heuristic continuation is an exact expectation of that heuristic, not an exact optimal game value.

### Four actions constrain what group size buys

There are at most four legal directions. Eight text responses necessarily repeat directions. Under uniform independent four-action sampling, expected distinct directions are:

\[
\mathbb E[\text{distinct actions}]=4[1-(3/4)^8]\approx3.60.
\]

Repeated directions are valid on-policy samples, but more text diversity is not more action diversity. Monitor distinct directions and their probabilities. Sampling every action once, replacing the policy-sampled baseline with an all-action average, or deduplicating the loss changes the estimator. An explicit categorical policy-gradient or action-value distillation baseline may be appealing here, but should be labeled accordingly.

The local candidate-scoring decoder also differs from unconstrained token generation or token-level schema-constrained decoding. If training normalizes full JSON-candidate scores into an action distribution, record that distribution and use its correct sampling likelihoods. Greedy deployment and stochastic training can coexist, but the comparison must use consistent, stated decoder settings.

### Other reward options and their limitations

| Candidate | Assessment |
| --- | --- |
| Final score gain / fixed positive constant | Closest simple return to the proposed primary objective. Long complete rollouts cost more and supply delayed credit. |
| Current move's merge score only | Verifiable but myopic when used as the entire decision reward. Summed over a complete game, merge scores exactly recover game score gain. |
| Binary reaches 2048 | Appropriate for that specific milestone objective, but sparse early and saturated later; ignores continued score. |
| Highest tile or newly reached tile exponent | Coarse progress signal; can neglect arrangement and score differences between games with the same maximum. |
| Log of total score | Monotonic on deterministic scores, but changes preferences over stochastic outcomes; generally favors a different risk tradeoff than expected raw score. |
| Empty cells, corner, snake order, mergeability | Useful candidate value features. Unvalidated as additive rewards; test separately rather than assuming appearance equals progress. |
| Survival per step | Changes the objective toward longevity; can be farmed by no-ops if attempts count as survival. |
| Format/legality bonus | Useful for an unconstrained model learning the interface. Constant among guaranteed-valid legal actions, so supplies no strategic distinction. |

Use a fixed positive scale if useful for numerical handling without claiming it strengthens standard group-normalized advantages. Once std scaling is removed or made batch-wide, raw scales and batch composition matter differently.

Use either summed merge-score increments or terminal score gain to represent complete-game score. Adding both double-counts the same gain; do it only as an intentional, documented rescaling, not as a second independent objective.

For unconstrained generation, invalid outputs can receive a defined low reward. To guarantee valid outputs outrank invalid ones, the gameplay reward must have a known lower bound or be gated into a bounded range. Never silently replace an invalid sampled move with a good legal action and credit the original response. Malformed output, a genuine environment terminal state, and infrastructure failure need distinct records.

### Potential shaping: useful theorem, limited transfer

Ng, Harada, and Russell establish policy invariance for appropriately formed potential shaping in an MDP:

\[
r'_t=r_t+\alpha[\gamma\Phi(s_{t+1})-\Phi(s_t)].
\]

This offers a principled alternative to arbitrary occupancy bonuses. The guarantee concerns the MDP and return under its assumptions; it does not automatically cover GRPO step-reward normalization or a changed finite-horizon objective. [Policy Invariance Under Reward Transformations](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf).

For episodic use, make boundary treatment explicit. With gamma = 1, common starting state, and terminal potential zero, the extra complete-game return telescopes to minus alpha times the initial potential. Every episode in that group receives the same added total; complete-episode scalar GRPO therefore gains no new reward differences. Shaping can still help an algorithm using intermediate credit or an appropriately defined bootstrapped horizon. An outcome-dependent terminal potential can create a new preference; a shared terminal constant at gamma = 1 still adds only a shared offset.

For raw final score, gamma below 1 discounts delayed merges and changes the objective. A rollout cut off at H moves is not truly terminal. Setting its continuation value to zero can undervalue slow setups. If the intended objective is a capped game, state that explicitly and report it separately from unrestricted game-over score.

### Whole-episode groups are a separate design

Another legitimate approach samples complete interactive trajectories from the same observed initial board/task instance within each group and assigns each its score gain. Initial boards may vary across groups. Merely drawing different initial boards from a common distribution does not preserve the original same-prompt comparison: initial-state difficulty can confound action quality. This approach directly trains against episodic outcomes but costs many model calls and gives delayed credit to early decisions. Specify action-token masks, treatment of environment observations, likelihoods, and aggregation across turns. A standard single-completion trainer does not by itself define interactive game credit assignment.

Do not conflate whole-episode groups with next-action groups scored by continuation rollouts. They have different units of sampling, horizons, variance, and compute costs.

## 4. Recommended verification and experiment sequence

These are proposed controls; no new gameplay benchmark or training run was performed for this report.

**Before training**, evaluate the reward on chosen boards and continuations. Check that equal canonical actions share an estimate, reproducible evaluator runs match, invalid/no-op requests cannot earn positive progress, true terminal states differ from cutoffs, and emergency corner-breaking moves can beat orderly losing moves. Include rotations/reflections and boards where immediate score conflicts with continuation. Inspect action differences relative to rollout uncertainty.

**For the revised first pilot**, compare SFT, SFT plus the score-only reward, and SFT plus score and corner. Hold prompt, deployment decoder, seed sets, and evaluation budget fixed. Benchmark random legal, immediate-merge greedy, and a search/value policy where affordable. See the persistent reward-design note for starting weights and optional later features.

**Add shaping only after that baseline**, comparing outcome-only with each added feature under a comparable compute budget. Change reward normalization separately from reward features when feasible, so the source of improvements remains interpretable. Include multiple training seeds when resources permit.

Report these parallel measures:

- Gameplay: raw mean, median and lower-tail final score; rates reaching 2048 and higher targets; max-tile distribution; actual game-over, move caps, timeouts and model failures.
- Uncertainty: paired policy comparisons on predeclared held-out seed lists with confidence intervals resampling games. Equal seeds are a pairing device, not identical future board trajectories.
- Training signal: zero-std group fraction, distinct directions per group, action entropy, reward component distributions, evaluator variability, clipping/KL diagnostics where applicable, and truncation.
- Cost: model calls/tokens, wall time, moves per second, reward-evaluator cost, and any teacher/search computation.

A rise in held-out raw game score under the stated setup supports the proposed score objective. A rise only in format accuracy, teacher agreement, corner occupancy, or training reward does not establish stronger gameplay. Reach probability and risk sensitivity should be judged on their own stated metrics.

## 5. Reading priorities and remaining uncertainty

For the first topic, read the original game implementation for mechanics, nneonneo's current code for practical search, and the TD/afterstate papers for learned evaluation. Treat snake instructions as useful heuristics with conditional exceptions. The theoretical probability bound and author-reported endgame results provide context rather than promises about this model.

For the second, read DeepSeekMath for the original algorithm, DAPO and Dr. GRPO for sampling/normalization caveats, the pinned trainer documentation for the actual implementation, and Ng's shaping theorem before adding geometry bonuses. GDPO is relevant if a genuinely necessary multi-reward setup emerges.

The reviewed evidence does not settle the best reward coefficients, group size, rollout horizon, decoder, or GRPO variant for this repository. Most recent GRPO studies use math, coding, or tool tasks; transferring their results to a stochastic four-action board game remains an experiment. The most defensible next step is to validate a reliable expected-score evaluator and run a small controlled comparison before adding a larger reward formula.
