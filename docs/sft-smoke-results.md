# First local SFT smoke test

Completed October 9, 2026. This verifies the pipeline on bounded source samples; the full 10k-decision pilot has not started.

## Implemented and checked

- Shared prompts for the game, importer, and model policy.
- Streaming game import, measured orientation conversion, full sample transition/reward checks, deterministic stage sampling, game splits, and symmetry overlap isolation.
- Pinned isolated MLX environment, model revision, template-prefix preflight, assistant-only LoRA loss, checkpoints, and run manifests.
- Random/greedy/MLX policies, committed development/final seed sets, complete-game evaluation, raw JSON generation checks, and paired comparison tooling.
- 84 backend/experiment tests pass, including plot scheduling and comparison checks. The frontend was not modified.

## Corrected training run

| Item | Measurement |
| --- | --- |
| Checkpoint | Qwen/Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Source data | yethdev/2048-gameplay-dataset, revision `6361134aa2ee0fb1f9097a45775878734e21fa62` |
| Data | 256 training decisions from two games; 64 development decisions from one other game |
| Held-out source sample | 64 decisions from two separate games; token-length audit only |
| LoRA | Rank 16, query/value projections in final 16 blocks; 1.835M trainable parameters |
| Base weight dtype | BF16 |
| Batch / learning rate / iterations | 4 / 1e-4 / 100 |
| Wall time | 119.0 seconds |
| Peak MLX memory | 11.01 decimal GB |
| Full example lengths | 394–411 tokens |
| Supervised tokens | Exactly six per decision: JSON answer plus EOS |
| Development loss | 1.694 initially → 0.214 at the end |

The first exploratory run used the installed trainer's default mask, which includes a padding target after EOS. It is preserved in `runs/sft-smoke/` and marked superseded. The corrected custom loss uses an exclusive sequence-length boundary; `runs/sft-smoke-v2/` is the valid smoke checkpoint. These loss values should not be compared to the superseded run because the target mask changed.

## Numerical and reload verification

BF16 cached versus full-forward scoring differed by up to 0.357 log-probability units on the checked board. Both evaluation policies now cast their weights to FP32; training remains BF16. The maximum absolute discrepancy on the numerical check was 0.00012207. The reloaded adapter measurably changed action scores. A synthetic padded-batch check confirms that prompt and padding targets are excluded.

## Development checks

| Check | Base | SFT smoke |
| --- | ---: | ---: |
| Expert agreement, legal-candidate scoring | 33.3% (8/24) | 50.0% (12/24) |
| Valid/legal unconstrained JSON outputs | 100.0% | 100.0% |
| Expert agreement, unconstrained output | 33.3% | 50.0% |
| Score, seed 100000 | 360 | 3308 |
| Score, seed 100001 | 452 | 672 |
| Mean score, these two games | 406 | 1990 |
| Failures / capped games | 0 / 0 | 0 / 0 |

Both models used the same non-thinking prompt, FP32 precision, complete-JSON candidate scoring, development seed list, and 10,000-move cap. Unconstrained checks used greedy decoding and a 64-token output cap. No final evaluation game seeds were used.

Separately, 20 development games produced mean scores of 1,044 for random legal moves and 3,695.2 for greedy merges. Those broader baseline means are not direct paired comparisons with the two-game model results.

These results demonstrate a working local training/evaluation path. They do not establish generalization: the training data spans only two games, label checks span one development game, and gameplay spans two seeds. Loss reduction includes learning the response format as well as action selection.

## Saved artifacts and next step

[PNG/SVG figures and portable plot data](figures/sft-smoke/README.md) are included in the repository. The loss/resource figures were generated from the saved smoke logs; the overview adds the matched base/SFT evaluation reports. Future training runs refresh loss/resource PNGs during training and save SVG versions on completion. The completed smoke run predates these plotting hooks and was not repeated solely to generate figures.

- `data/sft-smoke/`: formatted splits, canonical records, copied source license, manifest, and token audit.
- `artifacts/models/qwen3-1.7b/`: pinned base checkpoint and source metadata.
- `runs/sft-smoke-v2/`: adapter, iteration checkpoints, metrics, run manifest, numerical/reload check, and implementation file hashes.
- `runs/baselines/`: random/greedy development games and base/SFT smoke evaluations.

Weights, data, and detailed run outputs remain ignored by Git. This report and experiment source/configuration are reviewable repository files; no commit or remote publication was performed.

The next run is the 10,000-decision pilot drawn from at least 200 games. It requires the full filtered source files, full import validation, then the pilot config and a larger development-game comparison. [Commands and environment](../experiments/README.md), [experiment design](sft-plan.md). Web playback, fused-checkpoint validation in Transformers, and CUDA/GRPO integration remain subsequent work.
