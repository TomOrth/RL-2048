# 2048 dataset sample audit

Inspected October 9, 2026 for the [Mac SFT plan](sft-plan.md). Source: [yethdev/2048-gameplay-dataset](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset), revision `6361134aa2ee0fb1f9097a45775878734e21fa62`.

## Scope and file metadata

Read repository metadata and the license, then downloaded the first 2,097,152 bytes of each of `train.jsonl` and `val.jsonl`. Only complete game lines were parsed; each sample's incomplete final line was ignored. This checks sample compatibility, not whole-dataset integrity, distribution, or split isolation. No model weights or full data files were downloaded.

Hugging Face's [file metadata](https://huggingface.co/api/datasets/yethdev/2048-gameplay-dataset/tree/6361134aa2ee0fb1f9097a45775878734e21fa62) reports:

| Source file | Bytes | Approximate decimal GB |
| --- | ---: | ---: |
| train.jsonl | 5,712,671,092 | 5.71 |
| val.jsonl | 637,045,167 | 0.64 |
| games.jsonl | 6,562,770,344 | 6.56 |

The filtered train/validation files together are about 6.35 GB. Stream selected decisions into small derived files. `games.jsonl` is an overlapping unfiltered alternative, not additional independent training data.

The license grants use with notice preservation and explicitly requires Yeth attribution in derivatives/publications/distributions. Save the full [LICENSE.txt](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset/blob/6361134aa2ee0fb1f9097a45775878734e21fa62/LICENSE.txt) with derived data and credit it in reports/model documentation.

## Board orientation finding

The card's row-major description does not reproduce the sampled transitions with its named directions. Directly reshaping the flattened cells into rows produced 2,468 illegal labels, 11,508 reward mismatches, and 14,970 transition mismatches among 15,041 training-sample moves (15,038 observed next-state pairs).

Testing all 24 direction permutations against the unchanged reshaped board found one mapping with zero mismatches: numeric IDs 0/1/2/3 corresponded to left/down/right/up in that interpretation. Equivalently, **transpose the board and retain the documented up/right/down/left labels**. This second representation aligns with our app's coordinates:

```python
board = [[source_flat_board[4 * c + r] for c in range(4)] for r in range(4)]
direction = {0: "up", 1: "right", 2: "down", 3: "left"}[source_action]
```

Do not apply both corrections. A transpose and a direction remap together would reintroduce the mismatch. This result establishes a compatible coordinate convention on sampled records; it does not establish how the generator internally names its axes.

## Verification results after conversion

Used the existing `app.engine.slide` and `app.engine.legal_moves` from Git commit `2fba6caeeb7bfa056ef85d38630c17ceb909b518`.

| Check | Training sample | Validation sample |
| --- | ---: | ---: |
| Complete games | 3 (IDs 3, 5, 6) | 2 (IDs 2, 13) |
| Decisions | 15,041 | 13,920 |
| Consecutive next-state pairs | 15,038 | 13,918 |
| Illegal/no-op labels | 0 | 0 |
| Numeric action / action_name disagreement | 0 | 0 |
| Merge reward mismatches | 0 | 0 |
| Next-state mismatches | 0 | 0 |
| Summed rewards / final score mismatches | 0 | 0 |
| Stored num_moves / actual count mismatches | 0 | 0 |
| Observed spawned 2s / 4s | 13,598 / 1,440 | 12,542 / 1,376 |

A valid next-state pair means applying the labeled slide produces the next recorded board after exactly one formerly empty cell receives a 2 or 4. The final action of each game has no following recorded board and was excluded from this transition check. Recorded observations are pre-action boards on the checked pairs. Reward totals agree with game scores. These checks do not prove every initial/final state or spawn distribution in the full source is valid.

Byte-range SHA-256 values:

```text
train prefix: cede08cf6842c433198de677c037ef2a49be702fe938c918dcc1308b3ff6c99d
val prefix:   fbb8c52ab96913a2f61214169464b4c35c9c57d84159f26fc214c32bdbdc3acd
```

Repeat the same conversion, legal-label, reward, transition, and game-total checks while importing the selected data. Fail explicitly on mismatches. Independently audit duplicates, conflicting labels, full-file counts, and game-ID isolation before training. Evaluate on fresh games to measure behavior outside the source's prefiltered expert trajectories.
