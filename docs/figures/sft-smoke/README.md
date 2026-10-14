# Local SFT figures

These figures show the corrected October 9, 2026 Qwen3-1.7B smoke test on a MacBook with an M3 Max and 64 GB unified memory. They are real measurements from `runs/sft-smoke-v2/`, not illustrative curves. [Methods, precision checks, and limitations](../../sft-smoke-results.md).

![Training and development evaluation overview](smoke-overview.png)

| Figure | PNG, 1600 × 1000 | Editable vector |
| --- | --- | --- |
| Overview: learning curve, paired gameplay, expert agreement | [PNG](smoke-overview.png) | [SVG](smoke-overview.svg) |
| Training and development loss | [PNG](training-loss.png) | [SVG](training-loss.svg) |
| Individual game scores before and after fine-tuning | [PNG](gameplay-comparison.png) | [SVG](gameplay-comparison.svg) |
| Peak MLX memory and target-token throughput | [PNG](training-resources.png) | [SVG](training-resources.svg) |

Use the overview PNG as an attachment for a LinkedIn post, or use the individual figures for a carousel. Preserve the sample-size and dataset-credit captions. Training used 256 decisions from **two games**; expert agreement uses **24 boards from one development game**; gameplay uses **two paired seeds**. The results demonstrate a functioning pipeline and do not establish broader generalization.

The learning curve uses the logged completed-minibatch counts without shifting validation events: 0, 49, and 99. Training values are logging-window averages; each development check samples eight batches of four examples. Loss includes response JSON and EOS, so its reduction includes learning the format. Gameplay and expert agreement use legal-candidate scoring with both models in FP32; training uses BF16 base weights. Resource throughput counts supervised target tokens and excludes prompt tokens. Memory is cumulative peak MLX allocation in decimal GB, not total system memory.

The blue solid curve is **training loss**: prediction error on examples used to teach the model. The orange dashed curve is **validation loss**: prediction error on separate games used to check progress. Lower loss is better. Validation is the development split; test data remains held out.

Gameplay bars use blue for **before training** and orange for **after fine-tuning**, with scores printed directly on each bar. “Game 1” and “Game 2” identify matched comparisons, with the random seed underneath for reproducibility. Each pair starts from the same board and random seed. Higher scores are better. The separate gameplay figure shows every pair; overviews with more than four pairs show the average instead of crowding individual games.

The portable [plot input](plot-input.json) preserves the measured values, configuration, model revision, evaluation settings, and SHA-256 hashes of the original reports. [metrics.csv](metrics.csv) contains training/validation records in a tabular format. Local machine paths and model weights are excluded. Regenerate from the repository root, without downloading the model or dataset:

```sh
uv sync --project experiments/sft --locked
uv run --project experiments/sft python -m experiments.sft.plots \
  --input docs/figures/sft-smoke/plot-input.json
```

To export again from the original local run reports:

```sh
uv run --project experiments/sft python -m experiments.sft.plots \
  --run-dir runs/sft-smoke-v2 \
  --base runs/baselines/qwen3-base-smoke-fp32.json \
  --candidate runs/baselines/qwen3-sft-smoke-fp32.json \
  --output docs/figures/sft-smoke
```

Dataset: [yethdev/2048-gameplay-dataset](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset), by Yeth, revision `6361134aa2ee0fb1f9097a45775878734e21fa62`. [Preserved source license](../../../experiments/sft/dataset-LICENSE.txt).
