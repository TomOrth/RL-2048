# Qwen3-1.7B pilot comparison figures

The pilot trained on 10,000 decisions. These figures compare the base and adapted models on 100 complete games with the same seeds and 100 validation boards from 94 source games. Both evaluations use batch size 8. Training and evaluation results are development measurements.

- `gameplay-comparison.png` / `.svg`: fixed-size summary with all 100 paired games, average/median scores, and improved/worse/tied counts. Points above the dashed diagonal indicate a higher score after fine-tuning.
- `gameplay-details/page-01.png` through `page-10.png` (plus SVGs): exact scores for every seed, ten games per page using a common horizontal scale.
- `expert-agreement.png` / `.svg`: candidate-scored expert agreement (32% → 52%) and raw-generation agreement (31% → 52%) on the same 100 boards. Both models produced 100/100 valid raw actions.
- `training-loss.png` and `training-resources.png` (plus SVGs): training/validation loss, peak MLX allocation, and answer-token throughput.
- `smoke-overview.png` / `.svg`: combined pilot overview; the exporter retains this legacy filename.
- `plot-input.json` and `metrics.csv`: portable source data and training metrics.

Regenerate from the portable input without model weights or inference:

```sh
uv run --project experiments/sft python -m experiments.sft.plots \
  --input docs/figures/sft-pilot/plot-input.json \
  --output docs/figures/sft-pilot
```

The dataset is [yethdev/2048-gameplay-dataset](https://huggingface.co/datasets/yethdev/2048-gameplay-dataset), by Yeth. Expert agreement measures action imitation, while gameplay measures final score. This development sample does not establish performance on a separate final evaluation set.
