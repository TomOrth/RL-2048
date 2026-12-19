# Merged live-GRPO release

Published release: [tomorth212/qwen3-1.7b-2048-grpo-live](https://huggingface.co/tomorth212/qwen3-1.7b-2048-grpo-live), commit `68728aa2c799dd0ecd598c4eeb6480d059376c7b`. The repository is public. A fresh Hub read verified 62 release files, including the manifest, using LFS SHA256 or Git blob hashes; downloaded README/manifest bytes match locally. The model card passed Hugging Face validation. Receipt: `runs/grpo-live-huggingface-publication.json`.

The standalone export is at `artifacts/models/qwen3-1.7b-grpo-live-2048`. It merges the final evaluated `update-000064` cumulative GRPO adapter into the exact fused SFT weights used by evaluation. That adapter already contains its earlier corner-GRPO initialization. Do not apply the earlier adapter again, merge into raw pretrained Qwen, or apply the released optional adapter to the already-merged model.

The SFT base weight SHA256 is `2175c8c6ec507179d89597a5973b87fa3b1d3e6443f44f82840dca4a1e0112eb`, matching published SFT revision `fb80cbc817f54bb536fcf322bbbe8239e05bed65`. The final adapter weight SHA256 is `2b98039a21f107b685849e577e2fc4b722abb6a95f1ed2e042500541677e51f5`, matching both the durable checkpoint and the 100-game evaluation report.

## Export verification

`experiments.grpo.export` checks these hashes and the evaluated tokenizer/config/prompt before merging. It promotes the BF16 SFT weights to FP32, attaches the exact FP32 adapter, records legal-action scores, calls PEFT `merge_and_unload(safe_merge=True)`, writes standalone safetensors shards, reloads them, and compares scores and greedy actions. Exporting FP32 avoids rounding the small learned updates back into BF16 base weights.

The completed export matched greedy actions on 64/64 verification boards, with maximum absolute complete-JSON-plus-EOS log-probability error `6.29425048828125e-05` (threshold `2e-4`). Tokenizer prompt IDs also matched on 64/64 boards. The public serial inference helper was checked against the merged evaluator on two sample boards. Three lineage checks ensure that wrong base, wrong adapter and wrong evaluation/checkpoint pairings are rejected.

The full 100-game evaluation was performed before merging: mean score 2,748.96, median 2,504, 512 reached in 11 games, and no 1024/2048 games. There was no new full-game evaluation of the merged checkpoint. The model card states this explicitly and records uncertainty against historical SFT and the earlier GRPO adapter.

## Published contents

The release includes FP32 weights (two shards), model/tokenizer files, a validated model card, canonical prompt, standalone inference helper, original licenses/dataset attribution, evaluation reports, merge verification, a checksummed release manifest, the original training-source snapshot and selected inputs. An optional unmerged adapter is included under `adapter/`; its weights are unchanged, while its base locator/revision point to the published SFT checkpoint. The root is a full Transformers model and does not require PEFT for loading.

This release does not contain training from the stopped native OpenSpiel tutorial or the subsequently prepared teacher curriculum. The original SFT release, local base weights, original adapters and training checkpoints remain unchanged.

To repeat the export, choose a new output directory:

```sh
uv run --project experiments/grpo_mps --locked python -m experiments.grpo.export \
  --model-path artifacts/models/qwen3-1.7b-sft-2048 \
  --adapter-path runs/runpod-live-20261017/retrieved-20261018/repo/runs/grpo-live-overnight/checkpoints/update-000064/adapter \
  --evaluation runs/grpo-live-development-100-mps.json \
  --checkpoint-commit runs/runpod-live-20261017/retrieved-20261018/repo/runs/grpo-live-overnight/commit.json \
  --output artifacts/models/qwen3-1.7b-grpo-live-2048-new-export --device mps
```

The export command itself does not contact the Hub or upload anything. The release packaging additionally supplies the model card, inference helper, original source snapshot and portable adapter locator.
