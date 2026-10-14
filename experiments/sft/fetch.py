"""Download pinned artifacts into ignored workspace directories."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

from experiments.common import ROOT, write_json
from experiments.sft.prepare import DATASET_ID, DATASET_REVISION


def main() -> None:
    """Fetch the pinned model, dataset, or bounded smoke-test samples."""
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["model", "dataset", "samples"])
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/smoke.json"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text())

    if args.kind == "samples":
        destination = ROOT / "data/source/samples"
        destination.mkdir(parents=True, exist_ok=True)
        size = 2 * 1024 * 1024

        for filename in ("train.jsonl", "val.jsonl"):
            url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{DATASET_REVISION}/{filename}"
            request = Request(url, headers={"Range": f"bytes=0-{size-1}"})

            with urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise ValueError("Server did not honor the bounded byte-range request")

                content = response.read(size+1)
                if len(content) != size:
                    raise ValueError("Unexpected byte-range length")

            (destination / filename).write_bytes(content)

        shutil.copyfile(Path(__file__).with_name("dataset-LICENSE.txt"), destination / "LICENSE.txt")
        write_json(destination / "source.json", {"id": DATASET_ID, "revision": DATASET_REVISION,
                                                "scope": "first-2-MiB-per-file; incomplete final game"})
        print(destination)
        return

    if args.kind == "model":
        identifier, revision = config["model_id"], config["model_revision"]
        destination = ROOT / config["model_path"]
        patterns = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "README.md"]
        repo_type = "model"
    else:
        identifier, revision = DATASET_ID, DATASET_REVISION
        destination = ROOT / "data/source/yethdev-2048"
        patterns = ["train.jsonl", "val.jsonl", "LICENSE.txt", "README.md"]
        repo_type = "dataset"

    snapshot_download(identifier, revision=revision, repo_type=repo_type,
                      local_dir=destination, cache_dir=ROOT / "artifacts/hf-cache",
                      allow_patterns=patterns, max_workers=2)

    write_json(destination / "source.json", {"id": identifier, "revision": revision,
                                            "repo_type": repo_type})
    print(destination)


if __name__ == "__main__":
    main()
