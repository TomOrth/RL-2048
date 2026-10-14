"""Preflight and train Qwen3 using a pinned local MLX checkpoint."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import time
from pathlib import Path
from typing import Any

from experiments.common import ROOT, file_hash, git_state, write_json
from experiments.sft.tokenization import DecisionDataset, encode_example
from experiments.types import ChatTokenizer, MetricsPlot


def decision_loss(model: Any, batch: Any, lengths: Any) -> tuple[Any, Any]:
    """Compute cross-entropy over assistant JSON and EOS tokens only.

    Args:
        model: MLX model returning logits for the input token sequence.
        batch: Padded token ID matrix.
        lengths: Per-row completion start and exclusive end positions.

    Returns:
        Mean completion loss and the number of included target tokens.
    """
    import mlx.core as mx
    import mlx.nn as nn

    logits = model(batch[:, :-1])
    targets = batch[:, 1:]

    positions = mx.arange(1, targets.shape[1] + 1)
    mask = (positions >= lengths[:, 0:1]) & (positions < lengths[:, 1:])

    token_losses = nn.losses.cross_entropy(logits.astype(mx.float32), targets)
    count = mask.sum()

    return (token_losses * mask).sum() / count, count


def preflight(
    tokenizer: ChatTokenizer,
    data: Path,
    max_length: int,
    batch_size: int,
) -> tuple[dict[str, DecisionDataset], dict[str, dict[str, int]]]:
    """Verify manifest hashes and token lengths before model loading.

    Args:
        tokenizer: Tokenizer matching the pinned model chat template.
        data: Prepared dataset directory.
        max_length: Maximum allowed encoded sequence length.
        batch_size: Minimum number of examples required per split.

    Returns:
        Dataset objects by split and token-length summaries by split.

    Raises:
        ValueError: If a hash, split size, or encoded sequence fails preflight.
    """
    datasets, report = {}, {}
    manifest = json.loads((data / "manifest.json").read_text())

    for split in ("train", "valid", "test"):
        path = data / f"{split}.jsonl"
        if file_hash(path) != manifest["outputs"][split]["sha256"]:
            raise ValueError(f"Dataset hash changed: {split}")

        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if len(rows) < batch_size:
            raise ValueError(f"{split} is smaller than one minibatch")

        lengths, completions = [], []
        for row in rows:
            tokens, offset = encode_example(tokenizer, row["messages"])
            if len(tokens) > max_length:
                raise ValueError(f"{split} sample needs {len(tokens)} tokens, limit={max_length}")
            lengths.append(len(tokens))
            completions.append(len(tokens) - offset)

        datasets[split] = DecisionDataset(rows, tokenizer)
        report[split] = {"rows": len(rows), "min_tokens": min(lengths), "max_tokens": max(lengths),
                         "min_completion_tokens": min(completions), "max_completion_tokens": max(completions)}

    return datasets, report


class Metrics:
    """Persist MLX-LM loss callbacks and refresh optional live plots."""

    def __init__(self, adapter: Path, plots: MetricsPlot | None) -> None:
        """Create a metrics sink for one adapter run.

        Args:
            adapter: Run directory where metrics JSONL is appended.
            plots: Optional live plot updater.
        """
        self.adapter = adapter
        self.plots = plots

    def record(self, event: str, value: dict[str, Any]) -> None:
        """Validate, persist, and forward one metric event.

        Args:
            event: Stable event name used by the metrics schema.
            value: MLX-LM metric fields for that event.

        Raises:
            ValueError: If the reported loss is NaN or infinite.
        """
        if not math.isfinite(value.get("train_loss", value.get("val_loss", 0))):
            raise ValueError("Non-finite loss")

        with (self.adapter / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps({"event": event, **value}) + "\n")

        if self.plots:
            self.plots.update(event, value)

    def on_train_loss_report(self, info: dict[str, Any]) -> None:
        """Persist a training loss report from MLX-LM."""
        self.record("train", info)

    def on_val_loss_report(self, info: dict[str, Any]) -> None:
        """Persist a validation loss report from MLX-LM."""
        self.record("valid", info)


def main() -> None:
    """Run dataset preflight and optionally train the configured MLX adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/smoke.json"))
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--plot-every", type=int, default=100, help="Refresh training PNGs every N minibatches; also at validation")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Disable terminal progress bars; retain plain-text loss reports")
    args = parser.parse_args()

    if args.plot_every < 1:
        parser.error("--plot-every must be positive")

    config = json.loads(args.config.read_text())
    model_path = ROOT / config["model_path"]
    source = json.loads((model_path / "source.json").read_text())
    if source["id"] != config["model_id"] or source["revision"] != config["model_revision"]:
        raise ValueError("Local checkpoint provenance differs from configuration")

    data = ROOT / config["data"]
    adapter = ROOT / config["adapter_path"]
    if not args.preflight_only and adapter.exists():
        raise ValueError(f"Run directory already exists: {adapter}; choose a new adapter_path")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    datasets, report = preflight(tokenizer, data, config["max_seq_length"], config["batch_size"])
    print(json.dumps(report, indent=2), flush=True)

    if args.preflight_only:
        write_json(data / "preflight.json", report)
        return

    import mlx.core as mx
    import numpy as np
    import mlx.optimizers as optim
    from mlx_lm.lora import CONFIG_DEFAULTS
    from mlx_lm.utils import load
    from mlx_lm.tuner.trainer import TrainingArgs, train
    from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters
    from mlx_lm.tuner.datasets import CacheDataset

    if config["grad_accumulation_steps"] < 1 or config["iters"] < 1 or config["iters"] % config["grad_accumulation_steps"]:
        raise ValueError("Iterations must be positive and divisible by gradient accumulation")
    if config["fine_tune_type"] != "lora" or config["optimizer"] != "adam" or not config["mask_prompt"]:
        raise ValueError("This wrapper implements assistant-only LoRA with Adam")

    np.random.seed(config["seed"])
    mx.random.seed(config["seed"])

    model, _ = load(str(model_path))
    model.eval()

    from mlx.utils import tree_flatten

    dtypes = sorted({str(w.dtype) for _, w in tree_flatten(model.parameters())})

    adapter.mkdir(parents=True)
    metadata = {"config": config, "config_sha256": file_hash(args.config), "git": git_state(),
                "data_manifest_sha256": file_hash(data / "manifest.json"), "preflight": report,
                "parameter_dtypes": dtypes, "thinking": False,
                "versions": {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm", "transformers", "huggingface-hub")},
                "loss_version": "assistant-json-eos-exclusive-length-v1", "status": "running",
                "training_data_summary": json.loads((data / "manifest.json").read_text())["outputs"]["train"]}
    write_json(adapter / "run.json", metadata)

    from experiments.sft.plots import LivePlots
    from experiments.sft.progress import training_progress

    plots = None if args.no_plots else LivePlots(adapter, args.plot_every)

    settings = dict(CONFIG_DEFAULTS)
    settings.update({k: v for k, v in config.items() if k not in ("model_id", "model_revision", "model_path")})
    settings.update(model=str(model_path), data=str(data), adapter_path=str(adapter))

    model.freeze()
    linear_to_lora_layers(model, config["num_layers"], config["lora_parameters"])
    print_trainable_parameters(model)
    write_json(adapter / "adapter_config.json", settings)

    training_args = TrainingArgs(
        batch_size=config["batch_size"], iters=config["iters"], val_batches=config["val_batches"],
        steps_per_report=config["steps_per_report"], steps_per_eval=config["steps_per_eval"],
        steps_per_save=config["save_every"], adapter_file=adapter / "adapters.safetensors",
        max_seq_length=config["max_seq_length"], grad_accumulation_steps=config["grad_accumulation_steps"],
        grad_checkpoint=config.get("grad_checkpoint", False))

    started = time.perf_counter()
    try:
        with training_progress(enabled=not args.no_progress):
            train(model, optim.Adam(config["learning_rate"]), CacheDataset(datasets["train"]),
                  CacheDataset(datasets["valid"]), args=training_args, loss=decision_loss,
                  training_callback=Metrics(adapter, plots))

        metadata["status"] = "completed"
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        raise
    except KeyboardInterrupt:
        metadata["status"] = "interrupted"
        raise
    finally:
        metadata["elapsed_seconds"] = time.perf_counter() - started
        metadata["peak_memory_bytes"] = mx.get_peak_memory()
        write_json(adapter / "run.json", metadata)

        if plots and (adapter / "metrics.jsonl").exists():
            plots.finish()


if __name__ == "__main__":
    main()
