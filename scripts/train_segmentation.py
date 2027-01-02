"""Run B0, B1 or B2 on fit and validation. Use --overfit for a six-image B1 check."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from indvis.common import git_provenance, resolve_path  # noqa: E402
from indvis.vision.segmentation_run import experiment_config, load_sets, run  # noqa: E402
from indvis.vision.segmentation_smoke import overfit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("B0", "B1", "B2"))
    parser.add_argument("--data-root", default="data/raw/KolektorSDD2")
    parser.add_argument("--manifest", default="data/manifests/dataset_manifest.jsonl")
    parser.add_argument("--splits", default="data/splits")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overfit", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or (args.overfit and args.model != "B1"):
        parser.error("epochs must be positive, and --overfit requires B1")

    torch.set_num_threads(2)
    paths = tuple(resolve_path(path) for path in (args.data_root, args.manifest, args.splits))
    config = experiment_config(args.model, args.seed, smoke=args.smoke, epochs=args.epochs)
    if args.overfit:
        fit, _ = load_sets(*paths, tuple(config["canvas"]))
        result = overfit(fit, args.output, seed=args.seed)
    else:
        result = run(config, *paths, args.output, git_provenance(REPO_ROOT), device=args.device, resume=args.resume)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
