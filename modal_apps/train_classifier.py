"""Minimal Modal integration for M2 training (GPU only where it is needed).

One-time setup (from the repository root, with an already-authorised Modal account):

    modal volume create indvis-data
    modal volume put indvis-data data/raw/KolektorSDD2 /KolektorSDD2
    modal volume put indvis-data data/manifests /manifests
    modal volume put indvis-data data/splits /splits
    modal volume create indvis-runs

The raw dataset lives on a persistent volume, so later runs do not re-upload it.

    # 1. verify the volume contents (cheap, CPU only)
    modal run modal_apps/train_classifier.py::check_data

    # 2. smoke run: one epoch on 64+64 samples
    modal run modal_apps/train_classifier.py --config configs/classification/a2_resnet18.yaml --epochs 1 \
        --limit-train 64 --limit-val 64 --run-name smoke-a2

    # 3. full baseline (bounded to one hour by the function timeout)
    modal run modal_apps/train_classifier.py --config configs/classification/a2_resnet18.yaml --run-name a2-resnet18-seed42

Checkpoints and curves are written to the ``indvis-runs`` volume. The full run record
(metrics, config, fingerprint, git commit, split hashes) is also written to
``reports/experiments/`` on the machine that launches the run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

# Locally this is the repository. In the container the file sits in /root, next to the
# copied package, and REPO_ROOT is only used by the local entry point.
REPO_ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "indvis-m2"
DATA_VOLUME = "indvis-data"
RUNS_VOLUME = "indvis-runs"
DATA_MOUNT = "/data"
RUNS_MOUNT = "/runs"

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy>=1.26",
        "Pillow>=10.0",
        "scipy>=1.11",
        "PyYAML>=6.0",
        "matplotlib>=3.8",
    )
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(REPO_ROOT / "src" / "indvis", remote_path="/root/indvis", ignore=["**/__pycache__"])
)

data_volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
runs_volume = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True)


def _paths():
    from indvis.vision.train import TrainPaths

    return TrainPaths(
        data_root=Path(DATA_MOUNT) / "KolektorSDD2",
        manifest=Path(DATA_MOUNT) / "manifests" / "dataset_manifest.jsonl",
        splits=Path(DATA_MOUNT) / "splits",
    )


@app.function(image=image, volumes={DATA_MOUNT: data_volume}, timeout=300)
def check_data() -> dict:
    """Confirm the volume holds the audited dataset, manifest and splits."""
    paths = _paths()
    split_counts = {}
    for subset in ("train", "val", "test"):
        split_file = paths.splits / f"{subset}.txt"
        split_counts[subset] = len(split_file.read_text(encoding="utf-8").splitlines()) if split_file.is_file() else None
    manifest_lines = (
        sum(1 for _ in open(paths.manifest, encoding="utf-8")) if paths.manifest.is_file() else None
    )
    report = {
        "data_root": str(paths.data_root),
        "exists": paths.data_root.is_dir(),
        "train_files": len(list((paths.data_root / "train").glob("*.png"))) if (paths.data_root / "train").is_dir() else 0,
        "test_files": len(list((paths.data_root / "test").glob("*.png"))) if (paths.data_root / "test").is_dir() else 0,
        "manifest_lines": manifest_lines,
        "split_counts": split_counts,
    }
    print(json.dumps(report, indent=2))
    return report


@app.function(
    image=image,
    gpu="L4",
    volumes={DATA_MOUNT: data_volume, RUNS_MOUNT: runs_volume},
    timeout=60 * 60,
    retries=0,
)
def train_remote(config: dict, run_name: str, provenance: dict, limit_train: int = 0, limit_val: int = 0) -> dict:
    """Train on the GPU and return the full run record (the content of ``metrics.json``)."""
    from indvis.vision.train import run_training

    run_dir = Path(RUNS_MOUNT) / run_name
    try:
        run_training(
            config,
            _paths(),
            device="cuda",
            run_dir=run_dir,
            limit_train=limit_train or None,
            limit_val=limit_val or None,
            provenance=provenance,
        )
    finally:
        runs_volume.commit()  # keep the checkpoint and history of a failed run too
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    config: str = "configs/classification/a2_resnet18.yaml",
    run_name: str = "",
    epochs: int = 0,
    limit_train: int = 0,
    limit_val: int = 0,
    override: str = "",
) -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from indvis.common import git_provenance
    from indvis.vision.config import load_config

    overrides = [item for item in override.split(";") if item.strip()]
    if epochs:
        overrides.append(f"train.epochs={epochs}")
    cfg = load_config(REPO_ROOT / config, overrides=overrides)
    provenance = git_provenance(REPO_ROOT)
    if provenance["git_dirty"]:
        print("[modal] WARNING: uncommitted changes; the recorded commit does not fully describe this run")
    name = run_name or f"{cfg['experiment']}-{time.strftime('%Y%m%d-%H%M%S')}"

    print(f"[modal] launching {name} on L4: epochs={cfg['train']['epochs']} "
          f"limit_train={limit_train or 'all'} limit_val={limit_val or 'all'}")
    record = train_remote.remote(cfg, name, provenance, limit_train, limit_val)
    summary = record["summary"]

    out_dir = REPO_ROOT / "reports" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{name}.json"
    summary_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    metrics = summary["validation"]
    at = metrics["at_threshold"]
    print("\n=== remote run finished ===")
    print(f"run dir (volume): {summary['run_dir']}")
    print(f"record (local)  : {summary_path}")
    print(f"val AP={metrics['average_precision']} ROC-AUC={metrics['roc_auc']}")
    print(f"at threshold {at['threshold']:.4f}: precision={at['precision']:.3f} "
          f"recall={at['recall']:.3f} f1={at['f1']:.3f} specificity={at['specificity']:.3f}")
    print(f"confusion: tp={at['tp']} fp={at['fp']} tn={at['tn']} fn={at['fn']}")
    training = summary["training"]
    print(f"duration={training['duration_s']:.1f}s peak_gpu_memory={training['peak_gpu_memory_gb']}")
