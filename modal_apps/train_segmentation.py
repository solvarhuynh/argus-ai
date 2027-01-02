"""Train A8 on Modal L4 with audited fit and validation data."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("indvis-a8")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy>=1.26", "Pillow>=10.0", "scipy>=1.11")
    .env({"PYTHONPATH": "/root"})
    .add_local_dir(REPO_ROOT / "src" / "indvis", remote_path="/root/indvis", ignore=["**/__pycache__"])
)
data_volume = modal.Volume.from_name("indvis-data")
runs_volume = modal.Volume.from_name("indvis-runs")


@app.function(image=image, gpu="L4", volumes={"/data": data_volume, "/runs": runs_volume}, timeout=3600, retries=0)
def train_remote(config: dict, run_name: str, provenance: dict, resume: bool) -> dict:
    from indvis.vision.segmentation_run import run

    data = Path("/data")
    output = Path("/runs/a8") / run_name
    try:
        result = run(
            config, data / "KolektorSDD2", data / "manifests/dataset_manifest.jsonl", data / "splits",
            output, provenance, device="cuda", resume=resume,
        )
        (output / "metrics.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        runs_volume.commit()


@app.local_entrypoint()
def main(model: str, run_name: str, seed: int = 42, smoke: bool = False, resume: bool = False) -> None:
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from indvis.common import git_provenance
    from indvis.vision.segmentation_run import experiment_config

    if model not in ("B1", "B2") or not run_name or Path(run_name).name != run_name or run_name in (".", ".."):
        raise ValueError("choose B1 or B2 and supply a simple run name")
    provenance = git_provenance(REPO_ROOT)
    if not provenance.get("git_commit") or provenance["git_dirty"] is not False:
        raise ValueError("commit the training code and config before launching GPU runs")
    config = experiment_config(model, seed, smoke=smoke)
    result = train_remote.remote(config, run_name, provenance, resume)
    directory = REPO_ROOT / ("runs/a8/smoke" if smoke else "reports/experiments/segmentation")
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{run_name}.json"
    output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(output)
