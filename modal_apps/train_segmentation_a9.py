"""Run the bounded A9 segmentation matrix on Modal L4."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("indvis-a9")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "numpy>=1.26", "Pillow>=10.0", "scipy>=1.11")
    .env({"PYTHONPATH": "/root", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"})
    .add_local_dir(ROOT / "src" / "indvis", remote_path="/root/indvis", ignore=["**/__pycache__"])
)
data_volume = modal.Volume.from_name("indvis-data")
runs_volume = modal.Volume.from_name("indvis-runs")


@app.function(image=image, gpu="L4", cpu=2, max_containers=3, volumes={"/data": data_volume, "/runs": runs_volume}, timeout=3600, retries=0)
def train_remote(job: dict, provenance: dict, hashes: dict, resume: bool) -> dict:
    import torch

    from indvis.common import sha256_file
    from indvis.vision.segmentation_run import run

    torch.set_num_threads(2)
    data = Path("/data")
    output = Path("/runs/a9") / provenance["git_commit"][:12] / job["name"]
    result_path = output / "metrics.json"
    if result_path.is_file():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if previous["source"] != provenance or previous["data_sha256"] != hashes or previous["config"] != job["config"]:
            raise ValueError("existing A9 record differs from requested inputs")
        return previous
    result = run(
        job["config"], data / "KolektorSDD2", data / "manifests/dataset_manifest.jsonl", data / "splits",
        output, provenance, device="cuda", resume=resume and (output / "last.pt").is_file(),
        expected_hashes=hashes, sync_checkpoint=runs_volume.commit,
    )
    checkpoint = Path(result["training"]["checkpoint"])
    result["training"]["checkpoint_sha256"] = sha256_file(checkpoint)
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(result_path)
    runs_volume.commit()
    return result


@app.local_entrypoint()
def main(phase: str = "smoke", resume: bool = False) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from indvis.common import git_provenance, sha256_file
    from indvis.vision.segmentation_a9 import SEEDS, VARIANTS, a9_config

    provenance = git_provenance(ROOT)
    if not provenance["git_commit"] or provenance["git_dirty"] is not False:
        raise ValueError("commit A9 code and config before launching Modal")
    data = ROOT / "data"
    names = ("manifests/dataset_manifest.jsonl", "splits/train.txt", "splits/val.txt")
    hashes = {Path(name).name: sha256_file(data / name) for name in names}
    location = ROOT / "runs/a9" / provenance["git_commit"][:12]

    def require_record(variant: str, seed: int, *, small: bool = False) -> dict:
        name = f"{variant}-seed{seed}" + ("-smoke" if small else "")
        path = location / f"{name}.json"
        if not path.is_file():
            raise ValueError(f"complete {name} before this phase")
        record = json.loads(path.read_text(encoding="utf-8"))
        same_inputs = record["data_sha256"] == hashes and record["source"] == provenance
        if not same_inputs or record["config"] != a9_config(variant, seed, smoke=small):
            raise ValueError(f"A9 record differs from the frozen inputs: {path}")
        return record

    smoke = phase == "smoke"
    if smoke:
        keys = [("b2", 42)]
    elif phase == "pilot":
        require_record("b2", 42, small=True)
        keys = [(name, 42) for name in VARIANTS[1:3]]
    elif phase == "matrix":
        for variant in VARIANTS[1:3]:
            require_record(variant, 42)
        keys = [(name, seed) for name in VARIANTS[:4] for seed in SEEDS]
    elif phase == "hflip":
        matrix = [require_record(v, s) for v in VARIANTS[:4] for s in SEEDS]
        if any(r["validation"]["targets_met"] for r in matrix if r["config"]["variant"] in VARIANTS[1:3]):
            raise ValueError("hflip is conditional on both B3 variants missing the targets")
        keys = [("b3-hflip", seed) for seed in SEEDS]
    else:
        raise ValueError("phase must be smoke, pilot, matrix or hflip")
    location.mkdir(parents=True, exist_ok=True)
    jobs = []
    for variant, seed in keys:
        name = f"{variant}-seed{seed}" + ("-smoke" if smoke else "")
        if (location / f"{name}.json").is_file():
            require_record(variant, seed, small=smoke)
            continue
        jobs.append({"name": name, "config": a9_config(variant, seed, smoke=smoke)})
    failures = []
    for job, result in zip(
        jobs, train_remote.map(jobs, kwargs={"provenance": provenance, "hashes": hashes, "resume": resume}, return_exceptions=True),
        strict=True,
    ):
        if isinstance(result, Exception):
            failures.append((job["name"], str(result)))
            continue
        target = location / f"{job['name']}.json"
        target.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        print(target)
    if failures:
        raise RuntimeError(f"failed A9 runs: {failures}")
