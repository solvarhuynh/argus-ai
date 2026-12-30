"""Group the validation mistakes of finished runs by defect area, contrast and distance to the image edge.

    python scripts/analyze_errors.py runs/exp-a2-resnet18-seed42 runs/exp-a2-resnet18-seed43

Scores are recomputed from ``best.pt`` and must reproduce the AP recorded in ``metrics.json``.
Each run is judged at its own recorded threshold. Validation only: the loader refuses the test split.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from indvis.data.manifest import load_manifest, load_split_ids  # noqa: E402
from indvis.evaluation.metrics import average_precision  # noqa: E402
from indvis.vision.loaders import ClassificationDataset  # noqa: E402
from indvis.vision.models import build_model  # noqa: E402
from indvis.vision.train import predict  # noqa: E402
from indvis.vision.transforms import build_transform  # noqa: E402

RING_PX = 15


def defect_features(gray: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Area, contrast and edge distance of the annotated defect, in original image pixels.

    Contrast is |mean(defect) - mean(ring around it)| divided by the standard deviation of the ring.
    """
    ring = ndimage.binary_dilation(mask, iterations=RING_PX) & ~mask
    background = gray[ring]
    rows, cols = np.nonzero(mask)
    height, width = mask.shape
    return {
        "area_px": int(mask.sum()),
        "contrast": float(abs(gray[mask].mean() - background.mean()) / max(background.std(), 1.0)),
        "edge_px": int(min(rows.min(), cols.min(), height - 1 - rows.max(), width - 1 - cols.max())),
    }


def score_run(run_dir: Path, data_root: Path, records: dict, ids: list[str], device: torch.device) -> tuple[list[float], float]:
    """Validation scores of the best checkpoint and the threshold recorded for the run."""
    recorded = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["summary"]["validation"]
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    canvas = tuple(config["data"]["canvas"])
    model = build_model(config["model"]["name"], pretrained=False, dropout=float(config["model"]["dropout"]))
    model.load_state_dict(checkpoint["model"])
    dataset = ClassificationDataset(data_root, records, ids, canvas, build_transform(canvas), "val")
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(config["train"]["batch_size"]))
    amp = bool(config["train"]["amp"]) and device.type == "cuda"
    result = predict(model.to(device), loader, torch.nn.BCEWithLogitsLoss(), device, amp)
    ap = average_precision(result["scores"], result["labels"])
    if abs(ap - recorded["average_precision"]) > 1e-3:
        raise RuntimeError(f"{run_dir.name}: recomputed AP {ap:.4f} differs from the recorded {recorded['average_precision']:.4f}")
    return result["scores"], float(recorded["at_threshold"]["threshold"])


def miss_table(defects: list[dict], runs: int) -> str:
    """Miss rate by tercile of area and contrast, and by whether the defect touches the image edge."""
    lines = ["| group | defects | missed at least once | misses / (defects × runs) |", "|---|---|---|---|"]

    def add(name: str, rows: list[dict]) -> None:
        if rows:
            misses = sum(row["wrong_runs"] for row in rows)
            ever = sum(row["wrong_runs"] > 0 for row in rows)
            lines.append(f"| {name} | {len(rows)} | {ever} | {misses}/{len(rows) * runs} = {misses / (len(rows) * runs):.0%} |")

    for key in ("area_px", "contrast"):
        ordered = sorted(defects, key=lambda row: row[key])
        for name, part in zip(("low", "middle", "high"), np.array_split(np.arange(len(ordered)), 3), strict=True):
            rows = [ordered[i] for i in part]
            if rows:
                add(f"{key} {name} ({rows[0][key]:.4g} to {rows[-1][key]:.4g})", rows)
    add("touches the edge", [row for row in defects if row["edge_px"] == 0])
    add("does not touch the edge", [row for row in defects if row["edge_px"] > 0])
    return "\n".join(lines)


def save_gallery(rows: list[dict], data_root: Path, records: dict, path: Path, columns: int = 8) -> None:
    """Each image next to a copy with the annotated defect outlined in red."""
    width, height, header = 170, 470, 30
    lines = -(-len(rows) // columns)
    sheet = Image.new("RGB", (columns * (2 * width + 12), lines * (height + header)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        image_path = data_root / records[row["sample_id"]].image_path
        image = np.asarray(Image.open(image_path).convert("RGB"))
        mask = np.asarray(Image.open(image_path.with_name(f"{image_path.stem}_GT.png")).convert("L")) > 0
        outlined = image.copy()
        outlined[ndimage.binary_dilation(mask, iterations=4) & ~ndimage.binary_dilation(mask, iterations=2)] = (255, 0, 0)
        x, y = index % columns * (2 * width + 12), index // columns * (height + header)
        kind = "MISSED" if row["label"] else "FALSE ALARM"
        draw.text((x + 2, y + 8), f"{row['sample_id']} {kind} in {row['wrong_runs']} run(s)", fill="black")
        for offset, pixels in enumerate((image, outlined)):
            sheet.paste(Image.fromarray(pixels).resize((width, height)), (x + offset * (width + 2), y + header))
    sheet.save(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="run directories holding best.pt and metrics.json")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data/raw/KolektorSDD2")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data/manifests/dataset_manifest.jsonl")
    parser.add_argument("--splits", type=Path, default=REPO_ROOT / "data/splits")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs/error-analysis")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_manifest(args.manifest)
    ids = load_split_ids(args.splits, "val")
    rows = [{"sample_id": i, "label": records[i].label, "area_px": "", "contrast": "", "edge_px": "", "wrong_runs": 0} for i in ids]
    for run_dir in args.runs:
        scores, threshold = score_run(run_dir, args.data_root, records, ids, device)
        for row, score in zip(rows, scores, strict=True):
            row[run_dir.name] = score
            row["wrong_runs"] += int((score >= threshold) != bool(row["label"]))
        print(f"{run_dir.name}: threshold {threshold:.4g}")

    defects = [row for row in rows if row["label"]]
    for row in defects:
        image_path = args.data_root / records[row["sample_id"]].image_path
        gray = np.asarray(Image.open(image_path).convert("L"), dtype=float)
        mask = np.asarray(Image.open(image_path.with_name(f"{image_path.stem}_GT.png")).convert("L")) > 0
        row.update(defect_features(gray, mask))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "val.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    wrong = sorted((row for row in rows if row["wrong_runs"]), key=lambda row: (-row["label"], -row["wrong_runs"]))
    if wrong:
        save_gallery(wrong, args.data_root, records, args.out / "mistakes.png")
    print("\n" + miss_table(defects, len(args.runs)))
    print("\n| image | kind | wrong runs | area_px | contrast | edge_px |\n|---|---|---|---|---|---|")
    for row in wrong:
        contrast = f"{row['contrast']:.2f}" if row["label"] else ""
        kind = "missed defect" if row["label"] else "false alarm"
        print(f"| {row['sample_id']} | {kind} | {row['wrong_runs']}/{len(args.runs)} | {row['area_px']} | {contrast} | {row['edge_px']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
