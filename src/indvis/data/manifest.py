"""Read the audited manifest and the split id-lists.

Every model loads samples through these two readers, so classification and any later
task see the same audited samples and the same frozen splits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SUBSETS = ("train", "val", "test")


@dataclass(frozen=True)
class ManifestRecord:
    sample_id: str
    split: str
    image_path: str
    width: int
    height: int
    label: int
    mask_path: str = ""

    @classmethod
    def from_dict(cls, row: dict) -> ManifestRecord:
        try:
            sample_id = str(row["sample_id"])
            split = str(row["split"])
            image_path = str(row["image_path"])
            width = int(row["width"])
            height = int(row["height"])
            label = int(row["label"])
        except KeyError as exc:  # pragma: no cover - defensive
            raise ValueError(f"manifest row is missing field {exc.args[0]!r}: {row!r}") from exc
        if label not in (0, 1):
            raise ValueError(f"manifest label must be 0 or 1 for sample {sample_id}, got {label}")
        return cls(sample_id, split, image_path, width, height, label, str(row.get("mask_path", "")))


def load_manifest(path: str | Path) -> dict[str, ManifestRecord]:
    """Read ``dataset_manifest.jsonl`` written by the M1 audit."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"manifest not found: {path}. Run `python scripts/audit_dataset.py` (M1) first."
        )
    records: dict[str, ManifestRecord] = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = ManifestRecord.from_dict(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
            if record.sample_id in records:
                raise ValueError(f"duplicate sample_id {record.sample_id!r} in {path}")
            records[record.sample_id] = record
    if not records:
        raise ValueError(f"manifest is empty: {path}")
    return records


def load_split_ids(split_dir: str | Path, subset: str) -> list[str]:
    """Read one ``<subset>.txt`` id list produced by the M1 split builder."""
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}")
    path = Path(split_dir) / f"{subset}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"split manifest not found: {path}. Run `python scripts/audit_dataset.py` (M1).")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
