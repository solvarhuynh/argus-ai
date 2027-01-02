![Argus AI](docs/assets/argus-eye.gif)

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&amp;logo=python&amp;logoColor=white&amp;labelColor=555555" alt="Python 3.11+" height="20"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white&amp;labelColor=555555" alt="PyTorch 2.4+" height="20"></a>
  <a href="https://pytorch.org/vision/stable/"><img src="https://img.shields.io/badge/torchvision-0.19%2B-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white&amp;labelColor=555555" alt="torchvision 0.19+" height="20"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-1.26%2B-013243?style=flat&amp;logo=numpy&amp;logoColor=white&amp;labelColor=555555" alt="NumPy 1.26+" height="20"></a>
  <a href="https://scipy.org/"><img src="https://img.shields.io/badge/SciPy-1.11%2B-8CAAE6?style=flat&amp;logo=scipy&amp;logoColor=white&amp;labelColor=555555" alt="SciPy 1.11+" height="20"></a>
</p>

# Argus AI — Industrial Visual Inspection

Surface-defect inspection for manufactured metal components: a PASS/FAIL decision plus a
pixel mask that localizes the defect, with every number traceable to a reproducible command.

The project is growing into a complete inspection assistant: a simulated camera stream feeds the vision
models, which decide; a Telegram bot alerts the inspector; and a Vietnamese chatbot, built on a fine-tuned
and self-hosted open-weight LLM, answers questions with citations and drafts reports. Training runs on
Modal GPUs; everything else is designed to run on a single local machine.
Only the data layer and the classification pipeline exist today; see
[`docs/architecture.md`](docs/architecture.md) for the target system and
[`docs/team-plan.md`](docs/team-plan.md) for the remaining work.

## Surface Defect Inspection Workflow

![Original image → ground truth mask → defect overlay](docs/assets/inspection_workflow.svg)

An actual training sample and its ground truth annotation, not model predictions.

Rebuild the figure with `python scripts/visualize_workflow.py`.

**Status: M1 complete (dataset audit). M2 test evaluation completed with one frozen ResNet-18 checkpoint. Test AP was 0.928, F1 was 0.813, and recall at FPR ≤ 5% was 0.909. The last two metrics were below the 0.95 targets.**

## What exists today

| item | value |
|---|---|
| Audited dataset | KolektorSDD2 (official split preserved) |
| Samples | 3,335 (2,331 train / 1,004 test), 356 defective |
| Audit findings | 0 corrupt files, 2 accidental duplicate files, no train/test leakage detected |
| Splits | fit 1,981 / val 350 / test 1,004 (validation carved from train only) |
| Tests | 153 passing, synthetic fixtures only |
| Classification | [Baseline experiments](docs/milestones/m2-first-runs.md), [backbone comparison](docs/milestones/m2-backbone-comparison.md), and [one-time test evaluation](docs/milestones/m2-test-evaluation.md) |

Read [`reports/dataset-audit.md`](reports/dataset-audit.md) for the measured numbers and
[`docs/milestones/m2-classification.md`](docs/milestones/m2-classification.md) for the M2 pipeline.

## Dataset

[KolektorSDD2](https://www.vicos.si/Downloads/KolektorSDD2/) — images of metal components with
pixel-level surface-defect annotations.

* **License: CC BY-NC-SA 4.0** — non-commercial use, attribution and share-alike.
  This repository's *code* is Apache-2.0; the dataset is licensed separately.
* Please cite: Božič, Tabernik, Skočaj. *Mixed supervision for surface-defect detection:
  from weakly to fully supervised learning*. Computers in Industry 131 (2021).

Raw images, masks and the archive are **not** committed (`data/raw/` is gitignored). Machine-readable
metadata (manifest, split id-lists, summary, report) **is** committed so results can be verified
without redistributing the dataset.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Put the official archive at data/KolektorSDD2.zip, then:
python scripts/extract_dataset.py

# 2. Inspect the structure without reading pixels
python scripts/audit_dataset.py --show-layout

# 3. Full audit: manifest + splits + figures + report
python scripts/audit_dataset.py

# 4. Tests (synthetic data only — they never touch data/raw)
python -m pytest

# 5. M2 classification (CPU; GPU runs go through modal_apps/train_classifier.py — see docs/milestones/m2-classification.md)
python scripts/train_classifier.py --config configs/classification/a0_majority.yaml --run-dir runs/A0-majority-baseline
python scripts/train_classifier.py --config configs/classification/a2_resnet18.yaml --print-config
python scripts/visualize_batch.py --config configs/classification/a2_resnet18.yaml
```

If the dataset is missing, `audit_dataset.py` stops and prints exactly which file is required; it
never produces placeholder statistics.

## Repository layout

```text
argus-ai/
├── configs/
│   ├── dataset.yaml              # Dataset paths, official counts, split parameters
│   └── classification/           # One YAML per experiment (A0–A4)
├── src/indvis/
│   ├── common.py                 # Paths, hashing, git provenance
│   ├── data/                     # Discovery, audit, manifest, splits
│   ├── vision/                   # Preprocessing, loaders, models, training, config
│   └── evaluation/               # Metrics, thresholds, bootstrap
├── modal_apps/
│   └── train_classifier.py       # GPU training on Modal
├── scripts/                      # Command-line entry points
├── tests/                        # Unit and script tests on synthetic data
├── data/
│   ├── raw/                      # Local dataset; gitignored
│   ├── manifests/                # Audited samples and summary
│   └── splits/                   # Train/val/test ids and split metadata
├── docs/
│   ├── architecture.md           # Target system and design decisions
│   ├── project-spec.md           # Vision objectives, metrics, success criteria
│   ├── experiment-plan.md        # Frozen evaluation protocol and experiment matrix
│   ├── model-selection.md        # Candidate models and how they are compared
│   ├── data-plan.md              # What data exists, what is missing
│   ├── team-plan.md              # Task breakdown for two people
│   └── milestones/               # Status notes per milestone
└── reports/                      # Generated by scripts: audit, run records, figures
```

## Reproducibility contract

* The official test split is frozen; it is only ever used for final reporting.
* Hyperparameters and decision thresholds are selected on the validation split.
* `data/splits/splits.json` records the seed, fraction, strategy and a SHA-256 of each id list.
* `data/manifests/dataset_manifest.jsonl` records per-sample geometry, label, defect area and file
  hashes, so later stages can prove they are looking at the audited bytes.

## Roadmap

| milestone | scope | status |
|---|---|---|
| M1 | setup, spec, dataset audit, splits | done |
| M2 | binary PASS/FAIL classification baselines | test evaluation complete, [quality targets below goal](docs/milestones/m2-test-evaluation.md) |
| M3 | defect segmentation (localization) | [image–mask dataset ready](docs/milestones/m3-segmentation-data.md) (A6), [segmentation metrics](docs/experiment-plan.md#quy-ước-chấm-điểm-a7) (A7), [U-Net baselines trained](docs/milestones/m3-segmentation-baseline.md) (A8), targets not met yet |
| M4 | document retrieval for QC manuals: BM25, dense, hybrid, reranking | planned |
| M5 | Vietnamese chatbot on a fine-tuned, self-hosted LLM: citations, tools, reports | planned |
| M6 | simulated real-time inspection: ONNX, queue, API, database, UI, Telegram bot | planned |
| M7 | monitoring, fail-rate alarms, drift, load and cost | planned |
| M8 | final report and retrospective | planned |

See [`docs/experiment-plan.md`](docs/experiment-plan.md) for the experiment matrix and
[`docs/project-spec.md`](docs/project-spec.md) for objectives, metrics and success criteria.

## Team

* Huỳnh Trung Nghĩa
* Lê Minh Hoàng

## License

Code: Apache-2.0 (see `LICENSE`). Dataset: CC BY-NC-SA 4.0, © the KolektorSDD2 authors.
