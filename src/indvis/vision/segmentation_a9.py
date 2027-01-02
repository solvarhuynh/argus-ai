"""Frozen A9 validation matrix and paired-seed selection."""

from .segmentation_run import experiment_config

SEEDS = (42, 43, 44)
VARIANTS = ("b2", "b3-dice", "b3-weighted-bce", "b4-half", "b3-hflip")


def a9_config(variant: str, seed: int, *, smoke: bool = False) -> dict:
    if variant not in VARIANTS or seed not in SEEDS:
        raise ValueError("unknown A9 variant or seed")
    config = experiment_config("B2", seed, smoke=smoke)
    return config | {
        "variant": variant,
        "checkpoint_metric": "max_pooled_dice",
        "canvas": [320, 128] if variant == "b4-half" else [640, 256],
        "loss": {"b3-dice": "dice", "b3-weighted-bce": "weighted_bce"}.get(variant, "bce_dice"),
        "hflip": variant == "b3-hflip",
    }


def validation_rank(validation: dict) -> tuple:
    return (
        validation["threshold"] is not None,
        validation["targets_met"],
        validation.get("dice", float("-inf")),
    )


def select_a9(records: list[dict]) -> dict:
    """Compare each variant against the B2 run of the same seed."""
    groups: dict[str, dict[int, dict]] = {}
    fingerprints = set()
    for record in records:
        config = record["config"]
        variant, seed = config["variant"], config["seed"]
        if config != a9_config(variant, seed) or record["source"]["git_dirty"] is not False:
            raise ValueError("only clean, full A9 runs can be compared")
        fingerprints.add((record["source"]["git_commit"], tuple(sorted(record["data_sha256"].items()))))
        runs = groups.setdefault(variant, {})
        if seed in runs:
            raise ValueError(f"duplicate A9 run: {variant} seed {seed}")
        runs[seed] = record
    if len(fingerprints) != 1 or any(set(runs) != set(SEEDS) for runs in groups.values()):
        raise ValueError("A9 comparison needs matching provenance and all three seeds per variant")
    if not set(VARIANTS[:4]).issubset(groups):
        raise ValueError("complete B2, B3 and B4 before selecting a checkpoint")
    b3_passed = any(
        record["validation"]["targets_met"]
        for variant in VARIANTS[1:3]
        for record in groups[variant].values()
    )
    if not b3_passed and "b3-hflip" not in groups:
        raise ValueError("complete the three hflip seeds after both B3 variants missed the targets")

    base = groups["b2"]
    wins = {
        variant: sum(validation_rank(run["validation"]) > validation_rank(base[seed]["validation"]) for seed, run in runs.items())
        for variant, runs in groups.items()
    }

    def group_rank(variant: str) -> tuple:
        rows = [run["validation"] for run in groups[variant].values()]
        dice = [row["dice"] for row in rows if row["threshold"] is not None]
        return sum(row["targets_met"] for row in rows), sum(dice) / len(dice) if dice else float("-inf"), -VARIANTS.index(variant)

    chosen = max((v for v in groups if wins[v] >= 2), key=group_rank, default="b2")
    valid = [r for r in groups[chosen].values() if r["validation"]["threshold"] is not None]
    passing = [r for r in valid if r["validation"]["targets_met"]]

    def checkpoint_rank(record):
        row = record["validation"]
        return (
            row["dice"] if passing else row["defective_images_found"],
            row["dice"],
            -record["config"]["seed"],
        )

    candidate = max(passing or valid, key=checkpoint_rank, default=None)
    return {"variant": chosen, "paired_wins": wins, "candidate": candidate, "needs_test_decision": not passing}
