"""Ablation tests: the comparison has to be fair, or its answer means nothing.

The ablation exists to say whether the transformer earns its place. That claim
only holds if the two arms differ in exactly one respect - what the head sees -
so these tests are mostly about the *setup* rather than the result. A baseline
accidentally given fewer features, or a threshold picked on the test split for
one arm and validation for the other, would produce a number that looks like
evidence and is not.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from kavach.config import CFG

pytestmark = pytest.mark.skipif(
    not (CFG.artifact_dir / "schema.json").exists()
    or not (CFG.processed_dir / "features.parquet").exists(),
    reason="no trained artifacts; run `make all` first",
)


@pytest.fixture(scope="module")
def schema():
    from kavach.model.schema import FeatureSchema
    return FeatureSchema.load(CFG.artifact_dir / "schema.json")


@pytest.fixture(scope="module")
def frame():
    return pd.read_parquet(CFG.processed_dir / "features.parquet").head(3000)


def test_raw_matrix_encodes_every_field(schema, frame):
    """The baseline must see all 42 fields, not a convenient subset."""
    from kavach.eval.ablation import raw_matrix

    X = raw_matrix(schema, frame)
    expected = sum(schema.n_categories(c) for c in schema.categorical) \
        + len(schema.numerical)
    assert X.shape == (len(frame), expected)
    assert np.isfinite(X).all()


def test_raw_matrix_one_hot_rows_are_well_formed(schema, frame):
    """Exactly one category active per categorical field, per row."""
    from kavach.eval.ablation import raw_matrix

    X = raw_matrix(schema, frame)
    offset = 0
    for col in schema.categorical:
        width = schema.n_categories(col)
        block = X[:, offset:offset + width]
        assert np.array_equal(block.sum(axis=1), np.ones(len(frame)))
        offset += width
    # Numerics arrive as quantile positions, already on [0, 1] - the same
    # representation the encoder consumes, so neither arm gets better inputs.
    numeric = X[:, offset:]
    assert numeric.min() >= 0.0 and numeric.max() <= 1.0


def test_raw_matrix_is_deterministic(schema, frame):
    from kavach.eval.ablation import raw_matrix
    assert np.array_equal(raw_matrix(schema, frame), raw_matrix(schema, frame))


def test_unseen_category_maps_to_oov_rather_than_colliding(schema, frame):
    """An issuer never seen in training must land in the OOV slot (index 0)."""
    from kavach.eval.ablation import raw_matrix

    col = schema.categorical[0]
    mutated = frame.copy()
    mutated[col] = "a_value_that_was_never_in_training"
    X = raw_matrix(schema, mutated)
    assert np.array_equal(X[:, 0], np.ones(len(frame)))


# ==========================================================================
# the committed report
# ==========================================================================
@pytest.mark.skipif(not (CFG.artifact_dir / "ablation.json").exists(),
                    reason="run `python -m kavach.eval.ablation` first")
def test_committed_ablation_is_a_like_for_like_comparison():
    report = json.loads((CFG.artifact_dir / "ablation.json")
                        .read_text(encoding="utf-8"))

    assert report["tasks"], "no tasks in the ablation report"
    for task, arms in report["tasks"].items():
        assert "encoder_probe" in arms and "raw_linear" in arms, task
        counts = {arm["test"]["n"] for arm in arms.values()}
        positives = {arm["test"]["tp"] + arm["test"]["fn"] for arm in arms.values()}
        base = {round(arm["test"]["base_rate"], 9) for arm in arms.values()}
        # Same held-out rows, same positives, same base rate for every arm.
        # If these ever differ, the arms are not being scored on the same
        # problem and the comparison is meaningless.
        assert len(counts) == 1, f"{task}: arms scored on different row counts"
        assert len(positives) == 1, f"{task}: arms saw different positives"
        assert len(base) == 1, f"{task}: arms had different base rates"

    # The encoder arm must be the same dimensionality as the shipped probes.
    dims = {arms["encoder_probe"]["input_dim"] for arms in report["tasks"].values()}
    assert dims == {128}


@pytest.mark.skipif(not (CFG.artifact_dir / "ablation.json").exists(),
                    reason="run `python -m kavach.eval.ablation` first")
def test_ablation_encoder_arm_matches_the_shipped_probes():
    """The encoder arm should reproduce probe_report.json, not a near miss.

    It is the same model class on the same embeddings with the same threshold
    procedure, so any disagreement means one of the two paths has drifted -
    which would make the ablation a comparison against something other than
    what actually ships.
    """
    ablation = json.loads((CFG.artifact_dir / "ablation.json")
                          .read_text(encoding="utf-8"))["tasks"]
    report = json.loads((CFG.artifact_dir / "probe_report.json")
                        .read_text(encoding="utf-8"))["probes"]

    for task, arms in ablation.items():
        if task not in report:
            continue
        shipped = report[task]["test"]
        arm = arms["encoder_probe"]["test"]
        assert arm["pr_auc"] == pytest.approx(shipped["pr_auc"], abs=1e-6), task
        assert arm["roc_auc"] == pytest.approx(shipped["roc_auc"], abs=1e-6), task


@pytest.mark.skipif(not (CFG.artifact_dir / "ablation.json").exists(),
                    reason="run `python -m kavach.eval.ablation` first")
def test_verdict_arithmetic_is_consistent_with_the_per_task_numbers():
    report = json.loads((CFG.artifact_dir / "ablation.json")
                        .read_text(encoding="utf-8"))
    tasks, verdict = report["tasks"], report["verdict"]

    assert verdict["n_tasks"] == len(tasks)
    wins = sum(1 for a in tasks.values()
               if a["encoder_probe"]["test"]["pr_auc"] > a["raw_linear"]["test"]["pr_auc"])
    assert verdict["encoder_beats_raw_linear_on_pr_auc"] == wins

    mean = float(np.mean([a["encoder_probe"]["test"]["pr_auc"]
                          for a in tasks.values()]))
    assert verdict["mean_pr_auc"]["encoder_probe"] == pytest.approx(mean)
