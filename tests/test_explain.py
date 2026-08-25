"""Audit-trail tests. Skipped unless the pipeline has been run.

These need a real trained encoder and probe, so they are integration tests
rather than unit tests. ``make all`` first, then ``make test`` exercises them.
"""
from __future__ import annotations

import pandas as pd
import pytest

from kavach.config import CFG

pytestmark = pytest.mark.skipif(
    not (CFG.artifact_dir / "encoder.pt").exists()
    or not (CFG.processed_dir / "features.parquet").exists(),
    reason="no trained artifacts; run `make all` first",
)


@pytest.fixture(scope="module")
def bits():
    from kavach.data.splits import time_split
    from kavach.model.embed import load_encoder
    from kavach.probes.probe import ProbeRegistry

    registry = ProbeRegistry()
    names = registry.names()
    if not names:
        pytest.skip("no probes on disk")
    encoder, schema = load_encoder()
    df = pd.read_parquet(CFG.processed_dir / "features.parquet")
    return encoder, schema, registry.load(names[0]), time_split(df).test


def test_explanation_covers_every_field_exactly_once(bits):
    from kavach.explain.audit import MaskedFieldExplainer

    encoder, schema, probe, test = bits
    ex = MaskedFieldExplainer(encoder, schema, probe).explain(test.iloc[[0]])

    fields = [r.field for r in ex.reasons]
    assert sorted(fields) == sorted(schema.fields)
    assert len(fields) == len(set(fields))


def test_explanation_score_matches_the_probe(bits):
    """The explainer must explain the same number the detector acted on."""
    from kavach.explain.audit import MaskedFieldExplainer
    from kavach.model.embed import embed_frame

    encoder, schema, probe, test = bits
    row = test.iloc[[0]]
    direct = float(probe.score(embed_frame(encoder, schema, row))[0])
    ex = MaskedFieldExplainer(encoder, schema, probe).explain(row)

    assert ex.score == pytest.approx(direct, abs=1e-6)
    assert ex.flagged == (direct >= probe.threshold)


def test_attributions_are_not_all_zero(bits):
    """If masking never moves the score, the audit trail is decorative."""
    from kavach.explain.audit import MaskedFieldExplainer

    encoder, schema, probe, test = bits
    explainer = MaskedFieldExplainer(encoder, schema, probe)

    scored = test.copy()
    from kavach.model.embed import embed_frame
    scored["s"] = probe.score(embed_frame(encoder, schema, scored))
    top = scored.sort_values("s", ascending=False).head(3)

    for i in range(len(top)):
        ex = explainer.explain(top.iloc[[i]])
        assert any(abs(r.contribution) > 1e-6 for r in ex.reasons), \
            "masking every field individually changed nothing"


def test_explanation_is_deterministic(bits):
    """An audit trail that differs between runs is not an audit trail."""
    from kavach.explain.audit import MaskedFieldExplainer

    encoder, schema, probe, test = bits
    explainer = MaskedFieldExplainer(encoder, schema, probe)
    row = test.iloc[[1]]

    a = {r.field: r.contribution for r in explainer.explain(row).reasons}
    b = {r.field: r.contribution for r in explainer.explain(row).reasons}
    assert a == b
