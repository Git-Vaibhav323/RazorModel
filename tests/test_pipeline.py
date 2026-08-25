"""Mechanical tests: signing, the encoder's shapes, and the masking collator."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from kavach.ingest.signing import sign, verify
from kavach.model.encoder import EncoderConfig, MaskedFeatureModel, make_batch
from kavach.model.schema import FeatureSchema


# ==========================================================================
# webhook signing
# ==========================================================================
def test_signature_roundtrip():
    body = b'{"event":"payment.captured"}'
    assert verify(body, sign(body, "secret"), "secret")


def test_signature_rejects_tampering():
    body = b'{"event":"payment.captured","amount":100}'
    signature = sign(body, "secret")
    tampered = b'{"event":"payment.captured","amount":999}'
    assert not verify(tampered, signature, "secret")


def test_signature_rejects_wrong_secret_and_missing_header():
    body = b"{}"
    assert not verify(body, sign(body, "secret"), "other-secret")
    assert not verify(body, None, "secret")


def test_signature_is_over_raw_bytes_not_reserialised_json():
    """Key order changes the bytes, so it must change the signature.

    This is the failure everyone hits in production: parse, re-dump, verify,
    and it works locally and fails against the real gateway.
    """
    a = b'{"a":1,"b":2}'
    b = b'{"b":2,"a":1}'
    assert sign(a, "secret") != sign(b, "secret")


# ==========================================================================
# schema
# ==========================================================================
@pytest.fixture
def toy_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 500
    return pd.DataFrame({
        "method": rng.choice(["card", "upi", "netbanking"], n),
        "error_reason": rng.choice(["none", "insufficient_funds"], n),
        "hour_ist": rng.integers(0, 24, n),
        "international": rng.integers(0, 2, n),
        "attempt_failed": rng.integers(0, 2, n),
        "cust_is_first_txn": rng.integers(0, 2, n),
        "log_amount": rng.lognormal(6, 1, n),
        "cust_txn_24h": rng.integers(0, 40, n),
        "global_fail_ratio_5m": rng.random(n),
    })


@pytest.fixture
def toy_schema(toy_frame) -> FeatureSchema:
    return FeatureSchema.fit(toy_frame, list(toy_frame.columns), n_bins=8)


def test_schema_splits_categorical_and_numerical(toy_schema):
    assert set(toy_schema.categorical) == {
        "method", "error_reason", "hour_ist", "international",
        "attempt_failed", "cust_is_first_txn"}
    assert set(toy_schema.numerical) == {
        "log_amount", "cust_txn_24h", "global_fail_ratio_5m"}


def test_quantile_positions_are_bounded_and_monotone(toy_schema, toy_frame):
    _, num_pos, num_bin = toy_schema.transform(toy_frame)
    assert num_pos.min() >= 0.0 and num_pos.max() <= 1.0

    j = toy_schema.numerical.index("log_amount")
    order = np.argsort(toy_frame["log_amount"].to_numpy())
    positions = num_pos[order, j]
    assert np.all(np.diff(positions) >= -1e-6), "quantile map must be monotone"

    for k, col in enumerate(toy_schema.numerical):
        assert num_bin[:, k].max() < toy_schema.bins_for(col)


def test_unseen_category_maps_to_oov_not_a_real_class(toy_schema):
    frame = pd.DataFrame({c: [0] for c in toy_schema.fields})
    frame["method"] = ["a_rail_that_did_not_exist_at_training_time"]
    cat, _, _ = toy_schema.transform(frame)
    assert cat[0, toy_schema.categorical.index("method")] == 0  # OOV


def test_schema_survives_a_save_load_roundtrip(toy_schema, toy_frame, tmp_path):
    path = tmp_path / "schema.json"
    toy_schema.save(path)
    reloaded = FeatureSchema.load(path)

    a = toy_schema.transform(toy_frame)
    b = reloaded.transform(toy_frame)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)


# ==========================================================================
# encoder
# ==========================================================================
def test_encoder_shapes_and_embedding_dim(toy_schema, toy_frame):
    model = MaskedFeatureModel(toy_schema, EncoderConfig(d_model=16, n_layers=2,
                                                         n_heads=2, d_ff=32))
    cat, num, _ = toy_schema.transform(toy_frame.head(8))
    cat_t, num_t = torch.from_numpy(cat), torch.from_numpy(num)

    states = model.encoder(cat_t, num_t)
    assert states.shape == (8, 1 + len(toy_schema.fields), 16)

    emb = model.encoder.embed(cat_t, num_t)
    assert emb.shape == (8, model.encoder.embed_dim) == (8, 32)


def test_embedding_is_deterministic(toy_schema, toy_frame):
    """Dropout must be off. If it is not, every probe trains on noise."""
    model = MaskedFeatureModel(toy_schema, EncoderConfig(d_model=16, n_layers=2,
                                                         n_heads=2, d_ff=32))
    cat, num, _ = toy_schema.transform(toy_frame.head(4))
    cat_t, num_t = torch.from_numpy(cat), torch.from_numpy(num)

    model.train()  # deliberately leave the module in train mode
    a = model.encoder.embed(cat_t, num_t)
    b = model.encoder.embed(cat_t, num_t)
    torch.testing.assert_close(a, b)


def test_masking_a_field_changes_the_embedding(toy_schema, toy_frame):
    """If it does not, the explainer is attributing to nothing."""
    model = MaskedFeatureModel(toy_schema, EncoderConfig(d_model=16, n_layers=2,
                                                         n_heads=2, d_ff=32))
    cat, num, _ = toy_schema.transform(toy_frame.head(1))
    cat_t, num_t = torch.from_numpy(cat), torch.from_numpy(num)

    base = model.encoder.embed(cat_t, num_t)
    mask = torch.zeros((1, len(toy_schema.fields)), dtype=torch.bool)
    mask[0, 0] = True
    masked = model.encoder.embed(cat_t, num_t, mask_at=mask)
    assert not torch.allclose(base, masked)


def test_every_row_gets_at_least_one_masked_field(toy_schema, toy_frame):
    """A row with nothing masked contributes no gradient and silently shrinks
    the effective batch."""
    cat, num, _ = toy_schema.transform(toy_frame)
    gen = torch.Generator().manual_seed(0)
    _, _, mask_at, _ = make_batch(torch.from_numpy(cat), torch.from_numpy(num),
                                  toy_schema, p_mask=0.05, generator=gen)
    assert bool(mask_at.any(dim=1).all())


def test_mask_token_positions_are_a_subset_of_scored_positions(toy_schema, toy_frame):
    """The 80/10/10 split: everything masked is scored, not everything scored
    is masked."""
    cat, num, _ = toy_schema.transform(toy_frame)
    gen = torch.Generator().manual_seed(0)
    _, _, mask_at, mask_tok = make_batch(
        torch.from_numpy(cat), torch.from_numpy(num), toy_schema, generator=gen)

    assert bool((mask_tok & ~mask_at).sum() == 0)
    assert int(mask_tok.sum()) < int(mask_at.sum()), \
        "some scored positions should keep their value (the 10/10 part)"


def test_pretraining_loss_decreases(toy_schema, toy_frame):
    """A smoke test that the objective is actually learnable."""
    model = MaskedFeatureModel(toy_schema, EncoderConfig(d_model=16, n_layers=2,
                                                         n_heads=2, d_ff=32))
    cat, num, bins = toy_schema.transform(toy_frame)
    cat_t = torch.from_numpy(cat)
    num_t = torch.from_numpy(num)
    bin_t = torch.from_numpy(bins)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(30):
        c_in, n_in, mask_at, mask_tok = make_batch(cat_t, num_t, toy_schema,
                                                   generator=gen)
        loss, _ = model(c_in, n_in, mask_at, mask_tok, cat_t, bin_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss))

    assert np.mean(losses[-5:]) < np.mean(losses[:5]), \
        f"loss did not fall: {np.mean(losses[:5]):.3f} -> {np.mean(losses[-5:]):.3f}"
