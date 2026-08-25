"""Pretrain the encoder with masked-feature modelling, then freeze it.

    python -m kavach.model.pretrain --epochs 12

No labels are used anywhere in this file. That is the load-bearing claim of the
whole project: the representation is learned from the shape of the traffic, and
every labelled task afterwards is a probe on top of it.

Two choices to be ready to defend:

**Pretraining runs on the training split only.** Self-supervised pretraining
over the test window would be defensible in the literature (no labels are
touched), but it makes "held out" require an explanation. Training on the past
and testing on the future needs none, and it answers the question a payments
team actually has: how does this do on *next* month's traffic.

**Early stopping on validation reconstruction loss.** The stopping signal is the
masked-feature loss on unseen rows - still no labels. So the encoder is selected
without any label ever entering the process.

Outputs to ``artifacts/``:
    encoder.pt      frozen weights + config
    schema.json     the feature contract, fitted on train only
    pretrain.json   loss curve and per-field reconstruction loss
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import CFG, stream_progress
from ..data.featurize import feature_columns
from ..data.splits import time_split
from .encoder import EncoderConfig, MaskedFeatureModel, TransactionEncoder
from .schema import FeatureSchema


def _tensors(schema: FeatureSchema, df: pd.DataFrame
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cat, num, bins = schema.transform(df)
    return (torch.from_numpy(cat), torch.from_numpy(num), torch.from_numpy(bins))


def _epoch(model: MaskedFeatureModel, schema: FeatureSchema,
           cat: torch.Tensor, num: torch.Tensor, bins: torch.Tensor,
           *, batch_size: int, opt: torch.optim.Optimizer | None,
           gen: torch.Generator) -> tuple[float, dict[str, float]]:
    from .encoder import make_batch

    train = opt is not None
    model.train(train)
    order = torch.randperm(cat.size(0), generator=gen) if train else torch.arange(cat.size(0))

    total, n_batches = 0.0, 0
    field_loss: dict[str, list[float]] = {}

    for start in range(0, cat.size(0), batch_size):
        idx = order[start:start + batch_size]
        c, nu, b = cat[idx], num[idx], bins[idx]
        c_in, n_in, mask_at, mask_tok = make_batch(c, nu, schema, generator=gen)

        with torch.set_grad_enabled(train):
            loss, per_field = model(c_in, n_in, mask_at, mask_tok, c, b)

        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Small model, small batches: clipping costs nothing and removes
            # the one failure mode (a rare category producing a huge CE spike).
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        total += float(loss.detach())
        n_batches += 1
        for k, v in per_field.items():
            field_loss.setdefault(k, []).append(v)

    return (total / max(1, n_batches),
            {k: float(np.mean(v)) for k, v in field_loss.items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260905)
    args = ap.parse_args()

    stream_progress()
    CFG.ensure_dirs()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    features_path = args.features or (CFG.processed_dir / "features.parquet")
    if not features_path.exists():
        raise SystemExit(f"no features at {features_path} - run "
                         f"`python -m kavach.data.featurize` first")

    df = pd.read_parquet(features_path)
    split = time_split(df)
    print(f"[pretrain] {len(df):,} rows\n{split.describe()}")

    columns = feature_columns(df)
    leaked = [c for c in columns if c.startswith("y_")]
    assert not leaked, f"target column reached the feature set: {leaked}"

    # Fitted on train only. Fitting on everything would put the test window's
    # value distribution into the quantile edges - a real, if subtle, leak.
    schema = FeatureSchema.fit(split.train, columns)
    print(f"[pretrain] {schema}  ({len(schema.categorical)} categorical + "
          f"{len(schema.numerical)} numerical = {len(columns)} field tokens)")

    tr = _tensors(schema, split.train)
    va = _tensors(schema, split.val)

    cfg = EncoderConfig(d_model=args.d_model, n_layers=args.layers,
                        n_heads=args.heads, d_ff=args.d_model * 2)
    model = MaskedFeatureModel(schema, cfg)
    n_params = sum(p.numel() for p in model.encoder.parameters())
    print(f"[pretrain] encoder {n_params:,} params  ({cfg.n_layers}L x "
          f"{cfg.d_model}d x {cfg.n_heads}h), embedding dim "
          f"{model.encoder.embed_dim}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history: list[dict[str, float]] = []
    best_val, best_state, best_epoch, stale = float("inf"), None, -1, 0
    best_fields: dict[str, float] = {}
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, _ = _epoch(model, schema, *tr, batch_size=args.batch_size,
                               opt=opt, gen=gen)
        # A *fresh* generator with a fixed seed for validation. Sharing the
        # training generator would mask different fields every epoch, so the
        # val curve would move partly because the task changed rather than
        # because the model did - and early stopping would be reading noise.
        val_gen = torch.Generator().manual_seed(args.seed + 1)
        val_loss, val_fields = _epoch(model, schema, *va,
                                      batch_size=args.batch_size, opt=None,
                                      gen=val_gen)
        sched.step()
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss, "lr": sched.get_last_lr()[0]})
        flag = ""
        if val_loss < best_val - 1e-4:
            best_val, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().clone()
                          for k, v in model.encoder.state_dict().items()}
            best_fields = val_fields
            flag = "  *"
        else:
            stale += 1
        print(f"[pretrain] epoch {epoch:>2}  train {train_loss:.4f}  "
              f"val {val_loss:.4f}{flag}")
        if stale >= args.patience:
            print(f"[pretrain] no improvement in {args.patience} epochs, stopping")
            break

    assert best_state is not None
    encoder = TransactionEncoder(schema, cfg)
    encoder.load_state_dict(best_state)

    torch.save({"state_dict": best_state, "config": cfg.__dict__,
                "schema": schema.to_dict()}, CFG.artifact_dir / "encoder.pt")
    schema.save(CFG.artifact_dir / "schema.json")
    (CFG.artifact_dir / "pretrain.json").write_text(json.dumps({
        "history": history, "best_epoch": best_epoch, "best_val_loss": best_val,
        "n_params": n_params, "embed_dim": encoder.embed_dim,
        "train_rows": len(split.train), "val_rows": len(split.val),
        "seconds": round(time.time() - t0, 1),
        "val_loss_per_field": dict(sorted(best_fields.items(),
                                          key=lambda kv: -kv[1])),
    }, indent=2), encoding="utf-8")

    print(f"[pretrain] best epoch {best_epoch} (val {best_val:.4f}) in "
          f"{time.time() - t0:,.0f}s -> {CFG.artifact_dir / 'encoder.pt'}")
    print("[pretrain] hardest fields to reconstruct (highest val CE):")
    for col, loss in list(sorted(best_fields.items(), key=lambda kv: -kv[1]))[:8]:
        print(f"    {col:<28} {loss:.3f}")


if __name__ == "__main__":
    main()
