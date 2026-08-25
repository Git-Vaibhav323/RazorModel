"""The transaction encoder: one token per field, one transformer over them.

Architecture, and why each piece is the way it is
-------------------------------------------------
**One token per field, not one token per transaction.** Masked-feature
modelling needs the model to reconstruct an individual field from its
neighbours, which requires each field to have its own position for attention to
read and write. Flattening a transaction into a single vector would make
"reconstruct the masked field" impossible to express.

**Categoricals get embeddings; numericals get a learned per-field affine.**
A numeric field's token is ``quantile_position * w_j + b_j``. That is the
FT-Transformer construction, and it matters because it lets a numeric field
occupy the same d-dimensional token space as a categorical one, so attention can
relate ``cust_distinct_cards_24h`` to ``method`` directly.

**Pre-norm blocks.** At four layers and d=64, post-norm needs a warmup schedule
to train stably. Pre-norm does not. Fewer moving parts to defend.

**The embedding is [CLS] concatenated with the mean of the field tokens.**
[CLS] is a learned global summary; the mean retains field-level detail that a
*linear* probe can still exploit. Since the probes are deliberately linear, that
extra detail is the difference between the probe being able to separate a class
and not. Concatenating costs nothing at this size.

**BERT-style 80/10/10 corruption.** If masked positions were always the [MASK]
token, the encoder would only learn useful representations at positions marked
[MASK] - and at inference nothing is masked, so the embeddings would be off
distribution. Replacing 10% with a random value and leaving 10% untouched forces
every position to carry a contextual representation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import FeatureSchema


@dataclass
class EncoderConfig:
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 128
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")


class TransactionEncoder(nn.Module):
    """Field-token transformer over one transaction."""

    def __init__(self, schema: FeatureSchema, cfg: EncoderConfig | None = None) -> None:
        super().__init__()
        self.schema = schema
        self.cfg = cfg or EncoderConfig()
        d = self.cfg.d_model

        self.n_cat = len(schema.categorical)
        self.n_num = len(schema.numerical)
        self.n_fields = self.n_cat + self.n_num

        # --- categorical tokens: one shared table, offset per field --------
        sizes = [schema.n_categories(c) for c in schema.categorical]
        offsets = torch.tensor([0] + list(torch.tensor(sizes).cumsum(0))[:-1],
                               dtype=torch.long) if sizes else torch.zeros(0, dtype=torch.long)
        self.register_buffer("cat_offsets", offsets, persistent=True)
        self.cat_emb = nn.Embedding(max(1, sum(sizes)), d)

        # --- numerical tokens: per-field affine on the quantile position ---
        self.num_w = nn.Parameter(torch.empty(max(1, self.n_num), d))
        self.num_b = nn.Parameter(torch.zeros(max(1, self.n_num), d))

        # --- position, mask and CLS ---------------------------------------
        self.field_emb = nn.Parameter(torch.empty(self.n_fields, d))
        self.mask_token = nn.Parameter(torch.empty(d))
        self.cls_token = nn.Parameter(torch.empty(d))

        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=self.cfg.n_heads, dim_feedforward=self.cfg.d_ff,
            dropout=self.cfg.dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        # enable_nested_tensor is a no-op with norm_first=True and only emits a
        # warning; turned off explicitly so the log stays clean.
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=self.cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

        self._init_weights()

    def _init_weights(self) -> None:
        d = self.cfg.d_model
        std = 1.0 / math.sqrt(d)
        for p in (self.field_emb, self.num_w):
            nn.init.normal_(p, std=std)
        for p in (self.mask_token, self.cls_token):
            nn.init.normal_(p, std=std)
        nn.init.normal_(self.cat_emb.weight, std=std)

    @property
    def embed_dim(self) -> int:
        """Width of what the probes see: [CLS] ++ mean-pooled fields."""
        return self.cfg.d_model * 2

    # ----------------------------------------------------------------------
    def field_tokens(self, cat_idx: torch.Tensor, num_pos: torch.Tensor,
                     mask_at: torch.Tensor | None = None) -> torch.Tensor:
        """-> [B, n_fields, d], before the CLS token is prepended."""
        parts = []
        if self.n_cat:
            parts.append(self.cat_emb(cat_idx + self.cat_offsets))
        if self.n_num:
            parts.append(num_pos.unsqueeze(-1) * self.num_w + self.num_b)
        tokens = torch.cat(parts, dim=1)

        if mask_at is not None:
            # The MASK vector replaces the value; the field embedding added
            # below still tells the model *which* field it has to reconstruct.
            tokens = torch.where(mask_at.unsqueeze(-1), self.mask_token, tokens)

        return tokens + self.field_emb

    def forward(self, cat_idx: torch.Tensor, num_pos: torch.Tensor,
                mask_at: torch.Tensor | None = None) -> torch.Tensor:
        """-> [B, 1 + n_fields, d]. Position 0 is [CLS]."""
        tokens = self.field_tokens(cat_idx, num_pos, mask_at)
        cls = self.cls_token.expand(tokens.size(0), 1, -1)
        return self.norm(self.transformer(torch.cat([cls, tokens], dim=1)))

    @torch.no_grad()
    def embed(self, cat_idx: torch.Tensor, num_pos: torch.Tensor,
              mask_at: torch.Tensor | None = None) -> torch.Tensor:
        """The frozen representation the probes consume. -> [B, 2*d].

        ``mask_at`` is normally None. The explainer passes it to ask "what would
        this transaction look like if we did not know field j?" - a question the
        encoder can answer properly, because handling a masked field is exactly
        what it was pretrained to do.
        """
        self.eval()
        states = self.forward(cat_idx, num_pos, mask_at=mask_at)
        return torch.cat([states[:, 0], states[:, 1:].mean(dim=1)], dim=-1)


class MaskedFeatureModel(nn.Module):
    """Encoder plus one reconstruction head per field. Pretraining only.

    The heads are discarded after pretraining - only ``self.encoder`` is saved
    and frozen. That is the whole point of the architecture: the heads are
    scaffolding for learning the representation, the representation is the asset.
    """

    def __init__(self, schema: FeatureSchema, cfg: EncoderConfig | None = None) -> None:
        super().__init__()
        self.encoder = TransactionEncoder(schema, cfg)
        d = self.encoder.cfg.d_model
        self.schema = schema
        self.cat_heads = nn.ModuleList(
            [nn.Linear(d, schema.n_categories(c)) for c in schema.categorical])
        self.num_heads = nn.ModuleList(
            [nn.Linear(d, schema.bins_for(c)) for c in schema.numerical])

    def forward(self, cat_in: torch.Tensor, num_in: torch.Tensor,
                mask_at: torch.Tensor, mask_token_at: torch.Tensor,
                cat_idx: torch.Tensor, num_bin: torch.Tensor
                ) -> tuple[torch.Tensor, dict[str, float]]:
        """Cross-entropy over masked positions only.

        ``cat_in``/``num_in`` are the corrupted inputs and ``mask_token_at`` is
        where the [MASK] vector goes; ``cat_idx``/``num_bin`` are the original
        targets and ``mask_at`` is every position that gets scored - a superset,
        because the 10% "left as-is" positions are scored without being masked.

        Loss is averaged over scored positions, so a batch that happened to mask
        more fields does not get a proportionally larger gradient.
        """
        states = self.encoder(cat_in, num_in, mask_token_at)[:, 1:]  # drop CLS
        n_cat = self.encoder.n_cat

        total = states.new_zeros(())
        n_scored = 0
        per_field: dict[str, float] = {}

        for j, col in enumerate(self.schema.categorical):
            sel = mask_at[:, j]
            if not bool(sel.any()):
                continue
            logits = self.cat_heads[j](states[sel, j])
            loss = F.cross_entropy(logits, cat_idx[sel, j], reduction="sum")
            total = total + loss
            n_scored += int(sel.sum())
            per_field[col] = float(loss.detach()) / max(1, int(sel.sum()))

        for j, col in enumerate(self.schema.numerical):
            sel = mask_at[:, n_cat + j]
            if not bool(sel.any()):
                continue
            logits = self.num_heads[j](states[sel, n_cat + j])
            loss = F.cross_entropy(logits, num_bin[sel, j], reduction="sum")
            total = total + loss
            n_scored += int(sel.sum())
            per_field[col] = float(loss.detach()) / max(1, int(sel.sum()))

        return total / max(1, n_scored), per_field


# ==========================================================================
# masking
# ==========================================================================
def make_batch(
    cat_idx: torch.Tensor, num_pos: torch.Tensor, schema: FeatureSchema,
    *, p_mask: float = 0.15, generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (cat_in, num_in, mask_at, mask_token_at).

    ``mask_at`` selects positions to score; ``mask_token_at`` is the subset that
    actually gets the [MASK] vector. Keeping them separate is what implements
    the 80/10/10 split rather than approximating it.
    """
    b = cat_idx.size(0)
    n_cat, n_num = cat_idx.size(1), num_pos.size(1)
    n_fields = n_cat + n_num
    dev = cat_idx.device

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, device=dev, generator=generator)

    mask_at = rand(b, n_fields) < p_mask
    empty = ~mask_at.any(dim=1)
    if bool(empty.any()):
        pick = torch.randint(0, n_fields, (int(empty.sum()),), device=dev,
                             generator=generator)
        mask_at[empty, pick] = True

    roll = rand(b, n_fields)
    mask_token_at = mask_at & (roll < 0.8)
    use_random = mask_at & (roll >= 0.8) & (roll < 0.9)

    cat_in = cat_idx.clone()
    if n_cat:
        sizes = torch.tensor([schema.n_categories(c) for c in schema.categorical],
                             device=dev, dtype=torch.float32)
        random_cat = (rand(b, n_cat) * sizes).long().clamp_(min=0)
        random_cat = torch.minimum(random_cat, (sizes.long() - 1).clamp(min=0))
        cat_in = torch.where(use_random[:, :n_cat], random_cat, cat_in)

    num_in = num_pos.clone()
    if n_num:
        num_in = torch.where(use_random[:, n_cat:], rand(b, n_num), num_in)

    return cat_in, num_in, mask_at, mask_token_at
