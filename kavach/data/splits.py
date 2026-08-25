"""Train / validation / test splits, cut in time.

Why not a random split
----------------------
A random split on this data would inflate every number in the report, for two
independent reasons:

1. **Velocity features look backwards.** ``cust_txn_24h`` for a test row is
   computed from that identity's earlier attempts - which a random split happily
   puts in the training set. The model would be scored on rows whose features
   summarise data it trained on.
2. **Attacks are bursts.** A card-testing episode is 30-odd near-identical rows
   minutes apart. Split those at random and the model memorises half an episode
   and is tested on the other half. Precision goes up, and it means nothing.

So: sort by time, cut at fixed fractions, and additionally move any attack
episode that straddles a boundary *entirely into the later split*. Training must
never contain a single row from an episode the test set will be scored on. The
conservative direction costs a few training rows and removes the argument.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    #: Unix timestamps of the two cuts, before episode promotion.
    boundaries: tuple[int, int] = (0, 0)
    #: Rows moved into a later split because their episode straddled a cut.
    promoted: int = 0

    def describe(self) -> str:
        def line(name: str, d: pd.DataFrame) -> str:
            if d.empty:
                return f"  {name:<6} empty"
            span = (f"{pd.to_datetime(d.ts.min(), unit='s'):%Y-%m-%d} .. "
                    f"{pd.to_datetime(d.ts.max(), unit='s'):%Y-%m-%d}")
            attacks = int((d.y_label != "benign").sum())
            return (f"  {name:<6} {len(d):>7,} rows  {span}  "
                    f"attack rows {attacks:>6,} ({attacks / len(d):6.2%})")

        out = [line("train", self.train), line("val", self.val),
               line("test", self.test)]
        if any(self.boundaries):
            a, b = (pd.to_datetime(t, unit="s") for t in self.boundaries)
            out.append(f"  cuts at {a:%Y-%m-%d %H:%M} and {b:%Y-%m-%d %H:%M}")
        if self.promoted:
            # Said explicitly: the later splits reach back before their cut,
            # and that is the conservative direction, not a leak. Those rows
            # were REMOVED from training so that no episode is ever half-learnt
            # and half-scored.
            out.append(f"  {self.promoted:,} rows promoted to a later split to "
                       f"keep attack episodes whole (removed from training)")
        return "\n".join(out)


def time_split(df: pd.DataFrame, *, train_frac: float = 0.60,
               val_frac: float = 0.15) -> Split:
    """Chronological split with whole-episode integrity at the boundaries."""
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))

    part = pd.Series("test", index=df.index)
    part.iloc[:i_train] = "train"
    part.iloc[i_train:i_val] = "val"

    # Promote straddling episodes to their latest split. Rank order matters:
    # an episode seen in both train and test must end up wholly in test.
    rank = {"train": 0, "val": 1, "test": 2}
    inverse = {v: k for k, v in rank.items()}
    episodes = df["y_episode"].fillna("")
    has_episode = episodes != ""
    before = part.copy()
    if has_episode.any():
        latest = (part[has_episode].map(rank)
                  .groupby(episodes[has_episode]).transform("max"))
        part.loc[has_episode] = latest.map(inverse)

    return Split(
        train=df[part == "train"].reset_index(drop=True),
        val=df[part == "val"].reset_index(drop=True),
        test=df[part == "test"].reset_index(drop=True),
        boundaries=(int(df.ts.iloc[min(i_train, n - 1)]),
                    int(df.ts.iloc[min(i_val, n - 1)])) if n else (0, 0),
        promoted=int((part != before).sum()),
    )
