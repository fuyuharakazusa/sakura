"""
forecast/splits.py - fixed rules for which observations the model may learn from

Imported by Step 3b (check) and Step 4 (fitting), so the rules live in ONE place.
They only depend on WHERE (grid cell) and WHEN (season), never on bloom dates or
results, so every observation keeps its label as more data arrives.

Decide once, then leave it alone. Changing the rules after seeing results is peeking~
"""
import hashlib

import numpy as np

BLOCK_DEG = 1.0               # spatial blocks of 1° x 1° (about 110 km x 70 km in Germany)
RESERVE_BLOCK_SHARE = 0.20    # about 20% of blocks become "new places"
RESERVE_EVERY = 5             # every 5th season becomes a "new spring":
RESERVE_OFFSET = 3            #   1993, 1998, 2003, ..., 2018, 2023, 2028, ...
TRANSFER_COUNTRIES = ("CH",)  # whole countries never used for fitting
SALT = "sakura-v1"            # decides WHICH blocks are picked - set once, then leave it

SPLIT_ORDER = ["train", "new_season", "new_place", "new_both", "new_country"]


def is_reserved_season(season):
    """True for the held-out springs."""
    return np.asarray(season, dtype=int) % RESERVE_EVERY == RESERVE_OFFSET


def block_ids(cell_lat, cell_lon):
    """Block name per grid cell, e.g. '50_8' means 50-51°N, 8-9°E."""
    by = np.floor(np.asarray(cell_lat, dtype=float) / BLOCK_DEG + 1e-6).astype(int)
    bx = np.floor(np.asarray(cell_lon, dtype=float) / BLOCK_DEG + 1e-6).astype(int)
    return np.array([f"{a}_{b}" for a, b in zip(by, bx)])


def is_reserved_block(blocks):
    """Stable pseudo-random pick per block.
    (Python's built-in hash() changes every run - md5 gives the same answer forever.)"""
    unique, inverse = np.unique(np.asarray(blocks), return_inverse=True)
    score = np.array([int(hashlib.md5(f"{SALT}|{b}".encode()).hexdigest(), 16) % 10_000
                      for b in unique]) / 10_000
    return (score < RESERVE_BLOCK_SHARE)[inverse]


def assign_splits(cell_lat, cell_lon, season, country):
    """
    One label per observation:
      train        the only data the model may learn from (incl. cross-validation)
      new_season   known places, held-out springs
      new_place    held-out places, training springs
      new_both     held-out places in held-out springs - the strictest test
      new_country  whole countries kept out - the transferability test

    Pass GRID CELL coordinates (from site_cells.csv), not site coordinates: sites in
    the same cell share identical temperatures, so they must land on the same side.
    """
    new_s = is_reserved_season(season)
    new_p = is_reserved_block(block_ids(cell_lat, cell_lon))
    labels = np.full(new_s.shape, "train", dtype=object)
    labels[new_p] = "new_place"
    labels[new_s] = "new_season"
    labels[new_s & new_p] = "new_both"
    labels[np.isin(np.asarray(country, dtype=str), TRANSFER_COUNTRIES)] = "new_country"
    return labels.astype(str)


def season_folds(season, train_mask, k=5):
    """Cross-validation folds for Step 4: whole seasons only, never split.
    Returns a fold number per observation (-1 = not part of the training data)."""
    season = np.asarray(season, dtype=int)
    train_mask = np.asarray(train_mask, dtype=bool)
    fold_of = {s: i % k for i, s in enumerate(np.unique(season[train_mask]))}
    folds = np.array([fold_of.get(s, -1) for s in season])
    folds[~train_mask] = -1
    return folds
