"""
Step 3b - Check the train / reserve split  (no fitting, no accuracy numbers, no peeking)

Inputs:  data/training.npz, data/site_cells.csv  (Step 3)
         forecast/splits.py                       (the split rules)
Output:  data/step3b_splits.png

Run from the project folder:  python forecast/step3b_check_splits.py
"""

# %% ---------- Setup ----------
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_root():
    """$SAKURA_ROOT if set (e.g. on Colab), otherwise the folder containing requirements.txt."""
    if os.environ.get("SAKURA_ROOT"):
        return Path(os.environ["SAKURA_ROOT"])
    here = Path.cwd().resolve()
    for folder in [here, *here.parents]:
        if (folder / "requirements.txt").exists():
            return folder
    return here


ROOT = find_root()
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "forecast"))
from splits import (BLOCK_DEG, SPLIT_ORDER, assign_splits,  # noqa: E402
                    block_ids, season_folds)

d = np.load(DATA / "training.npz")
cells = pd.read_csv(DATA / "site_cells.csv", dtype={"site_id": str}).set_index("site_id")

obs = pd.DataFrame({"site": d["obs_site"], "season": d["obs_year"],
                    "country": d["obs_country"]})
obs = obs.join(cells[["cell_lat", "cell_lon"]], on="site")
if obs["cell_lat"].isna().any():
    raise SystemExit("training.npz and site_cells.csv are out of sync - re-run Step 3.")
obs["block"] = block_ids(obs["cell_lat"], obs["cell_lon"])
obs["split"] = assign_splits(obs["cell_lat"], obs["cell_lon"], obs["season"], obs["country"])
train = (obs["split"] == "train").to_numpy()


# %% ---------- 1. How much data lands where? ----------
table = (obs.groupby("split")
            .agg(observations=("site", "size"), sites=("site", "nunique"),
                 seasons=("season", "nunique"), blocks=("block", "nunique"))
            .reindex(SPLIT_ORDER).fillna(0).astype(int))
table["share_%"] = (100 * table["observations"] / len(obs)).round(1)
print(table.to_string())

held = sorted(obs.loc[obs["split"].isin(["new_season", "new_both"]), "season"].unique())
print("\nTraining seasons:", ", ".join(map(str, sorted(obs.loc[train, "season"].unique()))))
print("Held-out springs:", ", ".join(map(str, held)) or "none yet")


# %% ---------- 2. Leak checks ----------
cell_key = obs["cell_lat"].round(4).astype(str) + "," + obs["cell_lon"].round(4).astype(str)
new_place = obs["split"].isin(["new_place", "new_both"]).to_numpy()
shared_cells = set(cell_key[train]) & set(cell_key[new_place])
shared_seasons = set(obs.loc[train, "season"]) & set(held)
print(f"Grid cells used for training AND as new places: {len(shared_cells)} (should be 0)")
print(f"Held-out springs that sneaked into training:    {len(shared_seasons)} (should be 0)")


# %% ---------- 3. Cross-validation folds for Step 4 (whole seasons) ----------
obs["fold"] = season_folds(obs["season"], train)
print("\nCross-validation folds (training data only):")
for f, g in obs[train].groupby("fold"):
    print(f"  fold {f}: seasons {', '.join(map(str, sorted(g['season'].unique())))} "
          f"({len(g):,} observations)")


# %% ---------- 4. Map + season chart ----------
colors = {"train": "#f4a6c0", "new_season": "#a569bd", "new_place": "#5b6ee1",
          "new_both": "#1f2d5a", "new_country": "#f0a030"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

sites = obs.drop_duplicates("site").copy()
sites["place"] = "training place"
sites.loc[sites["split"].isin(["new_place", "new_both"]), "place"] = "new place"
sites.loc[sites["split"] == "new_country", "place"] = "new country"
place_colors = {"training place": colors["train"], "new place": colors["new_place"],
                "new country": colors["new_country"]}
for name, color in place_colors.items():
    s = sites[sites["place"] == name]
    ax1.scatter(s["cell_lon"], s["cell_lat"], s=8, color=color,
                label=f"{name} ({len(s)} sites)")
for x in np.arange(np.floor(sites["cell_lon"].min()),
                   np.ceil(sites["cell_lon"].max()) + BLOCK_DEG, BLOCK_DEG):
    ax1.axvline(x, color="grey", lw=0.3)
for y in np.arange(np.floor(sites["cell_lat"].min()),
                   np.ceil(sites["cell_lat"].max()) + BLOCK_DEG, BLOCK_DEG):
    ax1.axhline(y, color="grey", lw=0.3)
ax1.set_aspect(1 / np.cos(np.radians(50)))
ax1.set_title(f"Places ({BLOCK_DEG:g}° blocks)")
ax1.legend(loc="lower left", fontsize=8)

counts = (obs.groupby(["season", "split"]).size().unstack(fill_value=0)
             .reindex(columns=SPLIT_ORDER, fill_value=0))
counts.plot.bar(stacked=True, ax=ax2, width=0.85, color=[colors[c] for c in SPLIT_ORDER])
ax2.set_ylabel("observations")
ax2.set_title("Observations per season and split")

fig.tight_layout()
fig.savefig(DATA / "step3b_splits.png", dpi=120)
plt.show()
print("\n🔒 Reserve sealed. Step 4 fits on 'train' only and opens the reserve once, at the end.")
