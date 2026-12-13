"""
Status report - a compact summary to share (counts only: no bloom dates, no accuracy)

Prints to the screen AND saves data/logs/status_report.txt, so nothing is lost
even if the window closes. It creates no other files - that's by design.
Run from the project folder:  python forecast/status_report.py
"""
import os
import re
import sys
from pathlib import Path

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
from logkit import tee_output  # noqa: E402

tee_output(DATA / "logs" / "status_report.txt")
from splits import SPLIT_ORDER, assign_splits, season_folds  # noqa: E402

# --- Download progress ---
FILE_RE = re.compile(r"^t2m_mean_(\d{4})_(\d{2}(?:-\d{2})*)\.nc$")
months = set()
for f in (DATA / "raw" / "era5land").glob("t2m_mean_*.nc"):
    m = FILE_RE.match(f.name)
    if m:
        months.update((int(m.group(1)), int(x)) for x in m.group(2).split("-"))


def season_months(season):
    """Oct-Dec of the previous year, then Jan-Jun."""
    return [(season - 1, mm) for mm in (10, 11, 12)] + [(season, mm) for mm in range(1, 7)]


seasons = sorted({y + 1 if mm >= 10 else y for y, mm in months})
complete = [s for s in seasons if all(ym in months for ym in season_months(s))]
partial = [s for s in seasons if s not in complete]
print(f"=== ERA5-Land months on disk: {len(months)} ===")
print(f"Complete seasons ({len(complete)}): {', '.join(map(str, complete)) or 'none yet'}")
print(f"Partial seasons: {', '.join(map(str, partial)) or 'none'}\n")

# --- Training data ---
d = np.load(DATA / "training.npz")
cells = pd.read_csv(DATA / "site_cells.csv", dtype={"site_id": str}).set_index("site_id")
obs = pd.DataFrame({"site": d["obs_site"], "season": d["obs_year"],
                    "country": d["obs_country"], "source": d["obs_source"]})
obs = obs.join(cells[["cell_lat", "cell_lon"]], on="site")
obs["split"] = assign_splits(obs["cell_lat"], obs["cell_lon"], obs["season"], obs["country"])
train = obs["split"].eq("train").to_numpy()

print(f"=== training.npz: {d['T'].shape[1]:,} station-seasons, {len(obs):,} observations ===")
print("Seasons:", ", ".join(map(str, sorted(obs["season"].unique()))), "\n")

print("=== Per source ===")
print(obs.groupby("source").agg(observations=("site", "size"),
                                sites=("site", "nunique"),
                                seasons=("season", "nunique")).to_string(), "\n")

print("=== Observations per season and source ===")
print(pd.crosstab(obs["season"], obs["source"], margins=True, margins_name="total").to_string(), "\n")

print("=== Observations per season and split ===")
print(pd.crosstab(obs["season"], obs["split"])
        .reindex(columns=SPLIT_ORDER, fill_value=0).to_string(), "\n")

folds = season_folds(obs["season"], train)
n_train = obs.loc[train, "season"].nunique()
print(f"Training seasons: {n_train} -> {len(set(folds[train]))} cross-validation folds")
held = sorted(obs.loc[obs["split"].isin(["new_season", "new_both"]), "season"].unique())
print("Held-out springs:", ", ".join(map(str, held)) or "none yet")
