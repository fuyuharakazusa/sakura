"""Season 1991, follow-up: does ERA5-Land agree with DWD's own thermometers?

Decision rule (fixed before running, committed together with this script):
  1991 counts as a DATA ERROR if, in any month from October 1990 to May 1991, the
  difference between ERA5-Land's temperature anomaly (averaged over the DWD training
  stations) and DWD's anomaly for Germany as a whole lies more than 3 standard
  deviations from the same difference in the other training seasons.
  For scale: an 11-day calendar shift would move March-May 1991 about 1.5 °C away
  from DWD.

Weather only, training seasons only: no bloom dates are read, and the reserve stays
sealed. Writes data/logs/diag_1991_dwd.txt and changes nothing else."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from splits import is_reserved_season  # noqa: E402

SEASON = 1991
Z_LIMIT = 3.0
URL = ("https://opendata.dwd.de/climate_environment/CDC/regional_averages_DE/"
       "monthly/air_temperature_mean/regional_averages_tm_{:02d}.txt")
MONTHS = {10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May"}
OUT = Path("data/logs/diag_1991_dwd.txt")
lines = []


def say(text=""):
    lines.append(str(text))
    print(text)


def dwd_germany(month):
    """DWD's monthly mean temperature for Germany (°C), indexed by calendar year."""
    url = URL.format(month)
    try:
        text = requests.get(url, timeout=60).text.splitlines()
        start = next(i for i, line in enumerate(text) if line.strip().startswith("Jahr"))
        table = pd.read_csv(io.StringIO("\n".join(text[start:])), sep=";")
        table.columns = [str(c).strip() for c in table.columns]
        return pd.to_numeric(table.set_index("Jahr")["Deutschland"], errors="coerce")
    except Exception as err:
        sys.exit(f"✗ Could not read {url}\n  {type(err).__name__}: {err}\n"
                 "  Nothing was decided. Send this message to onee-san.")


# ---------- ERA5-Land: monthly anomalies at the DWD training stations ----------
with np.load("data/training.npz") as d:
    T = d["T"]
    col_site, col_season = d["col_site"], d["col_season"]
    obs_col, obs_source = d["obs_col"], d["obs_source"]

dwd_cols = np.unique(obs_col[np.char.startswith(obs_source, "dwd")])
cols = np.array([c for c in dwd_cols if not is_reserved_season(int(col_season[c]))])
seasons = np.unique(col_season[cols])
say(f"Training seasons: {len(seasons)} ({seasons.min()}-{seasons.max()}), "
    f"{len(cols):,} DWD station columns. No bloom dates are read.")

rows = []
for sea in seasons:
    c = cols[col_season[cols] == sea]
    month = pd.date_range(f"{sea - 1}-10-01", periods=T.shape[0], freq="D").month.to_numpy()
    for mon in MONTHS:
        rows.append(pd.DataFrame({"site": col_site[c], "season": sea, "month": mon,
                                  "t": T[month == mon][:, c].mean(axis=0)}))
mm = pd.concat(rows, ignore_index=True)
mm["anom"] = mm["t"] - mm.groupby(["site", "month"])["t"].transform("mean")
era = mm.groupby(["month", "season"])["anom"].mean().unstack()

# ---------- Compare with DWD, month by month ----------
i = int(np.flatnonzero(seasons == SEASON)[0])
say(f"\n{'month':<10}{'ERA5':>8}{'DWD':>8}{'diff':>8}{'z':>7}   (anomalies in °C)")
worst = 0.0
for mon, name in MONTHS.items():
    label = f"{name} {SEASON - 1 if mon >= 10 else SEASON}"
    years = seasons - 1 if mon >= 10 else seasons
    dwd = dwd_germany(mon).reindex(years).to_numpy(dtype=float)
    dwd_anom = dwd - np.nanmean(dwd)
    era_anom = era.loc[mon, seasons].to_numpy(dtype=float)
    diff = era_anom - dwd_anom
    others = np.delete(diff, i)
    z = (diff[i] - np.nanmean(others)) / np.nanstd(others, ddof=1)
    if np.isnan(z):
        sys.exit(f"✗ No DWD value for {label}: nothing decided. Send this to onee-san.")
    ok = ~np.isnan(dwd_anom)
    r = np.corrcoef(era_anom[ok], dwd_anom[ok])[0, 1]
    worst = max(worst, abs(z))
    say(f"{label:<10}{era_anom[i]:+8.2f}{dwd_anom[i]:+8.2f}{diff[i]:+8.2f}{z:+7.1f}   "
        f"r {r:.2f}, typical |diff| {np.nanmean(np.abs(others)):.2f}")

say()
if worst > Z_LIMIT:
    say(f"⚠ DATA ERROR by the pre-committed rule: largest |z| is {worst:.1f} (limit {Z_LIMIT}). "
        "Send this file to onee-san before changing anything.")
else:
    say(f"✿ ERA5-Land agrees with DWD (largest |z| {worst:.1f}, limit {Z_LIMIT}): "
        f"no data error, so {SEASON} stays by the rule.")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\n✿ Saved to {OUT}")
