"""
Step 3 - Pair every bloom observation with its season of ERA5-Land temperatures

Inputs:  data/bloom_obs.csv               (Step 1)
         data/raw/era5land/t2m_mean_*.nc  (Step 2, finished files only)
Outputs: data/training.npz                (training data for Step 4)
         data/site_cells.csv              (which grid cell each site uses)
         data/step3_check.png             (sanity-check plots)

A season runs from 1 October of the previous year to the end of June (273 days).
Only fully downloaded seasons are used, so re-run this whenever more months arrive.
It's safe to run while Step 2 is still downloading.

Run from the project folder:  python forecast/step3_build_training.py
"""

# %% ---------- Setup ----------
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree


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
RAW = DATA / "raw" / "era5land"

SEASON_START_MONTH = 10   # a season starts on 1 October of the previous year...
SEASON_LEN = 273          # ...and lasts 273 days (to 29/30 June)
JAN1 = 92                 # position of 1 January in a season (31 + 30 + 31 days)
MAX_DIST_KM = 15          # sites farther than this from any land cell are dropped
EARTH_RADIUS_KM = 6371

FILE_RE = re.compile(r"^t2m_mean_(\d{4})_(\d{2}(?:-\d{2})*)\.nc$")


def season_dates(season):
    """The 273 dates of one season, e.g. season 2024 = 1 Oct 2023 -> 29 Jun 2024."""
    start = pd.Timestamp(int(season) - 1, SEASON_START_MONTH, 1)
    return pd.date_range(start, periods=SEASON_LEN, freq="D")


def standardise(ds):
    """Return 2 m temperature as a (time, latitude, longitude) array in °C."""
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    var = "t2m" if "t2m" in ds.data_vars else list(ds.data_vars)[0]
    da = ds[var]
    extra = [d for d in da.dims if d not in ("time", "latitude", "longitude")]
    if extra:                       # e.g. a leftover "number" dimension of size 1
        da = da.mean(extra)
    return da.transpose("time", "latitude", "longitude") - 273.15


def unit_vectors(lat, lon):
    """Points on a unit sphere, so straight-line distances work anywhere on Earth."""
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(lat) * np.cos(lon),
                            np.cos(lat) * np.sin(lon),
                            np.sin(lat)])


# %% ---------- 1. Inventory: which temperature files do we have? ----------
files = sorted(f for f in RAW.glob("t2m_mean_*.nc") if FILE_RE.match(f.name))
if not files:
    raise SystemExit(f"No temperature files in {RAW} yet - is Step 2 running?")
print(f"{len(files)} temperature files found")

with xr.open_dataset(files[0]) as ds:
    ref = standardise(ds)
    lats = ref["latitude"].values
    lons = ref["longitude"].values
    land = np.isfinite(ref.isel(time=0).values)    # ERA5-Land is NaN over the sea
print(f"Grid: {len(lats)} x {len(lons)} cells, {land.sum():,} of them on land")


# %% ---------- 2. Match every site to its nearest land grid cell ----------
obs = pd.read_csv(DATA / "bloom_obs.csv", dtype={"site_id": str})
sites = obs.groupby("site_id").agg(lat=("lat", "first"), lon=("lon", "first"),
                                   alt=("alt", "first"), country=("country", "first"))

iy_land, ix_land = np.nonzero(land)
tree = cKDTree(unit_vectors(lats[iy_land], lons[ix_land]))
chord, k = tree.query(unit_vectors(sites["lat"], sites["lon"]))
sites["dist_km"] = 2 * EARTH_RADIUS_KM * np.arcsin(np.minimum(chord / 2, 1))
sites["iy"], sites["ix"] = iy_land[k], ix_land[k]
sites["cell_lat"] = lats[sites["iy"].to_numpy()]
sites["cell_lon"] = lons[sites["ix"].to_numpy()]

far = sites["dist_km"] > MAX_DIST_KM
if far.any():
    print(f"Dropping {far.sum()} sites more than {MAX_DIST_KM} km from a land cell:")
    print(sites[far].groupby("country").size().to_string())
sites = sites[~far].copy()

# Several sites can share one cell - read each cell only once
cells = sites[["iy", "ix"]].drop_duplicates().reset_index(drop=True)
cells["cell"] = np.arange(len(cells))
sites = sites.reset_index().merge(cells, on=["iy", "ix"]).set_index("site_id")
sites.to_csv(DATA / "site_cells.csv")
print(f"{len(sites):,} sites matched to {len(cells):,} grid cells "
      f"(median distance {sites['dist_km'].median():.1f} km)")


# %% ---------- 3. Read the temperatures at those cells from every file ----------
iy = xr.DataArray(cells["iy"].to_numpy(), dims="cell")
ix = xr.DataArray(cells["ix"].to_numpy(), dims="cell")

chunks = []
for n, f in enumerate(files, 1):
    with xr.open_dataset(f) as ds:
        da = standardise(ds)
        same_grid = (da.sizes["latitude"] == len(lats)
                     and da.sizes["longitude"] == len(lons)
                     and np.allclose(da["latitude"].values, lats)
                     and np.allclose(da["longitude"].values, lons))
        if not same_grid:
            print(f"  ⚠ {f.name} uses a different grid - skipped (was AREA changed?)")
            continue
        vals = da.isel(latitude=iy, longitude=ix).values.astype("float32")
        dates = pd.to_datetime(da["time"].values).normalize()
    chunks.append(pd.DataFrame(vals, index=dates))
    print(f"  [{n}/{len(files)}] {f.name}: {len(dates)} days")

temps = pd.concat(chunks).sort_index()
temps = temps[~temps.index.duplicated(keep="first")]   # a month in two files counts once
print(f"Temperatures: {temps.index.min():%d %b %Y} -> {temps.index.max():%d %b %Y}, "
      f"{len(temps):,} days")


# %% ---------- 4. Which seasons are complete? ----------
seasons = range(temps.index.min().year, temps.index.max().year + 2)
complete = [s for s in seasons if season_dates(s).isin(temps.index).all()]
partial = [s for s in seasons
           if s not in complete and season_dates(s).isin(temps.index).any()]
print(f"Complete seasons ({len(complete)}): {', '.join(map(str, complete)) or 'none yet'}")
if partial:
    print(f"Partial seasons (waiting for more downloads): {', '.join(map(str, partial))}")
if not complete:
    raise SystemExit("No complete season yet - let Step 2 run a bit longer~")


# %% ---------- 5. Build one temperature column per station-season ----------
obs = obs[obs["site_id"].isin(sites.index) & obs["year"].isin(complete)].copy()
pairs = obs[["site_id", "year"]].drop_duplicates().reset_index(drop=True)

T = np.full((SEASON_LEN, len(pairs)), np.nan, dtype="float32")
for season, idx in pairs.groupby("year").indices.items():
    block = temps.loc[season_dates(season)].to_numpy()        # (273 days, all cells)
    cell = sites.loc[pairs["site_id"].iloc[idx], "cell"].to_numpy()
    T[:, idx] = block[:, cell]

good = np.isfinite(T).all(axis=0)
if not good.all():
    print(f"Dropping {(~good).sum()} station-seasons with missing temperatures")
T, pairs = T[:, good], pairs[good].reset_index(drop=True)
pairs["col"] = np.arange(len(pairs))
obs = obs.merge(pairs, on=["site_id", "year"]).reset_index(drop=True)


# %% ---------- 6. Save ----------
np.savez_compressed(
    DATA / "training.npz",
    T=T,                                         # (273 days, station-seasons), °C
    col_site=pairs["site_id"].to_numpy(str),
    col_season=pairs["year"].to_numpy(int),
    obs_col=obs["col"].to_numpy(int),            # which column each observation uses
    y=obs["doy"].to_numpy(float),                # observed bloom day of year
    obs_year=obs["year"].to_numpy(int),
    obs_site=obs["site_id"].to_numpy(str),
    obs_source=obs["source"].to_numpy(str),
    obs_country=obs["country"].to_numpy(str),
    obs_lat=obs["lat"].to_numpy(float),
    obs_lon=obs["lon"].to_numpy(float),
    obs_alt=obs["alt"].to_numpy(float),
    jan1=JAN1,
    season_start_month=SEASON_START_MONTH,
)
print(f"✿ saved {len(obs):,} observations using {len(pairs):,} station-seasons "
      f"-> {DATA / 'training.npz'}")
print(obs.groupby("country").agg(sites=("site_id", "nunique"),
                                 observations=("doy", "size"),
                                 seasons=("year", "nunique")).to_string())


# %% ---------- 7. Sanity checks ----------
spring = T[JAN1 + 31 : JAN1 + 90].mean(axis=0)   # mean temperature, ~1 Feb - 31 Mar
chk = pd.DataFrame({"group": obs["site_id"] + "|" + obs["source"],
                    "x": spring[obs["col"].to_numpy()],
                    "y": obs["doy"].to_numpy(float)})

# Check A: across all observations (mixes "warm places" with "warm years")
slope, _ = np.polyfit(chk["x"], chk["y"], 1)
r = np.corrcoef(chk["x"], chk["y"])[0, 1]
print(f"A) All observations:            {slope:+.1f} days per °C (r = {r:.2f})")

# Check B: the same site in warmer vs. colder years - the real test of the pairing
chk = chk[chk.groupby("group")["x"].transform("size") >= 2].copy()
chk["xa"] = chk["x"] - chk.groupby("group")["x"].transform("mean")
chk["ya"] = chk["y"] - chk.groupby("group")["y"].transform("mean")
if len(chk) > 10:
    slope_b, _ = np.polyfit(chk["xa"], chk["ya"], 1)
    r_b = np.corrcoef(chk["xa"], chk["ya"])[0, 1]
    print(f"B) Same site, year to year:     {slope_b:+.1f} days per °C (r = {r_b:.2f})")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

if len(chk) > 10:
    hb = ax1.hexbin(chk["xa"], chk["ya"], gridsize=40, cmap="RdPu", mincnt=1)
    fig.colorbar(hb, ax=ax1, label="observations")
    xs = np.linspace(chk["xa"].min(), chk["xa"].max(), 50)
    ax1.plot(xs, slope_b * xs, "k--", label=f"{slope_b:+.1f} days per °C")
    ax1.axhline(0, color="grey", lw=0.5)
    ax1.axvline(0, color="grey", lw=0.5)
    ax1.set_xlabel("Feb-Mar temperature vs. that site's average (°C)")
    ax1.set_ylabel("bloom date vs. that site's average (days)")
    ax1.set_title("Same site, warmer year -> earlier blossoms?")
    ax1.legend()

# One example: the best-observed site, in its most recent season
best_site = obs["site_id"].value_counts().idxmax()
ex = obs[obs["site_id"] == best_site].sort_values("year").iloc[-1]
season, col, doy = int(ex["year"]), int(ex["col"]), int(ex["doy"])
bloom = pd.Timestamp(season, 1, 1) + pd.Timedelta(days=doy - 1)
ax2.plot(season_dates(season), T[:, col], lw=1)
ax2.axhline(0, color="grey", lw=0.5)
ax2.axvline(bloom, color="deeppink", lw=2, label=f"bloom: {bloom:%d %b}")
ax2.set_ylabel("daily mean temperature (°C)")
ax2.set_title(f"{best_site} ({ex['country']}), season {season}")
ax2.tick_params(axis="x", labelrotation=30)
ax2.legend()

fig.tight_layout()
fig.savefig(DATA / "step3_check.png", dpi=120)
plt.show()
