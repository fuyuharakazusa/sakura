"""
Step 5 (v2) - Hindcast maps: run the bloom model on every ERA5-Land cell for past springs

A hindcast uses the weather that really happened, so each map shows what the model
says with perfect knowledge of that season's temperatures.
🔒 No bloom observations are read here, so even the 2023 map leaves the reserve sealed.

New in v2:
- Colour stops tied to dates and packed closer in April -> more contrast where most
  Central European cherries bloom. Optional weekly bands (Japanese sakura-front style).
- Smooth coastlines: colours reach a few cells out to sea, and the web page draws the
  base map's own water on top, so the real shoreline trims the grid squares.
- Optional smoothing: the ~9 km squares blend into soft gradients (purely visual).

Inputs:  data/params_rehearsal.json               (Step 4)
         data/raw/era5land/t2m_mean_*.nc          (Step 2)
         data/training.npz, data/site_cells.csv   (Step 3 - temperatures only, for the trusted zone)
Outputs: site/maps/bloom_<season>.png    coloured picture (Web Mercator) for the web page
         site/maps/veil_<season>.png     soft veil over cells outside the model's experience
         site/maps/bloom_<season>.json   values for the click pop-up
         site/maps/index.json            seasons + colour legend (the web page reads this)
         data/step5_preview_<season>.png quick-look images (raw grid, no base map)
         data/logs/step5_hindcast.txt    everything printed, errors included

Run from the project folder:  python forecast/step5_hindcast_maps.py
"""

# %% ---------- Setup ----------
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # no pop-up windows - every picture is saved to a file
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
from matplotlib.colors import ListedColormap, to_rgba  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402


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
FORECAST = ROOT / "forecast"
OUT = ROOT / "site" / "maps"   # deliberately NOT "data": .gitignore's "data/" would hide it
OUT.mkdir(parents=True, exist_ok=True)

missing = [n for n in ("logkit.py", "model.py", "splits.py") if not (FORECAST / n).exists()]
if missing:
    raise SystemExit(f"✋ Not found in {FORECAST}: {', '.join(missing)}")

sys.path.insert(0, str(FORECAST))
from logkit import tee_output  # noqa: E402

tee_output(DATA / "logs" / "step5_hindcast.txt")
from model import bloom_doy, cumulative_forcing, n_shared  # noqa: E402
from splits import assign_splits  # noqa: E402

# ---------- Settings ----------
SEASONS = None        # None = every complete season on disk, or e.g. [2021, 2024, 2026]
MAP_SOURCE = "mean"   # cherry group shown: "mean" of all groups, or e.g. "dwd_early"

# Colour stops, early -> late: (day of year, colour).
# Packed closer together in April, where most Central European cherries bloom.
COLOR_STOPS = [
    (60,  "#FFD3B6"),   # 1 Mar   soft peach
    (91,  "#F9A0C4"),   # 1 Apr   pink
    (108, "#D6347F"),   # 18 Apr  darker pink
    (123, "#B79DEB"),   # 3 May   light lavender
    (152, "#4B1F86"),   # 1 Jun   purple
]
BAND_DAYS = None      # None = smooth gradient; 7 = weekly colour bands (sakura-front style)
SMOOTH = True         # True = soft gradients; False = crisp ~9 km squares
UPSAMPLE = 4          # picture pixels per grid cell (higher = smoother but bigger files)
COAST_CELLS = 3       # colours reach this many cells out to sea (the map's water hides it)
NO_BLOOM_COLOR = "#D9D9D9"   # no flowering predicted before July
VEIL_ALPHA = 200      # how strongly cells outside the trusted zone are faded (0-255)
ENVELOPE_MARGIN = 1.0 # °C of extra room around the training climate
TICKS = [(60, "1 Mar"), (74, "15 Mar"), (91, "1 Apr"), (105, "15 Apr"),
         (121, "1 May"), (135, "15 May"), (152, "1 Jun")]
CITIES = {"Berlin": (52.52, 13.40), "Hamburg": (53.55, 9.99), "Bonn": (50.73, 7.10),
          "Munich": (48.14, 11.58), "Amsterdam": (52.37, 4.90), "Paris": (48.86, 2.35),
          "Vienna": (48.21, 16.37), "Madrid": (40.42, -3.70), "Stockholm": (59.33, 18.07)}

SEASON_START_MONTH, SEASON_LEN = 10, 273
WINTER = slice(61, 151)    # season days: 1 Dec -> end of February
SPRING = slice(151, 212)   # season days: ~1 March -> 30 April
CHUNK = 20_000             # grid cells per batch (keeps memory use modest)
FILE_RE = re.compile(r"^t2m_mean_(\d{4})_(\d{2}(?:-\d{2})*)\.nc$")

STOP_DOY = np.array([d for d, _ in COLOR_STOPS], dtype=float)
STOP_RGB = np.array([to_rgba(c)[:3] for _, c in COLOR_STOPS]) * 255
DOY_MIN, DOY_MAX = int(STOP_DOY[0]), int(STOP_DOY[-1])
NO_BLOOM_RGBA = [round(c * 255) for c in to_rgba(NO_BLOOM_COLOR)]


# %% ---------- Helpers: data ----------
def season_dates(season):
    """The 273 dates of one season, e.g. season 2024 = 1 Oct 2023 -> 29 Jun 2024."""
    start = pd.Timestamp(int(season) - 1, SEASON_START_MONTH, 1)
    return pd.date_range(start, periods=SEASON_LEN, freq="D")


def season_months(season):
    """Oct-Dec of the previous year, then Jan-Jun."""
    return [(season - 1, m) for m in (10, 11, 12)] + [(season, m) for m in range(1, 7)]


def file_index():
    """{(year, month): [files]} for every finished temperature file."""
    have = {}
    for f in RAW.glob("t2m_mean_*.nc"):
        m = FILE_RE.match(f.name)
        if m:
            for mm in m.group(2).split("-"):
                have.setdefault((int(m.group(1)), int(mm)), []).append(f)
    return have


def standardise(ds):
    """2 m temperature as a (time, latitude, longitude) array in °C, north first."""
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    var = "t2m" if "t2m" in ds.data_vars else list(ds.data_vars)[0]
    da = ds[var]
    extra = [x for x in da.dims if x not in ("time", "latitude", "longitude")]
    if extra:
        da = da.mean(extra)
    da = da.sortby("latitude", ascending=False)
    return da.transpose("time", "latitude", "longitude") - 273.15


def load_season(season, have):
    """(273 days, lat, lon) temperatures plus lats and lons, or None if incomplete."""
    dates = season_dates(season)
    files = sorted({f for ym in season_months(season) for f in have.get(ym, [])})
    times, blocks, grid = [], [], None
    for f in files:
        with xr.open_dataset(f) as ds:
            da = standardise(ds)
            t = pd.to_datetime(da["time"].values).normalize()
            idx = np.nonzero(t.isin(dates))[0]
            if not len(idx):
                continue
            lat, lon = da["latitude"].values, da["longitude"].values
            if grid is None:
                grid = (lat, lon)
            same = (lat.shape == grid[0].shape and lon.shape == grid[1].shape
                    and np.allclose(lat, grid[0]) and np.allclose(lon, grid[1]))
            if not same:
                print(f"  ⚠ {f.name} uses a different grid - skipped (was AREA changed?)")
                continue
            blocks.append(da.isel(time=idx).values.astype("float32"))
            times.append(t[idx])
    if not blocks:
        return None
    t_all = pd.DatetimeIndex(np.concatenate([x.values for x in times]))
    vals = np.concatenate(blocks)
    keep = ~t_all.duplicated()                 # a month found in two files counts once
    t_all, vals = t_all[keep], vals[keep]
    pos = t_all.get_indexer(dates)
    if (pos < 0).any():
        return None
    return vals[pos], grid[0], grid[1]


def climate_features(T):
    """Two fingerprints of a season: mean Dec-Feb and mean Mar-Apr temperature (°C)."""
    return T[WINTER].mean(axis=0), T[SPRING].mean(axis=0)


def predict_grid(T_land):
    """Bloom day of year per land cell (-1 = no flowering before the season ends)."""
    out = np.empty(T_land.shape[1], dtype=np.int16)
    for a in range(0, T_land.shape[1], CHUNK):
        cum = cumulative_forcing(T_land[:, a:a + CHUNK], MODEL, SHARED)
        doy = np.clip(bloom_doy(cum, F_MAP, JAN1), 1, None)   # a December bloom shows as 1 Jan
        doy[cum[-1] < F_MAP] = -1
        out[a:a + CHUNK] = doy
    return out


def fmt(season, doy):
    return (pd.Timestamp(int(season), 1, 1) + pd.Timedelta(days=int(doy) - 1)).strftime("%d %b")


# %% ---------- Helpers: colours ----------
def color_doy(doy):
    """The day whose colour is shown (the band's middle day if BAND_DAYS is set)."""
    doy = np.clip(np.asarray(doy, dtype=float), DOY_MIN, DOY_MAX)
    if BAND_DAYS:
        doy = DOY_MIN + (np.floor((doy - DOY_MIN) / BAND_DAYS) + 0.5) * BAND_DAYS
        doy = np.minimum(doy, DOY_MAX)
    return doy


def doy_to_rgb(doy):
    """Day(s) of year -> RGB (0-255), following COLOR_STOPS."""
    d = color_doy(doy)
    return np.stack([np.interp(d, STOP_DOY, STOP_RGB[:, c]) for c in range(3)], axis=-1)


def to_hex(rgb):
    return "#" + "".join(f"{int(round(float(v))):02X}" for v in rgb)


def legend_stops():
    """[[percent along the legend bar, colour], ...] - matches the map exactly."""
    span = DOY_MAX - DOY_MIN
    if not BAND_DAYS:
        return [[round(100 * (d - DOY_MIN) / span, 2), c] for d, c in COLOR_STOPS]
    out, a = [], DOY_MIN
    while a < DOY_MAX:
        b = min(a + BAND_DAYS, DOY_MAX)
        c = to_hex(doy_to_rgb(a))
        out += [[round(100 * (a - DOY_MIN) / span, 2), c],
                [round(100 * (b - DOY_MIN) / span, 2), c]]
        a = b
    return out


PREVIEW_CMAP = ListedColormap(doy_to_rgb(np.linspace(DOY_MIN, DOY_MAX, 256)) / 255)


# %% ---------- Helpers: pictures ----------
def nearest_fill(values, valid):
    """Give every cell the value of its nearest valid cell; also return the distance (cells)."""
    dist, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
    return values[idx[0], idx[1]], dist


def merc(lat):
    """Latitude (degrees) -> Web Mercator y."""
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def picture_grid(lats, lons):
    """Fractional grid positions for every picture pixel: rows evenly spaced in Web
    Mercator (what web maps use), UPSAMPLE square pixels per grid cell across."""
    dlat, dlon = abs(float(lats[1] - lats[0])), float(lons[1] - lons[0])
    north, south = float(lats[0]) + dlat / 2, float(lats[-1]) - dlat / 2
    west, east = float(lons[0]) - dlon / 2, float(lons[-1]) + dlon / 2
    width = len(lons) * UPSAMPLE
    y_n, y_s = merc(north), merc(south)
    height = int(round((y_n - y_s) / np.radians(dlon / UPSAMPLE)))
    y = y_n - (np.arange(height) + 0.5) * (y_n - y_s) / height
    lat = np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)
    lon = west + (np.arange(width) + 0.5) * (east - west) / width
    rows = (float(lats[0]) - lat) / dlat       # north first
    cols = (lon - float(lons[0])) / dlon
    return rows, cols, (west, east, south, north)


def sample(field, rows, cols, order):
    """Read a grid field at fractional positions (order 0 = nearest cell, 1 = blended)."""
    out = np.empty((len(rows), len(cols)), dtype=np.float32)
    for a in range(0, len(rows), 256):         # in slices, to keep memory use modest
        rr, cc = np.meshgrid(rows[a:a + 256], cols, indexing="ij")
        out[a:a + len(rr)] = ndimage.map_coordinates(field, [rr, cc], order=order, mode="nearest")
    return out


def render(doy_ext, out_ext, lats, lons):
    """Web Mercator pictures: bloom colours and the soft veil."""
    rows, cols, (west, east, south, north) = picture_grid(lats, lons)
    order = 1 if SMOOTH else 0
    cat = np.where(doy_ext > 0, 1, np.where(doy_ext == -1, 2, 0)).astype(np.float32)
    bloom = doy_ext > 0
    field = (nearest_fill(doy_ext.astype(np.float32), bloom)[0] if bloom.any()
             else np.zeros(doy_ext.shape, dtype=np.float32))   # gap-free dates for blending

    cat_px = sample(cat, rows, cols, 0).astype(np.uint8)       # 0 sea, 1 flowering, 2 none
    doy_px = sample(field, rows, cols, order)
    out_px = sample(out_ext.astype(np.float32), rows, cols, order)

    rgba = np.zeros(cat_px.shape + (4,), dtype=np.uint8)
    b = cat_px == 1
    rgba[b, :3] = doy_to_rgb(doy_px[b]).round().astype(np.uint8)
    rgba[b, 3] = 255
    rgba[cat_px == 2] = NO_BLOOM_RGBA
    veil = np.zeros_like(rgba)
    veil[..., :3] = 245
    veil[..., 3] = np.where(cat_px > 0, np.round(VEIL_ALPHA * out_px), 0).astype(np.uint8)
    return rgba, veil, [[west, north], [east, north], [east, south], [west, south]]


def colorize_native(doy):
    """Raw-grid colours for the quick-look preview (land only, no smoothing)."""
    rgba = np.zeros(doy.shape + (4,), dtype=np.uint8)
    b = doy > 0
    rgba[b, :3] = doy_to_rgb(doy[b]).round().astype(np.uint8)
    rgba[b, 3] = 255
    rgba[doy == -1] = NO_BLOOM_RGBA
    return rgba


# %% ---------- 1. The model ----------
P_FILE = DATA / "params_final.json"
if not P_FILE.exists():
    P_FILE = DATA / "params_rehearsal.json"
print(f"Parameters: {P_FILE.name}")
P = json.loads(P_FILE.read_text(encoding="utf-8"))

MODEL, JAN1 = P["model"], int(P["jan1"])
NS = n_shared(MODEL)
params = np.asarray(P["params"], dtype=float)
SHARED, F_SRC = params[:NS], params[NS:]
MAP_EXCLUDE = ("full",)   # leave full-flowering sources out of the map's "mean" cherry
if MAP_SOURCE == "mean":
    use = [i for i, s in enumerate(P["sources"]) if not any(w in s for w in MAP_EXCLUDE)]
    F_MAP = float(F_SRC[use].mean())
    print(f"Map averages: {', '.join(P['sources'][i] for i in use)}")
else:
    F_MAP = float(F_SRC[P["sources"].index(MAP_SOURCE)])
print(f"Model: {MODEL} ({P['description']})")
print(f"Status: {P['status']}")
print(f"Map shows: {MAP_SOURCE} -> forcing requirement F* = {F_MAP:.1f}")
print(f"Look: {'weekly bands' if BAND_DAYS else 'smooth gradient'}, "
      f"{'smoothed' if SMOOTH else 'crisp squares'}, {UPSAMPLE} pixels per cell")


# %% ---------- 2. The trusted zone (temperatures only - no bloom dates are loaded) ----------
d = np.load(DATA / "training.npz")
cells = pd.read_csv(DATA / "site_cells.csv", dtype={"site_id": str}).set_index("site_id")
tr = pd.DataFrame({"site": d["obs_site"], "season": d["obs_year"],
                   "country": d["obs_country"], "col": d["obs_col"]})
tr = tr.join(cells[["cell_lat", "cell_lon"]], on="site")
tr["split"] = assign_splits(tr["cell_lat"], tr["cell_lon"], tr["season"], tr["country"])
cols_tr = np.unique(tr.loc[tr["split"].eq("train"), "col"].to_numpy())
w_tr, s_tr = climate_features(d["T"][:, cols_tr])
ENV = {
    "winter": [float(np.percentile(w_tr, 1) - ENVELOPE_MARGIN),
               float(np.percentile(w_tr, 99) + ENVELOPE_MARGIN)],
    "spring": [float(np.percentile(s_tr, 1) - ENVELOPE_MARGIN),
               float(np.percentile(s_tr, 99) + ENVELOPE_MARGIN)],
}
print(f"Trusted zone (training climate ± {ENVELOPE_MARGIN:g} °C, "
      f"from {len(cols_tr):,} station-seasons):")
print(f"  Dec-Feb mean {ENV['winter'][0]:.1f} to {ENV['winter'][1]:.1f} °C")
print(f"  Mar-Apr mean {ENV['spring'][0]:.1f} to {ENV['spring'][1]:.1f} °C")


# %% ---------- 3. Which seasons? ----------
have = file_index()
complete = sorted({s for (y, _) in have for s in (y, y + 1)
                   if all(ym in have for ym in season_months(s))})
todo = complete if SEASONS is None else [s for s in SEASONS if s in complete]
if SEASONS is not None and len(todo) < len(SEASONS):
    print("Not complete yet, skipped:",
          ", ".join(str(s) for s in SEASONS if s not in complete))
if not todo:
    raise SystemExit("No complete season on disk yet - let Step 2 run a bit longer~")
print(f"\nSeasons to map: {', '.join(map(str, todo))}")


# %% ---------- 4. One map per season ----------
all_p5, all_p95 = [], []
for season in todo:
    print(f"\n✿ Season {season}: loading temperatures...", flush=True)
    loaded = load_season(season, have)
    if loaded is None:
        print("  ⚠ incomplete after all - skipped")
        continue
    T, lats, lons = loaded
    nlat, nlon = len(lats), len(lons)
    land = np.isfinite(T).all(axis=0)        # ERA5-Land is empty over the sea
    T_land = T[:, land]
    del T

    doy = np.zeros((nlat, nlon), dtype=np.int16)     # 0 = sea / no data
    doy[land] = predict_grid(T_land)
    w, s = climate_features(T_land)
    inside = ((w >= ENV["winter"][0]) & (w <= ENV["winter"][1])
              & (s >= ENV["spring"][0]) & (s <= ENV["spring"][1]))
    outside = np.zeros((nlat, nlon), dtype=bool)
    outside[land] = ~inside
    del T_land

    # Reach a few cells out to sea - the web page draws the real shoreline on top
    near_doy, dist = nearest_fill(doy, land)
    coast = dist <= COAST_CELLS
    doy_ext = np.where(coast, near_doy, 0).astype(np.int16)
    out_ext = nearest_fill(outside, land)[0] & coast

    # Pictures for the web page
    print("  rendering pictures...", flush=True)
    rgba, veil, coords = render(doy_ext, out_ext, lats, lons)
    Image.fromarray(rgba).save(OUT / f"bloom_{season}.png", optimize=True)
    Image.fromarray(veil).save(OUT / f"veil_{season}.png", optimize=True)
    size_mb = (OUT / f"bloom_{season}.png").stat().st_size / 1e6

    # The numbers behind them, for the click pop-up
    dlat, dlon = float(lats[1] - lats[0]), float(lons[1] - lons[0])   # dlat < 0: north first
    info = {
        "season": int(season), "kind": "Hindcast with the observed weather",
        "model": MODEL, "status": P["status"], "map_source": MAP_SOURCE,
        "lat0": float(lats[0]), "lon0": float(lons[0]), "dlat": dlat, "dlon": dlon,
        "nlat": nlat, "nlon": nlon, "coordinates": coords,
        "doy": doy_ext.ravel().tolist(),
        "out": (out_ext.ravel().astype(np.uint8) + 48).tobytes().decode("ascii"),
    }
    with open(OUT / f"bloom_{season}.json", "w", encoding="utf-8") as f:
        json.dump(info, f, separators=(",", ":"))

    # Summary + a few cities
    trusted = (doy > 0) & ~outside
    share_in = 100 * (~outside[land]).mean()
    no_bloom = int((doy == -1).sum())
    print(f"  {int(land.sum()):,} land cells | {share_in:.0f}% inside the trusted zone | "
          f"no flowering before July: {no_bloom:,} cells | picture {size_mb:.1f} MB")
    if trusted.any():
        p5, p50, p95 = np.percentile(doy[trusted], [5, 50, 95])
        all_p5.append(p5)
        all_p95.append(p95)
        print(f"  trusted zone: 5% bloom by {fmt(season, p5)}, median {fmt(season, p50)}, "
              f"95% by {fmt(season, p95)}")
    for name, (la, lo) in CITIES.items():
        i, j = int(round((la - lats[0]) / dlat)), int(round((lo - lons[0]) / dlon))
        if not (0 <= i < nlat and 0 <= j < nlon) or doy_ext[i, j] == 0:
            print(f"    {name:<10} (no land cell)")
            continue
        v = int(doy_ext[i, j])
        txt = "no flowering before July" if v == -1 else fmt(season, v)
        print(f"    {name:<10} {txt}" + ("   (outside trusted zone)" if out_ext[i, j] else ""))

    # Quick-look image: the raw grid in plain lat/lon (the web page shows the polished one)
    veil_n = np.zeros((nlat, nlon, 4), dtype=np.uint8)
    veil_n[outside] = (245, 245, 245, VEIL_ALPHA)
    west, north = coords[0]
    east, south = coords[2]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor("#eef3f8")
    extent = [west, east, south, north]
    ax.imshow(colorize_native(doy), extent=extent, interpolation="nearest")
    ax.imshow(veil_n, extent=extent, interpolation="nearest")
    ax.set_aspect(1 / np.cos(np.radians(52)))
    sm = plt.cm.ScalarMappable(cmap=PREVIEW_CMAP, norm=plt.Normalize(DOY_MIN, DOY_MAX))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, shrink=0.7)
    cb.set_ticks([t for t, _ in TICKS])
    cb.set_ticklabels([label for _, label in TICKS])
    ax.set_title(f"Sweet cherry, first flowers - {season} (hindcast, {MODEL} rehearsal)")
    fig.savefig(DATA / f"step5_preview_{season}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✿ saved maps + data/step5_preview_{season}.png")

if all_p5:
    lo, hi = min(all_p5), max(all_p95)
    print(f"\nAcross these seasons, 90% of trusted-zone cells bloom between day {lo:.0f} "
          f"and day {hi:.0f} (about {fmt(2001, lo)} - {fmt(2001, hi)}).")
    print("Tip: the middle colour stops give the most contrast inside that window.")


# %% ---------- 5. Index for the web page ----------
made = sorted(int(m.group(1)) for f in OUT.glob("bloom_*.json")
              if (m := re.match(r"^bloom_(\d{4})\.json$", f.name)))
index = {
    "seasons": made, "latest": made[-1],
    "legend": legend_stops(), "doy_min": DOY_MIN, "doy_max": DOY_MAX,
    "color_stops": COLOR_STOPS, "band_days": BAND_DAYS, "smooth": SMOOTH,
    "no_bloom_color": NO_BLOOM_COLOR,
    "model": MODEL, "status": P["status"], "trusted_zone": ENV,
    "updated": datetime.now().isoformat(timespec="minutes"),
}
with open(OUT / "index.json", "w", encoding="utf-8") as f:
    json.dump(index, f, indent=2)
print(f"\n✿ {len(made)} seasons ready in {OUT}")
print("Open the map:  python -m http.server 8000 --directory site")
print("          then visit http://localhost:8000 (Ctrl+F5 if it shows the old look)~")
