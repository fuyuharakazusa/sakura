"""
Step 6b - The live forecast: when will the cherries bloom this spring?

For every ERA5-Land cell:
  1. the weather observed so far this season (since 1 October, from Steps 2 + 6a)
  2. the rest of the season filled in with each past spring's weather, one at a time,
     warmed to today's climate -> one possible bloom date per past spring
  3. the median member is the most likely date; the 10th-90th percentile is the likely
     range, widened a little by the model's own cross-validated error

🔒 No bloom observations are read (training.npz only provides temperatures for the
   trusted zone), so the reserve stays sealed.

Inputs:  data/params_final.json if it exists, else data/params_rehearsal.json   (Step 4)
         data/raw/era5land/*.nc + data/raw/era5land_recent/*.nc             (Steps 2 + 6a)
         site/maps/index.json                                (Step 5 - colours)
         data/training.npz, data/site_cells.csv              (trusted zone)
Outputs: site/maps/fc_bloom_<season>.png, fc_veil_<season>.png, fc_<season>.json
         site/maps/forecast.json   (tells the web page that a forecast exists)
         data/step6_preview_<season>.png, data/logs/step6b_forecast.txt

Run from the project folder:  python forecast/step6b_forecast.py
"""

# %% ---------- Setup ----------
import json
import os
import re
import sys
from datetime import date, datetime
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
MAIN = DATA / "raw" / "era5land"
RECENT = DATA / "raw" / "era5land_recent"
FORECAST = ROOT / "forecast"
OUT = ROOT / "site" / "maps"
OUT.mkdir(parents=True, exist_ok=True)

missing = [n for n in ("logkit.py", "model.py", "splits.py") if not (FORECAST / n).exists()]
if missing:
    raise SystemExit(f"✋ Not found in {FORECAST}: {', '.join(missing)}")

sys.path.insert(0, str(FORECAST))
from logkit import tee_output  # noqa: E402

tee_output(DATA / "logs" / "step6b_forecast.txt")
from model import MODELS, bloom_doy, cumulative_forcing, n_shared  # noqa: E402
from splits import assign_splits  # noqa: E402

# ---------- Settings ----------
FORECAST_SEASON = None    # None = the season in progress (Oct-Jun); or e.g. 2027
PRETEND_TODAY = None      # e.g. "2024-02-20" to see how the forecast looked on that day
N_ANALOGS = 30            # possible futures: the most recent N complete past seasons
WARMING_PER_DECADE = 0.4  # °C: borrowed past springs are warmed to today's climate (0 = off)
ADD_MODEL_ERROR = True    # widen the range by the model's cross-validated spring error
MAP_SOURCE = "mean"       # same meaning as in Step 5
MAP_EXCLUDE = ("full",)   # full-flowering sources are left out of the "mean" cherry
UPSAMPLE = 4              # keep these three the same as in Step 5
COAST_CELLS = 3
VEIL_ALPHA = 200
ENVELOPE_MARGIN = 1.0
CITIES = {"Berlin": (52.52, 13.40), "Hamburg": (53.55, 9.99), "Bonn": (50.73, 7.10),
          "Munich": (48.14, 11.58), "Amsterdam": (52.37, 4.90), "Paris": (48.86, 2.35),
          "Vienna": (48.21, 16.37), "Madrid": (40.42, -3.70), "Stockholm": (59.33, 18.07)}

SEASON_START_MONTH, SEASON_LEN = 10, 273
WINTER = slice(61, 151)    # season days: 1 Dec -> end of February
SPRING = slice(151, 212)   # season days: ~1 March -> 30 April
FEB_MAY = slice(123, 243)  # season days: 1 Feb -> 31 May (for the warming check)
CHUNK = 20_000             # grid cells per batch (keeps memory use modest)
Z90 = 1.2816               # 10th/90th percentile of a normal distribution, in std devs
TICKS = [(60, "1 Mar"), (74, "15 Mar"), (91, "1 Apr"), (105, "15 Apr"),
         (121, "1 May"), (135, "15 May"), (152, "1 Jun")]
MAIN_RE = re.compile(r"^t2m_mean_(\d{4})_(\d{2}(?:-\d{2})*)\.nc$")
RECENT_RE = re.compile(r"^t2m_recent_(\d{4})_(\d{2})\.nc$")

# ---------- Colours: borrowed from Step 5, so both maps always match ----------
look_file = OUT / "index.json"
if not look_file.exists():
    raise SystemExit("✋ site/maps/index.json not found - run Step 5 first (it sets the colours)~")
LOOK = json.loads(look_file.read_text(encoding="utf-8"))
COLOR_STOPS = [(float(d), c) for d, c in LOOK["color_stops"]]
BAND_DAYS = LOOK.get("band_days")
SMOOTH = LOOK.get("smooth", True)
STOP_DOY = np.array([d for d, _ in COLOR_STOPS], dtype=float)
STOP_RGB = np.array([to_rgba(c)[:3] for _, c in COLOR_STOPS]) * 255
DOY_MIN, DOY_MAX = int(STOP_DOY[0]), int(STOP_DOY[-1])
NO_BLOOM_RGBA = [round(c * 255) for c in to_rgba(LOOK.get("no_bloom_color", "#D9D9D9"))]


# %% ---------- Helpers: data ----------
def season_dates(season):
    """The 273 dates of one season, e.g. season 2027 = 1 Oct 2026 -> 29 Jun 2027."""
    start = pd.Timestamp(int(season) - 1, SEASON_START_MONTH, 1)
    return pd.date_range(start, periods=SEASON_LEN, freq="D")


def season_months(season):
    """Oct-Dec of the previous year, then Jan-Jun."""
    return [(season - 1, m) for m in (10, 11, 12)] + [(season, m) for m in range(1, 7)]


def file_index():
    """({(year, month): [files]}, set of complete months). Step 2 files are listed first,
    so a complete month always wins over a preliminary 'recent' file."""
    have, complete = {}, set()
    for folder, regex in ((MAIN, MAIN_RE), (RECENT, RECENT_RE)):
        for f in sorted(folder.glob("*.nc")):
            m = regex.match(f.name)
            if not m:
                continue
            for mm in m.group(2).split("-"):
                ym = (int(m.group(1)), int(mm))
                have.setdefault(ym, []).append(f)
                if folder == MAIN:
                    complete.add(ym)
    return have, complete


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


def load_dates(dates, have):
    """Temperatures on the requested dates that exist on disk.
    Returns (values [days, lat, lon], found dates, lats, lons), or None if nothing found."""
    want = pd.DatetimeIndex(dates)
    files = []
    for ym in sorted({(t.year, t.month) for t in want}):
        files += [f for f in have.get(ym, []) if f not in files]
    times, blocks, grid = [], [], None
    for f in files:
        with xr.open_dataset(f) as ds:
            da = standardise(ds)
            t = pd.to_datetime(da["time"].values).normalize()
            idx = np.nonzero(t.isin(want))[0]
            if not len(idx):
                continue
            lat, lon = da["latitude"].values, da["longitude"].values
            if grid is None:
                grid = (lat, lon)
            elif (lat.shape != grid[0].shape or lon.shape != grid[1].shape
                  or not (np.allclose(lat, grid[0]) and np.allclose(lon, grid[1]))):
                print(f"  ⚠ {f.name} uses a different grid - skipped (was AREA changed?)")
                continue
            blocks.append(da.isel(time=idx).values.astype("float32"))
            times.append(t[idx])
    if not blocks:
        return None
    t_all = pd.DatetimeIndex(np.concatenate([x.values for x in times]))
    vals = np.concatenate(blocks)
    keep = ~t_all.duplicated(keep="first")          # complete months were listed first
    t_all, vals = t_all[keep], vals[keep]
    order = np.argsort(t_all.values)
    return vals[order], t_all[order], grid[0], grid[1]


def climate_features(T):
    """Two fingerprints of a season: mean Dec-Feb and mean Mar-Apr temperature (°C)."""
    return T[WINTER].mean(axis=0), T[SPRING].mean(axis=0)


def predict_land(T_land):
    """Bloom day of year per land cell (-1 = no flowering before the season ends)."""
    out = np.empty(T_land.shape[1], dtype=np.int16)
    for a in range(0, T_land.shape[1], CHUNK):
        cum = cumulative_forcing(T_land[:, a:a + CHUNK], MODEL, SHARED)
        doy = np.clip(bloom_doy(cum, F_MAP, JAN1), 1, None)
        doy[cum[-1] < F_MAP] = -1
        out[a:a + CHUNK] = doy
    return out


def fmt(season, doy):
    return (pd.Timestamp(int(season), 1, 1) + pd.Timedelta(days=int(doy) - 1)).strftime("%d %b")


# %% ---------- Helpers: colours and pictures (same as Step 5) ----------
def color_doy(doy):
    doy = np.clip(np.asarray(doy, dtype=float), DOY_MIN, DOY_MAX)
    if BAND_DAYS:
        doy = DOY_MIN + (np.floor((doy - DOY_MIN) / BAND_DAYS) + 0.5) * BAND_DAYS
        doy = np.minimum(doy, DOY_MAX)
    return doy


def doy_to_rgb(doy):
    d = color_doy(doy)
    return np.stack([np.interp(d, STOP_DOY, STOP_RGB[:, c]) for c in range(3)], axis=-1)


PREVIEW_CMAP = ListedColormap(doy_to_rgb(np.linspace(DOY_MIN, DOY_MAX, 256)) / 255)


def nearest_fill(values, valid):
    dist, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
    return values[idx[0], idx[1]], dist


def merc(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def picture_grid(lats, lons):
    dlat, dlon = abs(float(lats[1] - lats[0])), float(lons[1] - lons[0])
    north, south = float(lats[0]) + dlat / 2, float(lats[-1]) - dlat / 2
    west, east = float(lons[0]) - dlon / 2, float(lons[-1]) + dlon / 2
    width = len(lons) * UPSAMPLE
    y_n, y_s = merc(north), merc(south)
    height = int(round((y_n - y_s) / np.radians(dlon / UPSAMPLE)))
    y = y_n - (np.arange(height) + 0.5) * (y_n - y_s) / height
    lat = np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)
    lon = west + (np.arange(width) + 0.5) * (east - west) / width
    return (float(lats[0]) - lat) / dlat, (lon - float(lons[0])) / dlon, (west, east, south, north)


def sample(field, rows, cols, order):
    out = np.empty((len(rows), len(cols)), dtype=np.float32)
    for a in range(0, len(rows), 256):
        rr, cc = np.meshgrid(rows[a:a + 256], cols, indexing="ij")
        out[a:a + len(rr)] = ndimage.map_coordinates(field, [rr, cc], order=order, mode="nearest")
    return out


def render(doy_ext, out_ext, lats, lons):
    rows, cols, (west, east, south, north) = picture_grid(lats, lons)
    order = 1 if SMOOTH else 0
    cat = np.where(doy_ext > 0, 1, np.where(doy_ext == -1, 2, 0)).astype(np.float32)
    bloom = doy_ext > 0
    field = (nearest_fill(doy_ext.astype(np.float32), bloom)[0] if bloom.any()
             else np.zeros(doy_ext.shape, dtype=np.float32))
    cat_px = sample(cat, rows, cols, 0).astype(np.uint8)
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
    rgba = np.zeros(doy.shape + (4,), dtype=np.uint8)
    b = doy > 0
    rgba[b, :3] = doy_to_rgb(doy[b]).round().astype(np.uint8)
    rgba[b, 3] = 255
    rgba[doy == -1] = NO_BLOOM_RGBA
    return rgba


# %% ---------- 1. The model and the season ----------
P_FILE = DATA / "params_final.json"
if not P_FILE.exists():
    P_FILE = DATA / "params_rehearsal.json"
P = json.loads(P_FILE.read_text(encoding="utf-8"))
MODEL, JAN1 = P["model"], int(P["jan1"])
NS = n_shared(MODEL)
params = np.asarray(P["params"], dtype=float)
SHARED, F_SRC = params[:NS], params[NS:]
if MAP_SOURCE == "mean":
    use = [i for i, s in enumerate(P["sources"]) if not any(w in s for w in MAP_EXCLUDE)]
    F_MAP = float(F_SRC[use].mean())
else:
    F_MAP = float(F_SRC[P["sources"].index(MAP_SOURCE)])
MODEL_ERROR = P.get("forecast_error_days") or P.get("cv", {}).get(MODEL, {}).get("spring_RMSE", 3.0)
SIGMA = float(MODEL_ERROR) if ADD_MODEL_ERROR else 0.0
print(f"Model error for the ranges: {SIGMA:.2f} d (from {P_FILE.name})")


today = date.fromisoformat(PRETEND_TODAY) if PRETEND_TODAY else date.today()
if FORECAST_SEASON is None and 7 <= today.month <= 9:
    raise SystemExit("Between seasons (July-September): the next season starts on 1 October~")
SEASON = FORECAST_SEASON or (today.year + 1 if today.month >= 10 else today.year)
print(f"Forecast for season {SEASON}, issued {today:%d %b %Y}"
      + ("  (PRETEND date - for testing)" if PRETEND_TODAY else ""))
print(f"Model: {MODEL} ({P['description']}) from {P_FILE.name} - {P['status']}")
print(f"Forcing requirement F* = {F_MAP:.1f} | model error added to the range: ±{SIGMA:.1f} d (1σ)")


# %% ---------- 2. The trusted zone (temperatures only - no bloom dates are loaded) ----------
d = np.load(DATA / "training.npz")
cells = pd.read_csv(DATA / "site_cells.csv", dtype={"site_id": str}).set_index("site_id")
trn = pd.DataFrame({"site": d["obs_site"], "season": d["obs_year"],
                    "country": d["obs_country"], "col": d["obs_col"]})
trn = trn.join(cells[["cell_lat", "cell_lon"]], on="site")
trn["split"] = assign_splits(trn["cell_lat"], trn["cell_lon"], trn["season"], trn["country"])
cols_tr = np.unique(trn.loc[trn["split"].eq("train"), "col"].to_numpy())
w_tr, s_tr = climate_features(d["T"][:, cols_tr])
ENV = {
    "winter": [float(np.percentile(w_tr, 1) - ENVELOPE_MARGIN),
               float(np.percentile(w_tr, 99) + ENVELOPE_MARGIN)],
    "spring": [float(np.percentile(s_tr, 1) - ENVELOPE_MARGIN),
               float(np.percentile(s_tr, 99) + ENVELOPE_MARGIN)],
}
del d


# %% ---------- 3. The weather observed so far ----------
have, complete_ym = file_index()
dates = season_dates(SEASON)
loaded = load_dates(dates[dates < pd.Timestamp(today)], have)
k, last_obs, known_vals = 0, None, None
if loaded is not None:
    vals, found, _, _ = loaded
    n = min(len(found), SEASON_LEN)
    same = found.values[:n] == dates.values[:n]
    k = int(n if same.all() else np.argmin(same))
    if k < len(found):
        if k:
            print(f"  ⚠ a gap in the observed days - only 1 Oct -> {dates[k - 1]:%d %b %Y} is used")
        else:
            print("  ⚠ observations don't start on 1 Oct")
    if k:
        known_vals, last_obs = vals[:k], dates[k - 1]
    del vals
if k:
    print(f"Observed weather: 1 Oct {SEASON - 1} -> {last_obs:%d %b %Y} ({k} days)")
else:
    print("Observed weather: none yet - the forecast is purely the spread of past springs")


# %% ---------- 4. Possible futures: each past spring, warmed to today, one at a time ----------
seasons_on_disk = {y + 1 if m >= 10 else y for (y, m) in complete_ym}
complete = sorted(s for s in seasons_on_disk
                  if s != SEASON and all(ym in complete_ym for ym in season_months(s)))
analogs = complete[-N_ANALOGS:]
if not analogs:
    raise SystemExit("✋ No complete past season on disk - let Step 2 run a bit longer~")
print(f"Possible futures: {len(analogs)} past springs ({', '.join(map(str, analogs))})")

land = lats = lons = T_known = None
members, used, spring_means = [], [], []
w_sum = s_sum = 0.0
for a in analogs:
    r = load_dates(season_dates(a), have)
    if r is None or len(r[1]) != SEASON_LEN:
        print(f"  ⚠ {a}: incomplete after all - skipped")
        continue
    vals_a, _, la, lo = r
    if land is None:
        lats, lons = la, lo
        land = np.isfinite(vals_a).all(axis=0)          # ERA5-Land is empty over the sea
        if k:
            if known_vals.shape[1:] != land.shape:
                raise SystemExit("✋ This season's files use a different grid than Step 2's - "
                                 "check that AREA is identical in Steps 2 and 6a.")
            T_known = known_vals[:, land]
            known_vals = None
    elif vals_a.shape[1:] != land.shape:
        print(f"  ⚠ {a}: different grid - skipped")
        continue

    T = vals_a[:, land]                                  # (273 days, land cells) for this spring
    del vals_a
    spring_means.append(float(T[FEB_MAY].mean(dtype=np.float64)))  # Feb-May as it really was
    shift = WARMING_PER_DECADE / 10 * (SEASON - a)       # warm this past spring to today
    T[k:] += shift                                       # only the borrowed days change
    if k:
        T[:k] = T_known                                  # observed days replace the analog's
    members.append(predict_land(T))
    w, s = climate_features(T)
    w_sum, s_sum = w_sum + w, s_sum + s
    used.append(a)
    print(f"  ✿ {a}'s spring done (warmed by {shift:+.2f} °C)", flush=True)
    del T

if not members:
    raise SystemExit("✋ None of the past seasons could be loaded.")

# Your own data: how fast have Feb-May temperatures risen across these springs?
if len(used) >= 5:
    x, y = np.array(used, dtype=float), np.array(spring_means)
    slope, icpt = np.polyfit(x, y, 1)
    resid = y - (slope * x + icpt)
    se = np.sqrt(resid @ resid / (len(x) - 2) / ((x - x.mean()) @ (x - x.mean())))
    print(f"Feb-May warming in your data: {10 * slope:+.2f} ± {10 * se:.2f} °C per decade "
          f"({len(used)} springs, whole map) | setting used: {WARMING_PER_DECADE:+.2f}")
    if len(used) < 20:
        print("  (too few springs to trust this yet - keep the setting until ~20 springs)")


# %% ---------- 5. Combine: most likely date + likely range ----------
M = np.stack(members)                                    # (members, land cells)
n_m = len(M)
S = np.sort(np.where(M < 0, 999, M), axis=0).astype(float)


def pick(q):
    return S[int(round(q * (n_m - 1)))]


p10, p50, p90 = pick(0.1), pick(0.5), pick(0.9)
bloom = p50 < 900
spread = Z90 * SIGMA
lo_l = np.where(bloom, np.maximum(1, np.round(p50 - np.hypot(p50 - p10, spread))), 0)
hi_l = np.where(bloom, np.where(p90 < 900, np.round(p50 + np.hypot(p90 - p50, spread)), -1), 0)
p50_l = np.where(bloom, p50, -1)
done_l = bloom & (p50 <= k - JAN1)                       # bloomed within the observed days

w_mean, s_mean = w_sum / len(used), s_sum / len(used)
inside = ((w_mean >= ENV["winter"][0]) & (w_mean <= ENV["winter"][1])
          & (s_mean >= ENV["spring"][0]) & (s_mean <= ENV["spring"][1]))


def to_grid(values, dtype=np.int16):
    g = np.zeros(land.shape, dtype=dtype)
    g[land] = values
    return g


p50_g, lo_g, hi_g = (to_grid(x.astype(np.int16)) for x in (p50_l, lo_l, hi_l))
done_g, out_g = to_grid(done_l, bool), to_grid(~inside, bool)

# Reach a few cells out to sea - the web page draws the real shoreline on top
dist, idx = ndimage.distance_transform_edt(~land, return_indices=True)
coast = dist <= COAST_CELLS


def ext(g):
    return np.where(coast, g[idx[0], idx[1]], 0).astype(g.dtype)


p50_e, lo_e, hi_e, done_e, out_e = (ext(g) for g in (p50_g, lo_g, hi_g, done_g, out_g))


# %% ---------- 6. Save pictures + data for the web page ----------
print("Rendering pictures...", flush=True)
rgba, veil, coords = render(p50_e, out_e, lats, lons)
Image.fromarray(rgba).save(OUT / f"fc_bloom_{SEASON}.png", optimize=True)
Image.fromarray(veil).save(OUT / f"fc_veil_{SEASON}.png", optimize=True)

dlat, dlon = float(lats[1] - lats[0]), float(lons[1] - lons[0])
issued = today.isoformat()
last_iso = last_obs.date().isoformat() if last_obs is not None else None
info = {
    "season": int(SEASON), "kind": "forecast", "issued": issued, "last_obs": last_iso,
    "n_members": n_m, "analogs": used, "model": MODEL, "status": P["status"],
    "sigma_days": round(SIGMA, 1), "map_source": MAP_SOURCE,
    "warming_per_decade": WARMING_PER_DECADE,
    "lat0": float(lats[0]), "lon0": float(lons[0]), "dlat": dlat, "dlon": dlon,
    "nlat": len(lats), "nlon": len(lons), "coordinates": coords,
    "doy": p50_e.ravel().tolist(), "lo": lo_e.ravel().tolist(), "hi": hi_e.ravel().tolist(),
    "out": (out_e.ravel().astype(np.uint8) + 48).tobytes().decode("ascii"),
    "done": (done_e.ravel().astype(np.uint8) + 48).tobytes().decode("ascii"),
}
with open(OUT / f"fc_{SEASON}.json", "w", encoding="utf-8") as f:
    json.dump(info, f, separators=(",", ":"))
with open(OUT / "forecast.json", "w", encoding="utf-8") as f:
    json.dump({"season": int(SEASON), "file": f"fc_{SEASON}.json", "issued": issued,
               "last_obs": last_iso, "n_members": n_m,
               "updated": datetime.now().isoformat(timespec="minutes")}, f, indent=2)


# %% ---------- 7. Summary ----------
trusted = inside & (M > 0).all(axis=0)
print(f"\n=== Possible futures (median date in the trusted zone, {trusted.sum():,} cells) ===")
for i, a in enumerate(used):
    v = M[i][trusted]
    if len(v):
        print(f"  if spring {SEASON} behaves like {a}: around {fmt(SEASON, np.median(v))}")
    else:
        print(f"  like {a}: -")

tz = bloom & inside & (hi_l > 0)
if tz.any():
    print(f"\nTrusted zone: most likely {fmt(SEASON, np.median(p50_l[tz]))}, "
          f"median width of the likely range {np.median(hi_l[tz] - lo_l[tz]):.0f} days")

print("\n=== Cities ===")
for name, (la_c, lo_c) in CITIES.items():
    i, j = int(round((la_c - lats[0]) / dlat)), int(round((lo_c - lons[0]) / dlon))
    if not (0 <= i < len(lats) and 0 <= j < len(lons)) or p50_e[i, j] == 0:
        print(f"  {name:<10} (no land cell)")
        continue
    v, a, b = int(p50_e[i, j]), int(lo_e[i, j]), int(hi_e[i, j])
    if v == -1:
        txt = "no flowering before July"
    elif done_e[i, j]:
        txt = f"probably flowered already (around {fmt(SEASON, v)})"
    else:
        end_txt = fmt(SEASON, b) if b > 0 else "July or later"
        txt = f"around {fmt(SEASON, v)} (likely {fmt(SEASON, a)} - {end_txt})"
    print(f"  {name:<10} {txt}" + ("   (outside trusted zone)" if out_e[i, j] else ""))

if not MODELS[MODEL]["has_chill"] and k <= int(SHARED[0]):
    start = pd.Timestamp(SEASON - 1, 10, 1) + pd.Timedelta(days=int(SHARED[0]))
    print(f"\n💡 The {MODEL} model starts counting warmth around {start:%d %b %Y}. Until then,")
    print("   the observed weather doesn't change the forecast - the map shows the spread of")
    print("   past springs. It becomes a real forecast from that date on~")

# Quick-look image: most likely date + how wide the range is
west, north = coords[0]
east, south = coords[2]
extent = [west, east, south, north]
veil_n = np.zeros(land.shape + (4,), dtype=np.uint8)
veil_n[out_g] = (245, 245, 245, VEIL_ALPHA)
width = np.where((p50_g > 0) & (hi_g > 0), hi_g - lo_g, np.nan).astype(float)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 7))
for ax in (ax1, ax2):
    ax.set_facecolor("#eef3f8")
    ax.set_aspect(1 / np.cos(np.radians(52)))
ax1.imshow(colorize_native(p50_g), extent=extent, interpolation="nearest")
ax1.imshow(veil_n, extent=extent, interpolation="nearest")
sm = plt.cm.ScalarMappable(cmap=PREVIEW_CMAP, norm=plt.Normalize(DOY_MIN, DOY_MAX))
sm.set_array([])
cb = fig.colorbar(sm, ax=ax1, shrink=0.7)
ticks = [t for t in TICKS if DOY_MIN <= t[0] <= DOY_MAX]
cb.set_ticks([t for t, _ in ticks])
cb.set_ticklabels([label for _, label in ticks])
ax1.set_title(f"Most likely first flowers - {SEASON} forecast")
im = ax2.imshow(width, extent=extent, cmap="Purples", interpolation="nearest")
fig.colorbar(im, ax=ax2, shrink=0.7, label="days between likely earliest and latest")
ax2.set_title("How uncertain? (width of the likely range)")
fig.savefig(DATA / f"step6_preview_{SEASON}.png", dpi=110, bbox_inches="tight")
plt.close(fig)

print(f"\n✿ Forecast saved in {OUT} + data/step6_preview_{SEASON}.png")
print("View it:  python -m http.server 8000 --directory site  ->  http://localhost:8000 (Ctrl+F5)")
