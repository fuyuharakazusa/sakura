"""
Step 4 (final) - open the sealed reserve ONCE, then refit on everything 🌸

Follows PREREGISTRATION.md, which was committed before this script ran.

  0. Checks, before anything reserved is touched:
     - this script, PREREGISTRATION.md and the code it relies on are committed and pushed
     - the three frozen files match the SHA-256 table in PREREGISTRATION.md
     - the reserve hasn't been opened before (data/reserve_opened.json)
     - the training data reproduce rehearsal v3 exactly: 25,417 observations, the same
       source weights, and fsd's fitted weighted RMSE from params_rehearsal.json
  1. dts shadow, part 1: dts fitted on the training springs with the rehearsal's
     settings (about 45 min). The reserve is still sealed.
  2. THE OPENING (a few seconds): fsd from params_rehearsal.json, unchanged, and the dts
     fit from part 1 predict every reserved observation. All scores are computed first,
     then printed and saved together.
  3. Refits on all DWD and Wenden data (all springs, all places; Switzerland stays out):
     fsd -> data/params_final.json       (used by Steps 5 and 6b)
     dts -> data/params_dts_shadow.json  (private shadow forecast, not on the website)

How reserved observations are predicted:
  - DWD and Wenden rows use their own source's F*.
  - Swiss rows use the map's threshold: the unweighted mean F* of the first-flower
    sources (full flowering excluded), as in Steps 5 and 6b.
Baselines, from training springs only:
  - the observation's own site and source: its average date in the training springs
  - no such history: the mean of the 5 nearest training stations' average dates
    (same source for DWD and Wenden; for Switzerland, DWD first-flower stations with
    all their sources pooled)
Cell-level error (for the forecast ranges): residuals on new_season, first-flower
sources only, averaged per grid cell and season for cells with 3+ trees, then RMSE.

Run from the project folder:
  python forecast/step4_final.py --check           checks + smoke test on training rows only
  python forecast/step4_final.py                   the real thing, exactly once
  python forecast/step4_final.py --finish-opening  only if the opening crashed before printing
  python forecast/step4_final.py --refit-only      only if part 3 crashed after the opening
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "forecast"))
from logkit import tee_output  # noqa: E402
from model import MODELS, bloom_doy, cumulative_forcing, n_shared, start_index  # noqa: E402
from splits import assign_splits  # noqa: E402

ap = argparse.ArgumentParser(description="Open the sealed reserve once, then refit on everything.")
flags = ap.add_mutually_exclusive_group()
flags.add_argument("--check", action="store_true", help="checks and a smoke test only; opens nothing")
flags.add_argument("--finish-opening", action="store_true", help="the opening crashed before printing")
flags.add_argument("--refit-only", action="store_true", help="part 3 crashed after the opening")
args = ap.parse_args()
MODE = ("check" if args.check else "finish" if args.finish_opening
        else "refit" if args.refit_only else "open")
tee_output(DATA / "logs" / f"step4_final_{MODE}.txt")

# ---- Copied from step4_rehearsal.py (v3). They must stay identical. ----
SITE_SHRINK = 2.0
SOURCE_SHARE = {"wenden": 0.15}
MAX_WEIGHT = 30.0
DE_SETTINGS = dict(popsize=10, maxiter=150, tol=1e-3, seed=42, polish=False)

# ---- Fixed in PREREGISTRATION.md ----
EXPECTED_TRAIN = 25_417
MAP_EXCLUDE = ("full",)          # same as Steps 5 and 6b
N_NEAREST = 5
FAR_KM = 25.0
CELL_MIN_TREES = 3
SWISS_BANDS = ([-np.inf, 600, 1000, np.inf], ["below 600 m", "600-1000 m", "1000 m and above"])
SPLITS = ["new_season", "new_place", "new_both", "new_country"]
MODEL_ROWS = ["baseline", "fsd", "fsd+site", "dts", "dts+site"]
METRICS = ["n", "RMSE", "MAE", "bias", "SD", "spring_RMSE"]

P_REHEARSAL = DATA / "params_rehearsal.json"
FROZEN = {"params_rehearsal.json": P_REHEARSAL,
          "training.npz": DATA / "training.npz",
          "bloom_obs.csv": DATA / "bloom_obs.csv"}
MARKER = DATA / "reserve_opened.json"
DTS_TRAIN = DATA / "params_dts_train.json"
SCORES = DATA / "reserve_scores.json"
PREDICTIONS = DATA / "reserve_predictions.csv"
REPORT = DATA / "logs" / "reserve_opening.txt"
FINAL = {"fsd": DATA / "params_final.json", "dts": DATA / "params_dts_shadow.json"}
MUST_BE_COMMITTED = ["PREREGISTRATION.md", "forecast/step4_final.py", "forecast/model.py",
                     "forecast/splits.py", "forecast/step5_hindcast_maps.py",
                     "forecast/step6b_forecast.py"]


# %% ---------- Small helpers ----------
def stop(msg):
    sys.exit(f"✋ {msg}\n   Nothing reserved was touched by this run. Send this message to onee-san~")


def git(*a):
    try:
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        stop("Python can't find git. Run this from the VS Code terminal where git works.")
    if r.returncode:
        stop(f"git {' '.join(a)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def to_json(obj, path):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item")
                               else str(o)), encoding="utf-8")


def xyz(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


# %% ---------- 0. Checks ----------
print(f"=== 0. Checks ({MODE} mode) ===")
dirty = git("status", "--porcelain", "--", *MUST_BE_COMMITTED)
if dirty:
    stop("Commit and push these first, so the exact code and promise are on GitHub:\n" + dirty)
if git("rev-list", "--count", "origin/main..HEAD") != "0":
    stop("Your newest commits aren't on GitHub yet: git pull --no-edit, then git push.")
HEAD = git("rev-parse", "--short", "HEAD")
PREREG = git("log", "-1", "--format=%h (%ci)", "--", "PREREGISTRATION.md")
print(f"  ok: committed and pushed (code {HEAD}, PREREGISTRATION.md {PREREG})")

promised = {n: h.lower() for n, h in re.findall(
    r"\|\s*([\w.]+)\s*\|\s*`([0-9a-fA-F]{64})`",
    (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8"))}
for name, path in FROZEN.items():
    if name not in promised:
        stop(f"No SHA-256 for {name} in PREREGISTRATION.md's table.")
    if sha256(path) != promised[name]:
        stop(f"{name} no longer matches its pre-registered SHA-256. Don't fix anything by hand.")
print("  ok: the three frozen files match the SHA-256 table in PREREGISTRATION.md")

state = json.loads(MARKER.read_text(encoding="utf-8"))["status"] if MARKER.exists() else None
if state != {"check": None, "open": None, "finish": "opening", "refit": "opened"}[MODE]:
    stop({None: "The reserve hasn't been opened yet: run without flags (or with --check).",
          "opening": "The opening started but never finished: use --finish-opening.",
          "opened": "The reserve was already opened, exactly once. Only --refit-only is possible."}
         [state])
print(f"  ok: reserve state is '{state or 'sealed'}'")

# ---- Load everything, the way Step 4 did ----
P = json.loads(P_REHEARSAL.read_text(encoding="utf-8"))
EXCLUDE = list(P.get("excluded_seasons", []))
with np.load(DATA / "training.npz") as d:
    JAN1 = int(d["jan1"])
    T_ALL = d["T"]
    obs = pd.DataFrame({
        "site": d["obs_site"], "season": d["obs_year"], "source": d["obs_source"],
        "country": d["obs_country"], "alt": d["obs_alt"], "lat": d["obs_lat"],
        "lon": d["obs_lon"], "col": d["obs_col"], "y": d["y"]})
cells = pd.read_csv(DATA / "site_cells.csv", dtype={"site_id": str}).set_index("site_id")
obs = obs.join(cells[["cell_lat", "cell_lon"]], on="site")
if obs["cell_lat"].isna().any():
    stop("training.npz and site_cells.csv are out of sync.")
obs["split"] = assign_splits(obs["cell_lat"], obs["cell_lon"], obs["season"], obs["country"])
obs["key"] = obs["site"] + "|" + obs["source"]

Y = obs["y"].to_numpy(float)
SEASON = obs["season"].to_numpy()
SPLIT = np.asarray(obs["split"])
KEY = obs["key"]
SRC = obs["source"].to_numpy()
FIRST = ~np.array([any(w in s for w in MAP_EXCLUDE) for s in SRC])
TRAIN = (SPLIT == "train") & ~np.isin(SEASON, EXCLUDE)
RESERVE = np.isin(SPLIT, SPLITS)
NEW_SEASON = SPLIT == "new_season"
SWISS = SPLIT == "new_country"

SOURCES = sorted(obs.loc[TRAIN, "source"].unique())
if SOURCES != list(P["sources"]):
    stop(f"Training sources {SOURCES} differ from the rehearsal's {P['sources']}.")
SRC_IDX = obs["source"].map({s: i for i, s in enumerate(SOURCES)}).fillna(-1).astype(int).to_numpy()


# %% ---------- Model helpers (as in step4_rehearsal.py) ----------
def source_weights(rows):
    """The rehearsal's weighting rule, applied to the given rows (counts only, no dates)."""
    rows = np.asarray(rows, bool)
    w = np.where(rows, 1.0, 0.0)
    groups = {p: rows & obs["source"].str.contains(p, regex=False).to_numpy() for p in SOURCE_SHARE}
    groups = {p: m for p, m in groups.items() if m.any()}
    in_group = (np.any(np.stack(list(groups.values())), axis=0) if groups
                else np.zeros(len(obs), dtype=bool))
    n_rest = int((rows & ~in_group).sum())
    total_share = sum(SOURCE_SHARE[p] for p in groups)
    for p, m in groups.items():
        w[m] = min(MAX_WEIGHT, SOURCE_SHARE[p] * n_rest / ((1 - total_share) * m.sum()))
    return w


def show_weights(rows, w):
    for s in SOURCES:
        m = rows & (SRC == s)
        print(f"  {s:<18} {m.sum():>6,} obs x {w[m][0]:>5.1f} = "
              f"{100 * w[m].sum() / w[rows].sum():5.1f}% of the fit")


def prepare(rows, w):
    rows = np.asarray(rows, bool)
    cols, inv = np.unique(obs["col"].to_numpy()[rows], return_inverse=True)
    return {"T": T_ALL[:, cols], "inv": inv, "src": SRC_IDX[rows], "y": Y[rows], "w": w[rows]}


def predict(params, model, data):              # identical to step4_rehearsal.py
    k = n_shared(model)
    cum = cumulative_forcing(data["T"], model, params[:k])
    F = np.asarray(params[k:])[data["src"]]
    return bloom_doy(cum[:, data["inv"]], F, JAN1)


def rmse(params, model, data):                 # identical to step4_rehearsal.py
    e = predict(params, model, data) - data["y"]
    return float(np.sqrt(np.average(e ** 2, weights=data["w"])))


def bounds_for(model):
    return MODELS[model]["shared_bounds"] + [MODELS[model]["F_bounds"]] * len(SOURCES)


def names_for(model):
    return MODELS[model]["param_names"] + [f"F* {s}" for s in SOURCES]


def fit(model, rows, w):
    t0 = time.perf_counter()
    res = differential_evolution(rmse, bounds_for(model), args=(model, prepare(rows, w)),
                                 **DE_SETTINGS)
    return res, (time.perf_counter() - t0) / 60


def site_offsets(resid, keys):                 # identical to step4_rehearsal.py
    g = pd.Series(np.asarray(resid)).groupby(np.asarray(keys))
    return g.sum() / (g.size() + SITE_SHRINK)


def f_map(params, model):
    """The map's threshold: unweighted mean F* of the first-flower sources (as Steps 5 and 6b)."""
    k = n_shared(model)
    return float(np.mean([f for s, f in zip(SOURCES, params[k:])
                          if not any(w in s for w in MAP_EXCLUDE)]))


def predict_rows(params, model, rows):
    """Any rows: their own source's F*, or the map's threshold for unseen sources (Switzerland)."""
    rows = np.asarray(rows, bool)
    params = np.asarray(params, float)
    k = n_shared(model)
    cols, inv = np.unique(obs["col"].to_numpy()[rows], return_inverse=True)
    cum = cumulative_forcing(T_ALL[:, cols], model, params[:k])
    F = np.append(params[k:], f_map(params, model))[SRC_IDX[rows]]   # index -1 = map threshold
    return bloom_doy(cum[:, inv], F, JAN1)


# ---- The exact-reproduction check ----
if TRAIN.sum() != EXPECTED_TRAIN:
    stop(f"{TRAIN.sum():,} training observations instead of {EXPECTED_TRAIN:,}.")
W_TRAIN = source_weights(TRAIN)
for s, w_old in P["source_weights"].items():
    if abs(W_TRAIN[TRAIN & (SRC == s)][0] - w_old) > 1e-9:
        stop(f"The weight for {s} differs from the rehearsal.")
if P.get("source_share") != SOURCE_SHARE or P["model"] != "fsd":
    stop("params_rehearsal.json doesn't match the pre-registered settings (fsd, Wenden 15%).")
P_FSD = np.asarray(P["params"], float)
again = rmse(P_FSD, "fsd", prepare(TRAIN, W_TRAIN))
if abs(again - P["fit_wrmse"]) > 1e-6:
    stop(f"fsd's weighted RMSE on the training data is {again:.6f} d, "
         f"but the rehearsal saved {P['fit_wrmse']:.6f} d.")
print(f"  ok: training data reproduce rehearsal v3 exactly ({TRAIN.sum():,} observations, "
      f"weighted RMSE {again:.6f} d)")
print(f"  reserved observations waiting: {RESERVE.sum():,} (not looked at)")


# %% ---------- Opening helpers (baseline, distances, scores) ----------
train_df = obs[TRAIN]
KEY_TAB = train_df.groupby("key").agg(y=("y", "mean"), lat=("lat", "first"),
                                     lon=("lon", "first"), source=("source", "first"))
SITE_TAB = train_df[FIRST[TRAIN]].groupby("site").agg(y=("y", "mean"), lat=("lat", "first"),
                                                     lon=("lon", "first"))
ALL_SITES = train_df.groupby("site")[["lat", "lon"]].first()


def nearest_mean(lat, lon, pool):
    k = min(N_NEAREST, len(pool))
    _, idx = cKDTree(xyz(pool["lat"], pool["lon"])).query(xyz(lat, lon), k=list(range(1, k + 1)))
    return pool["y"].to_numpy()[idx].mean(axis=1)

def baseline_for(rows, force_nearest=False):
    """Own site-and-source history in the training springs, else the 5 nearest stations.
    force_nearest=True is only for --check: it runs the nearest-station branch on training rows."""
    rows = np.asarray(rows, bool)
    base = KEY[rows].map(KEY_TAB["y"]).to_numpy(dtype=float, copy=True)   # copy: newer pandas hands out read-only arrays
    need = np.isnan(base) | force_nearest
    src, lat, lon = SRC[rows], obs["lat"].to_numpy()[rows], obs["lon"].to_numpy()[rows]
    for s in np.unique(src[need]):
        m = need & (src == s)
        pool = KEY_TAB[KEY_TAB["source"] == s] if s in SOURCES else SITE_TAB
        base[m] = nearest_mean(lat[m], lon[m], pool)
    return base, need



def km_to_training(rows):
    rows = np.asarray(rows, bool)
    chord, _ = cKDTree(xyz(ALL_SITES["lat"], ALL_SITES["lon"])).query(
        xyz(obs["lat"].to_numpy()[rows], obs["lon"].to_numpy()[rows]))
    return 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))


def score(pred, rows):
    rows = np.asarray(rows, bool) & ~np.isnan(pred)
    if not rows.any():
        return None
    e = pred[rows] - Y[rows]
    spring = pd.Series(e).groupby(SEASON[rows]).mean()
    return {"n": int(rows.sum()), "sites": int(obs.loc[rows, "site"].nunique()),
            "seasons": int(spring.size), "RMSE": rms(e), "MAE": float(np.mean(np.abs(e))),
            "bias": float(e.mean()), "SD": float(e.std()), "spring_RMSE": rms(spring)}


def table(pred, rows):
    out = {n: s for n in MODEL_ROWS if n in pred and (s := score(pred[n], rows)) is not None}
    return pd.DataFrame.from_dict(out, orient="index")


def cell_error(p, rows):
    m = np.asarray(rows, bool) & FIRST & ~np.isnan(p)
    df = pd.DataFrame({"lat": obs["cell_lat"].to_numpy()[m], "lon": obs["cell_lon"].to_numpy()[m],
                       "season": SEASON[m], "e": (p - Y)[m]})
    g = df.groupby(["lat", "lon", "season"])["e"]
    mean, size = g.mean(), g.size()
    big = mean[size >= CELL_MIN_TREES]
    return {"cell_RMSE": rms(big), "cell_years": int(big.size),
            "cell_RMSE_any_size": rms(mean), "cell_years_any_size": int(mean.size)}


# %% ---------- Check mode: smoke test on training rows only ----------
if MODE == "check":
    some = TRAIN & (SEASON == SEASON[TRAIN].max())
    pred = {"fsd": np.full(len(obs), np.nan), "baseline": np.full(len(obs), np.nan)}
    pred["fsd"][some] = predict_rows(P_FSD, "fsd", some)
    pred["baseline"][some], _ = baseline_for(some)
    predict_rows(np.array([np.mean(b) for b in bounds_for("dts")]), "dts", some)
    lat3, lon3 = obs["lat"].to_numpy()[some][:3], obs["lon"].to_numpy()[some][:3]
    nearest_mean(lat3, lon3, SITE_TAB)
    nearest_mean(lat3, lon3, KEY_TAB[KEY_TAB["source"] == SOURCES[0]])
    km_to_training(some)
    site_offsets(pred["fsd"][some] - Y[some], KEY[some].to_numpy())
    cell_error(pred["fsd"], some)
    t = table(pred, some)
    print(f"  ok: smoke test on {some.sum():,} training rows of {SEASON[TRAIN].max()} "
          f"(in-sample fsd RMSE {t.loc['fsd', 'RMSE']:.2f} d)")
    print("\n✿ All checks passed. Nothing was opened. When ready: python forecast/step4_final.py")
    sys.exit(0)


# %% ---------- 1. dts shadow on the training springs (still sealed) ----------
P_DTS = (np.asarray(json.loads(DTS_TRAIN.read_text(encoding="utf-8"))["params"], float)
         if DTS_TRAIN.exists() else None)
if MODE in ("open", "finish"):
    print("\n=== 1. dts shadow, part 1: fit on the training springs (reserve still sealed) ===")
    if P_DTS is not None:
        print(f"  reusing {DTS_TRAIN.name} (fitted on training springs only, before the opening)")
    else:
        print(f"  ⟳ fitting dts on {TRAIN.sum():,} training observations (about 45 min)...",
              flush=True)
        res, minutes = fit("dts", TRAIN, W_TRAIN)
        P_DTS = res.x
        to_json({"status": "dts on the training springs (rehearsal settings), before the opening",
                 "model": "dts", "n_shared": n_shared("dts"), "param_names": names_for("dts"),
                 "params": res.x.tolist(), "sources": SOURCES, "jan1": JAN1,
                 "fit_wrmse": res.fun}, DTS_TRAIN)
        print(f"  ✿ done in {minutes:.1f} min, weighted RMSE {res.fun:.2f} d (in-sample)")


# %% ---------- 2. THE OPENING ----------
if MODE in ("open", "finish"):
    print("\n=== 2. THE OPENING ===")
    started = (json.loads(MARKER.read_text(encoding="utf-8"))["started"] if MODE == "finish"
               else datetime.now().isoformat(timespec="seconds"))
    to_json({"status": "opening", "started": started, "code_commit": HEAD,
             "preregistration_commit": PREREG}, MARKER)

    # -- Everything is computed first. Nothing is shown until all of it has succeeded. --
    pred = {n: np.full(len(obs), np.nan) for n in MODEL_ROWS}
    base, fallback = baseline_for(RESERVE)
    pred["baseline"][RESERVE] = base
    for m, p_m in (("fsd", P_FSD), ("dts", P_DTS)):
        pred[m][RESERVE] = predict_rows(p_m, m, RESERVE)
        offs = site_offsets(predict_rows(p_m, m, TRAIN) - Y[TRAIN], KEY[TRAIN].to_numpy())
        pred[f"{m}+site"][NEW_SEASON] = (pred[m][NEW_SEASON]
                                         - KEY[NEW_SEASON].map(offs).fillna(0).to_numpy())
    dist = np.full(len(obs), np.nan)
    dist[SWISS] = km_to_training(SWISS)
    band = pd.cut(obs["alt"], SWISS_BANDS[0], right=False, labels=SWISS_BANDS[1]).to_numpy()

    tables = {s: table(pred, SPLIT == s) for s in SPLITS}
    for lab in SWISS_BANDS[1]:
        tables[f"Switzerland, {lab}"] = table(pred, SWISS & (band == lab))
    tables[f"Switzerland, over {FAR_KM:.0f} km from any training station"] = \
        table(pred, SWISS & (dist > FAR_KM))
    cell = {m: cell_error(pred[m], NEW_SEASON) for m in ("fsd", "dts")}
    fb = pd.Series(SPLIT[RESERVE][fallback]).value_counts().to_dict()

    rep = []
    add = rep.append
    add("🌸 THE SEALED RESERVE, opened once")
    add(f"Opened: {started} | code commit {HEAD} | PREREGISTRATION.md commit {PREREG}")
    if MODE == "finish":
        add("Note: the first attempt crashed before any score was shown and was completed with "
            "--finish-opening (all scores are deterministic).")
    add("Headline model: fsd from params_rehearsal.json, unchanged. dts = shadow, secondary.")
    add("Errors in days | bias > 0 = predicted too late | SD = RMSE with the mean bias removed")
    add("fsd+site and dts+site exist on new_season only (only known sites have a personality).")
    for name, tab in tables.items():
        add("")
        if tab.empty:
            add(f"--- {name}: no observations ---")
            continue
        r = tab.iloc[0]
        add(f"--- {name}: {int(r['n']):,} observations, {int(r['sites']):,} sites, "
            f"{int(r['seasons'])} seasons ---")
        add(tab[METRICS].round(2).to_string())
        if {"baseline", "fsd"} <= set(tab.index):
            gain = tab.loc["baseline", "RMSE"] - tab.loc["fsd", "RMSE"]
            add(f"  fsd vs. baseline: {gain:+.2f} d RMSE (+ = fsd better)")
    add("")
    add(f"--- Cell-level error (new_season, first flowers, cells with {CELL_MIN_TREES}+ trees "
        "in a season) ---")
    for m, c in cell.items():
        add(f"  {m}: {c['cell_RMSE']:.2f} d over {c['cell_years']:,} cell-years "
            f"(all cells: {c['cell_RMSE_any_size']:.2f} d over {c['cell_years_any_size']:,})")
    add(f"  -> forecast ranges will use {cell['fsd']['cell_RMSE']:.2f} d instead of "
        f"spring_RMSE {P['cv']['fsd']['spring_RMSE']:.2f} d")
    add("")
    add("Baseline used the 5 nearest training stations for: "
        + (", ".join(f"{k} {v:,}" for k, v in fb.items()) or "none"))
    add("")
    add("--- Pre-registered expectations, for comparison ---")
    add("  new_season: RMSE about 6.8 d, spring_RMSE about 3.1 d (as in cross-validation)")
    add("  new_place: fsd similar to new_season, while the baseline gets worse")
    add("  Switzerland: worse than Germany, most of all at 1000 m and above")
    text = "\n".join(rep) + "\n"

    try:
        with open(REPORT, "x", encoding="utf-8") as f:     # "x": never overwrites an opening
            f.write(text)
    except FileExistsError:
        sys.exit(f"✋ {REPORT.name} already exists. Send it to onee-san instead of re-running.")
    keep = ["site", "season", "source", "country", "split", "lat", "lon", "alt",
            "cell_lat", "cell_lon", "y"]
    out = obs.loc[RESERVE, keep].copy()
    for n in MODEL_ROWS:
        out[n] = pred[n][RESERVE]
    out["km_to_training"] = dist[RESERVE]
    out.round(3).to_csv(PREDICTIONS, index=False)
    to_json({"opened": started, "code_commit": HEAD, "preregistration_commit": PREREG,
             "tables": {k: v.round(3).to_dict(orient="index") for k, v in tables.items()},
             "cell_level": cell}, SCORES)
    to_json({"status": "opened", "started": started,
             "finished": datetime.now().isoformat(timespec="seconds"),
             "code_commit": HEAD, "preregistration_commit": PREREG}, MARKER)
    print(text)


# %% ---------- 3. Refits on all DWD and Wenden data ----------
print("\n=== 3. Refits on all DWD and Wenden data (Switzerland stays out) ===")
S = json.loads(SCORES.read_text(encoding="utf-8"))
FULL = (SPLIT != "new_country") & ~np.isin(SEASON, EXCLUDE)
if sorted(obs.loc[FULL, "source"].unique()) != SOURCES:
    sys.exit("✋ The full data has different sources than the training data. "
             "Send this to onee-san~")
W_FULL = source_weights(FULL)
print(f"{FULL.sum():,} observations, {obs.loc[FULL, 'site'].nunique():,} sites, "
      f"{len(np.unique(SEASON[FULL]))} seasons. Fit weights:")
show_weights(FULL, W_FULL)

for m in ("fsd", "dts"):
    if FINAL[m].exists():
        print(f"\n  {FINAL[m].name} already exists, skipped")
        continue
    print(f"\n  ⟳ fitting {m} on everything (fsd about 20 min, dts about 1-1.5 h)...", flush=True)
    res, minutes = fit(m, FULL, W_FULL)
    before = P_FSD if m == "fsd" else P_DTS
    if before is None:
        before = np.full(len(res.x), np.nan)
    print(f"  ✿ {m} done in {minutes:.1f} min, weighted RMSE {res.fun:.2f} d (in-sample)")
    print(f"  {'parameter':<32} {'final':>10} {'training springs only':>22}")
    for n, new, old, (lo, hi) in zip(names_for(m), res.x, before, bounds_for(m)):
        edge = "   ⚠ at the edge of its range" if min(new - lo, hi - new) < 0.02 * (hi - lo) else ""
        print(f"  {n:<32} {new:>10.2f} {old:>22.2f}{edge}")
    k = n_shared(m)
    st = start_index(T_ALL[:, np.unique(obs["col"].to_numpy()[FULL])], m, res.x[:k])
    q10, q50, q90 = (pd.Timestamp(2001, 10, 1) + pd.Timedelta(days=int(q))
                     for q in np.percentile(st, [10, 50, 90]))
    print(f"  warmth starts counting around {q50:%d %b} (10-90%: {q10:%d %b} - {q90:%d %b}); "
          f"map threshold {f_map(res.x, m):.1f}")
    to_json({
        "status": (f"final - reserve opened on {S['opened']}" if m == "fsd"
                   else "shadow (private) - not used by the website"),
        "model": m,
        "description": MODELS[m]["description"],
        "n_shared": k,
        "has_chill": MODELS[m]["has_chill"],
        "param_names": names_for(m),
        "params": res.x.tolist(),
        "sources": SOURCES,
        "source_weights": {s: float(W_FULL[FULL & (SRC == s)][0]) for s in SOURCES},
        "source_share": SOURCE_SHARE,
        "max_weight": MAX_WEIGHT,
        "jan1": JAN1,
        "train_seasons": sorted(np.unique(SEASON[FULL]).tolist()),
        "excluded_seasons": EXCLUDE,
        "fit_scope": "all DWD and Wenden observations, all springs and places; "
                     "Switzerland left out",
        "fit_wrmse": res.fun,
        "forecast_error_days": S["cell_level"][m]["cell_RMSE"],
        "reserve": {name: tab[m] for name, tab in S["tables"].items() if m in tab},
        "cv": P["cv"],
        "code_commit": HEAD,
    }, FINAL[m])
    print(f"  ✿ saved {FINAL[m].name}")

print("\n🌸 All done. Next: fill in the Results section, commit it, then Steps 5, 6a, 6b and publish.")
print("🔒 The reserve is now open. Its scores above are the headline numbers, never replaced.")
