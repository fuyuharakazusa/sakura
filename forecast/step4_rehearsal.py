"""
Step 4 (rehearsal, v3) - Fit and compare bloom models with season-by-season cross-validation

🔒 Uses ONLY the 'train' split. The reserve stays sealed until the final fit.

Compared on springs the model never saw:
  baseline      each site blooms on its average date (from the other training seasons)
  fsd           fixed start date + degree-day forcing (no chill phase)
  gdd           chill + degree-day forcing
  dts           chill + DTS forcing (the Japanese method)
  <model>+site  the same model plus each site's average error in the other training
                seasons ("tree personality"), shrunk toward zero for short records

New in v3:
- Source weights: small but valuable sources (Wenden's orchards in contrasted climates)
  get a fixed share of the fit instead of being drowned out by thousands of DWD trees
- Models are chosen by the weighted error (wRMSE), the same error they're fitted with
- Climate-change drift check: do the errors drift over the years?

Inputs:  data/training.npz, data/site_cells.csv                   (Step 3)
         forecast/splits.py, forecast/model.py (v2), forecast/logkit.py
Outputs: data/params_rehearsal.json, data/step4_cv.png
         data/logs/step4_rehearsal_v3.txt   (everything printed, errors included)

Run from the project folder:  python forecast/step4_rehearsal.py
"""

# %% ---------- Setup ----------
import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution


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
FORECAST = ROOT / "forecast"

missing = [n for n in ("logkit.py", "model.py", "splits.py") if not (FORECAST / n).exists()]
if missing:
    raise SystemExit(f"✋ Not found in {FORECAST}: {', '.join(missing)}\n"
                     "   Save them there with exactly these names (ending in .py), then re-run~")

sys.path.insert(0, str(FORECAST))
from logkit import tee_output  # noqa: E402

tee_output(DATA / "logs" / "step4_rehearsal_v3.txt")   # also catches error messages
import model as model_module  # noqa: E402

if not hasattr(model_module, "start_index"):
    raise SystemExit("✋ forecast/model.py is still the old version - replace it with model.py v2~")
from model import (MODELS, bloom_doy, cumulative_forcing,  # noqa: E402
                   n_shared, start_index)
from splits import assign_splits, season_folds  # noqa: E402

EXCLUDE_SEASONS = []   # e.g. [2026] to leave out a provisional, half-reported season
CHOOSE = None          # None = automatic choice; or force "fsd" / "gdd" / "dts"
PARSIMONY_DAYS = 0.2   # prefer a simpler model if it's within this many days of the best
SITE_SHRINK = 2.0      # site offset = sum of errors / (n seasons + SITE_SHRINK)
SOURCE_SHARE = {"wenden": 0.15}   # sources whose name contains this get this share of the fit
MAX_WEIGHT = 30.0      # no single observation counts more than this many ordinary ones
DE_SETTINGS = dict(popsize=10, maxiter=150, tol=1e-3, seed=42, polish=False)

if MODELS["fsd"]["shared_bounds"][1][0] > -10:
    print("💡 Reminder: fsd's Tbase hit its lower edge last time - widen it in model.py "
          "to (-10.0, 8.0)")


# %% ---------- 1. Load the training data (and only the training data) ----------
d = np.load(DATA / "training.npz")
JAN1 = int(d["jan1"])
T_ALL = d["T"]
cells = pd.read_csv(DATA / "site_cells.csv", dtype={"site_id": str}).set_index("site_id")

obs = pd.DataFrame({
    "site": d["obs_site"], "season": d["obs_year"], "source": d["obs_source"],
    "country": d["obs_country"], "alt": d["obs_alt"], "col": d["obs_col"], "y": d["y"],
})
obs = obs.join(cells[["cell_lat", "cell_lon"]], on="site")
if obs["cell_lat"].isna().any():
    raise SystemExit("training.npz and site_cells.csv are out of sync - re-run Step 3.")
obs["split"] = assign_splits(obs["cell_lat"], obs["cell_lon"], obs["season"], obs["country"])

# 🔒 From here on, only 'train' rows exist in this script
obs = obs[obs["split"].eq("train") & ~obs["season"].isin(EXCLUDE_SEASONS)].reset_index(drop=True)
assert obs["split"].eq("train").all()

SOURCES = sorted(obs["source"].unique())
obs["src"] = obs["source"].map({s: i for i, s in enumerate(SOURCES)})
obs["fold"] = season_folds(obs["season"], np.ones(len(obs), dtype=bool))
FOLDS = sorted(obs["fold"].unique())
Y = obs["y"].to_numpy(float)
SEASON = obs["season"].to_numpy()
KEY = obs["site"] + "|" + obs["source"]

print(f"Training data: {len(obs):,} observations, {obs['site'].nunique():,} sites, "
      f"{obs['season'].nunique()} seasons ({obs['season'].min()}-{obs['season'].max()})")
print(f"Sources: {', '.join(SOURCES)}")
print(f"Models: {', '.join(MODELS)} | {len(FOLDS)} cross-validation folds (whole seasons)")

# Source weights: listed sources get a fixed share of the total weight (counts only, no dates)
W = np.ones(len(obs))
groups = {p: obs["source"].str.contains(p, regex=False).to_numpy() for p in SOURCE_SHARE}
groups = {p: m for p, m in groups.items() if m.any()}
in_group = (np.any(np.stack(list(groups.values())), axis=0) if groups
            else np.zeros(len(obs), dtype=bool))
n_rest = int((~in_group).sum())
total_share = sum(SOURCE_SHARE[p] for p in groups)
for p, m in groups.items():
    W[m] = min(MAX_WEIGHT, SOURCE_SHARE[p] * n_rest / ((1 - total_share) * m.sum()))
print("Fit weights (how much each source counts):")
for s in SOURCES:
    m = (obs["source"] == s).to_numpy()
    print(f"  {s:<18} {m.sum():>6,} obs x {W[m][0]:>5.1f} = "
          f"{100 * W[m].sum() / W.sum():5.1f}% of the fit")


# %% ---------- 2. Helpers ----------
def prepare(mask):
    """Bundle what the model needs for a subset of observations."""
    mask = np.asarray(mask, dtype=bool)
    cols, inv = np.unique(obs["col"].to_numpy()[mask], return_inverse=True)
    return {"T": T_ALL[:, cols], "inv": inv, "src": obs["src"].to_numpy()[mask],
            "y": Y[mask], "w": W[mask]}


def predict(params, model, data):
    k = n_shared(model)
    cum = cumulative_forcing(data["T"], model, params[:k])
    F = np.asarray(params[k:])[data["src"]]
    return bloom_doy(cum[:, data["inv"]], F, JAN1)


def rmse(params, model, data):
    """Weighted RMSE - what the optimiser minimises."""
    e = predict(params, model, data) - data["y"]
    return float(np.sqrt(np.average(e ** 2, weights=data["w"])))


def bounds_for(model):
    return MODELS[model]["shared_bounds"] + [MODELS[model]["F_bounds"]] * len(SOURCES)


def names_for(model):
    return MODELS[model]["param_names"] + [f"F* {s}" for s in SOURCES]


def fit(model, mask):
    t0 = time.perf_counter()
    res = differential_evolution(rmse, bounds_for(model), args=(model, prepare(mask)),
                                 **DE_SETTINGS)
    return res, (time.perf_counter() - t0) / 60


def site_offsets(resid, keys):
    """Each site's average error, shrunk toward 0 when it has only a few seasons."""
    g = pd.Series(np.asarray(resid)).groupby(np.asarray(keys))
    return g.sum() / (g.size() + SITE_SHRINK)


def score(pred, mask=None):
    m = np.ones(len(Y), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    e = (pred - Y)[m]
    spring = pd.Series(e).groupby(SEASON[m]).mean()   # error in each spring's average timing
    return {"RMSE": np.sqrt(np.mean(e ** 2)),
            "wRMSE": np.sqrt(np.average(e ** 2, weights=W[m])),
            "MAE": np.mean(np.abs(e)), "bias": np.mean(e),
            "spring_RMSE": np.sqrt(np.mean(spring ** 2))}


# %% ---------- 3. How long will this take? ----------
probe = prepare(np.ones(len(obs), dtype=bool))
x_mid = [np.mean(b) for b in bounds_for("dts")]
t0 = time.perf_counter()
for _ in range(10):
    rmse(x_mid, "dts", probe)
per_eval = (time.perf_counter() - t0) / 10
evals_per_fit = DE_SETTINGS["popsize"] * len(x_mid) * (DE_SETTINGS["maxiter"] + 1)
n_fits = len(MODELS) * len(FOLDS) + 1
print(f"One evaluation takes {per_eval * 1000:.0f} ms -> at most "
      f"~{per_eval * evals_per_fit * n_fits / 60:.0f} min for {n_fits} fits "
      "(usually about half). Overnight is perfect~")


# %% ---------- 4. Cross-validation: leave whole seasons out ----------
NAMES = ["baseline", *MODELS, *(f"{m}+site" for m in MODELS)]
oof = {name: np.full(len(obs), np.nan) for name in NAMES}
fold_params = {m: {} for m in MODELS}
fallback = 0

for k in FOLDS:
    test = (obs["fold"] == k).to_numpy()
    train = ~test
    label = "+".join(map(str, sorted(obs.loc[test, "season"].unique())))

    # Baseline: each site's average date in the other seasons (source average if new)
    site_mean = obs[train].groupby(KEY[train])["y"].mean()
    src_mean = obs[train].groupby("source")["y"].mean()
    b = KEY[test].map(site_mean)
    fallback += int(b.isna().sum())
    oof["baseline"][test] = b.fillna(obs.loc[test, "source"].map(src_mean)).to_numpy()

    for m in MODELS:
        print(f"  ⟳ fitting {m} without {label}...", flush=True)
        res, minutes = fit(m, train)
        oof[m][test] = predict(res.x, m, prepare(test))
        # "Tree personality": each site's average error in THIS fold's training seasons
        offs = site_offsets(predict(res.x, m, prepare(train)) - Y[train], KEY[train])
        oof[f"{m}+site"][test] = oof[m][test] - KEY[test].map(offs).fillna(0).to_numpy()
        fold_params[m][f"without {label}"] = res.x
        r_raw = score(oof[m], test)["RMSE"]
        r_site = score(oof[f"{m}+site"], test)["RMSE"]
        print(f"  without {label}: {m} fit wRMSE {res.fun:.2f} d | held-out {r_raw:.2f} d, "
              f"with site offsets {r_site:.2f} d ({minutes:.1f} min)")

print(f"Baseline used the source average for {fallback} observations "
      f"(sites with no other training season)")


# %% ---------- 5. Results ----------
summary = pd.DataFrame({name: score(p) for name, p in oof.items()}).T
print("\n=== Cross-validated errors (days, springs the model never saw) ===")
print("RMSE / MAE / bias: individual observations (bias > 0 = predicted too late)")
print("wRMSE: the same, with the source weights - used to choose the model")
print("spring_RMSE: error in each spring's AVERAGE timing - what a map mostly shows")
print(summary.round(2).to_string())

err = pd.DataFrame({name: p - Y for name, p in oof.items()})
per_season = (err ** 2).groupby(SEASON).mean() ** 0.5
per_source = (err ** 2).groupby(obs["source"].to_numpy()).mean() ** 0.5
bias_season = err[["baseline", *MODELS]].groupby(SEASON).mean()

print("\n=== RMSE per held-out season ===")
print(per_season.round(2).to_string())
print("\n=== Bias per held-out season (days; + = predicted too late) ===")
print("(baseline column: + means that spring came EARLIER than usual)")
print(bias_season.round(2).to_string())

print("\n=== Climate-change check: do the errors drift over the years? ===")
yrs = bias_season.index.to_numpy(float)
if len(yrs) >= 5:
    for name in bias_season.columns:
        yv = bias_season[name].to_numpy()
        slope, icpt = np.polyfit(yrs, yv, 1)
        resid = yv - (slope * yrs + icpt)
        se = np.sqrt(resid @ resid / (len(yrs) - 2) / ((yrs - yrs.mean()) @ (yrs - yrs.mean())))
        print(f"  {name:<9} {10 * slope:+.1f} ± {10 * se:.1f} days per decade")
    print("  (A + drift for the baseline is expected: springs come earlier, so its fixed guess")
    print("   is increasingly late. A good weather model stays within about 2 ± of zero.)")
else:
    print("  (needs at least 5 training seasons)")

print("\n=== RMSE per source ===")
print(per_source.round(2).to_string())

for m in MODELS:
    print(f"\n=== {m}: parameters per fold (similar rows = well pinned down) ===")
    print(pd.DataFrame(fold_params[m], index=names_for(m)).T.round(2).to_string())

n_params = {m: len(bounds_for(m)) for m in MODELS}
best = min(MODELS, key=lambda m: summary.loc[m, "wRMSE"])
close = [m for m in MODELS
         if summary.loc[m, "wRMSE"] <= summary.loc[best, "wRMSE"] + PARSIMONY_DAYS]
simplest = min(close, key=lambda m: (n_params[m], summary.loc[m, "wRMSE"]))
winner = CHOOSE or simplest
print(f"\nBest by weighted CV: {best}. Simplest within {PARSIMONY_DAYS} d of it: {simplest}. "
      f"Using: {winner}.")
for name, what in [(winner, "weather only"), (f"{winner}+site", "weather + tree personality")]:
    g = summary.loc["baseline", "RMSE"] - summary.loc[name, "RMSE"]
    gw = summary.loc["baseline", "wRMSE"] - summary.loc[name, "wRMSE"]
    print(f"  {name:<10} improves on the baseline by {g:+.2f} d RMSE, "
          f"{gw:+.2f} d weighted ({what}; + = better)")


# %% ---------- 6. Rehearsal fit on all training seasons ----------
print(f"\n  ⟳ final rehearsal fit of {winner} on all training seasons...", flush=True)
everything = np.ones(len(obs), dtype=bool)
res, minutes = fit(winner, everything)
ns = n_shared(winner)
names, bounds = names_for(winner), bounds_for(winner)
print(f"\n=== {winner} fitted on all training data ({minutes:.1f} min), "
      f"weighted RMSE {res.fun:.2f} d ===")
for n, v, (lo, hi) in zip(names, res.x, bounds):
    edge = min(v - lo, hi - v) < 0.02 * (hi - lo)
    print(f"  {n:<30} {v:>10.2f}" + ("   ⚠ at the edge of its range" if edge else ""))

data_all = prepare(everything)
start = start_index(data_all["T"], winner, res.x[:ns])
oct1 = pd.Timestamp(2001, 10, 1)
q10, q50, q90 = (oct1 + pd.Timedelta(days=int(q)) for q in np.percentile(start, [10, 50, 90]))
kind = "after dormancy break" if MODELS[winner]["has_chill"] else "fixed start date"
print(f"Warmth starts counting around {q50:%d %b} "
      f"(10-90%: {q10:%d %b} - {q90:%d %b}), {kind}")

cum = cumulative_forcing(data_all["T"], winner, res.x[:ns])
ref = bloom_doy(cum, res.x[ns], JAN1)
for i, s in enumerate(SOURCES):
    shift = np.mean(bloom_doy(cum, res.x[ns + i], JAN1) - ref)
    print(f"  {s:<18} blooms {shift:+.1f} days vs. {SOURCES[0]} (same weather)")

with open(DATA / "params_rehearsal.json", "w") as f:
    json.dump({
        "status": "rehearsal - reserve still sealed",
        "model": winner,
        "description": MODELS[winner]["description"],
        "n_shared": ns,
        "has_chill": MODELS[winner]["has_chill"],
        "param_names": names,
        "params": res.x.tolist(),
        "sources": SOURCES,
        "source_weights": {s: float(W[(obs["source"] == s).to_numpy()][0]) for s in SOURCES},
        "source_share": SOURCE_SHARE,
        "jan1": JAN1,
        "train_seasons": sorted(obs["season"].unique().tolist()),
        "excluded_seasons": EXCLUDE_SEASONS,
        "fit_wrmse": res.fun,
        "cv": summary.round(3).to_dict(orient="index"),
    }, f, indent=2, default=lambda o: o.item())
print(f"✿ saved {DATA / 'params_rehearsal.json'}")


# %% ---------- 7. Plots ----------
colors = {"baseline": "#bdbdbd", "fsd": "#f8bbd0", "gdd": "#f06292", "dts": "#c2185b"}
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

p = oof[winner]
hb = ax1.hexbin(Y, p, gridsize=35, cmap="RdPu", mincnt=1)
fig.colorbar(hb, ax=ax1, label="observations")
lims = [min(Y.min(), p.min()), max(Y.max(), p.max())]
ax1.plot(lims, lims, "k--", lw=1)
ax1.set_xlabel("observed bloom day of year")
ax1.set_ylabel("predicted, with that season left out")
ax1.set_title(f"{winner}: cross-validated predictions")

cols = ["baseline", *MODELS, f"{winner}+site"]
per_season[cols].plot.bar(ax=ax2, width=0.85,
                          color=[colors.get(c, "#6a1b9a") for c in cols])
ax2.set_ylabel("RMSE (days)")
ax2.set_title("Error per held-out season (lower is better)")

resid = pd.Series(p - Y)
ax3.scatter(obs["alt"], resid, s=4, alpha=0.25, color="#c2185b")
bins = pd.cut(obs["alt"], [-50, 100, 200, 300, 400, 500, 700, 1000, 3000])
med = resid.groupby(bins, observed=True).median()
ax3.plot([iv.mid for iv in med.index], med.to_numpy(), "k-o", label="median per altitude band")
ax3.axhline(0, color="grey", lw=0.5)
ax3.set_xlabel("station altitude (m)")
ax3.set_ylabel("predicted - observed (days)")
ax3.set_title("Does the error grow with altitude?")
ax3.legend()

fig.tight_layout()
fig.savefig(DATA / "step4_cv.png", dpi=120)
print(f"✿ saved {DATA / 'step4_cv.png'} (close the plot window to finish the script)")
plt.show()
print("🔒 Reserve still sealed - these are rehearsal numbers from training data only.")
