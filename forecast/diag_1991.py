"""Season 1991: a data error or real weather?

Uses TRAINING observations only (split == "train"), so the sealed reserve stays
sealed. Read-only: writes data/logs/diag_1991.txt and changes nothing else."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find model.py and splits.py
from model import bloom_doy, cumulative_forcing             # noqa: E402
from splits import assign_splits                            # noqa: E402

SEASON = 1991
EXPECTED_TRAIN = 25_417            # training observations in the Step 4 log
DATA = Path("data")
OUT = DATA / "logs" / "diag_1991.txt"
lines, flags = [], []


def say(text=""):
    lines.append(str(text))
    print(text)


def check(name, problem, detail):
    if problem:
        flags.append(name)
    say(f"  {'⚠ ' + name if problem else 'ok'}: {detail}")


def best_lag(a, b, lo, max_lag=20):
    """Calendar shift (days) at which series a best matches series b, from index lo on."""
    best_l, best_r = 0, -2.0
    for lag in range(-max_lag, max_lag + 1):
        end = min(len(a), len(a) - lag)
        r = np.corrcoef(a[lo:end], b[lo + lag:end + lag])[0, 1]
        if r > best_r:
            best_l, best_r = lag, r
    return best_l


# ---------- Load, then keep training observations only ----------
with np.load(DATA / "training.npz") as d:
    T = d["T"]                                       # (273 days, columns), °C
    col_site, col_season = d["col_site"], d["col_season"]
    jan1 = int(d["jan1"])
    obs = pd.DataFrame({k: d[f"obs_{k}"] for k in
                        ("col", "year", "site", "source", "country", "lat", "lon", "alt")})
    obs["y"] = d["y"]

cells = pd.read_csv(DATA / "site_cells.csv", dtype={"site_id": str}).set_index("site_id")
obs["cell_lat"] = cells.loc[obs["site"], "cell_lat"].to_numpy()
obs["cell_lon"] = cells.loc[obs["site"], "cell_lon"].to_numpy()
obs["split"] = np.asarray(assign_splits(obs["cell_lat"], obs["cell_lon"], obs["year"], obs["country"]))
train = obs[obs["split"] == "train"].reset_index(drop=True)
del obs                                              # nothing below can see the reserve
if len(train) != EXPECTED_TRAIN:
    sys.exit(f"✗ {len(train):,} training observations instead of {EXPECTED_TRAIN:,}: the splits "
             "differ from Step 4, so stopping before anything is computed")
say(f"Training observations: {len(train):,} (matches Step 4). The reserve is not used.")

# ---------- fsd predictions with the rehearsal parameters (in-sample) ----------
P = json.loads((DATA / "params_rehearsal.json").read_text(encoding="utf-8"))
params = np.asarray(P["params"], dtype=float)
ns = int(P["n_shared"])
shared, f_src = params[:ns], params[ns:]
cols = np.unique(train["col"])
cum = cumulative_forcing(T[:, cols], P["model"], shared)
pos = np.searchsorted(cols, train["col"].to_numpy())
pred = np.full(len(train), np.nan)
for src, f_req in zip(P["sources"], f_src):
    m = (train["source"] == src).to_numpy()
    if m.any():
        pred[m] = np.asarray(bloom_doy(cum[:, pos[m]], f_req, jan1), dtype=float)
pred[(pred < 1) | (pred > 200)] = np.nan             # "never reached" codes
train["resid"] = pred - train["y"]                    # + = predicted too late, as in the Step 4 log

# ---------- A. Is 1991 really the outlier? ----------
say("\n===== A. fsd residuals per training season (in-sample) =====")
g = train.groupby("year")["resid"]
per = pd.DataFrame({"bias": g.mean(), "RMSE": np.sqrt(g.apply(lambda r: np.nanmean(r ** 2))),
                    "n": g.count()})
say(per.round(2).to_string())
rank = int((per["bias"] < per.loc[SEASON, "bias"]).sum()) + 1
say(f"{SEASON}: bias {per.loc[SEASON, 'bias']:+.2f} d, rank {rank} of {len(per)} (1 = most too early)")

# ---------- B. Bloom data ----------
say("\n===== B. Bloom data checks =====")
s = train[train["year"] == SEASON]
dups = int(s.duplicated(["site", "source"]).sum())
check("BLOOM_DUPLICATES", dups > 0, f"{dups} duplicated site/source rows in {SEASON}")
coords = train.groupby("site")[["lat", "lon"]].nunique()
moving = set(coords.index[(coords["lat"] > 1) | (coords["lon"] > 1)])
n_moving = len(moving & set(s["site"]))
check("MOVING_STATIONS", n_moving > 0,
      f"{n_moving} stations in {SEASON} whose coordinates change between seasons ({len(moving)} overall)")
key = train["site"] + "|" + train["source"]
grp = train.groupby(key)["y"]
n = grp.transform("count")
normal = (grp.transform("sum") - train["y"]) / (n - 1)        # each tree's normal without this season
train["obs_anom"] = (train["y"] - normal).where(n >= 3)
oa = train.groupby("year")["obs_anom"].agg(["mean", "std"])
rest = oa["mean"].drop(SEASON)
say(f"  info: observed timing in {SEASON}: {oa.loc[SEASON, 'mean']:+.1f} d vs. each tree's own normal "
    f"(+ = later; other springs {rest.min():+.1f} to {rest.max():+.1f})")
say(f"  info: spread between trees in {SEASON}: {oa.loc[SEASON, 'std']:.1f} d "
    f"(typical {oa['std'].median():.1f} d)")

# ---------- C. Where does the miss sit? ----------
say(f"\n===== C. Where does the {SEASON} miss sit? (mean residual in days, + = too late) =====")
dwd = train[train["source"].str.startswith("dwd")].copy()
dwd["lon_band"] = pd.cut(dwd["lon"], [-180, 9, 12, 180],
                         labels=["west of 9°E", "9-12°E", "east of 12°E"])
dwd["alt_band"] = pd.cut(dwd["alt"], [-500, 200, 500, 5000],
                         labels=["below 200 m", "200-500 m", "above 500 m"])
for col, frame in (("source", train), ("lon_band", dwd), ("alt_band", dwd)):
    which = np.where(frame["year"] == SEASON, str(SEASON), "other seasons")
    tab = frame.groupby([col, which], observed=True)["resid"].agg(["mean", "count"]).unstack()
    say(tab.round(2).to_string())
    say()

# ---------- D. Weather ----------
say("===== D. Weather checks (ERA5-Land columns of the DWD training stations) =====")
wcols = np.unique(dwd["col"])
wseason = col_season[wcols]
seasons = np.unique(wseason)
daily = pd.DataFrame({sea: T[:, wcols[wseason == sea]].mean(axis=1) for sea in seasons})
clim = daily.mean(axis=1)

flat = int((T[:, wcols[wseason == SEASON]].std(axis=0) < 1.0).sum())
check("WEATHER_FLAT", flat > 0, f"{flat} station columns in {SEASON} barely vary (std below 1 °C)")
r = daily.sub(clim, axis=0).corr()[SEASON].drop(SEASON)
check("WEATHER_DUPLICATE", r.abs().max() > 0.9,
      f"day-to-day anomalies vs. other seasons: max |r| {r.abs().max():.2f} ({r.abs().idxmax()})")
lags = {sea: best_lag(daily[sea].to_numpy(), clim.to_numpy(), jan1) for sea in seasons}
widest = max(abs(v) for k, v in lags.items() if k != SEASON)
check("WEATHER_SHIFT", abs(lags[SEASON]) > 10,
      f"Jan-Jun best matches the average calendar at a shift of {lags[SEASON]:+d} days "
      f"(other seasons: up to ±{widest})")

rows = []
for sea in seasons:
    c = wcols[wseason == sea]
    month = pd.date_range(f"{sea - 1}-10-01", periods=len(T), freq="D").month.to_numpy()
    for mon in (10, 11, 12, 1, 2, 3, 4, 5):
        rows.append(pd.DataFrame({"site": col_site[c], "season": sea, "month": mon,
                                  "t": T[month == mon][:, c].mean(axis=0)}))
mm = pd.concat(rows, ignore_index=True)
mm["anom"] = mm["t"] - mm.groupby(["site", "month"])["t"].transform("mean")
sm = mm.groupby(["month", "season"])["anom"].mean().unstack()
names = {10: "Oct", 11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May"}
zmax = 0.0
say("  Monthly temperature anomaly at the same stations (°C; z = compared with the other seasons):")
for mon, name in names.items():
    row = sm.loc[mon]
    others = row.drop(SEASON)
    z = (row[SEASON] - others.mean()) / others.std()
    zmax = max(zmax, abs(z))
    say(f"    {name} {SEASON - 1 if mon >= 10 else SEASON}: {row[SEASON]:+.1f} °C (z {z:+.1f})")
check("WEATHER_IMPLAUSIBLE", zmax > 4, f"largest monthly |z| is {zmax:.1f} (real months rarely pass 3)")

# ---------- E. Warmth timeline ----------
say(f"\n===== E. Warmth timeline: why did fsd expect {SEASON} early? =====")
f_map = float(np.mean([f for s_, f in zip(P["sources"], f_src) if "full" not in s_]))
cw = cum[:, np.searchsorted(cols, wcols)]
marks = {"by 1 Apr": jan1 + 90, "by 15 Apr": jan1 + 104, "by 1 May": jan1 + 120}
warm = pd.DataFrame({sea: [cw[i, wseason == sea].mean() for i in marks.values()] for sea in seasons},
                    index=list(marks)).T
say(f"  Warmth summed since the fixed start (°C·days; the map's cherry needs about {f_map:.0f}):")
say(f"    {SEASON}: " + ", ".join(f"{k} {v:.0f}" for k, v in warm.loc[SEASON].items()))
say("    other seasons (median): " + ", ".join(f"{k} {v:.0f}" for k, v in warm.drop(SEASON).median().items()))
cold = (daily.iloc[jan1 + 90:jan1 + 120] < 5).mean()
say(f"  April days with a station average below 5 °C: {cold[SEASON]:.0%} in {SEASON}, "
    f"median {cold.drop(SEASON).median():.0%} in other seasons")

# ---------- Summary ----------
say("\n===== Summary =====")
if flags:
    say("⚠ Possible data problems: " + ", ".join(flags) + ". Send this file to onee-san before deciding.")
else:
    say(f"✿ No data-error flags. By the pre-registered rule, {SEASON} stays as it is.")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\n✿ Saved to {OUT}")
