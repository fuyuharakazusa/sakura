"""
Check - how many days between beginning and full flowering in the DWD sweet cherry data?

Reads the files Step 1 already downloaded (no new downloads). Purely informational:
nothing here feeds the model, and reserved springs are left out anyway.
Run from the project folder:  python forecast/check_flowering_gap.py
"""
import os
import re
import sys
from pathlib import Path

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
RAW = ROOT / "data" / "raw" / "phenology"
sys.path.insert(0, str(ROOT / "forecast"))
from splits import is_reserved_season  # noqa: E402

BEGIN = r"bl\S{1,2}te\s*beginn|beginn\S*\s+der\s+bl|beginning of flowering"
FULL = r"vollbl|full flowering|full bloom"


def read_dwd(path):
    df = pd.read_csv(path, sep=";", encoding="latin-1", dtype=str)
    df.columns = df.columns.str.strip().str.lower()
    df = df.loc[:, ~df.columns.str.match(r"^(eor|unnamed)")]
    return df.replace(r"^\s+|\s+$", "", regex=True)


def variety(name):
    if re.search(r"fr(ue|ü)h", name, re.I):
        return "early"
    if re.search(r"sp(ae|ä)t", name, re.I):
        return "late"
    return "other"


# --- Which phases exist in the sweet cherry files? ---
desc_file = RAW / "PH_Beschreibung_Phase.txt"
if not desc_file.exists():
    raise SystemExit("PH_Beschreibung_Phase.txt not found - run Step 1 first.")
desc = read_dwd(desc_file)
desc["phase_id"] = pd.to_numeric(desc["phase_id"], errors="coerce")
desc["text"] = desc.drop(columns="phase_id").fillna("").agg(" | ".join, axis=1)

frames = [read_dwd(f).assign(variety=variety(f.name))
          for f in sorted(RAW.glob("*.txt")) if re.search(r"S(ue|ü)sskirsche", f.name, re.I)]
if not frames:
    raise SystemExit("No DWD sweet cherry files found - run Step 1 first.")
dwd = pd.concat(frames, ignore_index=True)
for c in ["stations_id", "referenzjahr", "phase_id"]:
    dwd[c] = pd.to_numeric(dwd[c], errors="coerce")
dwd["doy"] = pd.to_datetime(dwd["eintrittsdatum"], format="%Y%m%d",
                            errors="coerce").dt.dayofyear
dwd = dwd.dropna(subset=["stations_id", "referenzjahr", "phase_id", "doy"])
dwd = dwd.drop_duplicates(["stations_id", "referenzjahr", "phase_id", "variety"], keep="last")

present = desc[desc["phase_id"].isin(dwd["phase_id"].unique())]
print("Phases in the sweet cherry files:")
print(present[["phase_id", "text"]].to_string(index=False))
begin = present.loc[present["text"].str.contains(BEGIN, case=False), "phase_id"].tolist()
full = present.loc[present["text"].str.contains(FULL, case=False), "phase_id"].tolist()
if len(begin) != 1 or not full:
    raise SystemExit("\nNo full flowering (Vollblüte) phase found in the sweet cherry files.\n"
                     "No problem: Step 4's threshold per source handles the gap anyway~")

# --- Gap per station, year and cultivar group ---
key = ["stations_id", "referenzjahr", "variety"]
b = dwd[dwd["phase_id"] == begin[0]].set_index(key)["doy"]
f = dwd[dwd["phase_id"].isin(full)].groupby(key)["doy"].min()
both = pd.concat({"begin": b, "full": f}, axis=1, join="inner").reset_index()
both = both[(both["referenzjahr"] >= 1991) & ~is_reserved_season(both["referenzjahr"])]
both["gap"] = both["full"] - both["begin"]
both = both[both["gap"].between(0, 30)]
if both.empty:
    raise SystemExit("No station-years with both phases - the threshold per source will do the work~")

q = both["gap"].quantile([0.25, 0.5, 0.75])
print(f"\n{len(both):,} station-years with both phases (training springs since 1991)")
print(f"Gap from first to full flowering: median {q[0.5]:.0f} days "
      f"(middle half {q[0.25]:.0f}-{q[0.75]:.0f} days)")

bins = pd.cut(both["begin"], [0, 90, 100, 110, 120, 200],
              labels=["before 1 Apr", "1-10 Apr", "11-20 Apr", "21-30 Apr", "May or later"])
print("\nGap by flowering start (later starts usually meet warmer weather):")
print(both.groupby(bins, observed=True)["gap"]
          .agg(station_years="size", median_gap="median").to_string())
