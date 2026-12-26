"""
Step 1 - Collect cherry bloom observations  ->  data/bloom_obs.csv

Columns: site_id, lat, lon, alt, year, doy, source, country
Run from the project folder:  python forecast/step1_bloom_data.py
(or click "Run Cell" above each "# %%" block in VS Code)

Version 3:
- DWD: only the newest historical file per cultivar group; quality-checked historical
  data wins, the preliminary "recent" (akt) files only fill in later years
- PEP725: reads the archives you downloaded straight from data/raw/phenology/pep725/
  (.tar.gz / .tgz / .zip / .csv) and recognises tables by their columns, not file names
"""

# %% ---------- Setup ----------
import io
import os
import re
import tarfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests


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
RAW = DATA / "raw" / "phenology"
RAW.mkdir(parents=True, exist_ok=True)

FIRST_YEAR = 1991      # temperatures start Oct 1990, so 1991 is the first full season
PHASE_ID = None        # DWD code for "beginning of flowering" - detected automatically below
REFRESH_RECENT = FALSE  # re-download the small "akt" files every run (catches late reports);
                       # set to False to freeze the data while comparing model versions


def download(url, dest, force=False):
    """Download a file once (again if force=True), via a .part file so a broken
    download never pretends to be complete. Otherwise reuse the local copy."""
    dest = Path(dest)
    if force or not dest.exists():
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
        print("  ✿ downloaded", dest.name)
    return dest


def list_files(dir_url, pattern):
    """Names of files in a web folder listing that match a regex."""
    r = requests.get(dir_url, timeout=60)
    r.raise_for_status()
    names = {h.rstrip("/").split("/")[-1] for h in re.findall(r'href="([^"]+)"', r.text)}
    return sorted(n for n in names if re.search(pattern, n, re.I))


def read_dwd(path):
    """DWD tables: ';'-separated, values padded with spaces, a trailing 'eor' column."""
    df = pd.read_csv(path, sep=";", encoding="latin-1", dtype=str)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.match(r"(?i)^(eor|unnamed)")]
    df = df.rename(columns=lambda c: {"stations_id": "Stations_id",
                                      "phase_id": "Phase_id"}.get(c.lower(), c))
    return df.replace(r"^\s+|\s+$", "", regex=True)


# %% ---------- Source 1: DWD (Germany) ----------
CDC = "https://opendata.dwd.de/climate_environment/CDC"
PHENO = f"{CDC}/observations_germany/phenology"
FRUIT = f"{PHENO}/annual_reporters/fruit"
HIST_DIR = f"{FRUIT}/historical/"
RECENT_DIR = f"{FRUIT}/recent/"
HELP_DIRS = [f"{CDC}/help/", f"{PHENO}/"]
PATTERN = r"S(ue|ü)sskirsche.*\.txt$"   # Süßkirsche = sweet cherry


def find_url(pattern):
    """Search the DWD help folders for a description file."""
    for d in HELP_DIRS:
        try:
            names = list_files(d, pattern)
        except requests.RequestException:
            continue
        if names:
            return d + names[0]
    return None


def variety(filename):
    if re.search(r"fr(ue|ü)h", filename, re.I):
        return "early"   # early-ripening sweet cherry (fruehe Reife)
    if re.search(r"sp(ae|ä)t", filename, re.I):
        return "late"    # late-ripening sweet cherry (spaete Reife)
    return "other"       # sweet cherry without a ripening class


def end_year(filename):
    """Last year in a historical file name, e.g. ..._1925_2024_hist.txt -> 2024."""
    m = re.search(r"_(\d{4})_hist\.txt$", filename, re.I)
    return int(m.group(1)) if m else -1


print("DWD: looking for sweet cherry (Süßkirsche) files...")

# 1) Historical files (quality-checked). DWD keeps several versions online,
#    e.g. ..._1925_2018_hist and ..._1925_2024_hist - use only the newest per group.
hist_names = list_files(HIST_DIR, PATTERN)
newest = {}
for name in hist_names:
    v = variety(name)
    if v not in newest or end_year(name) > end_year(newest[v]):
        newest[v] = name
ignored = sorted(set(hist_names) - set(newest.values()))
if ignored:
    print(f"  ignoring {len(ignored)} older historical versions")

frames = []
for v, name in sorted(newest.items()):
    df = read_dwd(download(HIST_DIR + name, RAW / name))
    df["variety"], df["file_type"] = v, "historical"
    frames.append(df)
    print(f"  historical ({v}): {name}")

# 2) Recent ("akt") files: preliminary, re-downloaded each run to catch late reports
for name in list_files(RECENT_DIR, PATTERN):
    df = read_dwd(download(RECENT_DIR + name, RAW / name, force=REFRESH_RECENT))
    df["variety"], df["file_type"] = variety(name), "recent"
    frames.append(df)
    print(f"  recent ({variety(name)}): {name}")

if not frames:
    raise SystemExit(f"No sweet cherry files found. Open {HIST_DIR} "
                     "in your browser and check the file names.")

dwd = pd.concat(frames, ignore_index=True)
for col in ["Stations_id", "Referenzjahr", "Phase_id"]:
    dwd[col] = pd.to_numeric(dwd[col], errors="coerce")
dwd = dwd.dropna(subset=["Stations_id", "Referenzjahr", "Phase_id"])
dwd["date"] = pd.to_datetime(dwd["Eintrittsdatum"], format="%Y%m%d", errors="coerce")

# Historical data wins: recent files only fill in the years after it ends
hist_end = dwd[dwd["file_type"] == "historical"].groupby("variety")["Referenzjahr"].max()
recent = dwd["file_type"] == "recent"
covered = recent & (dwd["Referenzjahr"] <= dwd["variety"].map(hist_end).fillna(-1))
dwd = dwd[~covered]
dwd = dwd.drop_duplicates(["Stations_id", "Referenzjahr", "Phase_id", "variety"], keep="first")

print("  years used per group:")
for v, g in dwd.groupby("variety"):
    h = g.loc[g["file_type"] == "historical", "Referenzjahr"]
    r = g.loc[g["file_type"] == "recent", "Referenzjahr"]
    txt = f"historical {int(h.min())}-{int(h.max())}" if len(h) else "no historical file"
    if len(r):
        txt += f", recent {int(r.min())}-{int(r.max())}"
    print(f"    {v:<6} {txt}")

# Which phase is "beginning of flowering"? Show every phase in the files
summary = (dwd.assign(doy=dwd["date"].dt.dayofyear)
              .groupby("Phase_id")["doy"]
              .agg(n="size", median_doy="median")
              .reset_index())
url = find_url(r"^PH_Beschreibung_Phase\.txt$")
if url:
    desc = read_dwd(download(url, RAW / "PH_Beschreibung_Phase.txt"))
    desc["Phase_id"] = pd.to_numeric(desc["Phase_id"], errors="coerce")
    desc["description"] = desc.drop(columns="Phase_id").fillna("").agg(" | ".join, axis=1)
    summary = summary.merge(desc[["Phase_id", "description"]], on="Phase_id", how="left")
print(summary.to_string(index=False))

if PHASE_ID is None and "description" in summary:
    flowering = r"bl\S{1,2}te\s*beginn|beginn\S*\s+der\s+bl|beginning of flowering"
    hits = summary[summary["description"].fillna("").str.contains(flowering, case=False)]
    if len(hits) == 1:
        PHASE_ID = int(hits["Phase_id"].iloc[0])
if PHASE_ID is None:
    raise SystemExit("Couldn't detect the flowering phase automatically. Find the row "
                     "saying 'Blüte Beginn' in the table above and set PHASE_ID at the top.")
print(f"-> using Phase_id {PHASE_ID} (beginning of flowering)")

# Station coordinates
url = find_url(r"Stationen_Jahresmelder.*\.txt$")
if url is None:
    raise SystemExit("DWD station list not found - check the CDC 'help' folder in your browser.")
st = read_dwd(download(url, RAW / url.split("/")[-1]))


def column(pattern):
    return next(c for c in st.columns if re.search(pattern, c, re.I))


def number(col):
    return pd.to_numeric(st[col].str.replace(",", "."), errors="coerce")


stations = pd.DataFrame({
    "Stations_id": pd.to_numeric(st["Stations_id"], errors="coerce"),
    "lat": number(column(r"breite")),       # Breite = latitude
    "lon": number(column(r"l\S{1,2}nge")),  # Länge  = longitude
    "alt": number(column(r"h\S{1,2}he")),   # Höhe   = elevation
}).dropna(subset=["Stations_id"]).drop_duplicates("Stations_id")

fl = dwd[(dwd["Phase_id"] == PHASE_ID) & (dwd["Referenzjahr"] >= FIRST_YEAR)]
fl = fl[fl["date"].dt.year == fl["Referenzjahr"]].merge(stations, on="Stations_id")
dwd_obs = pd.DataFrame({
    "site_id": "DWD_" + fl["Stations_id"].astype(int).astype(str),
    "lat": fl["lat"], "lon": fl["lon"], "alt": fl["alt"],
    "year": fl["Referenzjahr"].astype(int),
    "doy": fl["date"].dt.dayofyear,
    "source": "dwd_" + fl["variety"],
    "country": "DE",
})
print(f"DWD: {len(dwd_obs):,} observations from {dwd_obs['site_id'].nunique():,} stations")


# %% ---------- Source 2: MeteoSwiss (via the GMU competition repo) ----------
GMU = ("https://raw.githubusercontent.com/"
       "GMU-CherryBlossomCompetition/peak-bloom-prediction/main/data")
sw_obs = None
swiss = []
for name in ["meteoswiss.csv", "liestal.csv"]:
    try:
        swiss.append(pd.read_csv(download(f"{GMU}/{name}", RAW / f"gmu_{name}")))
    except Exception as e:
        print(f"  (skipping {name}: {e})")

if swiss:
    sw = pd.concat(swiss, ignore_index=True).rename(columns={"long": "lon"})
    sw = sw[sw["year"] >= FIRST_YEAR]
    sw_obs = pd.DataFrame({
        "site_id": "CH_" + sw["location"].str.split("/").str[-1].str.replace(" ", "_"),
        "lat": sw["lat"], "lon": sw["lon"], "alt": sw.get("alt"),
        "year": sw["year"].astype(int), "doy": sw["bloom_doy"],
        "source": "meteoswiss", "country": "CH",
    })
    # Liestal may appear in both files - keep it once per year
    dup = sw_obs.assign(la=sw_obs["lat"].round(2), lo=sw_obs["lon"].round(2)) \
                .duplicated(["la", "lo", "year"])
    sw_obs = sw_obs[~dup]
    print(f"MeteoSwiss: {len(sw_obs):,} observations from {sw_obs['site_id'].nunique()} sites")


# %% ---------- Source 3 (optional): PEP725 for the rest of Europe ----------
# Download the Prunus avium archives from www.pep725.eu (free account) and drop them
# into data/raw/phenology/pep725/ - .tar.gz, .tgz, .zip or unpacked .csv all work.
# Tables are recognised by their columns, not their file names:
#   observations: PEP_ID;BBCH;YEAR;DAY        stations: PEP_ID;National_ID;LON;LAT;ALT;NAME
PEP_DIR = RAW / "pep725"
PEP_DIR.mkdir(parents=True, exist_ok=True)
PEP_SKIP = {"DE", "CH"}   # already covered by DWD and MeteoSwiss
PEP_BBCH = (60, 61)       # 60 = first flowers open, 61 = beginning of flowering (~10% open)
PEP_SPECIES = r"avium"    # use only observation files whose name mentions this
                          # (set to "" if your file names don't contain the species)


def pep_tables(folder):
    """(name, raw bytes) for every table in the folder, including inside archives."""
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        n = f.name.lower()
        if n.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(f, "r:*") as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.lower().endswith((".csv", ".txt")):
                        yield f"{f.name}/{m.name}", tf.extractfile(m).read()
        elif n.endswith(".zip"):
            with zipfile.ZipFile(f) as z:
                for m in z.namelist():
                    if m.lower().endswith((".csv", ".txt")):
                        yield f"{f.name}/{m}", z.read(m)
        elif n.endswith((".csv", ".txt")):
            yield f.name, f.read_bytes()


def read_pep(raw):
    """A PEP725 table as text columns with upper-case names (None if unreadable)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    for sep in (";", ","):
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
        except Exception:
            continue
        if df.shape[1] > 1:
            df.columns = df.columns.str.strip().str.upper()
            return df.apply(lambda c: c.str.strip())
    return None


def pep_country(name):
    """Country code from a file name like PEP725_AT_..., or '??' if there is none."""
    m = re.search(r"PEP725_([A-Z]{2})_", name, re.I)
    return m.group(1).upper() if m else "??"


station_parts, obs_parts, skipped = [], [], []
for name, raw in pep_tables(PEP_DIR):
    df = read_pep(raw)
    if df is None:
        continue
    cols = set(df.columns)
    if {"PEP_ID", "LAT", "LON"} <= cols:
        station_parts.append(df)
    elif {"PEP_ID", "BBCH", "YEAR", "DAY"} <= cols:
        if PEP_SPECIES and not re.search(PEP_SPECIES, name, re.I):
            skipped.append(name)
            continue
        obs_parts.append(df.assign(country=pep_country(name)))
    # anything else (BBCH code lists, READMEs) is simply ignored

pep_frames = []
if skipped:
    print(f"PEP725: skipped {len(skipped)} observation files without '{PEP_SPECIES}' "
          f"in their name, e.g. {skipped[0]}")
if not obs_parts:
    print(f"PEP725: no Prunus avium observations in {PEP_DIR} (optional - skipped)")
elif not station_parts:
    raise SystemExit("PEP725: observation files found but no station file "
                     "(PEP_ID;...;LON;LAT;ALT) - try downloading that archive again.")
else:
    st_pep = pd.concat(station_parts, ignore_index=True).drop_duplicates("PEP_ID")
    if "ALT" not in st_pep:
        st_pep["ALT"] = np.nan
    for c in ["LAT", "LON", "ALT"]:
        st_pep[c] = pd.to_numeric(st_pep[c], errors="coerce")

    o = pd.concat(obs_parts, ignore_index=True)
    for c in ["BBCH", "YEAR", "DAY"]:
        o[c] = pd.to_numeric(o[c], errors="coerce")
    o = o.dropna(subset=["BBCH", "YEAR", "DAY"])

    print("PEP725 phases found (BBCH code, all countries and years):")
    print(o.groupby("BBCH")["DAY"].agg(observations="size", median_doy="median").to_string())
    if o["country"].eq("??").any():
        print("  ⚠ some file names have no country code (PEP725_XX_...) - make sure no German "
              "or Swiss files are among them, or they'd duplicate DWD/MeteoSwiss")

    o = o[~o["country"].isin(PEP_SKIP) & o["BBCH"].isin(PEP_BBCH) & (o["YEAR"] >= FIRST_YEAR)]
    o = o.drop_duplicates(["PEP_ID", "BBCH", "YEAR"])
    o = o.merge(st_pep[["PEP_ID", "LAT", "LON", "ALT"]], on="PEP_ID", how="inner")
    pep_obs = pd.DataFrame({
        "site_id": "PEP_" + o["PEP_ID"],
        "lat": o["LAT"], "lon": o["LON"], "alt": o["ALT"],
        "year": o["YEAR"].astype(int), "doy": o["DAY"],
        "source": "pep725_bbch" + o["BBCH"].astype(int).astype(str),
        "country": o["country"],
    })
    pep_frames.append(pep_obs)
    print(f"PEP725: {len(pep_obs):,} observations from {pep_obs['site_id'].nunique():,} stations")
    print(pep_obs.groupby("country").agg(stations=("site_id", "nunique"),
                                         observations=("doy", "size"),
                                         first=("year", "min"),
                                         last=("year", "max")).to_string())

# %% ---------- Source 4 (optional): Wenden et al. 2016, prepared by step1b_wenden.py ----------
wenden_obs = None
if (DATA / "wenden_obs.csv").exists():
    wenden_obs = pd.read_csv(DATA / "wenden_obs.csv", dtype={"site_id": str, "country": str})
    print(f"Wenden 2016: {len(wenden_obs):,} site-years from "
          f"{wenden_obs['site_id'].nunique()} sites")

# %% ---------- Combine and clean ----------
parts = [p for p in [dwd_obs, sw_obs, *pep_frames, wenden_obs] if p is not None]

obs = pd.concat(parts, ignore_index=True).dropna(subset=["lat", "lon", "doy"])
obs = obs[obs["doy"].between(30, 170)]  # cherries don't start flowering in January or July

# Outlier check: actual date vs. "this station's normal" + "this year's anomaly in that country".
# Typos (e.g. a wrong month) end up ~30 days off and get caught here.
key = obs["site_id"] + "|" + obs["source"]
obs = obs[key.map(key.value_counts()) >= 5].copy()  # need 5+ years to know a station's normal
key = obs["site_id"] + "|" + obs["source"]
normal = obs.groupby(key)["doy"].transform("mean")
anomaly = (obs["doy"] - normal).groupby([obs["country"], obs["year"]]).transform("median")
resid = obs["doy"] - normal - anomaly
print(f"Removing {(resid.abs() > 20).sum():,} suspicious observations (>20 days off)")
obs = obs[resid.abs() <= 20]

obs = obs.sort_values(["country", "site_id", "year"]).reset_index(drop=True)
obs.to_csv(DATA / "bloom_obs.csv", index=False)
print(f"✿ saved {len(obs):,} observations -> {DATA / 'bloom_obs.csv'}")


# %% ---------- Sanity checks ----------
print(obs.groupby("country").agg(
    stations=("site_id", "nunique"), observations=("doy", "size"),
    first=("year", "min"), last=("year", "max"), median_doy=("doy", "median"),
).to_string())
print(obs.groupby("source").agg(
    stations=("site_id", "nunique"), observations=("doy", "size"),
).to_string())

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

site = obs.groupby("site_id").agg(lat=("lat", "first"), lon=("lon", "first"),
                                  doy=("doy", "mean"))
sc = ax1.scatter(site["lon"], site["lat"], c=site["doy"], s=6, cmap="RdPu_r")
fig.colorbar(sc, ax=ax1, label="mean bloom day of year")
ax1.set_aspect(1 / np.cos(np.radians(50)))  # roughly correct shape at European latitudes
ax1.set_title("Where our cherries are")

obs.groupby(["country", "year"])["doy"].median().unstack(0).plot(ax=ax2, marker="o", ms=3)
ax2.set_title("Median bloom day per year")
ax2.set_ylabel("day of year")

fig.tight_layout()
fig.savefig(DATA / "step1_check.png", dpi=120)
plt.show()
print("Next: re-run Step 3, then Step 3b, then the status report~")
