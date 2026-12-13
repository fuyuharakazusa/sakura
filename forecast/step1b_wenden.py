"""
Step 1b - Wenden et al. 2016 sweet cherry phenology (Dryad) -> data/wenden_obs.csv

Experimental orchards across Europe, many cultivars per site, 1978-2015.
Each cultivar has its own "personality" (some always flower early, some late), so this
script removes those offsets and keeps ONE value per site and year: the flowering date
of a typical cultivar. Step 1 then picks up data/wenden_obs.csv automatically.

🔒 Cultivar offsets are estimated from training springs only (springs held out by
   splits.py are excluded), so no reserved bloom date shapes the training targets.

Input:  the Dryad download (.zip or unpacked) in data/raw/phenology/wenden2016/
        optional: data/raw/phenology/wenden2016/sites.csv  (site,lat,lon,alt,country)
Output: data/wenden_obs.csv  (site_id, lat, lon, alt, year, doy, source, country)
        data/logs/step1b_wenden.txt

Run from the project folder:  python forecast/step1b_wenden.py
"""

# %% ---------- Setup ----------
import io
import os
import re
import sys
import warnings
import zipfile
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
SRC_DIR = DATA / "raw" / "phenology" / "wenden2016"
SRC_DIR.mkdir(parents=True, exist_ok=True)
SITES_FILE = SRC_DIR / "sites.csv"

sys.path.insert(0, str(ROOT / "forecast"))
from logkit import tee_output  # noqa: E402

tee_output(DATA / "logs" / "step1b_wenden.txt")
from splits import is_reserved_season  # noqa: E402

# ---------- Settings ----------
PHASE = "full"          # "begin" = beginning of flowering (matches DWD); "full" = full flowering
COLUMNS = {}             # manual overrides if auto-detection picks wrong, e.g.
                         # {"site": "Site", "cultivar": "Cultivar", "year": "Year", "begin": "BF"}
MIN_CULTIVAR_YEARS = 3   # a cultivar needs this many training springs at a site for its offset
MIN_CULTIVARS = 3        # a site-year needs at least this many cultivars
MIN_YEARS = 5            # a site needs at least this many years
SOURCE = f"wenden2016_{PHASE}"

# Column names are matched after lower-casing and removing spaces/symbols
PATTERNS = {
    "site":     r"^(site|location|station|orchard|place)(name)?$",
    "country":  r"^country(name|code)?$",
    "cultivar": r"^(cultivar|variety|genotype|accession|cv)(name)?$",
    "year":     r"^(year|yr|season)$",
    "lat":      r"^lat(itude)?(deg|dd|n)?$",
    "lon":      r"^lon(g|gitude)?(deg|dd|e)?$",
    "alt":      r"^(alt(itude)?|elev(ation)?|height)(m|masl)?$",
    "begin":    r"(begin|start|onset|first).*flow|flow.*(begin|start|onset)|^(bf|fb|f1|bbch6[01])$",
    "full":     r"full.*(flow|bloom)|(flow|bloom).*full|^(ff|f2|f50|bbch65)$",
    "stage":    r"^(phase|stage|bbch|phenophase|event)(name|code)?$",
    "value":    r"^(date|doy|day|julianday|dayofyear|value)$",
}

COUNTRIES = {
    "france": "FR", "germany": "DE", "italy": "IT", "spain": "ES", "portugal": "PT",
    "greece": "GR", "switzerland": "CH", "austria": "AT", "belgium": "BE",
    "netherlands": "NL", "unitedkingdom": "GB", "uk": "GB", "england": "GB",
    "ireland": "IE", "denmark": "DK", "norway": "NO", "sweden": "SE", "finland": "FI",
    "poland": "PL", "czechrepublic": "CZ", "czechia": "CZ", "slovakia": "SK",
    "hungary": "HU", "romania": "RO", "bulgaria": "BG", "serbia": "RS", "croatia": "HR",
    "slovenia": "SI", "bosniaandherzegovina": "BA", "montenegro": "ME",
    "northmacedonia": "MK", "macedonia": "MK", "albania": "AL", "latvia": "LV",
    "lithuania": "LT", "estonia": "EE", "turkey": "TR", "turkiye": "TR", "ukraine": "UA",
    "moldova": "MD", "luxembourg": "LU", "cyprus": "CY",
}


# %% ---------- Helpers ----------
def norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def find_col(df, key):
    """The column meaning `key` (e.g. 'site'), or None."""
    if key in COLUMNS:
        return COLUMNS[key] if COLUMNS[key] in df.columns else None
    return next((c for c in df.columns if re.search(PATTERNS[key], norm(c))), None)


def read_any(name, raw):
    """All tables in one file as {label: DataFrame}; Excel sheets become separate tables."""
    n = name.lower()
    if n.endswith((".xlsx", ".xlsm", ".xls")):
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None)
        return {f"{name} [{s}]": df for s, df in sheets.items()}
    if n.endswith((".csv", ".txt", ".tsv", ".tab")):
        for enc in ("utf-8-sig", "latin-1"):
            try:
                return {name: pd.read_csv(io.BytesIO(raw), sep=None, engine="python",
                                          encoding=enc)}
            except Exception:
                continue
    return {}


def all_tables(folder):
    tables = {}
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        if f.name.lower() in ("sites.csv", "sites_template.csv"):
            continue
        if f.suffix.lower() == ".zip":
            with zipfile.ZipFile(f) as z:
                for m in z.namelist():
                    if not m.endswith("/"):
                        tables.update(read_any(f"{f.name}/{m}", z.read(m)))
        else:
            tables.update(read_any(f.name, f.read_bytes()))
    return tables


def to_doy(values, year):
    """Day of year from day numbers, Excel date numbers, real dates or date text."""
    num = pd.to_numeric(values, errors="coerce")
    if num.notna().mean() > 0.8:
        ok = num.dropna()
        if ok.between(1, 366).mean() > 0.95:
            return num                                     # already a day of year
        if ok.gt(10_000).mean() > 0.95:                    # Excel serial date numbers
            values = pd.to_datetime(num, unit="D", origin="1899-12-30")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = pd.to_datetime(values, errors="coerce", dayfirst=True)
    parts = pd.DataFrame({"year": year, "month": dt.dt.month, "day": dt.dt.day})
    return pd.to_datetime(parts, errors="coerce").dt.dayofyear


def to_deg(x):
    """Decimal degrees from 44.1, '44,1' or text like 44°07'N."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        pass
    nums = [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s)]
    if not nums:
        return np.nan
    deg = nums[0] + sum(v / 60 ** (i + 1) for i, v in enumerate(nums[1:3]))
    return -deg if re.search(r"[SWsw]", s) else deg


def country_code(x):
    if pd.isna(x) or not str(x).strip():
        return "??"
    s = str(x).strip()
    if re.fullmatch(r"[A-Za-z]{2}", s):
        return s.upper()
    return COUNTRIES.get(norm(s), "??")


def extract(df):
    """Observation rows (site, cultivar, year, doy + any site info) from one table."""
    site, year = find_col(df, "site"), find_col(df, "year")
    if site is None or year is None:
        return None
    df = df.copy()
    df[site] = df[site].ffill()                  # Excel layouts often name a site only once
    cultivar = find_col(df, "cultivar")
    if cultivar:
        df[cultivar] = df[cultivar].ffill()
    phase_col = find_col(df, PHASE)
    if phase_col is not None:                    # wide layout: one column per stage
        values, how = df[phase_col], f"column '{phase_col}'"
    else:                                        # long layout: a stage column + a value column
        stage, value = find_col(df, "stage"), find_col(df, "value")
        if stage is None or value is None:
            return None
        keep = df[stage].astype(str).map(norm).str.contains(PATTERNS[PHASE], regex=True)
        if not keep.any():
            return None
        df = df[keep]
        values, how = df[value], f"rows where '{stage}' = {PHASE} flowering, from '{value}'"
    out = pd.DataFrame({
        "site": df[site].astype(str).str.strip(),
        "cultivar": df[cultivar].astype(str).str.strip() if cultivar else "all",
        "year": pd.to_numeric(df[year], errors="coerce"),
    })
    out["doy"] = to_doy(values, out["year"])
    for key in ("lat", "lon", "alt", "country"):
        col = find_col(df, key)
        out[key] = df[col] if col else np.nan
    return out.dropna(subset=["year", "doy"]), how, cultivar is not None


def site_table(df):
    """Site information (site, lat, lon, alt, country) if this table has it."""
    site, lat, lon = find_col(df, "site"), find_col(df, "lat"), find_col(df, "lon")
    if None in (site, lat, lon):
        return None
    info = pd.DataFrame({"site": df[site].astype(str).str.strip(),
                         "lat": df[lat], "lon": df[lon]})
    for key in ("alt", "country"):
        col = find_col(df, key)
        info[key] = df[col] if col else np.nan
    return info.dropna(subset=["lat", "lon"]).drop_duplicates("site").set_index("site")


# %% ---------- 1. What's in the download? ----------
tables = all_tables(SRC_DIR)
if not tables:
    raise SystemExit(f"✋ No tables found in {SRC_DIR}\n"
                     "   Put the Dryad zip (or its unpacked files) there, then re-run~")
print(f"Found {len(tables)} table(s):")
for name, df in tables.items():
    cols = ", ".join(map(str, df.columns[:15])) + (" ..." if df.shape[1] > 15 else "")
    print(f"  {name}: {len(df):,} rows | {cols}")


# %% ---------- 2. Flowering observations ----------
parts, has_cultivar = [], False
for name, df in tables.items():
    r = extract(df)
    if r is None or r[0].empty:
        continue
    rows, how, has_cv = r
    has_cultivar |= has_cv
    parts.append(rows)
    print(f"✿ {name}: {len(rows):,} observations ({how})")
if not parts:
    raise SystemExit("✋ Couldn't recognise the flowering observations automatically.\n"
                     "   Send onee-san the table list above, or set COLUMNS at the top~")

obs = pd.concat(parts, ignore_index=True)
obs["year"] = obs["year"].astype(int)
obs = obs.groupby(["site", "cultivar", "year"], as_index=False).agg(
    doy=("doy", "mean"), lat=("lat", "first"), lon=("lon", "first"),
    alt=("alt", "first"), country=("country", "first"))
bad = ~obs["doy"].between(30, 170)
if bad.any():
    print(f"Removing {bad.sum():,} dates outside 30 Jan - 19 Jun (typos or other stages)")
obs = obs[~bad]
print(f"{len(obs):,} cultivar-years | {obs['site'].nunique()} sites | "
      f"{obs['cultivar'].nunique()} cultivars | {obs['year'].min()}-{obs['year'].max()} | "
      f"median day of year {obs['doy'].median():.0f}")


# %% ---------- 3. Site coordinates ----------
sites = sorted(obs["site"].unique())
info = obs.groupby("site")[["lat", "lon", "alt", "country"]].first()
for df in tables.values():                       # other tables with site details
    t = site_table(df)
    if t is not None:
        info = info.combine_first(t)
if SITES_FILE.exists():                          # your own sites.csv always wins
    user = pd.read_csv(SITES_FILE, dtype=str)
    user["site"] = user["site"].str.strip()
    info = user.set_index("site").combine_first(info)
info = info.reindex(sites)
info.index.name = "site"
info["lat"], info["lon"] = info["lat"].map(to_deg), info["lon"].map(to_deg)
info["alt"] = pd.to_numeric(info["alt"], errors="coerce")
info["country"] = info["country"].map(country_code)

missing = info["lat"].isna() | info["lon"].isna()
if missing.any():
    info.reset_index()[["site", "lat", "lon", "alt", "country"]].to_csv(
        SRC_DIR / "sites_template.csv", index=False)
    raise SystemExit(
        f"✋ {missing.sum()} of {len(info)} sites have no coordinates in the download.\n"
        f"   Open {SRC_DIR / 'sites_template.csv'}, fill in lat, lon (decimal degrees),\n"
        "   alt and a 2-letter country code (Table 1 of Wenden et al. 2016 lists every site),\n"
        "   save it as sites.csv in the same folder, and re-run~")
odd = ~(info["lat"].between(34, 72) & info["lon"].between(-12, 42))
if odd.any():
    print("⚠ Coordinates outside Europe (swapped lat/lon?):", ", ".join(info.index[odd]))
if info["country"].eq("??").any():
    print("⚠ Unknown country for:", ", ".join(info.index[info["country"].eq("??")]),
          "-> add a 2-letter code in sites.csv (Swiss sites must say CH for the transfer test)")


# %% ---------- 4. One "typical cultivar" date per site and year ----------
min_cv = MIN_CULTIVARS if has_cultivar else 1


def typical_dates(g):
    """Remove each cultivar's personality, then take the median per year."""
    tab = g.pivot_table(index="year", columns="cultivar", values="doy", aggfunc="mean")
    fit = ~is_reserved_season(tab.index.to_numpy())          # 🔒 training springs only
    tab = tab.loc[:, tab[fit].notna().sum() >= MIN_CULTIVAR_YEARS]
    if tab.empty:
        return None
    eff = pd.Series(0.0, index=tab.columns)                  # cultivar personalities
    for _ in range(50):
        year_val = tab.sub(eff, axis=1).median(axis=1)
        new = tab[fit].sub(year_val[fit], axis=0).median()
        new -= new.median()                                  # 0 = a typical cultivar
        done = (new - eff).abs().max() < 0.01
        eff = new
        if done:
            break
    adj = tab.sub(eff, axis=1)
    return pd.DataFrame({"year": tab.index.to_numpy(),
                         "doy": adj.median(axis=1).round(1).to_numpy(),
                         "n_cultivars": adj.notna().sum(axis=1).to_numpy()})


rows = []
for site, g in obs.groupby("site"):
    t = typical_dates(g)
    if t is not None:
        rows.append(t.assign(site=site))
typ = pd.concat(rows, ignore_index=True).dropna(subset=["doy"])
typ = typ[typ["n_cultivars"] >= min_cv]
typ = typ[typ.groupby("site")["year"].transform("size") >= MIN_YEARS]
typ = typ.join(info, on="site")


# %% ---------- 5. Save + summary ----------
out = pd.DataFrame({
    "site_id": "WEN_" + typ["site"].str.replace(r"[^A-Za-z0-9]+", "_", regex=True).str.strip("_"),
    "lat": typ["lat"], "lon": typ["lon"], "alt": typ["alt"],
    "year": typ["year"].astype(int), "doy": typ["doy"],
    "source": SOURCE, "country": typ["country"],
}).sort_values(["country", "site_id", "year"])
out.to_csv(DATA / "wenden_obs.csv", index=False)

summary = (typ.groupby("site")
              .agg(country=("country", "first"), lat=("lat", "first"), lon=("lon", "first"),
                   years=("year", "size"), first=("year", "min"), last=("year", "max"),
                   cultivars=("n_cultivars", "median"), median_doy=("doy", "median"))
              .sort_values("lat"))
print("\n=== Typical-cultivar flowering per site (south -> north) ===")
print(summary.round(1).to_string())
usable = out["year"].between(1991, 2015).sum()
print(f"\n✿ saved {len(out):,} site-years from {out['site_id'].nunique()} sites "
      f"-> {DATA / 'wenden_obs.csv'}")
print(f"  {usable:,} of them fall in 1991-2015 (used as Step 2 reaches those seasons), "
      f"{(out['year'] < 1991).sum():,} are older")
print("Next: run Step 1, then Step 3 and Step 3b~")
