"""
Step 2 (bundled + sequential) - Download ERA5-Land daily mean 2 m temperature
-> data/raw/era5land/t2m_mean_<year>_<months>.nc
   e.g. t2m_mean_2024_01-02-03-04-05-06.nc  (Jan-Jun 2024 in one file)

- Bundles several months of the SAME calendar year into one request
  (default: Jan-Jun + Oct-Dec = 2 requests per year instead of 9)
- One request at a time, with a polite pause in between
- Retries with growing waits when the CDS is busy
- Splits a bundle in half automatically if the CDS says it's too large
- Reuses your existing one-month files (t2m_mean_YYYY_MM.nc)
- Safe to stop (Ctrl+C) and re-run: only missing months are requested

Run from the project folder:  python forecast/step2_download_era5.py
"""

# %% ---------- Setup ----------
import calendar
import os
import re
import shutil
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import cdsapi
import xarray as xr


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
RAW = ROOT / "data" / "raw" / "era5land"
RAW.mkdir(parents=True, exist_ok=True)
LOG_FILE = RAW.parent / "era5land_download_log.txt"

DATASET = "derived-era5-land-daily-statistics"
AREA = [71, -11, 35, 40]   # North, West, South, East (continental Europe)
FIRST_SEASON = 1991        # a season = Oct of the previous year -> Jun of this year
NEWEST_FIRST = True        # recent seasons first, so Step 3 can start early

# How months are bundled. Each group must stay inside ONE calendar year.
#   Default: [[1, 2, 3, 4, 5, 6], [10, 11, 12]]                    -> 2 requests per year
#   Bolder:  [[1, 2, 3, 4, 5, 6, 10, 11, 12]] with MAX_MONTHS = 9  -> 1 request per year
MONTH_GROUPS = [[1, 2, 3, 4, 5, 6, 10, 11, 12]]   # one request per calendar year
MAX_MONTHS_PER_REQUEST = 9 

PAUSE_SECONDS = 15         # polite break between requests
MAX_ATTEMPTS = 6           # tries per bundle before moving on (re-run later to retry)
MAX_WAIT = 30 * 60         # longest wait between retries, in seconds

# Messages meaning "this request is too big" -> split it instead of retrying
SIZE_HINTS = ("cost", "too large", "too big", "request size")
# Messages meaning "retrying won't help" -> stop and explain
FATAL_HINTS = ("401", "unauthorized", "authentication", "licence", "license",
               "terms of use", "bad request", "invalid request")

FILE_RE = re.compile(r"^t2m_mean_(\d{4})_(\d{2}(?:-\d{2})*)\.nc$")

client = cdsapi.Client(quiet=True)   # reads ~/.cdsapirc


class TooBig(Exception):
    """The CDS rejected a request for being too large."""


def log(msg):
    """Print with a timestamp and keep a copy in a log file (handy after a night run)."""
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def time_dim(ds):
    return "valid_time" if "valid_time" in ds.dims else "time"


def season_of(year, month):
    """Oct-Dec belong to the following spring's season."""
    return year + 1 if month >= 10 else year


def season_months(season):
    """The 9 months of one season: Oct-Dec of the previous year, then Jan-Jun."""
    return [(season - 1, m) for m in (10, 11, 12)] + [(season, m) for m in range(1, 7)]


def is_available(year, month):
    """True if the whole month is at least a week old (ERA5-Land lags ~5 days)."""
    month_end = date(year, month, calendar.monthrange(year, month)[1])
    return month_end <= date.today() - timedelta(days=7)


def label(year, months):
    """Readable name for a bundle, e.g. '2024 Jan-Jun'."""
    names = [calendar.month_abbr[m] for m in months]
    if len(months) > 1 and months == list(range(months[0], months[-1] + 1)):
        return f"{year} {names[0]}-{names[-1]}"
    return f"{year} {','.join(names)}"


def bundle_path(year, months):
    return RAW / f"t2m_mean_{year}_{'-'.join(f'{m:02d}' for m in months)}.nc"


def files_by_month():
    """{(year, month): [files]} for every month covered by a finished file."""
    have = {}
    for f in RAW.glob("t2m_mean_*.nc"):
        match = FILE_RE.match(f.name)
        if match:
            for mm in match.group(2).split("-"):
                have.setdefault((int(match.group(1)), int(mm)), []).append(f)
    return have


def needed_months():
    """Every (year, month) the model needs that is already available at the CDS."""
    wanted = sorted({m for group in MONTH_GROUPS for m in group})
    return [(y, m) for y in range(FIRST_SEASON - 1, date.today().year + 1)
            for m in wanted
            if season_of(y, m) >= FIRST_SEASON and is_available(y, m)]


def plan_jobs():
    """Bundle the missing months: same calendar year, same group, limited size."""
    missing = set(needed_months()) - set(files_by_month())
    jobs = []
    for y in sorted({y for y, _ in missing}):
        for group in MONTH_GROUPS:
            months = [m for m in group if (y, m) in missing]
            for i in range(0, len(months), MAX_MONTHS_PER_REQUEST):
                jobs.append((y, months[i:i + MAX_MONTHS_PER_REQUEST]))
    # Order by the season each bundle completes, so full seasons arrive early
    jobs.sort(key=lambda j: (max(season_of(j[0], m) for m in j[1]), j[0], j[1][0]),
              reverse=NEWEST_FIRST)
    return jobs


def make_request(year, months, days=None, area=AREA):
    return {
        "variable": ["2m_temperature"],
        "year": str(year),                                  # one year per request...
        "month": [f"{m:02d}" for m in months],              # ...but several months are fine
        "day": days or [f"{d:02d}" for d in range(1, 32)],  # invalid dates are ignored
        "daily_statistic": "daily_mean",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": area,
    }


def fetch(request, dest):
    """Download one request to dest via a .part file, unzipping if the CDS sends a zip."""
    tmp = dest.with_name(dest.name + ".part")
    client.retrieve(DATASET, request).download(str(tmp))
    if zipfile.is_zipfile(tmp):
        with zipfile.ZipFile(tmp) as z:
            nc_files = [n for n in z.namelist() if n.endswith(".nc")]
            if not nc_files:
                raise RuntimeError(f"No .nc file inside the zip: {z.namelist()}")
            with z.open(nc_files[0]) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
        tmp.unlink()
    else:
        tmp.replace(dest)
    return dest


def fetch_with_retries(request, dest):
    """Try a request several times, waiting longer after each failure."""
    wait = 60
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return fetch(request, dest)
        except Exception as e:
            msg = str(e)
            if any(h in msg.lower() for h in SIZE_HINTS):
                raise TooBig(msg) from e
            if any(h in msg.lower() for h in FATAL_HINTS):
                raise SystemExit(f"\n✋ Stopping - retrying won't fix this one:\n{msg}")
            if attempt == MAX_ATTEMPTS:
                raise
            log(f"   ⚠ attempt {attempt}/{MAX_ATTEMPTS} failed: {msg[:200]}")
            log(f"   ☕ waiting {wait // 60} min before trying again...")
            time.sleep(wait)
            wait = min(wait * 2, MAX_WAIT)


def download_bundle(year, months):
    """Download one bundle; if the CDS says it's too large, split it in half."""
    try:
        fetch_with_retries(make_request(year, months), bundle_path(year, months))
    except TooBig as e:
        if len(months) == 1:
            raise RuntimeError(f"even a single month is too large: {e}") from e
        half = len(months) // 2
        log(f"   ✂ {label(year, months)} is too large for one request - splitting it")
        download_bundle(year, months[:half])
        download_bundle(year, months[half:])


# %% ---------- Quick test: does a multi-month request work? ----------
test_file = RAW.parent / "era5land_test_bundle.nc"   # kept outside the main folder
if not test_file.exists():
    log("Sending a tiny bundled test (2 months x 1 day, Switzerland)...")
    fetch_with_retries(make_request(2024, [3, 4], days=["01"], area=[48, 5, 45, 11]),
                       test_file)
with xr.open_dataset(test_file) as ds:
    n_days = ds.sizes[time_dim(ds)]
if n_days == 2:
    log("✿ Test OK: 2 months arrived in one file - bundling works!")
else:
    log(f"⚠ Test file has {n_days} time steps instead of 2 - check it before the big run")


# %% ---------- Full download: one bundle at a time ----------
for leftover in RAW.glob("*.part"):   # half-finished files from an interrupted run
    leftover.unlink()

jobs = plan_jobs()
n_needed = len(needed_months())
n_missing = sum(len(months) for _, months in jobs)
log(f"{n_missing}/{n_needed} months missing -> {len(jobs)} bundled requests")

failed, durations = [], []
for i, (y, months) in enumerate(jobs, 1):
    name = label(y, months)
    log(f"[{i}/{len(jobs)}] ⟳ {name} requested ({len(months)} months, queued at the CDS~)")
    t0 = time.time()
    try:
        download_bundle(y, months)
        durations.append(time.time() - t0)
        eta_h = (len(jobs) - i) * sum(durations) / len(durations) / 3600
        log(f"[{i}/{len(jobs)}] ✅ {name} done in {durations[-1] / 60:.0f} min "
            f"(~{eta_h:.1f} h left at this pace)")
    except Exception as e:
        failed.append(name)
        log(f"[{i}/{len(jobs)}] ❌ {name} skipped for now: {str(e)[:200]}")
    if i < len(jobs):
        time.sleep(PAUSE_SECONDS)

if failed:
    log(f"{len(failed)} bundles failed: {', '.join(failed)}")
    log("Just run the script again later - it only requests what's missing.")
else:
    log("✿ All months downloaded!")


# %% ---------- Check: completeness, day counts, complete seasons, a peek ----------
import matplotlib.pyplot as plt

have = files_by_month()
needed = needed_months()
missing = [label(y, [m]) for y, m in needed if (y, m) not in have]
doubled = [label(y, [m]) for (y, m), fs in sorted(have.items()) if len(fs) > 1]
files = sorted(f for f in RAW.glob("t2m_mean_*.nc") if FILE_RE.match(f.name))
size_gb = sum(f.stat().st_size for f in files) / 1e9
print(f"{len(files)} files covering {len(needed) - len(missing)}/{len(needed)} months, "
      f"{size_gb:.1f} GB total")
if missing:
    print("Missing:", ", ".join(missing[:20]), "..." if len(missing) > 20 else "")
if doubled:
    print("⚠ Months found in more than one file (delete the extra copy):", ", ".join(doubled))

# Does each file contain exactly the days its name promises?
problems = []
for f in files:
    match = FILE_RE.match(f.name)
    year, mms = int(match.group(1)), [int(x) for x in match.group(2).split("-")]
    expected = sum(calendar.monthrange(year, mm)[1] for mm in mms)
    with xr.open_dataset(f) as ds:
        n = ds.sizes[time_dim(ds)]
    if n != expected:
        problems.append(f"{f.name}: {n} days (expected {expected})")
print("Day counts:", "all correct ✿" if not problems else "problems found!")
for p in problems:
    print("  ⚠", p, "-> delete this file and re-run the script")

complete = [s for s in range(FIRST_SEASON, date.today().year + 1)
            if all(ym in have for ym in season_months(s))]
print(f"Complete seasons ready for Step 3: {len(complete)}")
print(", ".join(map(str, complete)) or "(none yet)")

if files:
    with xr.open_dataset(files[-1]) as ds:
        print(ds)                                     # dimensions, coordinates, variable name
        var = "t2m" if "t2m" in ds.data_vars else list(ds.data_vars)[0]
        t = (ds[var].isel({time_dim(ds): 0}) - 273.15).load()   # Kelvin -> °C
    print(f"Temperature range: {float(t.min()):.1f} to {float(t.max()):.1f} °C")
    t.plot(cmap="RdYlBu_r", figsize=(9, 6))
    plt.title(f"{files[-1].name}: first day, daily mean (°C)")
    plt.show()
