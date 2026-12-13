"""
Step 6a - Fetch this season's newest temperatures for the live forecast

Downloads ERA5-Land daily means for the CURRENT season (from 1 October) that are
missing on disk:
  - complete months        -> data/raw/era5land/t2m_mean_YYYY_MM.nc
                              (Step 2 sees them and skips those months)
  - the unfinished month   -> data/raw/era5land_recent/t2m_recent_YYYY_MM.nc
                              (replaced each run, up to about 6 days ago)
Same dataset, area and settings as Step 2, so the grids match exactly.

⚠ The CDS currently handles one request at a time: pause Step 2 right after a ✅,
  run this script, then start Step 2 again (it continues where it left off).

Run from the project folder:  python forecast/step6a_fetch_recent.py
"""

# %% ---------- Setup ----------
import calendar
import os
import re
import shutil
import sys
import time
import zipfile
from datetime import date, timedelta
from pathlib import Path

import cdsapi
import pandas as pd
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
DATA = ROOT / "data"
MAIN = DATA / "raw" / "era5land"
RECENT = DATA / "raw" / "era5land_recent"
MAIN.mkdir(parents=True, exist_ok=True)
RECENT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "forecast"))
from logkit import tee_output  # noqa: E402

tee_output(DATA / "logs" / "step6a_fetch_recent.txt")

DATASET = "derived-era5-land-daily-statistics"
AREA = [71, -11, 35, 40]   # must be IDENTICAL to Step 2, or the grids won't line up
FORECAST_SEASON = None     # None = the season in progress (Oct-Jun); or e.g. 2027
LAG_DAYS = 6               # ERA5-Land runs about 5 days behind real time
STEP_BACK_DAYS = 2         # if the newest days aren't ready yet, ask for 2 days fewer...
MAX_STEPS_BACK = 3         # ...up to 3 times
FATAL_HINTS = ("401", "unauthorized", "authentication", "licence", "license", "terms of use")
MAIN_RE = re.compile(r"^t2m_mean_(\d{4})_(\d{2}(?:-\d{2})*)\.nc$")

client = cdsapi.Client(quiet=True)   # reads ~/.cdsapirc, same as Step 2


def make_request(year, month, days):
    return {
        "variable": ["2m_temperature"],
        "year": str(year),
        "month": [f"{month:02d}"],
        "day": days,
        "daily_statistic": "daily_mean",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
    }


def fetch(request, dest):
    """Download one request to dest via .part files, unzipping if the CDS sends a zip."""
    tmp = dest.with_name(dest.name + ".part")
    client.retrieve(DATASET, request).download(str(tmp))
    if zipfile.is_zipfile(tmp):
        unzipped = dest.with_name(dest.name + ".unzip.part")
        with zipfile.ZipFile(tmp) as z:
            nc_files = [n for n in z.namelist() if n.endswith(".nc")]
            if not nc_files:
                raise RuntimeError(f"No .nc file inside the zip: {z.namelist()}")
            with z.open(nc_files[0]) as src, open(unzipped, "wb") as out:
                shutil.copyfileobj(src, out)
        unzipped.replace(dest)
        tmp.unlink()
    else:
        tmp.replace(dest)
    return dest


def check_fatal(error):
    """Stop for errors that retrying can't fix; otherwise return the message."""
    msg = str(error)
    if any(h in msg.lower() for h in FATAL_HINTS):
        raise SystemExit(f"✋ Stopping - retrying won't fix this one:\n{msg}")
    return msg


def complete_months():
    """(year, month) pairs already covered by Step 2-style files."""
    have = set()
    for f in MAIN.glob("t2m_mean_*.nc"):
        m = MAIN_RE.match(f.name)
        if m:
            have.update((int(m.group(1)), int(x)) for x in m.group(2).split("-"))
    return have


def last_day_in(path):
    """Newest date inside a temperature file (None if it can't be read)."""
    try:
        with xr.open_dataset(path) as ds:
            tdim = "valid_time" if "valid_time" in ds.dims else "time"
            return pd.Timestamp(ds[tdim].values.max()).date()
    except Exception:
        return None


def fetch_full_month(year, month):
    """A complete month into Step 2's folder, with a few patient retries."""
    dest = MAIN / f"t2m_mean_{year}_{month:02d}.nc"
    days = [f"{d:02d}" for d in range(1, 32)]           # invalid dates are ignored
    for attempt in range(1, 4):
        print(f"  ⟳ requesting all of {year}-{month:02d} (queued at the CDS~)", flush=True)
        try:
            return fetch(make_request(year, month, days), dest)
        except Exception as e:
            print(f"  ⚠ attempt {attempt}/3 failed: {check_fatal(e)[:200]}")
            if attempt < 3:
                time.sleep(120 * attempt)
    return None


def fetch_partial_month(year, month, end):
    """Days 1..end of the unfinished month; steps back a little if the newest days aren't ready."""
    dest = RECENT / f"t2m_recent_{year}_{month:02d}.nc"
    first = date(year, month, 1)
    for step in range(MAX_STEPS_BACK + 1):
        if end < first:
            break
        days = [f"{d:02d}" for d in range(1, end.day + 1)]
        print(f"  ⟳ requesting {year}-{month:02d}, days 1-{end.day} (queued at the CDS~)",
              flush=True)
        try:
            fetch(make_request(year, month, days), dest)
            return end
        except Exception as e:
            print(f"  ⚠ failed: {check_fatal(e)[:200]}")
            end -= timedelta(days=STEP_BACK_DAYS)
            if step < MAX_STEPS_BACK and end >= first:
                print(f"  ☕ trying again up to {end:%d %b} in a minute...")
                time.sleep(60)
    return None


# %% ---------- Fetch what's missing ----------
today = date.today()
if FORECAST_SEASON is None and 7 <= today.month <= 9:
    raise SystemExit("Between seasons (July-September): the next season starts on 1 October~")
season = FORECAST_SEASON or (today.year + 1 if today.month >= 10 else today.year)
last_ok = min(today - timedelta(days=LAG_DAYS), date(season, 6, 30))
print(f"Season {season}: observed temperatures wanted from 1 Oct {season - 1} "
      f"to about {last_ok:%d %b %Y}")

have = complete_months()
reached = None
months = [(season - 1, m) for m in (10, 11, 12)] + [(season, m) for m in range(1, 7)]
for y, m in months:
    first = date(y, m, 1)
    last = date(y, m, calendar.monthrange(y, m)[1])
    recent_file = RECENT / f"t2m_recent_{y}_{m:02d}.nc"
    if first > last_ok:
        break
    if (y, m) in have:
        print(f"  ✓ {y}-{m:02d} complete already")
        recent_file.unlink(missing_ok=True)   # superseded by the complete month
        reached = last
        continue
    if last <= last_ok:                       # a whole month is ready at the CDS
        if not fetch_full_month(y, m):
            print(f"  ❌ {y}-{m:02d} failed - run this script again later")
            break
        print(f"  ✅ {y}-{m:02d} saved as a complete month (Step 2 will skip it)")
        recent_file.unlink(missing_ok=True)
        reached = last
        continue
    # The month in progress
    have_until = last_day_in(recent_file) if recent_file.exists() else None
    if have_until and have_until >= last_ok:
        print(f"  ✓ {y}-{m:02d} already up to {have_until:%d %b} - nothing newer yet")
        reached = have_until
        break
    got = fetch_partial_month(y, m, last_ok)
    if got:
        print(f"  ✅ {y}-{m:02d} days 1-{got.day} saved")
        reached = got
    else:
        print(f"  ❌ couldn't fetch {y}-{m:02d} right now - try again later")
        reached = have_until or reached
    break

if reached:
    print(f"\n✿ Season {season}: observed temperatures now reach {reached:%d %b %Y}")
else:
    print(f"\nNothing observed for season {season} yet (it starts on 1 October).")
print("Next: python forecast/step6b_forecast.py  - and restart Step 2 if you paused it~")
