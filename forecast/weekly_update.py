"""
Weekly update - fetch the newest temperatures, rebuild the forecast, publish it

  python forecast/weekly_update.py               Step 6a -> Step 6b -> publish
  python forecast/weekly_update.py --skip-fetch  Step 6b -> publish (no CDS request)
  python forecast/weekly_update.py --check       everything, but don't upload

⚠ While Step 2 is still downloading, pause it right after a ✅ before running this
  (the CDS currently handles one request at a time), then start Step 2 again.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path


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
ap = argparse.ArgumentParser(description="Fetch, forecast and publish in one go")
ap.add_argument("--skip-fetch", action="store_true", help="don't request new temperatures")
ap.add_argument("--check", action="store_true", help="build everything, but don't upload")
args = ap.parse_args()

steps = [] if args.skip_fetch else [["step6a_fetch_recent.py"]]
steps += [["step6b_forecast.py"], ["publish.py", *(["--check"] if args.check else [])]]

for step in steps:
    print(f"\n{'=' * 60}\n✿ {' '.join(step)}\n{'=' * 60}", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "forecast" / step[0]), *step[1:]], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"✋ {step[0]} stopped with an error - the live site was NOT changed.\n"
                         "   Its log is in data/logs/~")

print("\n🌸 All done!" + ("" if args.check else " The new forecast goes live within a few minutes."))
