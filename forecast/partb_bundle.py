"""Collect everything onee-san needs for Part B into data/logs/partb_bundle.txt.
Read-only: it never changes data, parameters or code."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/logs/partb_bundle.txt")
lines = []


def say(text=""):
    lines.append(str(text))


def grep(path, patterns, context=0, ignore_case=False):
    """Matching lines with line numbers, like Select-String."""
    path = Path(path)
    if not path.exists():
        say(f"({path} not found)")
        return
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rx = re.compile("|".join(patterns), re.IGNORECASE if ignore_case else 0)
    shown = set()
    for i, line in enumerate(text):
        if rx.search(line):
            for j in range(max(0, i - context), min(len(text), i + context + 1)):
                if j not in shown:
                    shown.add(j)
                    say(f"{path.name}:{j + 1}: {text[j].rstrip()}")


def outline(obj, indent=0):
    """The shape of a JSON dict, without printing thousands of numbers."""
    pad = "  " * indent
    for key, val in obj.items():
        if isinstance(val, dict) and len(val) <= 25:
            say(f"{pad}{key}:")
            outline(val, indent + 1)
        elif isinstance(val, (dict, list)):
            say(f"{pad}{key}: {type(val).__name__} with {len(val)} entries")
        else:
            say(f"{pad}{key}: {val!r}"[:160])


def npz_arrays():
    with np.load("data/training.npz") as d:
        for name in d.files:
            try:
                a = d[name]
            except ValueError:
                say(f"{name}: object array")
                continue
            info = f"{name}: {a.dtype}, shape {a.shape}"
            if a.size and a.dtype.kind in "fiu":
                info += f", min {np.nanmin(a):.6g}, max {np.nanmax(a):.6g}"
            if a.dtype.kind == "f":
                info += f", NaN count {int(np.isnan(a).sum())}"
            elif a.dtype.kind == "b":
                info += f", True count {int(a.sum())}"
            elif a.dtype.kind in "US" and a.size:
                info += f", e.g. {np.unique(a)[:6].tolist()}"
            say(info)


def relabelling():
    o = pd.read_csv("data/bloom_obs.csv")
    other_old = set(o.loc[(o.source == "dwd_other") & (o.year <= 2013), "site_id"])
    early_old = set(o.loc[(o.source == "dwd_early") & (o.year <= 2013), "site_id"])
    early_new = set(o.loc[(o.source == "dwd_early") & (o.year >= 2014), "site_id"])
    both = other_old & early_new
    say(f"stations with dwd_other up to 2013:       {len(other_old)}")
    say(f"stations with dwd_early from 2014:        {len(early_new)}")
    say(f"in both:                                  {len(both)}")
    say(f"  of which new to dwd_early after 2013:   {len(both - early_old)}")


def step4_header():
    log = Path("data/logs/step4_rehearsal_v3.txt")
    if not log.exists():
        say(f"({log} not found)")
        return
    for n, line in enumerate(log.read_text(encoding="utf-8", errors="replace").splitlines()):
        if line.startswith("=== Cross-validated") or n >= 80:
            break
        say(line.rstrip())


def step6b_log():
    logs = sorted(Path("data/logs").glob("*6b*"), key=lambda p: p.stat().st_mtime)
    if not logs:
        say("(no Step 6b log found)")
        return
    say(f"(from {logs[-1].name})")
    grep(logs[-1], [r"warm", r"analog", r"member"], ignore_case=True)


def map_threshold():
    for f in ("forecast/step5_hindcast_maps.py", "forecast/step6b_forecast.py"):
        grep(f, [r"MAP_EXCLUDE"], context=4)


def code_outline():
    const = r"^[A-Z_][A-Z0-9_]*\s*="
    grep("forecast/model.py", [r"^def ", r"^class ", const, r"dts_rate", r"exp\("])
    grep("forecast/splits.py", [r"^def ", const])
    grep("forecast/step4_rehearsal.py", [r"^def ", r"^import ", r"^from ", const,
                                         r"np\.load", r"read_csv", r"savez", r"to_csv", r"json\.dump"])
    for f in ("forecast/step5_hindcast_maps.py", "forecast/step6b_forecast.py"):
        grep(f, [r"params_"])


def params_outline():
    params = json.loads(Path("data/params_rehearsal.json").read_text(encoding="utf-8"))
    if isinstance(params, dict):
        outline(params)
    else:
        say(f"top level: {type(params).__name__} with {len(params)} entries")


def saved_files():
    skip = {"raw", "publish_repo", "forecast_archive", "frozen"}
    for f in sorted(Path("data").rglob("*")):
        if f.is_file() and not (skip & set(f.parts)) and re.search(r"cv|pred|resid|\.png$", f.name, re.I):
            say(f"{f.relative_to('data')}  ({f.stat().st_size / 1e6:.1f} MB)")


SECTIONS = [
    ("1. training.npz arrays", npz_arrays),
    ("2. dwd_other -> dwd_early relabelling", relabelling),
    ("3. Step 4 log, top part (weights and shares)", step4_header),
    ("4. Newest Step 6b log (warming, analogs)", step6b_log),
    ("5. Which threshold paints the map", map_threshold),
    ("6. Code outline for step4_final.py", code_outline),
    ("7. params_rehearsal.json (structure only)", params_outline),
    ("8. Saved predictions and plots in data/", saved_files),
]

for title, func in SECTIONS:
    say()
    say(f"===== {title} =====")
    try:
        func()
    except Exception as err:          # one missing file shouldn't hide the other sections
        say(f"(failed: {type(err).__name__}: {err})")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"✿ Wrote {len(lines)} lines to {OUT}")
