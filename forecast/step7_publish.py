"""
Step 7 - Publish the website to GitHub Pages

Copies site/ (index.html, about.html and the map files) into a small publishing
repository in data/publish_repo/ and pushes it to the gh-pages branch of your repo.

- gh-pages always holds exactly ONE commit: each publish replaces it, so weekly
  forecast pictures never pile up in your repository's history.
- Files that didn't change (e.g. old hindcast maps) aren't uploaded again.
- Safety checks run first: missing map files, file types, local paths, file sizes.

Your code lives on the main branch as before - commit and push it the usual way.

Run from the project folder:
  python forecast/publish.py --check     checks only - nothing is uploaded
  python forecast/publish.py             checks, then publish
"""

# %% ---------- Setup ----------
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import date, datetime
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
SITE = ROOT / "site"
MAPS = SITE / "maps"
REPO = ROOT / "data" / "publish_repo"   # inside data/, so .gitignore keeps it out of main
BRANCH = "gh-pages"

sys.path.insert(0, str(ROOT / "forecast"))
from logkit import tee_output  # noqa: E402

tee_output(ROOT / "data" / "logs" / "publish.txt")

# ---------- Settings ----------
MAX_HINDCASTS = None   # None = publish every hindcast season; e.g. 15 = only the newest 15
ALLOWED = {".html", ".css", ".js", ".json", ".png", ".svg", ".ico", ".txt", ".webmanifest"}
TEXT = (".html", ".css", ".js", ".json", ".txt")
WARN_FILE_MB, MAX_FILE_MB = 50, 95      # GitHub refuses single files over 100 MB
WARN_SITE_MB = 800                      # a GitHub Pages site may be up to 1 GB
LOCAL_PATH = re.compile(r"[A-Za-z]:(?:\\\\|\\|/)+Users|/home/\w|/Users/\w")

ap = argparse.ArgumentParser(description="Publish site/ to GitHub Pages")
ap.add_argument("--check", action="store_true", help="run the checks only, upload nothing")
ap.add_argument("--message", help="commit message for this publish (optional)")
args = ap.parse_args()

if shutil.which("git") is None:
    raise SystemExit("✋ git not found - install Git for Windows, then restart VS Code~")


def git(*cmd, cwd=REPO, check=True):
    """Run a git command quietly and return its output."""
    r = subprocess.run(["git", "-c", "core.autocrlf=false", *cmd], cwd=cwd,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        if check:
            raise SystemExit(f"✋ git {' '.join(cmd)} failed:\n{(r.stderr or r.stdout).strip()}")
        return ""
    return r.stdout.strip()


# %% ---------- 1. What goes online? ----------
problems, warnings = [], []
for f, fix in ((SITE / "index.html", "save the web page"), (MAPS / "index.json", "run Step 5")):
    if not f.exists():
        problems.append(f"missing {f.relative_to(ROOT).as_posix()} ({fix})")
if problems:
    raise SystemExit("✋ " + "\n✋ ".join(problems))

wanted = {".nojekyll": b""}   # tells GitHub Pages to serve the files exactly as they are
for f in sorted(SITE.rglob("*")):
    rel = f.relative_to(SITE).as_posix()
    if not f.is_file() or rel.startswith("maps/"):
        continue
    if f.suffix.lower() in ALLOWED:
        wanted[rel] = f
    else:
        warnings.append(f"skipped site/{rel} (not a web file type)")

# Hindcast maps listed in index.json
index = json.loads((MAPS / "index.json").read_text(encoding="utf-8"))
seasons = sorted(int(s) for s in index["seasons"])
if MAX_HINDCASTS:
    seasons = seasons[-MAX_HINDCASTS:]
if not seasons:
    raise SystemExit("✋ index.json lists no seasons - run Step 5 first~")
for s in seasons:
    for name in (f"bloom_{s}.png", f"veil_{s}.png", f"bloom_{s}.json"):
        if (MAPS / name).exists():
            wanted[f"maps/{name}"] = MAPS / name
        else:
            problems.append(f"missing maps/{name} - re-run Step 5")
index_out = dict(index, seasons=seasons, latest=seasons[-1])
wanted["maps/index.json"] = (json.dumps(index_out, indent=2) + "\n").encode("utf-8")

# The live forecast (optional)
fc = None
if (MAPS / "forecast.json").exists():
    fc = json.loads((MAPS / "forecast.json").read_text(encoding="utf-8"))
    s = int(fc["season"])
    files = ["forecast.json", fc["file"], f"fc_bloom_{s}.png", f"fc_veil_{s}.png"]
    gone = [n for n in files if not (MAPS / n).exists()]
    if gone:
        problems.append(f"forecast files missing: {', '.join(gone)} - re-run Step 6b")
    for n in files:
        if n not in gone:
            wanted[f"maps/{n}"] = MAPS / n
    today = date.today()
    age = (today - date.fromisoformat(fc["issued"])).days
    if today > date(s, 6, 30):
        warnings.append(f"the {s} forecast's season is over - delete site/maps/forecast.json "
                        "to show hindcasts only")
    elif age > 10:
        warnings.append(f"the forecast was issued {age} days ago - run Step 6a + 6b "
                        "(or weekly_update.py) for a fresh one")
else:
    warnings.append("no forecast yet - the site shows hindcasts only (run Step 6b)")

# Size and privacy checks
total = 0
for rel, src in wanted.items():
    size = len(src) if isinstance(src, bytes) else src.stat().st_size
    total += size
    if size > MAX_FILE_MB * 1e6:
        problems.append(f"{rel} is {size / 1e6:.0f} MB - GitHub refuses files over 100 MB "
                        "(lower UPSAMPLE in Steps 5 and 6b)")
    elif size > WARN_FILE_MB * 1e6:
        warnings.append(f"{rel} is {size / 1e6:.0f} MB - large for a web page")
    if rel.endswith(TEXT):
        text = (src.decode("utf-8", "replace") if isinstance(src, bytes)
                else src.read_text(encoding="utf-8", errors="replace"))
        if LOCAL_PATH.search(text):
            problems.append(f"{rel} contains a file path from your computer "
                            "(possibly your user name) - tell onee-san which file~")
if total > WARN_SITE_MB * 1e6:
    warnings.append(f"the site is {total / 1e6:.0f} MB - GitHub Pages allows up to 1 GB; "
                    "set MAX_HINDCASTS to publish fewer past seasons")

print(f"Files to publish: {len(wanted)} ({total / 1e6:.1f} MB)")
print(f"Hindcast seasons: {seasons[0]}-{seasons[-1]} ({len(seasons)} seasons)")
if fc:
    print(f"Forecast: season {fc['season']}, issued {fc['issued']}, "
          f"weather observed until {fc.get('last_obs') or '-'}")
for w in warnings:
    print("  ⚠", w)
if problems:
    raise SystemExit("✋ Not publishing:\n  - " + "\n  - ".join(problems))
print("✿ All checks passed")
if args.check:
    print("(--check: nothing was uploaded)")
    sys.exit(0)


# %% ---------- 2. Where does it go? ----------
url = git("remote", "get-url", "origin", cwd=ROOT, check=False)
if not url:
    raise SystemExit("✋ Your project has no 'origin' remote. Check with:  git remote -v\n"
                     "   Add it with:  git remote add origin https://github.com/<you>/<repo>.git")
pages_url = None
m = re.search(r"github\.com[:/]+([^/]+)/([^/]+?)(?:\.git)?/?$", url)
if m:
    user, repo = m.group(1), m.group(2)
    pages_url = (f"https://{repo.lower()}/" if repo.lower() == f"{user.lower()}.github.io"
                 else f"https://{user.lower()}.github.io/{repo}/")


# %% ---------- 3. Mirror the files into the publishing repository ----------
if not (REPO / ".git").exists():
    REPO.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    git("symbolic-ref", "HEAD", f"refs/heads/{BRANCH}")
    print(f"✿ created the publishing repository in {REPO}")
if "origin" in git("remote").split():
    git("remote", "set-url", "origin", url)
else:
    git("remote", "add", "origin", url)

for f in sorted(REPO.rglob("*"), reverse=True):        # files before their folders
    rel_path = f.relative_to(REPO)
    if rel_path.parts[0] == ".git":
        continue
    if f.is_file() and rel_path.as_posix() not in wanted:
        f.unlink()                                       # e.g. last season's forecast
    elif f.is_dir() and not any(f.iterdir()):
        f.rmdir()

changed = 0
for rel, src in wanted.items():
    dest = REPO / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(src, bytes):
        if not dest.exists() or dest.read_bytes() != src:
            dest.write_bytes(src)
            changed += 1
    else:
        st = src.stat()
        dt = dest.stat() if dest.exists() else None
        if dt is None or dt.st_size != st.st_size or int(dt.st_mtime) != int(st.st_mtime):
            shutil.copy2(src, dest)
            changed += 1


# %% ---------- 4. One fresh commit, pushed over the old one ----------
git("add", "-A")
tree = git("write-tree")
if tree == git("rev-parse", "--verify", "-q", f"refs/remotes/origin/{BRANCH}^{{tree}}", check=False):
    print("✿ Nothing changed since the last publish - the live site is already up to date~")
    sys.exit(0)

name = git("config", "user.name", cwd=ROOT, check=False) or "sakura-publisher"
email = (git("config", "user.email", cwd=ROOT, check=False)
         or "sakura-publisher@users.noreply.github.com")
msg = args.message or (f"Publish {datetime.now():%Y-%m-%d %H:%M}"
                       + (f" (forecast issued {fc['issued']})" if fc else ""))
commit = git("-c", f"user.name={name}", "-c", f"user.email={email}",
             "commit-tree", tree, "-m", msg)          # no parent: history is always one commit
git("update-ref", f"refs/heads/{BRANCH}", commit)

print(f"Uploading ({changed} new or changed files; a GitHub sign-in window may appear)...",
      flush=True)
r = subprocess.run(["git", "push", "--force", "origin", BRANCH], cwd=REPO)
if r.returncode != 0:
    raise SystemExit("✋ Upload failed - see git's message above. Usually a sign-in problem;\n"
                     "   the live site was NOT changed. Fix it and run publish.py again~")

# Tidy up: forget older versions locally (the remote keeps only the newest anyway)
git("reflog", "expire", "--expire=now", "--all", check=False)
git("gc", "--prune=now", "--quiet", check=False)

print(f"\n🌸 Published! {pages_url or 'Your GitHub Pages site'} updates within a few minutes.")
print("   First time? GitHub -> Settings -> Pages -> 'Deploy from a branch' -> gh-pages / (root) -> Save")
