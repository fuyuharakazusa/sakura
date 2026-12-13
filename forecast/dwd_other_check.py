import re
from pathlib import Path
import pandas as pd

for f in sorted(Path("data/raw/phenology").glob("*.txt")):
    if re.search(r"S(ue|ü)sskirsche", f.name, re.I):
        print(f.name)

obs = pd.read_csv("data/bloom_obs.csv", dtype={"site_id": str})
other = obs.loc[obs["source"] == "dwd_other", ["site_id", "year"]]
for src in ["dwd_early", "dwd_late"]:
    both = other.merge(obs.loc[obs["source"] == src, ["site_id", "year"]])
    print(f"dwd_other site-years also reported as {src}: {len(both)} of {len(other)}")
