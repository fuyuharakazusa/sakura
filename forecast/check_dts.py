"""Thirty-second sanity check for the DTS rate in model.py (read-only, changes nothing)."""
import numpy as np
import model

# 1. Which unit do the training temperatures use? Expect roughly -30 ... 35 (°C).
with np.load("data/training.npz") as npz:
    for name in npz.files:
        try:
            arr = npz[name]
        except ValueError:                  # object arrays: not temperatures anyway
            continue
        if arr.dtype.kind == "f" and arr.size:
            print(f"{name}: shape {arr.shape}, min {np.nanmin(arr):.1f}, max {np.nanmax(arr):.1f}")

# 2. Does the DTS rate behave?
TEMPS = np.array([-5.0, 0.0, 5.0, 15.0, 25.0])  # daily means in °C, like the data
EA = 80_000   # J/mol. Use 80 if your function expects kJ/mol, or 19.1 for kcal/mol.

with np.errstate(all="ignore"):              # let the checks below explain problems
            rates = np.asarray(model.forcing_rate(TEMPS, "dts", EA), dtype=float)   # the model's real formula

print()
for t, r in zip(TEMPS, rates):
    print(f"{t:6.1f} °C -> {r:.3f} standard days")

assert np.all(np.isfinite(rates)), "inf or nan: °C is going into a Kelvin formula"
assert abs(rates[3] - 1) < 1e-9, "a 15 °C day should count exactly 1.0"
assert np.all(np.diff(rates) > 0), "rates must rise with temperature"
assert rates[2] < 0.6, "5 °C counts almost a full day: the Ea unit and R don't match"
print("✿ DTS rate looks healthy")
