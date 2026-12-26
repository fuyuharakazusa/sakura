"""
forecast/model.py - the sakura bloom models (v2)

  fsd  fixed start date + degree-day forcing         shared: start, Tbase
  gdd  chill (dormancy break) + degree-day forcing   shared: Tc, C*, Tbase
  dts  chill + DTS forcing (Japanese method)         shared: Tc, C*, Ea
Every cherry source also gets its own forcing requirement F*.
The LAST shared parameter is always the forcing parameter (Tbase or Ea).

Shared by Step 4 (fitting) and later steps (maps, live forecast).
Season layout: index 0 = 1 October of the previous year; jan1 = index of 1 January.
"""
import numpy as np

R = 8.314      # gas constant, J/(mol·K)
TS = 288.15    # DTS standard temperature: 15 °C in Kelvin
KELVIN = 273.15
R_GAS = 8.314        # J/(mol·K), so Ea must be in J/mol
DTS_TS_C = 15.0      # the DTS standard temperature, °C

def dts_rate(temp_c, ea_j):
    """Standard days per day for daily mean temperatures in °C (exactly 1.0 at 15 °C)."""
    t = np.asarray(temp_c, dtype=float) + KELVIN
    ts = DTS_TS_C + KELVIN
    return np.exp(ea_j * (t - ts) / (R_GAS * t * ts))


MODELS = {
    "fsd": {
        "description": "fixed start date + degree-day forcing (no chill phase)",
        "param_names": ["start (season day, 0 = 1 Oct)", "Tbase (°C)"],
        "shared_bounds": [(61.0, 167.0), (-10.0, 8.0)],  # start between 1 Dec and mid-March
        "F_bounds": (20.0, 2000.0),                      # degree-days
        "has_chill": False,
    },
    "gdd": {
        "description": "chill + degree-day forcing",
        "param_names": ["Tc (°C)", "C* (chill days)", "Tbase (°C)"],
        "shared_bounds": [(-5.0, 12.0), (5.0, 150.0), (-3.0, 8.0)],
        "F_bounds": (20.0, 2000.0),                      # degree-days
        "has_chill": True,
    },
    "dts": {
        "description": "chill + DTS forcing (Japanese method)",
        "param_names": ["Tc (°C)", "C* (chill days)", "Ea (J/mol)"],
        "shared_bounds": [(-5.0, 12.0), (5.0, 150.0), (20e3, 200e3)],
        "F_bounds": (5.0, 200.0),                        # "standard 15 °C days"
        "has_chill": True,
    },
}


def n_shared(model):
    """How many parameters all sources share (the rest are one F* per source)."""
    return len(MODELS[model]["shared_bounds"])


def dormancy_break(T, Tc, C_req):
    """Index of the day the buds wake: the first day with C_req days colder than Tc.
    Equals the season length if the chilling requirement is never met."""
    chill = np.cumsum(T < Tc, axis=0)
    return (chill < C_req).sum(axis=0)


def start_index(T, model, shared):
    """Season day from which warmth counts, one value per column."""
    if model == "fsd":
        return np.full(T.shape[1], int(shared[0]))
    return dormancy_break(T, shared[0], shared[1]) + 1


def forcing_rate(T, model, p):
    """Daily warmth units: DTS (p = Ea) or degree-days above a base (p = Tbase)."""
    if model == "dts":
        Tk = T + 273.15
        return np.exp(p * (Tk - TS) / (R * Tk * TS))
    return np.clip(T - p, 0.0, None)


def cumulative_forcing(T, model, shared):
    """Warmth accumulated from the start day onward. T: (days, columns) in °C."""
    start = start_index(T, model, shared)
    days = np.arange(T.shape[0])[:, None]
    f = np.where(days >= start, forcing_rate(T, model, shared[-1]), 0.0)
    return np.cumsum(f, axis=0)


def bloom_doy(cum, F_req, jan1):
    """Day of year when cumulative forcing first reaches F_req (scalar or one per column).
    If it's never reached, the last day of the season is returned - a big, honest error."""
    idx = np.minimum((cum < F_req).sum(axis=0), cum.shape[0] - 1)
    return (idx - jan1 + 1).astype(float)
