# Part B pre-registration 🌸

Written on 2026-12-22, before the sealed reserve was opened.
Updated on 2026-12-22 with the outcome of the 1991 check, still before the opening.
The commit history of this file on GitHub is the authoritative record of what was
written when.

The reserve (seasons 1993, 1998, 2003, 2008, 2013, 2018 and 2023; about 20% of
1° × 1° blocks chosen with SALT = "sakura-v1"; all of Switzerland) has not been
scored by any model.

## Frozen inputs (SHA-256)

| File | SHA-256 |
|---|---|
| params_rehearsal.json | `44D8B71514610DC31FE211258D41D9398C014A74B8A24BD72D99123332B9BC0E` |
| training.npz | `B0473BD5F2F4C505A07D90B03D2F93247D90EEFF2231D131C7F8A2447F651CD6` |
| bloom_obs.csv | `C70C19365F7504CECFB497A72BC7E6F4FE832B8E9151BD75A2B8152F4AFB5554` |

Computed with PowerShell's Get-FileHash (SHA-256). Private safety copies of all
three files are kept in data/frozen/.
Data frozen with REFRESH_RECENT = False. Swiss data runs through 2023.

## Model
- Season 2027 uses **fsd**, chosen by weighted CV error in rehearsal v3 (rule set in advance).
- The reserve is scored with params_rehearsal.json, exactly as fingerprinted above.
- fsd+site is scored on new_season only. Site offsets are recomputed from the training
  residuals with SITE_SHRINK = 2.0, as in Step 4 (the parameter file doesn't store them).
- dts shadow forecast: **yes**. dts is fitted on the training springs with the rehearsal
  settings and scored on the reserve as a secondary number, then refitted on all data for
  a private forecast scored next to fsd in spring 2027. Neither changes the model used
  for 2027.

## The opening
- The reserve is opened once, by forecast/step4_final.py.
- Before scoring anything, the script checks the three files above against these hashes
  and stops if any of them differs.

## Scores reported at the opening (once)
- RMSE, MAE, bias and spring_RMSE for new_season, new_place, new_both and new_country
- Switzerland also by station altitude (below 600 m, 600–1000 m, above 1000 m),
  and without stations within 25 km of any training station
- Baselines use training springs only: each site's average date, or, for sites without
  history (new places, Switzerland), the mean of the 5 nearest training stations
- Cell-level error on new_season (cells with 3+ trees), used for the forecast ranges
- Also the error SD (RMSE with the mean bias removed) for every split, since MeteoSwiss's
  flowering stage may differ from DWD's first flowers

## Expectations (written before seeing any reserve result)
- new_season: RMSE about 6.8 d and spring_RMSE about 3.1 d, as in cross-validation
- new_place: fsd uses no site history, so its error should stay similar,
  while the baseline gets worse
- Switzerland: worse than Germany, most of all above 1000 m
- The 2027 forecast may lean late by about 2–4 days: fsd's in-sample bias for 2020–2026
  averages +3.6 d. It is not corrected.
- Whatever the numbers are, they are reported as they come out.

## Decisions fixed before opening
- No elevation correction in the model.
- The map paints the unweighted mean of the three DWD thresholds (MAP_SOURCE = "mean",
  full flowering excluded), as Steps 5 and 6b already do. The observation-weighted mean
  differs by under 0.1 day.
- WARMING_PER_DECADE stays 0.40 for 2027 (measured: +0.49 ± 0.15 °C per decade, 30 springs).
- The final fit uses the rehearsal's weighting rules (Wenden share 15%, MAX_WEIGHT 30) and
  DE_SETTINGS (seed 42). With 237 Wenden site-years, the cap leaves Wenden at about 14.7%.
- Forecast ranges: Step 6b uses the cell-level error measured at the opening instead of
  spring_RMSE. Hindcast maps (Step 5) switch to params_final.json together with the forecast.
- Known limitation, no correction: at most 64 stations moved from dwd_other to dwd_early
  after 2013.
- Season 1991 stays as it is unless forecast/diag_1991.py raises a data-error flag
  (WEATHER_FLAT, WEATHER_DUPLICATE, WEATHER_SHIFT, WEATHER_IMPLAUSIBLE, BLOOM_DUPLICATES or
  MOVING_STATIONS) that points to a real error. Bias patterns alone (by region, altitude
  or source) are not data errors. If an error is found, it is fixed before the opening:
  Steps 1, 3 and 4 are rerun and the fingerprints renewed.
  Outcome of the check (diag_1991.py run on 2026-12-22, after the rule was committed): **kept**.
  One flag fired: WEATHER_SHIFT (best calendar match at −11 days). It does not point to
  a real error: its 10-day threshold was set without calibration, and the same test puts
  other, ordinary seasons at up to ±20 days. No other flag fired (no flat, duplicated or
  implausible weather; no duplicated bloom rows). Independent check against DWD's monthly
  Germany means (forecast/diag_1991_dwd.py, run on 2026-12-22, rule committed before
  running): largest |z| = 2.8 (in APRIL), limit 3, so no calendar shift. The value is
  close to the limit and is reported as it came out. A lagging calendar would also have
  made fsd predict late, while it predicted early.
  The fsd miss (in-sample bias −6.4 d) matches a warm March and early April followed by a
  cold second half of April (27% of April days below 5 °C, median 13%), and it grows inland
  and with altitude. Under the rule, such bias patterns are not data errors.
  No further checks of 1991 are made.
- After the opening, fsd is refitted (the model type is not re-chosen) on all DWD and
  Wenden data, all 36 springs and all places, giving params_final.json.
  Switzerland stays out of the fit.

## After the opening
- The scores above are the headline numbers and are never replaced.
- Spring 2027 is scored against DWD's first-flower reports, using the archived
  forecasts, including whether about 80% of cell-years fall inside the 10–90% ranges.
- Later improvements are reported separately, each with its own date.
- After the opening, only the Results section below changes.

## Results (filled in once, at the opening)
- Opened on: 26 DEC 2026
- Pre-registration commit: ______
- Scores: ______

## The opening
- The reserve is opened once, by forecast/step4_final.py, committed and pushed before it runs.
- Before scoring anything, the script stops unless: the three files above match these
  hashes; the training data reproduce rehearsal v3 exactly (25,417 observations, the same
  source weights, and fsd's fitted weighted RMSE from params_rehearsal.json); and the code
  and this file are committed and pushed.
- The dts shadow's training-springs fit is done before the opening, with the rehearsal's
  settings.
- Reserved DWD and Wenden observations are predicted with their own source's F*.
  Swiss observations use the map's threshold (the unweighted mean F* of the first-flower
  sources), for fsd and dts alike.
- Baselines without site history: the mean of the 5 nearest training stations' average
  dates, using stations of the same source for DWD and Wenden, and DWD first-flower
  stations (all their sources pooled) for Switzerland.
- Cell-level error: residuals on new_season, first-flower sources only, averaged per grid
  cell and season for cells with 3+ trees, then the root mean square. The fsd value is
  stored in params_final.json as forecast_error_days and replaces spring_RMSE in Step 6b.
- All scores are computed before any is shown, then printed and saved together.

