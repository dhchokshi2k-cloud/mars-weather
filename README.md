# mars-weather

Baseline forecasts of Mars surface weather from the OpenMARS reanalysis
(via [ARCO-OpenMars](https://arxiv.org/pdf/2606.21701)).

`pipeline.py` extracts daily surface pressure, surface temperature and dust opacity at the
Viking 1, Curiosity, InSight and Perseverance sites, then scores persistence, climatology and
linear forecasts. It runs in GitHub Actions on each change to the pipeline, or from
**Actions > Mars data pipeline > Run workflow**. Results are in the run summary and the
`mars-results` download.

OpenMARS is a model constrained by orbiter observations, not ground measurements.

## Physics model (`model/`)

Runs the [NASA Ames Mars Global Climate Model](https://github.com/nasa/amesgcm) (V3.2) on free GitHub Actions machines. NASA's code is downloaded at build time and is not stored here.

- `model/build.sh` builds it with gfortran and OpenMPI on Ubuntu 24.04.
- `.github/workflows/gcm.yml` simulates two Mars years in six parts, on a coarse grid (C12, about 7.5 degrees per cell, 56 layers).
- Limits: it starts from a still atmosphere, so the early part is spin-up. Dust is prescribed from a background scenario, so it makes no storms of its own. It simulates the climate, not the weather on a particular date.
