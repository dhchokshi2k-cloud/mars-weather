# mars-weather

Baseline forecasts of Mars surface weather from the OpenMARS reanalysis
(via [ARCO-OpenMars](https://arxiv.org/pdf/2606.21701)).

`pipeline.py` extracts daily surface pressure, surface temperature and dust opacity at the
Viking 1, Curiosity, InSight and Perseverance sites, then scores persistence, climatology and
linear forecasts. It runs in GitHub Actions on each change to the pipeline, or from
**Actions > Mars data pipeline > Run workflow**. Results are in the run summary and the
`mars-results` download.

OpenMARS is a model constrained by orbiter observations, not ground measurements.
