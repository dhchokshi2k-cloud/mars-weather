#!/usr/bin/env python3
"""OpenMARS -> daily series per landing site -> baseline forecast scores.

Run by .github/workflows/mars.yml (or locally). Outputs go to out/:
  <site>_<var>.csv  columns year,ls,sol,value  (the Forecast lab's defaults)
  scores.md         RMSE of persistence, climatology and linear forecasts
  dataset.txt       what the source actually contains

Assumptions, checked at run time where possible:
  * 2-hourly output, so 12 samples make one sol (the daily mean)
  * variables ps, tsurf, dustcol plus Ls and MY
"""
import os, sys
import numpy as np
import xarray as xr

REPO = "datasets/ananyo01/ARCO-OpenMars"
SITES = {"viking1": (22.3, -48.0), "curiosity": (-4.6, 137.4),
         "insight": (4.5, 135.6), "perseverance": (18.4, 77.5)}
VARS = ["ps", "tsurf", "dustcol"]
LEADS = [1, 3, 10, 30]
PER_SOL = 12


def open_sources():
    """Every store in the dataset (it is split by Mars-year range)."""
    local = os.environ.get("MARS_STORE")          # for testing on local stores
    if local:
        return [xr.open_zarr(p, decode_times=False) for p in local.split(",")]
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    # openmars_unified.zarr repeats these under prefixed names, so skip it
    stores = sorted(p for p in fs.ls(REPO, detail=False)
                    if p.endswith(".zarr") and "openmars_MY" in p)
    if not stores:
        sys.exit(f"No .zarr store at the top of {REPO}. Found: {fs.ls(REPO, detail=False)}")
    print("stores:", stores)
    return [xr.open_zarr(fs.get_mapper(p), decode_times=False) for p in stores]


def find(ds, *names):
    lower = {str(n).lower(): n for n in ds.variables}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    sys.exit(f"None of {names} in the data. See out/dataset.txt:\n{ds}")


def daily(year, ls, value):
    """Average consecutive samples into sols, separately for each Mars year."""
    rows, sol = [], 0
    for y in np.unique(year):
        idx = np.flatnonzero(year == y)            # file order is time order
        for i in range(0, len(idx) - PER_SOL + 1, PER_SOL):
            j = idx[i:i + PER_SOL]
            v = np.nanmean(value[j])
            if np.isfinite(v):
                rows.append((int(y), float(ls[j][PER_SOL // 2]), sol, float(v)))
            sol += 1
    return rows


def climatology(train):
    tot, num = np.zeros(72), np.zeros(72)
    for _, ls, _, v in train:
        k = int((ls % 360) // 5)
        tot[k] += v
        num[k] += 1
    mean = np.mean([r[3] for r in train])
    table = np.where(num > 0, tot / np.maximum(num, 1), mean)

    def clim(ls):
        x = (ls % 360) / 5 - 0.5
        i = int(np.floor(x))
        return table[i % 72] * (1 - (x - i)) + table[(i + 1) % 72] * (x - i)
    return clim


def score(rows):
    """Hold out one Mars year at a time, train on the others, pool the errors."""
    years = sorted({r[0] for r in rows})
    if len(years) < 2:
        return None
    errors = {h: [[], [], []] for h in LEADS}
    for held in years:
        for h, errs in fold(rows, held):
            for bucket, e in zip(errors[h], errs):
                bucket.extend(e)
    rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))
    return years, [(h, *map(rmse, errors[h])) for h in LEADS if errors[h][0]]


def fold(rows, held):
    train = [r for r in rows if r[0] != held]
    test = [r for r in rows if r[0] == held]
    clim = climatology(train)

    def design(part, h):
        by = {(r[0], r[2]): r for r in part}
        X, y, now, then, ct = [], [], [], [], []
        for r in part:
            t = by.get((r[0], r[2] + h))
            l1, l2 = by.get((r[0], r[2] - 1)), by.get((r[0], r[2] - 2))
            if t and l1 and l2:
                X.append([q[3] - clim(q[1]) for q in (r, l1, l2)])
                c = clim(t[1])
                y.append(t[3] - c)
                now.append(r[3])
                then.append(t[3])
                ct.append(c)
        return tuple(map(np.array, (X, y, now, then, ct)))

    for h in LEADS:
        X, y, *_ = design(train, h)
        Xt, _, now, then, ct = design(test, h)
        if len(y) == 0 or len(then) == 0:
            continue
        w = np.linalg.solve(X.T @ X + 1e-6 * np.eye(3), X.T @ y)
        yield h, (now - then, ct - then, ct + Xt @ w - then)


def extract(ds):
    """Return {(site, var): (year, ls, value)} for one store.
    Each field is downloaded once, then all sites are read from memory."""
    lat, lon = find(ds, "lat", "latitude"), find(ds, "lon", "longitude")
    year_name, ls_name = find(ds, "MY", "mars_year"), find(ds, "Ls", "solar_longitude")
    east360 = float(ds[lon].max()) > 180
    year, ls = np.ravel(ds[year_name].values), np.ravel(ds[ls_name].values)
    out = {}
    for name in VARS:
        var = find(ds, name, {"ps": "psurf", "dustcol": "coldust"}.get(name, name))
        field = ds[var].load()
        for site, (la, lo) in SITES.items():
            point = field.sel({lat: la, lon: lo % 360 if east360 else lo}, method="nearest")
            out[site, name] = (year, ls, np.ravel(point.values).astype(float))
    return out


def main():
    os.makedirs("out", exist_ok=True)
    parts, described = [], []
    for ds in open_sources():
        described.append(str(ds))
        print(ds)
        parts.append(extract(ds))
    open("out/dataset.txt", "w").write("\n\n".join(described))
    parts.sort(key=lambda p: next(iter(p.values()))[0][0])     # oldest store first
    report = ["# Baseline scores on OpenMARS (daily means)", "",
              "RMSE, lower is better. Each Mars year is held out in turn and predicted from the others.", ""]
    for site in SITES:
        for name in VARS:
            year, ls, value = (np.concatenate([p[site, name][i] for p in parts]) for i in range(3))
            rows = daily(year, ls, value)
            with open(f"out/{site}_{name}.csv", "w") as f:
                f.write("year,ls,sol,value\n")
                f.writelines(f"{y},{l:.3f},{s},{v:.6g}\n" for y, l, s, v in rows)
            result = score(rows)
            if result:
                years, table = result
                report += [f"## {site}: {name} (MY {years[0]}-{years[-1]}, {len(rows)} sols)", "",
                           "| Sols ahead | Persistence | Climatology | Linear |", "|---|---|---|---|"]
                report += [f"| {h} | {p:.3g} | {c:.3g} | {l:.3g} |" for h, p, c, l in table] + [""]
    text = "\n".join(report)
    open("out/scores.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
