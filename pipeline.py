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


def open_source():
    local = os.environ.get("MARS_STORE")          # for testing on a local store
    if local:
        return xr.open_zarr(local, decode_times=False)
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    stores = [p for p in fs.ls(REPO, detail=False) if p.endswith(".zarr")]
    if not stores:
        sys.exit(f"No .zarr store at the top of {REPO}. Found: {fs.ls(REPO, detail=False)}")
    print("opening", stores[0])
    return xr.open_zarr(fs.get_mapper(stores[0]), decode_times=False)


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


def score(rows):
    """Train on every year but the last complete one in the list, test on it."""
    years = sorted({r[0] for r in rows})
    if len(years) < 2:
        return None
    last = years[-1]
    train = [r for r in rows if r[0] != last]
    test = [r for r in rows if r[0] == last]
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

    out = []
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    for h in LEADS:
        X, y, *_ = design(train, h)
        Xt, _, now, then, ct = design(test, h)
        if len(y) == 0 or len(then) == 0:
            continue
        w = np.linalg.solve(X.T @ X + 1e-6 * np.eye(3), X.T @ y)
        out.append((h, rmse(now - then), rmse(ct - then), rmse(ct + Xt @ w - then)))
    return last, out


def main():
    os.makedirs("out", exist_ok=True)
    ds = open_source()
    open("out/dataset.txt", "w").write(str(ds))
    print(ds)
    lat, lon = find(ds, "lat", "latitude"), find(ds, "lon", "longitude")
    year_name, ls_name = find(ds, "MY", "mars_year"), find(ds, "Ls", "solar_longitude")
    east360 = float(ds[lon].max()) > 180
    report = ["# Baseline scores on OpenMARS (daily means)", "",
              "RMSE, lower is better. Tested on the last Mars year in the data, which may be partial.", ""]
    for site, (la, lo) in SITES.items():
        point = ds.sel({lat: la, lon: lo % 360 if east360 else lo}, method="nearest")
        for name in VARS:
            var = find(ds, name, {"ps": "psurf", "dustcol": "coldust"}.get(name, name))
            value, year, ls = xr.broadcast(point[var], point[year_name], point[ls_name])
            rows = daily(np.ravel(year.values), np.ravel(ls.values), np.ravel(value.values).astype(float))
            with open(f"out/{site}_{name}.csv", "w") as f:
                f.write("year,ls,sol,value\n")
                f.writelines(f"{y},{l:.3f},{s},{v:.6g}\n" for y, l, s, v in rows)
            result = score(rows)
            print(site, name, len(rows), "sols")
            if result:
                last, table = result
                report += [f"## {site}: {name} (test year MY{last}, {len(rows)} sols in total)", "",
                           "| Sols ahead | Persistence | Climatology | Linear |", "|---|---|---|---|"]
                report += [f"| {h} | {p:.3g} | {c:.3g} | {l:.3g} |" for h, p, c, l in table] + [""]
    open("out/scores.md", "w").write("\n".join(report))


if __name__ == "__main__":
    main()
