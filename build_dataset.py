#!/usr/bin/env python3
"""Build one forecasting dataset from every Mars weather source, all treated alike.

    python build_dataset.py <source>     download and convert one source
    python build_dataset.py report       summarise what was built

Common format, one row per Mars day:
  my, sol   Mars Year and day of year (0 = Ls 0), computed the same way for every source
  ls        season angle
  ps [Pa], tsurf [K], dust [column optical depth] on a 36 x 72 grid (5 degrees),
            or at a single point for landers and rovers
No source is primary. Differences between them are kept, not averaged away here:
dust in particular is defined differently between products, so never merge it unscaled.
"""
import datetime as dt
import glob
import json
import os
import sys
import urllib.request
import numpy as np

LAT = np.arange(-87.5, 90, 5.0)
LON = np.arange(-180.0, 180, 5.0)
YEAR_SOLS = 668.6
OUT = "dataset"


def sol_of_year(ls):
    """Invert Kepler's equation: season angle -> days since Ls 0 (uniform in time)."""
    e = 0.0934

    def mean_anomaly(l):
        v = np.radians(l - 251.0)
        E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(v / 2), np.sqrt(1 + e) * np.cos(v / 2))
        return E - e * np.sin(E)
    return ((mean_anomaly(ls) - mean_anomaly(0.0)) / (2 * np.pi) % 1) * YEAR_SOLS


def daily(my, ls, fields, sol=None):
    """Average all samples that fall on the same (year, sol).
    Pass sol when the source has exact dates: a rounded Ls would merge neighbouring days."""
    if sol is None:
        sol = np.floor(sol_of_year(ls % 360)).astype(int)
    key = my.astype(int) * 1000 + sol
    days, inverse = np.unique(key, return_inverse=True)
    out = {"my": days // 1000, "sol": days % 1000,
           "ls": np.array([ls[inverse == i][0] for i in range(len(days))])}
    for name, a in fields.items():
        total = np.zeros((len(days),) + a.shape[1:], "float64")
        count = np.zeros_like(total)
        good = np.isfinite(a)
        np.add.at(total, inverse, np.where(good, a, 0))
        np.add.at(count, inverse, good)
        out[name] = (total / np.where(count, count, np.nan)).astype("float32")
    return out


def regrid(a, lat, lon):
    """Nearest neighbour onto the common grid. a is (time, lat, lon)."""
    i = np.abs(lat[None, :] - LAT[:, None]).argmin(1)
    j = np.abs((lon[None, :] - LON[:, None] + 180) % 360 - 180).argmin(1)
    return a[:, i][:, :, j]


def find(ds, names):
    lower = {str(n).lower().removeprefix("anal_mean_"): n for n in ds.variables}
    return next((lower[n] for n in names if n in lower), None)


NAMES = {"ps": ["ps", "psurf"], "tsurf": ["tsurf"], "dust": ["dustcol", "coldust", "cdod", "cdodtot", "cdod610"]}


def count_years(ls, first=24):
    """Mars Year from the season angle alone. A new year counts only after the second half
    of the old one has been seen, so jitter around Ls 0 is not counted twice."""
    my, year, armed = np.empty(len(ls), int), first, False
    for i, l in enumerate(ls):
        if 150 < l < 300:
            armed = True
        elif armed and l < 60:
            year, armed = year + 1, False
        my[i] = year
    return my


def convert_gridded(ds, label):
    print(ds, flush=True)
    lat, lon = find(ds, ["lat", "latitude"]), find(ds, ["lon", "longitude"])
    ls_name, my_name = find(ds, ["ls", "solar_longitude"]), find(ds, ["my", "mars_year", "marsyear"])
    if not (lat and lon and ls_name):
        sys.exit(f"{label}: no latitude, longitude or Ls variable (see listing above)")
    ls = np.ravel(ds[ls_name].values).astype(float)
    if my_name:
        my = np.broadcast_to(np.ravel(ds[my_name].values), ls.shape).astype(int)
    else:
        my = count_years(ls)            # assumption: these archives start in MY 24
        print(f"{label}: no Mars Year variable, counted from MY 24 by season")
    fields = {}
    for name, options in NAMES.items():
        var = find(ds, options)
        if var is None:
            continue
        v = ds[var]
        lat_dim, lon_dim = ds[lat].dims[0], ds[lon].dims[0]
        other = [d for d in v.dims if d not in (lat_dim, lon_dim)]
        if len(other) != 1:
            print(f"{label}: skipped {var}, unexpected dimensions {v.dims}")
            continue
        a = v.transpose(other[0], lat_dim, lon_dim).values.astype("float32")
        a[~((a > -1e20) & (a < 1e20))] = np.nan
        fields[name] = regrid(a, ds[lat].values.astype(float), ds[lon].values.astype(float))
        print(f"{label}: read {var} as {name}", flush=True)
    if not fields:
        sys.exit(f"{label}: none of the wanted variables found")
    return daily(my, ls, fields)


def concat(parts):
    keys = set.intersection(*[set(p) for p in parts])
    joined = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    order = np.lexsort((joined["sol"], joined["my"]))
    _, first = np.unique((joined["my"] * 1000 + joined["sol"])[order], return_index=True)
    return {k: v[order][first] for k, v in joined.items()}


def huggingface(repo, wanted):
    import xarray as xr
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    stores = sorted(p for p in fs.ls(repo, detail=False) if p.endswith(".zarr") and wanted in p.split("/")[-1])
    if not stores:
        sys.exit(f"No store matching '{wanted}' in {repo}: {fs.ls(repo, detail=False)}")
    return concat([convert_gridded(xr.open_zarr(fs.get_mapper(p), decode_times=False), p) for p in stores])


def openmars():
    return huggingface("datasets/ananyo01/ARCO-OpenMars", "openmars_MY")


def emars():
    return huggingface("datasets/ananyo01/ARCO-EMARS", "emars_combined")


def macda():
    return huggingface("datasets/ananyo01/ARCO-MACDA", "macda_combined")


def dustmaps():
    """Montabone et al. gridded dust maps (CC BY-SA 3.0)."""
    import xarray as xr
    base = "https://www-mars.lmd.jussieu.fr/mars/dust_climatology/dataset_v2/"
    parts = []
    for y in range(24, 37):
        name = f"griddedcdod_MY{y}_v2-{5 if y >= 34 else 1 if y == 33 else 0}.nc"
        if os.path.exists(f"manual/{name}"):          # downloaded by hand if the site is unreachable
            name = f"manual/{name}"
        else:
            with urllib.request.urlopen(base + name, timeout=90) as r, open(name, "wb") as f:
                f.write(r.read())
        ds = xr.open_dataset(name, decode_times=False)
        ds = ds.assign(my=((), y))
        parts.append(convert_gridded(ds, name))
    return concat(parts)


def curiosity():
    """Curiosity REMS daily reports from NASA's public weather feed."""
    url = "https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json"
    req = urllib.request.Request(url, headers={"User-Agent": "mars-weather"})
    ls, ps, ts, when, dates = [], [], [], [], []
    for s in json.load(urllib.request.urlopen(req, timeout=120))["soles"]:
        try:
            season, date = float(s["ls"]), dt.date.fromisoformat(s["terrestrial_date"][:10])
        except (KeyError, ValueError, TypeError):
            continue

        def num(key, lo, hi):
            try:
                v = float(s[key])
            except (KeyError, ValueError, TypeError):
                return np.nan
            return v if lo <= v <= hi else np.nan
        when.append((date - dt.date(1955, 4, 11)).days / 686.973)     # Mars years since MY 1 began
        dates.append(date)
        ls.append(season)
        ps.append(num("pressure", 600, 1100))
        # midpoint of the day's ground low and high, not a true daily mean
        ts.append((num("min_gts_temp", -150, 50) + num("max_gts_temp", -100, 60)) / 2 + 273.15)
    when = np.array(when)
    out = daily(np.floor(when).astype(int) + 1, np.array(ls),
                {"ps": np.array(ps, "float32"), "tsurf": np.array(ts, "float32")},
                sol=np.floor((when % 1) * YEAR_SOLS).astype(int))
    print("curiosity: feed covers", min(dates), "to", max(dates))
    out["lat"], out["lon"] = np.float32(-4.6), np.float32(137.4)
    return out


def manual():
    """Files you add under manual/ (Viking, InSight, Perseverance, ...).
    CSV header: my,ls,lat,lon,ps,tsurf,dust   (leave unknown values empty)."""
    files = sorted(glob.glob("manual/*.csv"))
    if not files:
        print("manual: no files in manual/ yet")
        return None
    parts = []
    for f in files:
        t = np.atleast_1d(np.genfromtxt(f, delimiter=",", names=True))
        p = daily(t["my"], t["ls"], {k: t[k].astype("float32") for k in ("ps", "tsurf", "dust")})
        p["lat"], p["lon"] = np.float32(t["lat"][0]), np.float32(t["lon"][0])
        os.makedirs(OUT, exist_ok=True)
        np.savez_compressed(f"{OUT}/manual_{os.path.basename(f)[:-4]}.npz", **p)
        parts.append(f)
    print("manual: converted", parts)
    return None


SOURCES = {"openmars": openmars, "emars": emars, "macda": macda, "dustmaps": dustmaps,
           "curiosity": curiosity, "manual": manual}

NOT_YET = [
    ("Viking, InSight, Perseverance (NASA PDS)", "archive blocks automated downloads; add files to manual/"),
    ("Emirates Hope orbiter", "no reader yet; access method not checked"),
    ("ESA Mars Express and Trace Gas Orbiter", "no reader yet"),
    ("China (Tianwen-1) and India (Mars Orbiter Mission)", "access not checked"),
]


def report():
    lines = ["# Dataset coverage", "", "| Source | Days | Mars Years | Latest (MY, Ls) | Variables | Shape |",
             "|---|---|---|---|---|---|"]
    built = set()
    for f in sorted(glob.glob(f"{OUT}/**/*.npz", recursive=True)):
        d = np.load(f)
        name = os.path.basename(f)[:-4]
        built.add(name.split("_")[0])
        have = [v for v in ("ps", "tsurf", "dust") if v in d.files and np.isfinite(d[v]).any()]
        first = d[have[0]]
        full = [int((d["my"] == y).sum()) for y in np.unique(d["my"])[1:-1]]
        print(name, "days in each full year:", full)     # about 669 when complete
        lines.append(f"| {name} | {len(d['my'])} | {d['my'].min()}-{d['my'].max()} | "
                     f"{d['my'][-1]}, {d['ls'][-1]:.0f} | {', '.join(have)} | "
                     f"{'global grid' if first.ndim == 3 else 'one site'} |")
    lines += ["", "## Not in this build", ""]
    lines += [f"- **{s}**: failed or empty, see its job log" for s in SOURCES if s != "manual" and s not in built]
    lines += [f"- **{a}**: {b}" for a, b in NOT_YET]
    text = "\n".join(lines)
    open("coverage.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "report":
        report()
    else:
        data = SOURCES[what]()
        if data is not None:
            os.makedirs(OUT, exist_ok=True)
            np.savez_compressed(f"{OUT}/{what}.npz", **data)
            print(what, "saved:", len(data["my"]), "days")
