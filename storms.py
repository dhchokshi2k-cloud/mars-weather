#!/usr/bin/env python3
"""Will a dust storm start in this region within h sols? Scored as hits, misses and false alarms.

Data: Montabone et al. daily gridded column dust maps (observations only), MY 24-36,
https://www-mars.lmd.jussieu.fr/mars/dust_climatology/ (CC BY-SA 3.0).
Years: learn MY 24-31, choose the warning level on 32-33, test on 34-36.
Note: each daily map is built from a time window of a few sols around the day, so
lead times shorter than about 5 sols would see a little of the future. Leads are 5, 10, 20.
"""
import os, sys, urllib.request, warnings
import numpy as np
import xarray as xr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)
BASE = "https://www-mars.lmd.jussieu.fr/mars/dust_climatology/dataset_v2/"
YEARS = range(24, 37)
BANDS = [(-60, -20, "south"), (-20, 20, "equator"), (20, 60, "north")]
LEADS = [5, 10, 20]


def filename(y):
    return f"griddedcdod_MY{y}_v2-{5 if y >= 34 else 1 if y == 33 else 0}.nc"


def pick(ds, names, kind):
    for n in ds.variables:
        if str(n).lower() in names:
            return n
    sys.exit(f"No {kind} variable found. File contents:\n{ds}")


def read_year(y):
    path = os.path.join(os.environ.get("DUST_DIR", "dust"), filename(y))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(BASE + filename(y), timeout=60) as r, open(path + ".part", "wb") as f:
            f.write(r.read())
        os.replace(path + ".part", path)
    ds = xr.open_dataset(path, decode_times=False)
    if y == YEARS[0]:
        print(ds)
    lat = pick(ds, {"latitude", "lat"}, "latitude")
    lon = pick(ds, {"longitude", "lon"}, "longitude")
    ls = pick(ds, {"ls"}, "Ls")
    names = [n for n, v in ds.data_vars.items() if v.ndim == 3 and "cdod" in str(n).lower()
             and not any(w in str(n).lower() for w in ("unc", "rms", "std", "num", "rel"))]
    if not names:
        sys.exit(f"No dust variable found. File contents:\n{ds}")
    if y == YEARS[0]:
        print("using dust variable", names[0])
    field = ds[names[0]]
    time_dim = [d for d in field.dims if d not in (ds[lat].dims[0], ds[lon].dims[0])][0]
    a = field.transpose(time_dim, ds[lat].dims[0], ds[lon].dims[0]).values.astype(float)
    a[(a < 0) | (a > 20)] = np.nan
    la, lo = ds[lat].values, ds[lon].values % 360
    boxes = np.full((len(a), 3, 6), np.nan)          # 3 latitude bands x 6 sectors of 60 degrees
    for b, (s, n, _) in enumerate(BANDS):
        for k in range(6):
            cell = a[:, (la >= s) & (la < n)][:, :, (lo >= 60 * k) & (lo < 60 * (k + 1))].reshape(len(a), -1)
            enough = np.isfinite(cell).mean(1) >= 0.3
            boxes[enough, b, k] = np.nanmean(cell[enough], axis=1)
    return boxes, ds[ls].values.astype(float)[: len(a)]


def read_openmars():
    """Fallback: daily dust maps from the OpenMARS reanalysis (12 samples = 1 sol)."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    repo = "datasets/ananyo01/ARCO-OpenMars"
    stores = sorted(p for p in fs.ls(repo, detail=False) if p.endswith(".zarr") and "openmars_MY" in p)
    boxes, ls, year = [], [], []
    for p in stores:
        ds = xr.open_zarr(fs.get_mapper(p), decode_times=False)
        a = ds["dustcol"].transpose("time", "lat", "lon").values.astype("float32")
        my, l = np.ravel(ds["MY"].values).astype(int), np.ravel(ds["Ls"].values).astype(float)
        la, lo = ds["lat"].values, ds["lon"].values % 360
        cells = np.full((len(a), 3, 6), np.nan, "float32")
        for b, (s, n, _) in enumerate(BANDS):
            for k in range(6):
                cells[:, b, k] = np.nanmean(a[:, (la >= s) & (la < n)][:, :, (lo >= 60 * k) & (lo < 60 * (k + 1))], axis=(1, 2))
        for y in np.unique(my):
            i = np.flatnonzero(my == y)
            for j in range(0, len(i) - 11, 12):
                boxes.append(cells[i[j:j + 12]].mean(0))
                ls.append(l[i[j + 6]])
                year.append(y)
        print("read", p, flush=True)
    return np.array(boxes, float), np.array(ls), np.array(year)


def load():
    for attempt in (1, 2):
        try:
            parts = [read_year(y) for y in YEARS]
            return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                    np.concatenate([np.full(len(p[0]), y) for y, p in zip(YEARS, parts)]),
                    "Montabone gridded dust maps")
        except (OSError, TimeoutError) as e:
            print(f"dust map archive unreachable (try {attempt}): {e}", flush=True)
    boxes, ls, year = read_openmars()
    return boxes, ls, year, "OpenMARS reanalysis dust (the dust map archive did not respond)"


def fill_forward(x, limit=5):
    """Carry the last seen value forward (past only)."""
    out, last, age = x.copy(), np.full(x.shape[1:], np.nan), np.zeros(x.shape[1:])
    for t in range(len(x)):
        seen = np.isfinite(x[t])
        last[seen], age[seen] = x[t][seen], 0
        age[~seen] += 1
        out[t] = np.where(age <= limit, last, np.nan)
    return out


def main():
    boxes, ls, year, source = load()
    filled = fill_forward(boxes)
    train_days, val_days, test_days = year <= 31, (year == 32) | (year == 33), year >= 34
    level = np.nanpercentile(boxes[train_days], 90)
    stormy = filled > level
    print(f"{len(ls)} sols; a region counts as stormy above dust optical depth {level:.3f}")

    lsbin = ((ls % 360) // 15).astype(int)
    usual = np.array([np.nanmean(stormy[train_days & (lsbin == i)], axis=0) for i in range(24)])
    T = len(ls)
    lag = lambda d: np.concatenate([np.repeat(filled[:1], d, 0), filled[:-d]])
    past2, past5 = lag(2), lag(5)
    everywhere = np.nanmean(filled, axis=(1, 2))
    south = np.nanmean(filled[:, 0], axis=1)

    def features(b, k):
        around = np.nanmean(filled[:, :, [(k - 1) % 6, (k + 1) % 6]], axis=(1, 2))
        ang = np.radians(ls)
        return np.stack([filled[:, b, k], filled[:, b, k] - past2[:, b, k], filled[:, b, k] - past5[:, b, k],
                         around, everywhere, south, np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang),
                         np.full(T, b), np.full(T, np.sin(np.pi * k / 3)), np.full(T, np.cos(np.pi * k / 3)),
                         usual[lsbin, b, k]], axis=1)

    X = np.stack([features(b, k) for b in range(3) for k in range(6)], axis=1)     # sol, region, feature
    S = stormy.reshape(T, 18)
    seen = np.isfinite(filled).reshape(T, 18)
    out = ["# Dust storm warnings, tested on Mars Years 34-36", "", f"Data: {source}.", "",
           f"A storm is a 40 x 60 degree region averaging above {level:.2f} dust optical depth "
           "(top 10% of region-sols in MY 24-31). A warning on a calm sol says one starts within the lead time.", ""]
    head = "| Lead (sols) | Method | Storm starts caught | Missed | Warnings that were false | Skill |"
    out += [head, "|---" * 6 + "|"]
    missed_note = []
    for h in LEADS:
        label = np.zeros((T, 18), bool)
        valid = np.zeros((T, 18), bool)
        for y in YEARS:
            i = np.flatnonzero(year == y)
            for t in i[:-h]:
                label[t] = S[t + 1:t + h + 1].any(0)
                valid[t] = seen[t] & ~S[t] & (seen[t + 1:t + h + 1].mean(0) >= 0.5)
        mask = lambda days: valid & days[:, None]
        tr, va, te = mask(train_days), mask(val_days), mask(test_days)
        x = np.nan_to_num(X, nan=0.0)
        models = {
            "Season only": None,
            "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "Boosted trees": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=200,
                                                            min_samples_leaf=200, l2_regularization=1.0),
        }
        base_rate = label[tr].mean()
        for name, m in models.items():
            if m is None:       # chance from the calendar and place alone
                p = 1 - (1 - np.minimum(X[:, :, 13], 0.99)) ** (h / 5)
            else:
                m.fit(x[tr], label[tr])
                p = m.predict_proba(x.reshape(T * 18, -1))[:, 1].reshape(T, 18)
            # warning level: best critical success index on the validation years
            def csi(q):
                w, o = p[va] >= q, label[va]
                return (w & o).sum() / max((w | o).sum(), 1)
            q = max(np.quantile(p[va], np.linspace(0.3, 0.99, 60)), key=csi)
            warn = (p >= q) & te
            caught, missed = 0, []
            for r in range(18):
                for t in np.flatnonzero(S[1:, r] & ~S[:-1, r]) + 1:   # storm starts
                    before = np.arange(max(t - h, 0), t)
                    if test_days[t] and year[before[0]] == year[t] and valid[before, r].any():
                        if warn[before, r].any():
                            caught += 1
                        else:
                            missed.append((year[t], ls[t], r, float(np.nanmax(filled[t:t + 10, r // 6, r % 6]))))
            total = caught + len(missed)
            false = 1 - label[warn].mean() if warn.any() else float("nan")
            brier = np.mean((p[te] - label[te]) ** 2) / np.mean((base_rate - label[te]) ** 2)
            skill = "-" if m is None else f"{1 - brier:+.2f}"
            out.append(f"| {h} | {name} | {caught} of {total} | {len(missed)} | {false:.0%} | {skill} |")
            if h == 10 and name == "Logistic regression":
                missed_note = sorted(missed, key=lambda s: -s[3])[:6]
    out += ["", "Skill is the Brier skill score against a constant storm chance: above 0 is better.", "",
            "## Biggest storms missed (logistic regression, 10 sols)", "",
            "| Mars Year | Ls | Region | Peak dust |", "|---|---|---|---|"]
    out += [f"| {y} | {l:.0f} | {BANDS[r // 6][2]}, {60 * (r % 6)}-{60 * (r % 6) + 60}E | {d:.2f} |"
            for y, l, r, d in missed_note]
    text = "\n".join(out)
    open("storms.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
