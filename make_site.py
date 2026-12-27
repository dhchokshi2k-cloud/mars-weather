#!/usr/bin/env python3
"""Pack temperature, pressure and dust, plus forecasts, into small files for the globe page.

Each value is stored as a departure from the usual value for that place and season,
one signed byte (-128 = no data). "Usual" and the forecast weights come only from
Mars Years <= 31, so forecasts shown for MY 32 onwards are on years the fit never saw.
Forecast for a day = usual + weights x the departures seen h, h+1 and h+2 sols before it.
"""
import glob
import json
import os
import shutil
import sys
import numpy as np

SOURCES = {"openmars": "OpenMARS", "macda": "MACDA"}
VARS = {"tsurf": 0.25, "ps": 1.0, "dust": 0.02}     # size of one byte step: K, Pa, optical depth
STEP, FIT_LAST, LEADS, BINS = 4, 31, (1, 10), 72
data_dir = sys.argv[1] if len(sys.argv) > 1 else "dataset"


def pack(x, step, path):
    q = np.where(np.isfinite(x), np.clip(np.round(x / step), -127, 127), -128).astype(np.int8)
    q.tofile(path)
    return float((np.abs(q[q != -128].astype(int)) == 127).mean())     # share that hit the limit


def build(key, d):
    my, sol, ls = d["my"], d["sol"], d["ls"]
    day = np.round(my * 668.6 + sol).astype(int)
    where = {v: i for i, v in enumerate(day)}
    fit = my <= FIT_LAST
    bins = ((ls % 360) // (360 / BINS)).astype(int)
    frames = np.arange(0, len(day), STEP)
    test = frames[my[frames] > FIT_LAST]
    info = {"id": key, "label": SOURCES[key], "my": my[frames].tolist(),
            "ls": [round(float(v), 1) for v in ls[frames]],
            "forecast_from": int(np.argmax(my[frames] > FIT_LAST)), "vars": {}}
    for name, step in VARS.items():
        a = d[name].reshape(len(day), -1).astype("float32")             # days x cells
        usual = np.full((BINS, a.shape[1]), np.nan, "float32")
        for b in range(BINS):
            rows = a[fit & (bins == b)]
            if len(rows):
                good = np.isfinite(rows)
                n = good.sum(0)
                usual[b] = np.where(n, np.where(good, rows, 0).sum(0) / np.maximum(n, 1), np.nan)
        for b in range(BINS):                                            # fill an empty season bin
            if not np.isfinite(usual[b]).any():
                usual[b] = usual[b - 1]
        dep = a - usual[bins]
        usual.tofile(f"docs/data/{key}_{name}_usual.bin")
        clipped = pack(dep[frames], step, f"docs/data/{key}_{name}_actual.bin")
        entry = {"step": step, "clipped": round(clipped, 4), "scores": {}}
        clean = np.nan_to_num(dep)
        for h in LEADS:
            lag = np.array([[where.get(v - h - k, -1) for k in range(3)] for v in day])
            ok = (lag >= 0).all(1)
            xtx = np.zeros((a.shape[1], 3, 3))
            xty = np.zeros((a.shape[1], 3))
            rows = np.flatnonzero(ok & fit)
            for s in range(0, len(rows), 500):
                r = rows[s:s + 500]
                x = clean[lag[r]].astype("float64")                      # rows x 3 x cells
                xtx += np.einsum("tic,tjc->cij", x, x)
                xty += np.einsum("tic,tc->ci", x, clean[r].astype("float64"))
            w = np.linalg.solve(xtx + 1e-6 * np.eye(3), xty[..., None])[..., 0]     # cells x 3
            guess = np.full((len(test), a.shape[1]), np.nan, "float32")
            for n, i in enumerate(test):
                if ok[i]:
                    guess[n] = np.einsum("ic,ci->c", clean[lag[i]], w)
            pack(guess, step, f"docs/data/{key}_{name}_f{h}.bin")
            # typical error over the test days, same days for all three methods
            truth = dep[test]
            same = np.where((lag[test, 0] >= 0)[:, None], clean[lag[test, 0]] + usual[bins[lag[test, 0]]]
                            - usual[bins[test]], np.nan)                 # "same as h sols ago"
            m = np.isfinite(truth) & np.isfinite(guess) & np.isfinite(same)
            rmse = lambda p: round(float(np.sqrt(np.mean((p[m] - truth[m]) ** 2))), 4)
            entry["scores"][h] = {"forecast": rmse(guess), "usual": rmse(np.zeros_like(truth)), "same": rmse(same)}
        absolute = a[fit][np.isfinite(a[fit])]
        entry["range"] = [float(np.percentile(absolute, p)) for p in (1, 75, 99)]
        info["vars"][name] = entry
        print(key, name, "clipped", entry["clipped"], entry["scores"], flush=True)
    return info


def main():
    shutil.rmtree("docs/data", ignore_errors=True)
    os.makedirs("docs/data")
    index = []
    for key in SOURCES:
        found = glob.glob(f"{data_dir}/**/{key}.npz", recursive=True)
        if found:
            index.append(build(key, np.load(found[0])))
        else:
            print("no data for", key)
    if not index:
        sys.exit("No data found")
    json.dump({"leads": LEADS, "step_sols": STEP, "sources": index}, open("docs/data/index.json", "w"),
              separators=(",", ":"))
    shutil.copy("site/index.html", "docs/index.html")


if __name__ == "__main__":
    main()
