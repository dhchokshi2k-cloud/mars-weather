#!/usr/bin/env python3
"""Test the model against what the Curiosity rover measured, find what is wrong, correct it,
and check the correction and forecasts on years that played no part in fitting.

Model: OpenMARS daily values at Gale crater (from pipeline.py).
Truth: Curiosity REMS daily reports from NASA's public weather feed.
Fit on Mars Years <= 33, test on >= 34.
"""
import datetime as dt
import json
import os
import sys
import urllib.request
import numpy as np

FEED = "https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json"
DATA = sys.argv[1] if len(sys.argv) > 1 else "out"
MY1 = dt.date(1955, 4, 11)          # start of Mars Year 1
SPLIT = 34


def measurements():
    path = os.environ.get("REMS_FILE")
    raw = open(path).read() if path else urllib.request.urlopen(
        urllib.request.Request(FEED, headers={"User-Agent": "mars-weather"}), timeout=120).read()
    soles = json.loads(raw)["soles"]
    print("feed rows:", len(soles), "fields:", sorted(soles[0]))
    rows = []
    for s in soles:
        try:
            ls, sol = float(s["ls"]), int(s["sol"])
            date = dt.date.fromisoformat(s["terrestrial_date"][:10])
        except (KeyError, ValueError, TypeError):
            continue

        def num(key, lo, hi):
            try:
                v = float(s[key])
            except (KeyError, ValueError, TypeError):
                return np.nan
            return v if lo <= v <= hi else np.nan

        year = int(round((date - MY1).days / 686.973 + 1 - ls / 360))
        ground = (num("min_gts_temp", -150, 50) + num("max_gts_temp", -100, 60)) / 2 + 273.15
        rows.append((year, ls, sol, num("pressure", 600, 1100), ground))
    a = np.array(sorted(rows, key=lambda r: r[2]))
    return a[:, 0].astype(int), a[:, 1], a[:, 2].astype(int), a[:, 3], a[:, 4]


def model_at(var, when):
    """OpenMARS value at the same Mars Year and season; NaN where it has no data nearby."""
    t = np.genfromtxt(f"{DATA}/curiosity_{var}.csv", delimiter=",", skip_header=1)
    x = t[:, 0] + t[:, 1] / 360
    order = np.argsort(x)
    x, v = x[order], t[order, 3]
    i = np.clip(np.searchsorted(x, when), 1, len(x) - 1)
    near = np.minimum(np.abs(when - x[i - 1]), np.abs(x[i] - when))
    out = np.interp(when, x, v)
    out[near > 3 / 360] = np.nan
    return out


def terms(ls, sol, kind):
    cols = [np.ones_like(ls)]
    if kind >= 2:
        p = np.radians(ls)
        cols += [np.sin(p), np.cos(p), np.sin(2 * p), np.cos(2 * p)]
    if kind >= 3:
        cols.append(sol / 1000)
    return np.stack(cols, 1)


def rmse(e):
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e ** 2))) if e.size else float("nan")


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def study(name, unit, obs, model, year, ls, sol, dust, ratio):
    """ratio=True corrects by a factor (pressure), else by an offset (temperature)."""
    ok = np.isfinite(obs) & np.isfinite(model)
    fit, test = ok & (year < SPLIT), ok & (year >= SPLIT)
    gap = np.log(obs / model) if ratio else obs - model
    apply = (lambda g: model * np.exp(g)) if ratio else (lambda g: model + g)
    out = [f"## {name}", "", f"Matched sols: {fit.sum()} to fit (MY {year[fit].min()}-{year[fit].max()}), "
           f"{test.sum()} to test (MY {year[test].min()}-{year[test].max()}).", ""]
    kinds = ["Model as it is", "+ fixed offset", "+ seasonal pattern", "+ slow drift with rover sol"]
    rows, fixed = [], []
    for k, label in enumerate(kinds):
        if k == 0:
            pred, coef = model, None
        else:
            coef = np.linalg.lstsq(terms(ls[fit], sol[fit], k), gap[fit], rcond=None)[0]
            pred = apply(terms(ls, sol, k) @ coef)
        fixed.append((pred, coef))
        rows.append([label, f"{rmse((pred - obs)[fit]):.3g}", f"{rmse((pred - obs)[test]):.3g}",
                     f"{np.mean((pred - obs)[test]):+.3g}"])
    out += [f"### How wrong is it? ({unit})", ""] + table(
        ["Version", "Error, fit years", "Error, test years", "Average bias, test"], rows)

    best = min(range(4), key=lambda k: rmse((fixed[k][0] - obs)[fit]))   # chosen without looking at test
    pred, coef = fixed[best]
    out += ["", f"Chosen on fit years: **{kinds[best]}**."]
    if ratio and best == 3:
        out.append(f"Drift: {100 * coef[-1]:+.2f}% pressure per 1000 sols, which is what a climb of "
                   f"about {-coef[-1] * 10800:.0f} m per 1000 sols would cause.")
    err = obs - pred

    out += ["", "### Where is it still wrong? (test years, measured minus corrected)", ""]
    rows = []
    for lo in range(0, 360, 60):
        m = test & (ls >= lo) & (ls < lo + 60)
        if m.sum():
            rows.append([f"{lo}-{lo + 60}", str(m.sum()), f"{err[m].mean():+.3g}", f"{rmse(err[m]):.3g}",
                         f"{np.nanmean(dust[m]):.2f}"])
    out += table(["Season (Ls)", "Sols", "Bias", "Error", "Model dust"], rows)

    # worst stretches of about 30 sols in the test years
    idx = np.flatnonzero(test)
    chunks = [idx[i:i + 30] for i in range(0, len(idx) - 29, 30)]
    chunks.sort(key=lambda c: -rmse(err[c]))
    out += ["", "Worst 30-sol stretches:", ""] + table(
        ["Mars Year", "Ls", "Error", "Bias", "Model dust (usual)"],
        [[str(year[c[0]]), f"{ls[c[0]]:.0f}-{ls[c[-1]]:.0f}", f"{rmse(err[c]):.3g}", f"{err[c].mean():+.3g}",
          f"{np.nanmean(dust[c]):.2f} ({np.nanmean(dust[test]):.2f})"] for c in chunks[:3]])

    # forecasts of the rover's own readings: only information available on the day, plus past years
    where = {s: i for i, s in enumerate(sol)}

    def pairs(h, mask):
        p = [(i, where[sol[i] + h]) for i in np.flatnonzero(np.isfinite(obs))
             if sol[i] + h in where and mask[where[sol[i] + h]]]
        return np.array(p).T

    # seasonal forecast: model's average over fit years, then the chosen correction
    t = np.genfromtxt(f"{DATA}/curiosity_{'ps' if ratio else 'tsurf'}.csv", delimiter=",", skip_header=1)
    past = t[t[:, 0] < SPLIT]
    bins = ((past[:, 1] % 360) // 5).astype(int)
    avg = np.array([past[bins == b, 3].mean() for b in range(72)])
    base = np.interp(ls, np.arange(72) * 5 + 2.5, avg, period=360)
    season = base if best == 0 else (base * np.exp(terms(ls, sol, best) @ coef) if ratio
                                     else base + terms(ls, sol, best) @ coef)
    rows = []
    for h in (1, 3, 10, 30):
        i, j = pairs(h, fit)
        use = np.isfinite(obs[j])
        a, b = (obs - season)[i][use], (obs - season)[j][use]
        damp = float(a @ b / (a @ a))
        i, j = pairs(h, test)
        rows.append([str(h), f"{rmse(obs[i] - obs[j]):.3g}", f"{rmse(season[j] - obs[j]):.3g}",
                     f"{rmse(season[j] + damp * (obs - season)[i] - obs[j]):.3g}"])
    out += ["", f"### Forecasting the rover's readings, test years ({unit})", ""] + table(
        ["Sols ahead", "Same as today", "Corrected seasonal", "Seasonal + today's miss"], rows)
    return out + [""]


def main():
    year, ls, sol, pressure, ground = measurements()
    when = year + ls / 360
    dust = model_at("dustcol", when)
    out = ["# Model against the Curiosity rover", "",
           "Fit on MY <= 33, tested on MY >= 34. Errors are RMSE.", ""]
    out += study("Surface pressure", "Pa", pressure, model_at("ps", when), year, ls, sol, dust, True)
    out += study("Ground temperature", "K", ground, model_at("tsurf", when), year, ls, sol, dust, False)
    out.append("Ground temperature truth is the midpoint of the day's min and max, "
               "which is not the same as a true daily mean.")
    text = "\n".join(out)
    open("validation.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
