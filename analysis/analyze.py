"""Compare the model runs with each other and with Curiosity.

python3 analysis/analyze.py IN_DIR OUT_DIR
IN_DIR holds control.npz, my34.npz, free.npz (storm experiments) and part4..6.npz (year 2 of the main run).
"""
import csv
import datetime as dt
import json, os, sys, urllib.request
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

src, out = sys.argv[1], sys.argv[2]
GALE = (137.4, -4.6)  # east longitude, latitude
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def table(head, rows):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(x) for x in r) + " |")
    say()


def grid():
    """Cell centres of the C12 cubed sphere. The model's own grid file comes out as zeros, so
    this rebuilds it; the six tile orientations were matched against MOLA topography."""
    a = np.arcsin(3 ** -0.5)
    edge = np.sqrt(2) * np.tan(-a + 2 * a * np.arange(13) / 12)
    x, y = np.meshgrid(edge, edge)
    one = np.ones_like(x)
    faces = {3: (x, -one, y), 4: (-y, x, one), 5: (y, x, -one)}
    lon, lat = [], []
    for face, o, shift in ((3, 0, 80), (3, 0, 170), (4, 0, 80), (3, 5, 260), (3, 5, 350), (5, 3, 170)):
        p = np.stack(faces[face])
        p = p / np.linalg.norm(p, axis=0)
        c = p[:, :-1, :-1] + p[:, 1:, :-1] + p[:, :-1, 1:] + p[:, 1:, 1:]
        c = c / np.linalg.norm(c, axis=0)
        if o & 1:
            c = c[:, ::-1, :]
        if o & 2:
            c = c[:, :, ::-1]
        if o & 4:
            c = c.transpose(0, 2, 1)
        lon.append((np.degrees(np.arctan2(c[1], c[0])) + shift) % 360)
        lat.append(np.degrees(np.arcsin(c[2])))
    return np.array(lat), np.array(lon)


def load(path):
    z = np.load(path)
    lat, lon = grid()
    n = z["ts"].shape[0] // 12  # 12 samples a day
    day = lambda a: a[: n * 12].reshape(n, 12, *a.shape[1:])
    areo = z["areo"].reshape(len(z["time"]), -1)[:, 0]
    r = dict(lat=lat, lon=lon, ls=day(areo).mean(1) % 360, ps=day(z["ps"]).mean(1), ts=day(z["ts"]).mean(1))
    d = np.radians
    dist = np.sin(d(lat)) * np.sin(d(GALE[1])) + np.cos(d(lat)) * np.cos(d(GALE[1])) * np.cos(d(lon - GALE[0]))
    g = np.unravel_index(np.argmax(dist), lat.shape)
    ts = day(z["ts"])[(slice(None), slice(None), *g)]
    r.update(g_ps=r["ps"][(slice(None), *g)], g_tmin=ts.min(1), g_tmax=ts.max(1), cell=(float(lon[g]), float(lat[g])))
    if "tau" in z.files:
        r["tau"] = day(z["tau"]).mean(1)
        r["g_tau"] = r["tau"][(slice(None), *g)]
    return r


# cube-sphere cells differ in size; weight by the area of an equiangular cube face
a = np.arcsin(3 ** -0.5)
x = np.sqrt(2) * np.tan(-a + 2 * a * (np.arange(12) + 0.5) / 12)
X, Y = np.meshgrid(x, x)
w = (1 + X**2) * (1 + Y**2) / (1 + X**2 + Y**2) ** 1.5
W = np.repeat(w[None], 6, 0)
W = W / W.sum()
gmean = lambda a: (a * W).sum((-3, -2, -1))


def bins(ls, v, edges):
    return [float(np.nanmean(v[(ls >= a) & (ls < b)])) if ((ls >= a) & (ls < b)).any() else np.nan
            for a, b in zip(edges[:-1], edges[1:])]


# ---------- Curiosity ----------
url = "https://mars.nasa.gov/rss/api/?feed=weather&category=msl&feedtype=json"
feed = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "mars-weather"}), timeout=120))
starts = {31: dt.date(2011, 9, 13)}
for y in range(32, 40):
    starts[y] = starts[31] + dt.timedelta(days=round((y - 31) * 686.973))
rows = []
for s in feed["soles"]:
    try:
        date = dt.date.fromisoformat(s["terrestrial_date"])
        rows.append((max(y for y, d0 in starts.items() if d0 <= date), float(s["ls"]),
                     float(s["pressure"]), float(s["min_gts_temp"]) + 273.15, float(s["max_gts_temp"]) + 273.15))
    except (ValueError, KeyError):
        continue
obs = np.array(rows)
say(f"Curiosity feed reaches {max(x['terrestrial_date'] for x in feed['soles'])} (read when this report ran).\n")
my, ols, op, omin, omax = obs.T

# ---------- storm experiments ----------
runs = {m: load(f"{src}/{m}.npz") for m in ("control", "my34", "free")}
edges = list(range(110, 271, 20))
labels = [f"{a}-{a+20}" for a in edges[:-1]]
say("# Storm experiments: 300 sols from one starting state\n")
say("## Does dust rise into a storm? Global mean dust opacity by season (Ls)")
table(["run"] + labels, [[m] + [f"{v:.2f}" for v in bins(r["ls"], gmean(r["tau"]), edges)] for m, r in runs.items()])
say("## Share of the planet with opacity above 1 (percent)")
table(["run"] + labels, [[m] + [f"{100*v:.0f}" for v in bins(r["ls"], gmean((r["tau"] > 1).astype(float)), edges)] for m, r in runs.items()])

c, m = runs["control"], runs["my34"]
say("## What the Year 34 storm changes compared with control, Ls 190-230")
sel = (c["ls"] >= 190) & (c["ls"] < 230)
dT, dP = (m["ts"][sel] - c["ts"][sel]).mean(0), (m["ps"][sel] - c["ps"][sel]).mean(0)
band = [(-90, -45), (-45, -15), (-15, 15), (15, 45), (45, 90)]
rows = []
for a, b in band:
    k = (c["lat"] >= a) & (c["lat"] < b)
    rows.append([f"{a} to {b}", f"{np.average(dT[k], weights=W[k]):+.1f}", f"{np.average(dP[k], weights=W[k]):+.1f}"])
table(["latitude", "daily mean ground temperature (K)", "surface pressure (Pa)"], rows)

say(f"## Gale crater: daily ground temperature swing (max minus min, K). Model cell centre {c['cell'][0]:.0f}E {c['cell'][1]:.0f}N")
rows = [[f"model {n}"] + [f"{v:.0f}" for v in bins(r["ls"], r["g_tmax"] - r["g_tmin"], edges)] for n, r in runs.items()]
for name, k in (("Curiosity MY34 (storm year)", my == 34), ("Curiosity other years", np.isin(my, [32, 33, 35, 36, 37]))):
    rows.append([name] + [f"{v:.0f}" for v in bins(ols[k], (omax - omin)[k], edges)])
table(["source"] + labels, rows)

# ---------- year 2 of the main run against Curiosity ----------
parts = [load(f"{src}/part{i}.npz") for i in (4, 5, 6)]
y2 = {k: np.concatenate([p[k] for p in parts]) for k in ("ls", "g_ps", "g_tmin", "g_tmax")}
edges = list(range(0, 361, 30))
labels = [str(a) for a in edges[:-1]]
normal = np.isin(my, [32, 33, 35, 36, 37])
mp, op_ = np.array(bins(y2["ls"], y2["g_ps"], edges)), np.array(bins(ols[normal], op[normal], edges))
# Height correction from MOLA terrain alone: the rover area is at -4.49 km, the model cell around it
# averages about -1.78 km, and the atmosphere's scale height is about 11.3 km. No rover data used.
scale = float(np.exp((4.485 - 1.782) / 11.3))
mT, oT = np.array(bins(y2["ls"], (y2["g_tmin"] + y2["g_tmax"]) / 2, edges)), np.array(bins(ols[normal], ((omin + omax) / 2)[normal], edges))
say("# Model year 2 against Curiosity (non-storm years), by 30 degrees of Ls\n")
table(["quantity"] + labels, [
    ["pressure, model (Pa)"] + [f"{v:.0f}" for v in mp],
    ["pressure, Curiosity (Pa)"] + [f"{v:.0f}" for v in op_],
    ["pressure, model with terrain correction"] + [f"{v:.0f}" for v in mp * scale],
    ["ground temp, model (K)"] + [f"{v:.0f}" for v in mT],
    ["ground temp, Curiosity (K)"] + [f"{v:.0f}" for v in oT]])
rmse = lambda a, b: float(np.sqrt(np.nanmean((a - b) ** 2)))
say(f"- Pressure correction factor from terrain alone: {scale:.3f}")
say(f"- Pressure error: {rmse(mp, op_):.0f} Pa raw, {rmse(mp*scale, op_):.1f} Pa after terrain correction (Curiosity's own seasonal range {np.ptp(op_):.0f} Pa)")
say(f"- Ground temperature error: {rmse(mT, oT):.1f} K raw, mean offset {np.nanmean(mT-oT):+.1f} K")

# ---------- a locked forecast, written once, scored when newer measurements appear ----------
def mars_ls(date):
    """Season angle for an Earth date (Allison and McEwen 2000, without planetary perturbations)."""
    t = (dt.datetime.combine(date, dt.time(12)) - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    M = np.radians(19.3871 + 0.52402073 * t)
    eq = (10.691 + 3e-7 * t) * np.sin(M) + 0.623 * np.sin(2 * M) + 0.050 * np.sin(3 * M) + 0.005 * np.sin(4 * M)
    return float((270.3871 + 0.524038496 * t + eq) % 360)


path = "predictions/gale_outlook.csv"
if not os.path.exists(path):
    o = np.argsort(y2["ls"])
    at = lambda ls, v: float(np.interp(ls, y2["ls"][o], v[o], period=360))
    with open(path, "w") as f:
        f.write("earth_date,ls,pressure_pa,ground_min_k,ground_max_k\n")
        day = dt.date(2026, 8, 26)
        while day <= dt.date(2027, 12, 31):
            ls = mars_ls(day)
            f.write(f"{day},{ls:.1f},{at(ls, y2['g_ps']) * scale:.1f},{at(ls, y2['g_tmin']):.1f},{at(ls, y2['g_tmax']):.1f}\n")
            day += dt.timedelta(days=1)
made = {r["earth_date"]: r for r in csv.DictReader(open(path))}
new = [(made[x["terrestrial_date"]], x) for x in feed["soles"] if x["terrestrial_date"] in made]
err_p, err_t = [], []
for p_, x in new:
    try:
        err_p.append(float(p_["pressure_pa"]) - float(x["pressure"]))
        err_t.append((float(p_["ground_min_k"]) + float(p_["ground_max_k"])) / 2 - 273.15
                     - (float(x["min_gts_temp"]) + float(x["max_gts_temp"])) / 2)
    except ValueError:
        continue
say("\n# Score of the locked forecast (predictions/gale_outlook.csv)")
if err_p:
    say(f"{len(err_p)} measured days. Pressure: mean offset {np.mean(err_p):+.1f} Pa, RMSE {np.sqrt(np.mean(np.square(err_p))):.1f}. "
        f"Ground temperature: mean offset {np.mean(err_t):+.1f} K, RMSE {np.sqrt(np.mean(np.square(err_t))):.1f}.")
else:
    say("No measurements yet for the forecast dates.")

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
for n, r in runs.items():
    ax[0, 0].plot(r["ls"], gmean(r["tau"]), label=n)
    ax[0, 1].plot(r["ls"], r["g_tmax"] - r["g_tmin"], label=n)
k = my == 34
o = np.argsort(ols[k])
ax[0, 1].plot(ols[k][o], (omax - omin)[k][o], "k.", ms=3, label="Curiosity MY34")
ax[0, 0].set_title("Global mean dust opacity")
ax[0, 1].set_title("Gale daily temperature swing (K)")
ax[0, 1].set_xlim(105, 280)
mid = np.arange(15, 360, 30)
for a, mod, real, title in ((ax[1, 0], mp * scale, op_, "Gale pressure (Pa), terrain corrected"), (ax[1, 1], mT, oT, "Gale ground temperature (K)")):
    a.plot(mid, mod, label="model")
    a.plot(mid, real, "k", label="Curiosity")
    a.set_title(title)
for a in ax.flat:
    a.set_xlabel("Ls (degrees)")
    a.legend()
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{out}/report.png", dpi=110)
open(f"{out}/report.md", "w").write("\n".join(lines) + "\n")
