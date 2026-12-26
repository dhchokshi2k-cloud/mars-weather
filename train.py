#!/usr/bin/env python3
"""Train a small neural network on the daily OpenMARS series made by pipeline.py.

Years:  learn from MY <= 31, decide when to stop on MY 32-33, test once on MY 34-35.
Target: departure from the seasonal average, h sols ahead (pressure, temperature, dust).
Compared on identical test sols with persistence, climatology and two linear models.
"""
import sys
import numpy as np
from sklearn.neural_network import MLPRegressor

DATA = sys.argv[1] if len(sys.argv) > 1 else "out"
SITES = ["viking1", "curiosity", "insight", "perseverance"]
VARS = ["ps", "tsurf", "dustcol"]
NAMES = ["surface pressure (Pa)", "surface temperature (K)", "dust opacity"]
LEADS = [1, 3, 10, 30]
TRAIN = lambda y: y <= 31
VAL = lambda y: (y == 32) | (y == 33)
TEST = lambda y: (y == 34) | (y == 35)


def load(site):
    tables = [np.genfromtxt(f"{DATA}/{site}_{v}.csv", delimiter=",", skip_header=1) for v in VARS]
    for t in tables[1:]:
        assert np.array_equal(t[:, [0, 2]], tables[0][:, [0, 2]]), "files do not line up"
    year, ls, sol = tables[0][:, 0].astype(int), tables[0][:, 1], tables[0][:, 2].astype(int)
    return year, ls, sol, np.stack([t[:, 3] for t in tables], axis=1)


def climatology(ls, values):
    """Seasonal average in 5-degree Ls bins, interpolated."""
    k = ((ls % 360) // 5).astype(int)
    table = np.array([values[k == i].mean(0) if np.any(k == i) else values.mean(0) for i in range(72)])

    def at(q):
        x = (q % 360) / 5 - 0.5
        i = np.floor(x).astype(int)
        f = (x - i)[:, None]
        return table[i % 72] * (1 - f) + table[(i + 1) % 72] * f
    return at


def prepare():
    sites = []
    for n, name in enumerate(SITES):
        year, ls, sol, raw = load(name)
        clim = climatology(ls[TRAIN(year)], raw[TRAIN(year)])   # training years only
        normal = clim(ls)
        anom = raw - normal
        scale = anom[TRAIN(year)].std(0)                        # training years only
        sites.append(dict(n=n, year=year, ls=ls, sol=sol, raw=raw, normal=normal, z=anom / scale, scale=scale))
    return sites


def samples(s, h):
    """Rows where sols t-2, t-1, t and t+h all exist inside the same Mars year."""
    where = {(y, d): i for i, (y, d) in enumerate(zip(s["year"], s["sol"]))}
    rows = []
    for (y, d), i in where.items():
        j = [where.get((y, d + o)) for o in (-1, -2, h)]
        if None not in j:
            rows.append((i, *j))
    i, l1, l2, t = np.array(rows).T
    phase = np.radians(s["ls"][t])
    site = np.zeros((len(i), len(SITES)))
    site[:, s["n"]] = 1
    x = np.hstack([s["z"][i], s["z"][l1], s["z"][l2], np.sin(phase)[:, None], np.cos(phase)[:, None], site])
    return dict(x=x, y=s["z"][t], year=s["year"][t], now=s["raw"][i], then=s["raw"][t],
                normal=s["normal"][t], i=i, l1=l1, l2=l2)


def ridge(x, y, new):
    x1, n1 = np.c_[x, np.ones(len(x))], np.c_[new, np.ones(len(new))]
    return n1 @ np.linalg.solve(x1.T @ x1 + 1e-3 * np.eye(x1.shape[1]), x1.T @ y)


def train_network(x, y, xv, yv, seed):
    net = MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh", alpha=1e-3,
                       learning_rate_init=1e-3, batch_size=128, random_state=seed)
    best, best_error, waited = None, np.inf, 0
    for _ in range(300):
        net.partial_fit(x, y)                                   # one pass over the training data
        error = np.mean((net.predict(xv) - yv) ** 2)
        if error < best_error - 1e-5:
            best, best_error, waited = ([w.copy() for w in net.coefs_], [b.copy() for b in net.intercepts_]), error, 0
        else:
            waited += 1
            if waited == 25:
                break
    net.coefs_, net.intercepts_ = best
    return net


def main():
    sites = prepare()
    methods = ["Same as today", "Seasonal average", "Linear", "Linear, all inputs", "Neural network"]
    results = {}
    for h in LEADS:
        data = [samples(s, h) for s in sites]
        pool = lambda pick, key: np.vstack([d[key][pick(d["year"])] for d in data])
        nets = [train_network(pool(TRAIN, "x"), pool(TRAIN, "y"), pool(VAL, "x"), pool(VAL, "y"), k) for k in range(5)]
        for s, d in zip(sites, data):
            tr, te = TRAIN(d["year"]), TEST(d["year"])
            own = np.empty((te.sum(), 3))
            for v in range(3):                                  # linear on the variable's own 3 sols
                x = np.c_[s["z"][d["i"], v], s["z"][d["l1"], v], s["z"][d["l2"], v]]
                own[:, v] = ridge(x[tr], d["y"][tr, v], x[te])
            every = ridge(d["x"][tr][:, :11], d["y"][tr], d["x"][te][:, :11])
            net = np.mean([m.predict(d["x"][te]) for m in nets], axis=0)
            back = lambda z: d["normal"][te] + z * s["scale"]
            guesses = [d["now"][te], d["normal"][te], back(own), back(every), back(net)]
            error = np.stack([g - d["then"][te] for g in guesses])
            results[h, s["n"]] = (error, d["year"][te])
        print("trained lead", h, flush=True)

    out = ["# Neural network against simpler forecasts", "",
           "RMSE on Mars Years 34-35, which no model learned from. Lower is better. MY 34 had a global dust storm."]
    for v, name in enumerate(NAMES):
        out += ["", f"## {name}, all four sites", "",
                "| Test year | Sols ahead | " + " | ".join(methods) + " |", "|---" * 7 + "|"]
        for year in (34, 35):
            for h in LEADS:
                e = np.concatenate([results[h, n][0][:, results[h, n][1] == year, v] for n in range(4)], axis=1)
                if e.size:
                    r = np.sqrt((e ** 2).mean(axis=1))
                    out.append(f"| {year} | {h} | " + " | ".join(f"{q:.3g}" for q in r) + " |")
    text = "\n".join(out)
    open("results.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
