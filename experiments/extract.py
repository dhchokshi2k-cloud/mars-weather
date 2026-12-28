"""Pack one run's 2-hourly surface temperature and pressure into one small file.

python3 extract.py WORKDIR OUT.npz
"""
import glob, os, sys, tarfile, tempfile
import netCDF4
import numpy as np

work, out = sys.argv[1], sys.argv[2]
with tempfile.TemporaryDirectory() as tmp:
    tars = glob.glob(os.path.join(work, "history", "*.nc.tar")) + glob.glob(os.path.join(work, "history", ".nc.tar"))
    assert len(tars) == 1, f"expected one history file, found {tars}"
    with tarfile.open(tars[0]) as t:
        t.extractall(tmp, filter="data")
    ts, ps, tau, lon, lat = [], [], [], [], []
    for tile in range(1, 7):
        with netCDF4.Dataset(glob.glob(f"{tmp}/*atmos_daily.tile{tile}.nc")[0]) as d:
            ts.append(np.ma.filled(d["ts"][:], np.nan))
            ps.append(np.ma.filled(d["ps"][:], np.nan))
            tau.append(np.ma.filled(d["taudust_VIS"][:], np.nan))
            time, areo = np.array(d["time"][:]), np.array(d["areo"][:])
        with netCDF4.Dataset(glob.glob(f"{tmp}/*grid_spec.tile{tile}.nc")[0]) as g:
            x, y = np.squeeze(g["grid_lon"][:]), np.squeeze(g["grid_lat"][:])
            # grid_spec holds cell corners; average the four around each cell
            corners = np.radians([x[:-1, :-1], x[1:, :-1], x[:-1, 1:], x[1:, 1:]]), \
                np.radians([y[:-1, :-1], y[1:, :-1], y[:-1, 1:], y[1:, 1:]])
            cx = np.cos(corners[1]) * np.cos(corners[0])
            cy = np.cos(corners[1]) * np.sin(corners[0])
            cz = np.sin(corners[1])
            cx, cy, cz = cx.mean(0), cy.mean(0), cz.mean(0)
            lon.append(np.degrees(np.arctan2(cy, cx)) % 360)
            lat.append(np.degrees(np.arctan2(cz, np.hypot(cx, cy))))
ts, ps = np.stack(ts, 1).astype("float32"), np.stack(ps, 1).astype("float32")  # time, tile, y, x
tau = np.stack(tau, 1).astype("float32")
for name, a, lo, hi in (("ts", ts, 100, 350), ("ps", ps, 20, 2000), ("tau", tau, -1e-6, 100)):
    assert np.isfinite(a).all() and a.min() > lo and a.max() < hi, f"{name} is not physical"
    print(name, round(float(a.min()), 1), round(float(a.mean()), 1), round(float(a.max()), 1))
print("sols", float(time[0]), "to", float(time[-1]), "areo", float(areo.min()), "to", float(areo.max()))
np.savez_compressed(out, ts=ts, ps=ps, tau=tau, time=time, areo=areo, lon=np.array(lon), lat=np.array(lat))
