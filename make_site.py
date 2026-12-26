#!/usr/bin/env python3
"""Pack surface temperature from the built dataset into small files the globe page can load.
One frame every 5 Mars days; each cell is one byte: 0 = no data, 1..255 = 140..260 K."""
import glob
import json
import os
import shutil
import sys
import numpy as np

SOURCES = {"openmars": "OpenMARS", "macda": "MACDA"}
STEP, LOW, HIGH = 5, 140.0, 260.0
data_dir = sys.argv[1] if len(sys.argv) > 1 else "dataset"
os.makedirs("docs/data", exist_ok=True)
index = []
for key, label in SOURCES.items():
    found = glob.glob(f"{data_dir}/**/{key}.npz", recursive=True)
    if not found:
        print("no data for", key)
        continue
    d = np.load(found[0])
    t = d["tsurf"][::STEP]
    byte = np.where(np.isfinite(t), np.clip((t - LOW) / (HIGH - LOW) * 254 + 1, 1, 255), 0).round().astype(np.uint8)
    byte.tofile(f"docs/data/{key}.bin")                  # frames x 36 lat (south first) x 72 lon (from 180W)
    index.append({"id": key, "label": label, "my": d["my"][::STEP].tolist(),
                  "ls": [round(float(v), 1) for v in d["ls"][::STEP]]})
    print(key, len(byte), "frames", round(byte.nbytes / 1e6, 2), "MB")
if not index:
    sys.exit("No temperature data found")
json.dump({"low": LOW, "high": HIGH, "sources": index}, open("docs/data/index.json", "w"), separators=(",", ":"))
shutil.copy("site/index.html", "docs/index.html")
