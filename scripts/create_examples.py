"""
Extract 3 example SAR records from train.json for the Gradio demo.
Creates: app/examples/ship_example.json
         app/examples/iceberg_example_1.json
         app/examples/iceberg_example_2.json
Each file is a JSON list with one record containing band_1, band_2,
inc_angle, and is_iceberg (rounded to 4 decimal places for compactness).
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.config import TRAIN_JSON

out_dir = pathlib.Path(__file__).resolve().parent.parent / "app" / "examples"
out_dir.mkdir(parents=True, exist_ok=True)

with open(TRAIN_JSON) as f:
    records = json.load(f)

ships    = [r for r in records if r.get("is_iceberg") == 0]
icebergs = [r for r in records if r.get("is_iceberg") == 1]

selected = [
    ("ship_example.json",      ships[0]),
    ("iceberg_example_1.json", icebergs[0]),
    ("iceberg_example_2.json", icebergs[5]),
]

for fname, rec in selected:
    out = {
        "band_1":    [round(v, 4) for v in rec["band_1"]],
        "band_2":    [round(v, 4) for v in rec["band_2"]],
        "inc_angle": rec.get("inc_angle", "na"),
        "is_iceberg": rec.get("is_iceberg"),
    }
    dest = out_dir / fname
    with open(dest, "w") as f:
        json.dump([out], f)
    size_kb = dest.stat().st_size // 1024
    print(f"  {fname}: is_iceberg={out['is_iceberg']}  ({size_kb} KB)")

print("Examples written to app/examples/")
