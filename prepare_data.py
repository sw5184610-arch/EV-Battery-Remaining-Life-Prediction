"""Step 1: turn the NASA .mat files into one table (battery_cycles.csv)."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]
RATED_CAPACITY = 2.0   # Ah
END_OF_LIFE = 1.45     # Ah (72.5% of rated)
HERE = Path(__file__).parent


def read_battery(name):
    mat = loadmat(HERE / "data" / f"{name}.mat", simplify_cells=True)
    rows = []
    for cycle in mat[name]["cycle"]:
        if cycle["type"] != "discharge":
            continue
        d = cycle["data"]
        capacity = np.ravel(d["Capacity"])
        if capacity.size == 0:
            continue
        rows.append({
            "battery": name,
            "cycle": len(rows) + 1,
            "capacity": float(capacity[0]),
            "avg_voltage": float(np.mean(d["Voltage_measured"])),
            "avg_temperature": float(np.mean(d["Temperature_measured"])),
            "discharge_time": float(np.max(d["Time"])),
        })
    return pd.DataFrame(rows)


tables = []
for name in BATTERIES:
    df = read_battery(name)
    df["health_percent"] = df["capacity"] / RATED_CAPACITY * 100
    below = df[df["capacity"] < END_OF_LIFE]
    if below.empty:
        print(f"{name}: never reaches end of life, skipped")
        continue
    end_cycle = below["cycle"].iloc[0]
    df = df[df["cycle"] <= end_cycle].copy()
    df["remaining_life"] = end_cycle - df["cycle"]
    print(f"{name}: end of life at discharge cycle {end_cycle}")
    tables.append(df)

pd.concat(tables).to_csv(HERE / "battery_cycles.csv", index=False)
print("Saved battery_cycles.csv")
