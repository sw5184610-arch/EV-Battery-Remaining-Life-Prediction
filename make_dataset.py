"""Creates a SIMULATED battery dataset (not real measurements): 6000 rows."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
lives = []
for _ in range(20):                      # 40 batteries, 150 cycles each on average
    d = int(rng.integers(0, 51))
    lives += [150 - d, 150 + d]

tables = []
for i, n in enumerate(lives, start=1):
    cycle = np.arange(1, n + 1)
    ambient = rng.uniform(15, 40)
    current = rng.uniform(1.0, 3.0)
    start = rng.normal(1.95, 0.03)
    shape = rng.uniform(0.8, 1.3)        # how curved the ageing is
    true_capacity = start - (start - 1.45) * ((cycle - 1) / (n - 1)) ** shape
    capacity = true_capacity + rng.normal(0, 0.008, n)
    resistance = 0.05 + 0.12 * (start - true_capacity) + rng.normal(0, 0.004, n)
    voltage = 3.65 - current * resistance - 0.1 * (start - true_capacity) + rng.normal(0, 0.01, n)
    temperature = ambient + 3 * current + 20 * resistance + rng.normal(0, 0.6, n)
    seconds = capacity / current * 3600 + rng.normal(0, 25, n)
    tables.append(pd.DataFrame({
        "battery": f"SIM{i:02d}",
        "cycle": cycle,
        "ambient_temperature": ambient.__round__(2),
        "discharge_current": current.__round__(2),
        "capacity": capacity.round(4),
        "internal_resistance": resistance.round(4),
        "avg_voltage": voltage.round(4),
        "avg_temperature": temperature.round(2),
        "discharge_time": seconds.round(1),
        "health_percent": (capacity / 2.0 * 100).round(2),
        "remaining_life": n - cycle,
    }))

data = pd.concat(tables)
data.to_csv(Path(__file__).parent / "battery_cycles.csv", index=False)
print("Rows, columns:", data.shape)
