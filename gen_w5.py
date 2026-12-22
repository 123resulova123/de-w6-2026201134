# gen_w5.py — Həftə 5 fərdi böyük dataset (skew-lu)
import sys, numpy as np, pandas as pd, os
sid = int(sys.argv[1]); rng = np.random.default_rng(sid)
n_zones = 120 + sid % 80
hot = int(rng.integers(1, n_zones + 1))
hot_share = 0.35 + (sid % 30) / 100
os.makedirs(f"trips_{sid}", exist_ok=True)
for month in range(1, 4):                         # 3 ay, hər ay ayrıca fayl
    n = 1_500_000 + int(rng.integers(0, 500_000))
    zone = np.where(rng.random(n) < hot_share, hot, rng.integers(1, n_zones + 1, n))
    start = np.datetime64(f"2026-{month:02d}-01")
    ts = start + rng.integers(0, 28 * 86400, n).astype("timedelta64[s]")
    dist = np.round(rng.gamma(2.0, 2.5, n), 2)
    fare = np.round(2 + dist * rng.uniform(0.6, 1.2, n), 2)
    bad = rng.random(n) < 0.002; fare[bad] = -fare[bad]
    df = pd.DataFrame({"trip_id": np.arange(n) + month * 10_000_000, "pickup_ts": ts,
                       "pickup_zone": zone, "distance_km": dist, "fare": fare,
                       "payment": rng.choice(["card", "cash", "CARD ", "app"], n)})
    df.to_parquet(f"trips_{sid}/month={month:02d}.parquet", index=False)
pd.DataFrame({"zone_id": range(1, n_zones + 1),
              "district": [f"rayon_{(z * 7) % 12 + 1}" for z in range(1, n_zones + 1)]}).to_csv(f"zones_{sid}.csv", index=False)
print(f"trips_{sid}/ və zones_{sid}.csv yaradıldı ({n_zones} zona)")
