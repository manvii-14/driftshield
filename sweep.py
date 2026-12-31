import csv
import numpy as np
import matplotlib.pyplot as plt
from driftlib import drift_report

emb_before = np.load("emb_before.npy")   # NFCorpus documents (the "normal" world)
emb_after  = np.load("emb_after.npy")    # SciFact documents (the "new" world)

N = 150                                  # sample size, same as before
LEVELS = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]   # share of SciFact mixed in
N_SEEDS = 10                             # repeat each level 5 times for fairness
COSINE_THRESHOLD = 0.9                   # the usual arbitrary cosine cutoff
ALPHA = 0.05                             # DriftShield's significance level

# ---- Step 1: no-drift baseline (same idea as severity.py) ----
print("Building no-drift baseline...")
base_mmd, base_cos = [], []
for seed in range(10):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(emb_before))
    half = len(emb_before) // 2
    r = drift_report(emb_before[idx[:half]], emb_before[idx[half:half * 2]], n=N)
    base_mmd.append(r["mmd"])
    base_cos.append(r["cosine_centroid"])
mmd_base_max = max(base_mmd)
cos_base_min, cos_base_max = min(base_cos), max(base_cos)
print(f"MMD baseline max: {mmd_base_max:.6f}")
print(f"Cosine baseline range: {cos_base_min:.4f} to {cos_base_max:.4f}")

# ---- Step 2: the sweep ----
rows = []
for level in LEVELS:
    n_sci = int(round(level * N))     # how many SciFact docs in the "current" sample
    n_nf = N - n_sci                  # the rest are NFCorpus docs
    cos_vals, mmd_vals, p_vals = [], [], []

    for seed in range(N_SEEDS):
        rng = np.random.RandomState(100 + seed)
        nf_idx = rng.permutation(len(emb_before))
        reference = emb_before[nf_idx[:N]]                  # fixed "normal" sample
        nf_part = emb_before[nf_idx[N:N + n_nf]]            # different NFCorpus docs
        sci_part = emb_after[rng.permutation(len(emb_after))[:n_sci]]
        current = np.vstack([nf_part, sci_part])

        r = drift_report(reference, current, n=N)
        cos_vals.append(r["cosine_centroid"])
        mmd_vals.append(r["mmd"])
        p_vals.append(r["mmd_p"])

    row = {
        "mix_pct": int(level * 100),
        "cosine_mean": float(np.mean(cos_vals)),
        "mmd_mean": float(np.mean(mmd_vals)),
        "mmd_x_baseline": float(np.mean(mmd_vals) / mmd_base_max),
        "cosine_alarm_rate": float(np.mean([c < COSINE_THRESHOLD for c in cos_vals])),
        "driftshield_alarm_rate": float(np.mean([p < ALPHA for p in p_vals])),
        "cosine_min": float(np.min(cos_vals)),
        "cosine_max": float(np.max(cos_vals)),
    }
    rows.append(row)
    print(f"{row['mix_pct']:>3}% SciFact | cosine={row['cosine_mean']:.4f} "
          f"| MMD={row['mmd_x_baseline']:.1f}x baseline "
          f"| cosine alarm {row['cosine_alarm_rate']:.0%} "
          f"| DriftShield alarm {row['driftshield_alarm_rate']:.0%}")

# ---- Step 3: save the table ----
with open("sweep_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("Saved sweep_results.csv")

# ---- Step 4: charts ----
x = [r["mix_pct"] for r in rows]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# Left: how often each alarm rings
ax1.plot(x, [r["cosine_alarm_rate"] * 100 for r in rows], "o-", color="gray", label="Cosine-only (threshold 0.9)")
ax1.plot(x, [r["driftshield_alarm_rate"] * 100 for r in rows], "o-", color="crimson", label="DriftShield (p < 0.05)")
ax1.set_xlabel("% of SciFact mixed into NFCorpus")
ax1.set_ylabel("% of runs where the alarm rang")
ax1.set_title("Which alarm rings first?")
ax1.legend()

# Right: where the cosine score sits vs the 0.9 line and the normal-noise band
ax2.axhspan(rows[0]["cosine_min"], rows[0]["cosine_max"], color="lightgray", alpha=0.7, label="Normal noise range")
ax2.axhline(COSINE_THRESHOLD, color="gray", linestyle="--", label="Cosine-only threshold (0.9)")
ax2.plot(x, [r["cosine_mean"] for r in rows], "o-", color="steelblue", label="Measured cosine similarity")
ax2.set_xlabel("% of SciFact mixed into NFCorpus")
ax2.set_ylabel("Cosine centroid similarity")
ax2.set_title("The 0.9 threshold vs. real noise")
ax2.legend()

plt.tight_layout()
plt.savefig("sweep_chart.png")
print("Saved sweep_chart.png")