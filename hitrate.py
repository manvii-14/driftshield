import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from driftlib import drift_report

N = 150                                    # query sample size per run
K = 5                                      # hit-rate@5, same as pipeline.py
LEVELS = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]
N_SEEDS = 10
COSINE_THRESHOLD = 0.9
ALPHA = 0.05

# ---- Load embeddings and ids ----
emb_before = np.load("emb_before.npy").astype(np.float32)   # NFCorpus docs
emb_after  = np.load("emb_after.npy").astype(np.float32)    # SciFact docs
q_before   = np.load("q_before.npy").astype(np.float32)     # NFCorpus queries
q_after    = np.load("q_after.npy").astype(np.float32)      # SciFact queries

ids_before  = ["nf:" + str(i) for i in json.load(open("ids_before.json"))]
ids_after   = ["sf:" + str(i) for i in json.load(open("ids_after.json"))]
qids_before = [str(i) for i in json.load(open("qids_before.json"))]
qids_after  = [str(i) for i in json.load(open("qids_after.json"))]

print("Docs:", emb_before.shape, emb_after.shape, "| Queries:", q_before.shape, q_after.shape)
assert len(ids_before) == len(emb_before) and len(ids_after) == len(emb_after), "doc ids don't match embeddings"
assert len(qids_before) == len(q_before) and len(qids_after) == len(q_after), "query ids don't match embeddings"

# ---- Load the answer keys (qrels) ----
def load_qrels(name, prefix):
    ds = load_dataset(name)
    split = "test" if "test" in ds else list(ds.keys())[0]
    cols = ds[split].column_names
    qcol = next(c for c in ("query-id", "query_id", "qid") if c in cols)
    dcol = next(c for c in ("corpus-id", "corpus_id", "doc_id", "docid") if c in cols)
    scol = "score" if "score" in cols else None
    rel = {}
    for row in ds[split]:
        if scol is None or row[scol] > 0:
            rel.setdefault(str(row[qcol]), set()).add(prefix + str(row[dcol]))
    return rel

print("Loading answer keys (first run downloads them)...")
rel_nf = load_qrels("BeIR/nfcorpus-qrels", "nf:")
rel_sf = load_qrels("BeIR/scifact-qrels", "sf:")

# ---- Hit-rate for every query, under two libraries ----
def per_query_hits(Q, qids, D, doc_ids, rel, k=K):
    d2 = (Q ** 2).sum(1)[:, None] - 2 * Q @ D.T + (D ** 2).sum(1)[None, :]
    top = np.argpartition(d2, k - 1, axis=1)[:, :k]
    hits = np.full(len(Q), np.nan)
    for i, qid in enumerate(qids):
        relevant = rel.get(qid)
        if not relevant:
            continue
        retrieved = {doc_ids[j] for j in top[i]}
        hits[i] = 1.0 if (retrieved & relevant) else 0.0
    return hits

D_stale, ids_stale = emb_before, ids_before
D_fresh = np.vstack([emb_before, emb_after])
ids_fresh = ids_before + ids_after

hits_nf_stale = per_query_hits(q_before, qids_before, D_stale, ids_stale, rel_nf)
hits_sf_stale = per_query_hits(q_after,  qids_after,  D_stale, ids_stale, rel_sf)
hits_nf_fresh = per_query_hits(q_before, qids_before, D_fresh, ids_fresh, rel_nf)
hits_sf_fresh = per_query_hits(q_after,  qids_after,  D_fresh, ids_fresh, rel_sf)

print("\n--- SANITY CHECKS ---")
print(f"NFCorpus queries, stale index:     {np.nanmean(hits_nf_stale):.4f}  (pipeline.py reported about 0.625)")
print(f"SciFact queries,  stale index:     {np.nanmean(hits_sf_stale):.4f}  (expected close to 0)")
print(f"NFCorpus queries, refreshed index: {np.nanmean(hits_nf_fresh):.4f}  (expected close to 0.6)")
print(f"SciFact queries,  refreshed index: {np.nanmean(hits_sf_fresh):.4f}  (expected clearly above 0.5)")
if abs(np.nanmean(hits_nf_stale) - 0.625) > 0.05:
    print("WARNING: NFCorpus hit-rate is far from 0.625. The id mapping may be off. Stop and tell Claude.")

# ---- No-drift baseline and calibrated cosine threshold (on QUERY embeddings) ----
print("\nBuilding no-drift baseline on queries...")
base_mmd = []
for seed in range(10):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(q_before))
    half = len(q_before) // 2
    r = drift_report(q_before[idx[:half]], q_before[idx[half:half * 2]], n=N)
    base_mmd.append(r["mmd"])
mmd_base_max = max(base_mmd)

print("Calibrating cosine threshold from noise...")
cal_cos = []
for seed in range(10):
    rng = np.random.RandomState(500 + seed)
    idx = rng.permutation(len(q_before))
    r = drift_report(q_before[idx[:N]], q_before[idx[N:2 * N]], n=N)
    cal_cos.append(r["cosine_centroid"])
CAL_THRESHOLD = float(np.mean(cal_cos) - 3 * np.std(cal_cos))
print(f"MMD baseline max: {mmd_base_max:.6f} | calibrated cosine threshold: {CAL_THRESHOLD:.4f}")

# ---- The sweep ----
rows = []
for level in LEVELS:
    n_sf = int(round(level * N))
    n_nf = N - n_sf
    cos_vals, mmd_vals, p_vals, stale_vals, fresh_vals = [], [], [], [], []

    for seed in range(N_SEEDS):
        rng = np.random.RandomState(100 + seed)
        nf_perm = rng.permutation(len(q_before))
        ref_idx = nf_perm[:N]                        # the "normal" reference queries
        cur_nf_idx = nf_perm[N:N + n_nf]             # different NFCorpus queries
        sf_idx = rng.permutation(len(q_after))[:n_sf]

        reference = q_before[ref_idx]
        current = np.vstack([q_before[cur_nf_idx], q_after[sf_idx]])

        r = drift_report(reference, current, n=N)
        cos_vals.append(r["cosine_centroid"])
        mmd_vals.append(r["mmd"])
        p_vals.append(r["mmd_p"])

        stale_vals.append(np.nanmean(np.concatenate([hits_nf_stale[cur_nf_idx], hits_sf_stale[sf_idx]])))
        fresh_vals.append(np.nanmean(np.concatenate([hits_nf_fresh[cur_nf_idx], hits_sf_fresh[sf_idx]])))

    row = {
        "mix_pct": int(level * 100),
        "hit_stale": float(np.mean(stale_vals)),
        "hit_fresh": float(np.mean(fresh_vals)),
        "mmd_x_baseline": float(np.mean(mmd_vals) / mmd_base_max),
        "cosine_alarm_rate": float(np.mean([c < COSINE_THRESHOLD for c in cos_vals])),
        "cosine_calibrated_alarm_rate": float(np.mean([c < CAL_THRESHOLD for c in cos_vals])),
        "driftshield_alarm_rate": float(np.mean([p < ALPHA for p in p_vals])),
    }
    rows.append(row)
    print(f"{row['mix_pct']:>3}% | stale hit={row['hit_stale']:.3f} | refreshed hit={row['hit_fresh']:.3f} "
          f"| cosine@0.9 {row['cosine_alarm_rate']:.0%} | cosine calibrated {row['cosine_calibrated_alarm_rate']:.0%} "
          f"| DriftShield {row['driftshield_alarm_rate']:.0%}")

base_quality = rows[0]["hit_stale"]
for row in rows:
    row["stale_quality_lost_pct"] = 100 * (1 - row["hit_stale"] / base_quality) if base_quality > 0 else float("nan")

# ---- Headline: how much quality is already gone when each alarm first rings? ----
print("\n--- HEADLINE ---")
for label, key in [("Cosine (fixed 0.9)", "cosine_alarm_rate"),
                   ("Cosine (calibrated)", "cosine_calibrated_alarm_rate"),
                   ("DriftShield", "driftshield_alarm_rate")]:
    first = next((r for r in rows if r[key] >= 0.5), None)
    if first:
        print(f"{label}: first rings in at least half of runs at {first['mix_pct']}% mixing, "
              f"when stale-index quality is already down {first['stale_quality_lost_pct']:.0f}%")
    else:
        print(f"{label}: never rang in at least half of runs")

# ---- Save CSV and markdown table ----
with open("hitrate_sweep.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

with open("hitrate_table.md", "w") as f:
    f.write("| % new-topic queries | Hit-rate (stale index) | Quality lost | Hit-rate (refreshed index) "
            "| Cosine @0.9 | Cosine calibrated | DriftShield |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for r in rows:
        f.write(f"| {r['mix_pct']} | {r['hit_stale']:.3f} | {r['stale_quality_lost_pct']:.0f}% | {r['hit_fresh']:.3f} "
                f"| {r['cosine_alarm_rate']:.0%} | {r['cosine_calibrated_alarm_rate']:.0%} | {r['driftshield_alarm_rate']:.0%} |\n")
print("Saved hitrate_sweep.csv and hitrate_table.md")

# ---- Chart: quality on top, alarms below, same x axis ----
x = [r["mix_pct"] for r in rows]
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), sharex=True)

ax1.plot(x, [r["hit_stale"] for r in rows], "o-", color="firebrick", label="Stale index (NFCorpus docs only)")
ax1.plot(x, [r["hit_fresh"] for r in rows], "o-", color="seagreen", label="Refreshed index (NFCorpus + SciFact docs)")
ax1.set_ylabel("Retrieval hit-rate@5")
ax1.set_title("Search quality as query topics drift")
ax1.legend()

ax2.plot(x, [r["cosine_alarm_rate"] * 100 for r in rows], "o-", color="gray", label="Cosine-only (fixed 0.9)")
ax2.plot(x, [r["cosine_calibrated_alarm_rate"] * 100 for r in rows], "o--", color="steelblue", label="Cosine-only (noise-calibrated)")
ax2.plot(x, [r["driftshield_alarm_rate"] * 100 for r in rows], "o-", color="crimson", label="DriftShield (p < 0.05)")
ax2.set_xlabel("% of SciFact queries mixed into the query stream")
ax2.set_ylabel("% of runs where the alarm rang")
ax2.set_title("When each alarm rings")
ax2.legend()

plt.tight_layout()
plt.savefig("hitrate_chart.png")
print("Saved hitrate_chart.png")