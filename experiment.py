"""Gradual drift test for any two datasets prepared by prepare_data.py.

Usage:  python experiment.py --before nfcorpus --after fiqa
"""
import argparse
import csv
import json
import os

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

N, K, RUNS, PERMS, ALPHA = 150, 5, 100, 200, 0.05
LEVELS = [0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]

p = argparse.ArgumentParser()
p.add_argument("--before", required=True)
p.add_argument("--after", required=True)
args = p.parse_args()


def load(name):
    d = f"data/{name}"
    with open(f"{d}/meta.json") as f:
        meta = json.load(f)
    return np.load(f"{d}/docs.npy"), np.load(f"{d}/queries.npy"), meta


docs_b, q_b, meta_b = load(args.before)
docs_a, q_a, meta_a = load(args.after)


def cosine(x, y):
    a, b = x.mean(0), y.mean(0)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def mmd_alarm(x, y, rng):
    """Same MMD and permutation test as driftlib.py, computed in one matrix step."""
    z = np.vstack([x, y])
    kernel = rbf_kernel(z, z)
    base = np.r_[np.ones(N), -np.ones(N)] / N
    signs = np.column_stack([base] + [rng.permutation(base) for _ in range(PERMS)])
    stats = (signs * (kernel @ signs)).sum(0)
    p_value = (1 + (stats[1:] >= stats[0] - 1e-12).sum()) / (PERMS + 1)
    return p_value < ALPHA


def hits(queries, meta, docs, doc_ids):
    """1 if a relevant document is in the top K, for each query."""
    top = np.argpartition(-(queries @ docs.T), K - 1, axis=1)[:, :K]
    return np.array([
        float(bool(set(meta["qrels"][qid]) & {doc_ids[j][1] for j in row if doc_ids[j][0] == meta["name"]}))
        for qid, row in zip(meta["query_ids"], top)
    ])


def sweep(kind, ref, new, quality):
    if len(ref) < 2 * N or len(new) < N:
        print(f"Skipping {kind}: not enough items for samples of {N}")
        return []
    # Cosine threshold that false-alarms about 5% of the time, set on separate no-drift runs
    cal = []
    for s in range(1000):
        i = np.random.default_rng(10_000 + s).permutation(len(ref))
        cal.append(cosine(ref[i[:N]], ref[i[N:2 * N]]))
    threshold = np.quantile(cal, ALPHA)

    rows = []
    for level in LEVELS:
        n = int(round(level * N))
        alarms, qual = np.zeros(3), []
        for s in range(RUNS):
            rng = np.random.default_rng(s)
            i = rng.permutation(len(ref))
            j = rng.permutation(len(new))[:n]
            cur = i[N:2 * N - n]
            x, y = ref[i[:N]], np.vstack([ref[cur], new[j]])
            c = cosine(x, y)
            alarms += [c < 0.9, c < threshold, mmd_alarm(x, y, rng)]
            if quality:
                qual.append([np.r_[h_b[cur], h_a[j]].mean() for h_b, h_a in quality])
        row = {"type": kind, "mix_pct": round(level * 100),
               "cosine_fixed": alarms[0] / RUNS, "cosine_tuned": alarms[1] / RUNS,
               "driftshield": alarms[2] / RUNS}
        if quality:
            row["hit_old_index"], row["hit_updated_index"] = np.mean(qual, axis=0).round(3)
        else:
            row["hit_old_index"] = row["hit_updated_index"] = ""
        rows.append(row)
        print(row["type"], f"{row['mix_pct']:>3}%", f"fixed {row['cosine_fixed']:.0%}",
              f"tuned {row['cosine_tuned']:.0%}", f"DriftShield {row['driftshield']:.0%}",
              f"hit old {row['hit_old_index']} updated {row['hit_updated_index']}")
    return rows


quality = None
if not (meta_b["docs_sampled"] or meta_a["docs_sampled"]):
    meta_b["name"], meta_a["name"] = "before", "after"
    ids_b = [("before", i) for i in meta_b["doc_ids"]]
    ids_a = [("after", i) for i in meta_a["doc_ids"]]
    both, both_ids = np.vstack([docs_b, docs_a]), ids_b + ids_a
    quality = [
        (hits(q_b, meta_b, docs_b, ids_b), hits(q_a, meta_a, docs_b, ids_b)),       # old index
        (hits(q_b, meta_b, both, both_ids), hits(q_a, meta_a, both, both_ids)),     # updated index
    ]

rows = sweep("documents", docs_b, docs_a, None) + sweep("questions", q_b, q_a, quality)
os.makedirs("results", exist_ok=True)
out = f"results/{args.before}_to_{args.after}.csv"
with open(out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("Saved", out)