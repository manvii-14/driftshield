"""Download a BEIR dataset and save embeddings + ids + answer key to data/<name>/.

Usage:
  python prepare_data.py fiqa
  python prepare_data.py scidocs
  python prepare_data.py trec-covid --max-docs 10000   (document drift only)
"""
import argparse
import json
import os

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("--max-docs", type=int, help="random sample of documents; do not use for hit-rate")
args = p.parse_args()

out = os.path.join("data", args.name)
os.makedirs(out, exist_ok=True)

docs = load_dataset(f"BeIR/{args.name}", "corpus")["corpus"]
if args.max_docs and args.max_docs < len(docs):
    keep = np.random.default_rng(42).choice(len(docs), args.max_docs, replace=False)
    docs = docs.select(sorted(keep.tolist()))

# Answer key: only rows marked relevant (score > 0)
qrels = {}
for row in load_dataset(f"BeIR/{args.name}-qrels")["test"]:
    if row["score"] > 0:
        qrels.setdefault(str(row["query-id"]), []).append(str(row["corpus-id"]))

queries = load_dataset(f"BeIR/{args.name}", "queries")["queries"]
queries = [q for q in queries if str(q["_id"]) in qrels]

# Text only (no title), same as pipeline.py, so results stay comparable
model = SentenceTransformer("all-MiniLM-L6-v2")
np.save(f"{out}/docs.npy", model.encode([d["text"] for d in docs], show_progress_bar=True))
np.save(f"{out}/queries.npy", model.encode([q["text"] for q in queries], show_progress_bar=True))

meta = {
    "doc_ids": [str(d["_id"]) for d in docs],
    "query_ids": [str(q["_id"]) for q in queries],
    "qrels": qrels,
    "docs_sampled": bool(args.max_docs),
}
with open(f"{out}/meta.json", "w") as f:
    json.dump(meta, f)

print(f"{args.name}: {len(docs)} docs, {len(queries)} queries -> {out}/")
