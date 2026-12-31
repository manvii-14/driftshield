# DriftShield vs Cosine-Only Model — Comparison

| Aspect | Cosine-Only Model (Existing) | DriftShield (Ours) |
|---|---|---|
| Drift signal | Cosine similarity: 0.4453 | MMD: 0.001017 | Energy: 0.0657 |
| Decision rule | Fixed threshold (0.9) | Permutation-tested p-value vs. measured baseline |
| Statistical confidence | None | p = 0.0050 |
| Baseline grounding | None | 10 random splits of real corpus |
| Baseline range (this metric) | 0.9972 - 0.9983 | max = 0.000081 |
| Falls outside baseline? | True | True |
| Multiple above baseline | N/A | 12.6x |
| Drift detected? | Drift flagged | Drift flagged |
| Severity grading | None | LOW / MEDIUM / HIGH (this case: HIGH) |
| Explains *why* drift happened | No | Yes — cluster/topic fingerprinting |
