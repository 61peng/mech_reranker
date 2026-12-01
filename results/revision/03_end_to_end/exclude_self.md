# Retrieval with the target relation excluded

The control removes the target relation record before collecting evidence and refills the relation budget. Each evidence record belongs to one source relation. Its associated positives consequently leave the reference set when that source is excluded. Evidence associated with other relations in the same paper remains eligible. Compare the two candidate recall values with their respective denominators in view.

## Stage-1 recall

| Run | Gold | n_pos | R@50 | R@100 | R@150 | R@200 |
|---|---|---:|---:|---:|---:|---:|
| Target excluded | Other source relations | 22819 | 50.70 | 70.62 | 85.84 | 98.35 |
| Standard RER | Full gold union | 34257 | 69.20 | 81.69 | 90.74 | 98.86 |

[Standard retrieval at all cutoffs](stage1_recall.md)

## End-to-end (exclude-self gold)

| Model | pool cov. | R@20 | MRR | MAP | R-Prec. | nDCG@20 |
|---|---:|---:|---:|---:|---:|---:|
| Mech-Ranker 8B | 98.35 | 68.58 | 83.06 | 58.02 | 51.43 | 67.88 |

## Pool-local (in-pool positives; 1859 queries)

| Hit@1 | Hit@5 | nDCG@20 | MRR | MAP |
|---:|---:|---:|---:|---:|
| 75.52 | 92.74 | 68.57 | 83.24 | 58.97 |
