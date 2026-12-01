# Train / Test dataset statistics (revision step7)

Sources:
- Train: `data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl` (8000)
- Test: `data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl` (2000)
- Categories: `data/pipeline_output/retrieval/revision/categories/{train,test}_category.json`
- Tokenizer: Qwen3-Reranker-8B

> Current tables live in `data/analysis/01_benchmark_dataset_stats/` (**step7**).
> “Evidence items per relation” = candidate pool size (top-200). Reviewer “positives per relation” → **Positive evidence items**.
> Train meta coverage (journal/year/type): `data/analysis/01_benchmark_dataset_stats/train_meta_coverage/`.

## Scale

| split | queries | evidence items |
|---|---:|---:|
| train | 8000 | 1599989 |
| test | 2000 | 400000 |

## Evidence length (tokens)

| split | mean | p50 | p90 | p95 | max |
|---|---:|---:|---:|---:|---:|
| train | 59.4 | 52 | 99 | 119 | 1812 |
| test | 59.5 | 53 | 99 | 119 | 697 |

## Positive evidences per causal relation

| split | mean | p50 | p90 | p95 | max |
|---|---:|---:|---:|---:|---:|
| train | 16.55 | 14 | 33 | 42 | 116 |
| test | 16.94 | 14 | 34 | 43 | 115 |

## Candidate evidences per relation (pool)

| split | mean | min | max |
|---|---:|---:|---:|
| train | 200.0 | 189 | 200 |
| test | 200.0 | 200 | 200 |

## PSPP link distribution

| name | train n | train % | test n | test % |
|---|---:|---:|---:|---:|
| Structure → Property | 2317 | 28.96 | 575 | 28.75 |
| Processing → Structure | 1381 | 17.26 | 353 | 17.65 |
| Property → Performance | 984 | 12.30 | 228 | 11.40 |
| Processing → Property | 915 | 11.44 | 244 | 12.20 |
| Structure → Structure | 802 | 10.03 | 200 | 10.00 |
| Processing → Performance | 800 | 10.00 | 200 | 10.00 |
| Structure → Performance | 800 | 10.00 | 200 | 10.00 |
| Material → Shape Efficiency | 1 | 0.01 | 0 | 0.00 |

## Journal distribution

| name | train n | train % | test n | test % |
|---|---:|---:|---:|---:|
| Acta_Materialia | 907 | 11.34 | 208 | 10.40 |
| Advanced_Materials | 711 | 8.89 | 175 | 8.75 |
| Biomaterials | 635 | 7.94 | 161 | 8.05 |
| Advanced_Functional_Materials | 567 | 7.09 | 135 | 6.75 |
| Materials_Characterization | 477 | 5.96 | 137 | 6.85 |
| Nano_Letters | 494 | 6.17 | 120 | 6.00 |
| Progress_in_Organic_Coatings | 473 | 5.91 | 118 | 5.90 |
| Advanced_Energy_Materials | 469 | 5.86 | 121 | 6.05 |
| Journal_of_Materials_Science_&_Technology | 444 | 5.55 | 117 | 5.85 |
| Rare_Metals | 418 | 5.22 | 108 | 5.40 |
| Nature_Materials | 405 | 5.06 | 100 | 5.00 |
| Advanced_Composites_and_Hybrid_Materials | 400 | 5.00 | 100 | 5.00 |
| Bioactive_Materials | 400 | 5.00 | 100 | 5.00 |
| Journal_of_Magnesium_and_Alloys | 400 | 5.00 | 100 | 5.00 |
| Journal_of_Advanced_Ceramics | 400 | 5.00 | 100 | 5.00 |
| Progress_in_Materials_Science | 400 | 5.00 | 100 | 5.00 |

## Material subdomain (multi-label)

| name | train n | train % | test n | test % |
|---|---:|---:|---:|---:|
| Nanomaterial | 4043 | 19.15 | 1039 | 20.50 |
| Composite Material | 3944 | 18.68 | 861 | 16.99 |
| Metals and Alloys | 3367 | 15.95 | 788 | 15.55 |
| Ceramic | 3066 | 14.53 | 780 | 15.39 |
| Coatings and Thin Films | 2826 | 13.39 | 706 | 13.93 |
| Polymer | 2256 | 10.69 | 537 | 10.60 |
| Biomaterial | 1465 | 6.94 | 331 | 6.53 |
| Paper and Wood-based Materials | 127 | 0.60 | 23 | 0.45 |

Full detail: `data/analysis/01_benchmark_dataset_stats/`
