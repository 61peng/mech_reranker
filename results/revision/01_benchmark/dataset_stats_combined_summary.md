# MatMech-EvR benchmark composition

The split contains 8,000 training queries and 2,000 test queries. Candidate counts refer to query–evidence entries before training negatives are sampled. The same evidence text can occur for several queries. Token counts use the Qwen3-Reranker-8B tokenizer. [Token and positive-count histograms](evidence_length_table.md)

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

## Positive evidence items per causal relation

| split | mean | p50 | p90 | p95 | max |
|---|---:|---:|---:|---:|---:|
| train | 16.55 | 14 | 33 | 42 | 116 |
| test | 16.94 | 14 | 34 | 43 | 115 |

## Candidate evidence items per relation (pool)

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
| Acta Materialia | 907 | 11.34 | 208 | 10.40 |
| Advanced Materials | 711 | 8.89 | 175 | 8.75 |
| Biomaterials | 635 | 7.94 | 161 | 8.05 |
| Advanced Functional Materials | 567 | 7.09 | 135 | 6.75 |
| Materials Characterization | 477 | 5.96 | 137 | 6.85 |
| Nano Letters | 494 | 6.17 | 120 | 6.00 |
| Progress in Organic Coatings | 473 | 5.91 | 118 | 5.90 |
| Advanced Energy Materials | 469 | 5.86 | 121 | 6.05 |
| Journal of Materials Science & Technology | 444 | 5.55 | 117 | 5.85 |
| Rare Metals | 418 | 5.22 | 108 | 5.40 |
| Nature Materials | 405 | 5.06 | 100 | 5.00 |
| Advanced Composites and Hybrid Materials | 400 | 5.00 | 100 | 5.00 |
| Bioactive Materials | 400 | 5.00 | 100 | 5.00 |
| Journal of Magnesium and Alloys | 400 | 5.00 | 100 | 5.00 |
| Journal of Advanced Ceramics | 400 | 5.00 | 100 | 5.00 |
| Progress in Materials Science | 400 | 5.00 | 100 | 5.00 |

## Material subdomains

A query can carry several labels. Percentages in this table use the total number of subfield assignments in each split.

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

![Distribution of queries by PSPP link, journal and material subfield](../../images/01_benchmark_dataset_stats_train_test.png)

[Figure (PDF)](../../images/01_benchmark_dataset_stats_train_test.pdf)
