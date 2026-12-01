# Revision listwise leakage (paper-level vs query-level)

Figure: [`../../images/01_benchmark_leakage_revision_listwise_query_nn_density.pdf`](../../images/01_benchmark_leakage_revision_listwise_query_nn_density.pdf).

Full tables: `data/analysis/01_benchmark_leakage_revision_listwise/`.

- Train selected: `data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl` (n=8000)
- Test selected: `data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl` (n=2000)
- Pair embeddings: `Qwen3-Embedding-8B`

## Query exact / paper overlap

| metric | value |
| --- | ---: |
| n_train | 8000 |
| n_test | 2000 |
| exact_pair_id_overlap | 0 |
| exact_doi_link_aspect_overlap | 0 |
| exact_pair_text_overlap | 0 |
| n_train_dois | 6702 |
| n_test_dois | 1895 |
| n_shared_dois | 0 |
| frac_test_dois_in_train | 0.0000 |
| frac_train_dois_in_test | 0.0000 |
| n_test_queries_with_doi_in_train | 0 |
| frac_test_queries_same_paper | 0.0000 |
| n_train_queries_with_doi_in_test | 0 |
| frac_train_queries_same_paper | 0.0000 |

## Query near-duplicate (cosine NN to train)

| metric | value |
| --- | ---: |
| n | 2000 |
| min | 0.5803 |
| p25 | 0.7115 |
| p50 | 0.7415 |
| p75 | 0.7754 |
| p90 | 0.8086 |
| p95 | 0.8313 |
| p99 | 0.8729 |
| max | 0.9713 |
| mean | 0.7438 |

| threshold | count | fraction |
| --- | ---: | ---: |
| ≥ 0.9 | 7 | 0.35% |
| ≥ 0.95 | 2 | 0.10% |
| ≥ 0.97 | 1 | 0.05% |
| ≥ 0.99 | 0 | 0.00% |
| ≥ 0.995 | 0 | 0.00% |

## Evidence literal overlap (normalized exact text)

Normalized exact string match of evidence text (statement|original_context; lowercased, whitespace-collapsed). Test candidate evidences vs all train candidate evidences. No embedding; no source-pair_id proxy.

Complexity: `O(n_train_unique + n_test_unique) hash-set intersection`

| metric | value |
| --- | ---: |
| n_train_evidence_items | 1599989 |
| n_test_evidence_items | 400000 |
| n_train_unique_texts | 1051541 |
| n_test_unique_texts | 348030 |
| n_exact_overlap_unique_texts | 173229 |
| frac_test_unique_in_train | 0.4977 |
| frac_train_unique_in_test | 0.1647 |
| n_test_items_with_text_in_train | 209528 |
| frac_test_items_with_text_in_train | 0.5238 |
| n_test_positive_items | 33884 |
| n_test_positive_items_with_text_in_train | 15182 |
| frac_test_positive_items_with_text_in_train | 0.4481 |
| positive_n_train_unique | 114864 |
| positive_n_test_unique | 31179 |
| positive_n_overlap_unique | 3234 |
| positive_frac_test_in_train_positives | 0.1037 |
| positive_n_test_unique_in_train_pool | 13600 |
| positive_frac_test_unique_in_train_pool | 0.4362 |
| train_gold_filled_queries | 0 |
| test_gold_filled_queries | 0 |

## Output files

- `test_query_nn_to_train.csv`
- `test_evidence_literal_match_to_train.csv`
- `test_evidence_nn_to_train.csv` (alias: exact_text_in_train flag)
- `same_paper_test_queries.csv`
- `summary.json` / `summary.md`

