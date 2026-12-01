# Overlap after splitting by paper

DOI overlap is calculated on the source papers of the 8,000 training and 2,000 test queries. Exact evidence overlap is a separate audit of normalized candidate text before training-negative sampling. Across the two candidate pools, 173,229 distinct evidence texts recur. Matching text alone does not identify the DOI or target relation. [Original split](leakage_summary.md)

## Query records and source papers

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

## Nearest training query by cosine similarity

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

## Exact evidence-text overlap

Evidence statements or original contexts are lowercased and whitespace is normalized before matching across the training and test candidate pools.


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

[Nearest-neighbor similarity distribution (PDF)](../../images/01_benchmark_leakage_revision_listwise_query_nn_density.pdf)
