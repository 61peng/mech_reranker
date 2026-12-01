# Overlap in the original query-level split

Of the 1,895 test papers, 415 also contributed training queries under the original split. Affected test queries numbered 489. For the benchmark used in the revised manuscript, see the [paper-level split](leakage_revision_listwise_summary.md).

## Query records and source papers

| metric | value |
| --- | ---: |
| n_train | 8000 |
| n_test | 2000 |
| exact_pair_id_overlap | 0 |
| exact_doi_link_aspect_overlap | 0 |
| exact_pair_text_overlap | 0 |
| n_train_dois | 6842 |
| n_test_dois | 1895 |
| n_shared_dois | 415 |
| frac_test_dois_in_train | 0.2190 |
| frac_train_dois_in_test | 0.0607 |
| n_test_queries_with_doi_in_train | 489 |
| frac_test_queries_same_paper | 0.2445 |
| n_train_queries_with_doi_in_test | 732 |
| frac_train_queries_same_paper | 0.0915 |

## Nearest training query by cosine similarity

| metric | value |
| --- | ---: |
| n | 2000 |
| min | 0.5794 |
| p25 | 0.7133 |
| p50 | 0.7455 |
| p75 | 0.7798 |
| p90 | 0.8167 |
| p95 | 0.8398 |
| p99 | 0.8918 |
| max | 0.9737 |
| mean | 0.7489 |

| threshold | count | fraction |
| --- | ---: | ---: |
| ≥ 0.9 | 14 | 0.70% |
| ≥ 0.95 | 2 | 0.10% |
| ≥ 0.97 | 1 | 0.05% |
| ≥ 0.99 | 0 | 0.00% |
| ≥ 0.995 | 0 | 0.00% |

## Exact evidence-text overlap

Evidence statements or original contexts are lowercased and whitespace is normalized before matching across the training and test candidate pools.


| metric | value |
| --- | ---: |
| n_train_evidence_items | 1000483 |
| n_test_evidence_items | 400000 |
| n_train_unique_texts | 759405 |
| n_test_unique_texts | 347246 |
| n_exact_overlap_unique_texts | 129688 |
| frac_test_unique_in_train | 0.3735 |
| frac_train_unique_in_test | 0.1708 |
| n_test_items_with_text_in_train | 158980 |
| frac_test_items_with_text_in_train | 0.3975 |
| n_test_positive_items | 11448 |
| n_test_positive_items_with_text_in_train | 2761 |
| frac_test_positive_items_with_text_in_train | 0.2412 |
| positive_n_train_unique | 45289 |
| positive_n_test_unique | 11381 |
| positive_n_overlap_unique | 171 |
| positive_frac_test_in_train_positives | 0.0150 |
| positive_n_test_unique_in_train_pool | 2733 |
| positive_frac_test_unique_in_train_pool | 0.2401 |
| train_gold_filled_queries | 3087 |
| test_gold_filled_queries | 0 |

[Nearest-neighbor similarity distribution (PDF)](../../images/01_benchmark_leakage_nn_similarity_density.pdf)
