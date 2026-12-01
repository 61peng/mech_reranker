# Expert validation of negative labels

In an audit of 100 queries, experts examined candidates previously treated as negatives. Similarity is the maximum cosine similarity between a candidate and known positive evidence for the same query. Experts judged 236 of the 243 candidates at similarity ≥0.99 to support the target mechanism. In the adjacent interval [0.98, 0.99), 34 of 67 candidates were supportive.

**Revised test set.** Original evidence associations are retained as positives. Experts judged additional candidates pooled from similar-relation and direct evidence retrieval. Hard test negatives are similar-relation candidates judged non-supportive. Twenty annotators worked in ten domain-matched pairs, each independently double-labeling 20 of its 200 queries. Before adjudication, mean exact agreement was 97.30% and mean Cohen’s κ was 0.849 across pairs.

![Expert judgments by candidate similarity in the original negative-label audit](../../images/01_benchmark_reviewer3_similarity_scatter.png)

[Audit figure (PDF)](../../images/01_benchmark_reviewer3_similarity_scatter.pdf) · [Retrieval difficulty after expert review](easy_hard_rerank.md)
