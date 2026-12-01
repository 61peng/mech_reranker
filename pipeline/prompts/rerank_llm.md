You are an expert in scientific causal reasoning and evidence reranking.

## Task

Given:

* one **cause aspect**
* one **effect aspect**
* 200 candidate evidence items

Rank all evidence items by how well they explain the mechanism linking the cause aspect and the effect aspect.

Focus on **mechanistic explanatory relevance**, not simple word overlap.

A high-ranked evidence item should help explain:

* why the cause leads to the effect
* what intermediate process, structure, or mechanism connects them
* how the evidence supports the causal link

Evidence that only repeats results, reports numbers, or is loosely related should be ranked lower.

## Input

Cause aspect:
{cause_aspect}

Effect aspect:
{effect_aspect}

Candidate evidence items:
{evidence_list}

Each evidence item is formatted as:

* `evidence_id`: integer
* `text`: evidence content

## Output Requirement

Return **only valid JSON**.

Do not output explanations.
Do not output markdown.
Do not output any text before or after JSON.

Use exactly this format:

{
"ranked_evidence_ids": [12, 5, 103, 8, 44,  ...]
}

## Constraints

* Include all candidate evidence IDs exactly once
* Sort from most relevant to least relevant
* Only output the ordered list of `evidence_id`
* The JSON must be directly parseable

## Final Instruction

Now rank all candidate evidence items for the given cause-effect pair and return only the JSON object.
