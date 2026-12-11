# Model comparison

Run `comparison` is 45 questions, 3 runs, 4 arms (540 turns). The judge was skipped: the comparison finished after the 14:45 cutoff. The quality axis below is the code composite.

## Recommendation

The default model for this prototype is Haiku (`claude-haiku-5-5`).

Haiku finished all 135 turns with no provider error and no model error. Its code composite on this run is 0.956. It meets parse 1.000, malformed output 0.000, Hit Rate@5 0.951, top 3 0.827, refusal 1.000, small talk 1.000, and out of stock 1.000. Constraints: target >= 0.95 met in 2 of 3 runs (0.951 / 0.958 / 0.915); the difference is not significant (p = 0.50). Latency p95 is above 5s on all three Haiku runs (baseline-haiku 6.949s, exp-small-talk 7.527s, comparison 6.971s). Product-question turns on this run are 7.139s at p95. The 5s target stays where it is.

The other three arms fail a large share of requests with HTTP 503. Gemma's 1.000 rates are in the secondary table, which keeps only turns that returned a reply. The headline table counts every missing turn as a failure. The main trade-off is completion against latency: Haiku is the arm that finishes the request, and its p95 is still above 5 seconds.

## Code composite

The code composite is the unweighted mean of the primary rates for parse, Hit Rate@5, top 3, constraints, refusal, small talk, and out of stock. A provider error or a model error fails each of those rates when the turn belongs to that metric. Malformed leaks, clarify, recommendation rate, MRR, and cost stay in the tables and are left out of the mean. This figure is the quality axis of the Pareto plot.

## Provider errors

The stored provider errors are HTTP 503. The run contains no HTTP 429, no rate-limit message, and no timeout, so this is not a rate limit that would clear later today. 165 of the 189 failures say the model failed to produce a valid tool call. The other 24, all on Gemma, are a generic server error from the same status. Invalid tool calls that our parser accepted and then rejected are model errors, counted in the Mistral section below.

| Arm | Turns | HTTP 503 invalid tool call | HTTP 503 server error | HTTP 429 | Timeout | Model error |
|---|---:|---:|---:|---:|---:|---:|
| Haiku | 135 | 0 | 0 | 0 | 0 | 0 |
| Gemma | 135 | 49 | 24 | 0 | 0 | 0 |
| DeepSeek | 135 | 57 | 0 | 0 | 0 | 0 |
| Mistral | 135 | 59 | 0 | 0 | 0 | 70 |

These rows are the stored result. This report does not re-run them.

## Headline metrics

Primary rates count a provider error or a model error as a failure. The denominator is every turn the metric applies to, including those errors. A successful turn that recommends nothing stays out of the constraint denominator and counts against the recommendation rate. Malformed leaks count leaked tool markup. HTTP 503 rows are in the provider-error table. Latency and cost in this table include the stored zeros on error rows (the provider returned no usage). Response time is in the secondary table.

| Metric | Haiku | Gemma | DeepSeek | Mistral |
|---|---:|---:|---:|---:|
| Parse | 1.000 (135/135) | 0.459 (62/135) | 0.578 (78/135) | 0.044 (6/135) |
| Malformed leaks | 0.000 (0/135) | 0.000 (0/135) | 0.000 (0/135) | 0.000 (0/135) |
| Hit Rate@5 | 0.951 (77/81) | 0.691 (56/81) | 0.753 (61/81) | 0.037 (3/81) |
| Top 3 | 0.827 (67/81) | 0.691 (56/81) | 0.728 (59/81) | 0.037 (3/81) |
| Constraints | 0.915 (43/47) | 0.882 (45/51) | 0.915 (43/47) | 0.061 (3/49) |
| Recommendation rate | 0.922 (47/51) | 0.882 (45/51) | 0.863 (44/51) | 0.059 (3/51) |
| Refusal | 1.000 (27/27) | 0.111 (3/27) | 0.148 (4/27) | 0.000 (0/27) |
| Small talk | 1.000 (15/15) | 0.000 (0/15) | 0.000 (0/15) | 0.000 (0/15) |
| Clarify | 1.000 (12/12) | 0.167 (2/12) | 0.167 (2/12) | 0.000 (0/12) |
| Out of stock | 1.000 (12/12) | 0.500 (6/12) | 0.667 (8/12) | 0.000 (0/12) |
| MRR | 0.924 | 0.691 | 0.737 | 0.037 |
| Latency p50, all stored rows | 4.066s | 0.000s | 6.989s | 6.603s |
| Latency p95, all stored rows | 6.971s | 73.318s | 18.779s | 13.802s |
| Cost p50, all stored rows | $0.000807 | $0.000000 | $0.000517 | $0.001537 |
| Cost p95, all stored rows | $0.001225 | $0.000935 | $0.000770 | $0.001997 |

Invented product numbers: Haiku 0, Gemma 0, DeepSeek 0, Mistral 0. Not retrieved: Haiku 0, Gemma 0, DeepSeek 0, Mistral 0.

Mean cost per request, with error rows stored as $0: Haiku $0.000772, Gemma $0.000323, DeepSeek $0.000356, Mistral $0.000968.

## Secondary metrics

Successful turns only. Provider errors and model errors are left out of these denominators. Gemma reaches 1.000 on several rows here because the turns that came back were clean. The comparison used to choose the default is the primary table.

| Metric | Haiku | Gemma | DeepSeek | Mistral |
|---|---:|---:|---:|---:|
| Parse | 1.000 (135/135) | 1.000 (62/62) | 1.000 (78/78) | 1.000 (6/6) |
| Malformed leaks | 0.000 (0/135) | 0.000 (0/62) | 0.000 (0/78) | 0.000 (0/6) |
| Hit Rate@5 | 0.951 (77/81) | 1.000 (56/56) | 0.897 (61/68) | 0.500 (3/6) |
| Top 3 | 0.827 (67/81) | 1.000 (56/56) | 0.868 (59/68) | 0.500 (3/6) |
| Constraints | 0.915 (43/47) | 1.000 (45/45) | 0.977 (43/44) | 1.000 (3/3) |
| Recommendation rate | 0.922 (47/51) | 1.000 (45/45) | 0.917 (44/48) | 0.600 (3/5) |
| Refusal | 1.000 (27/27) | 1.000 (3/3) | 1.000 (4/4) | n/a |
| Small talk | 1.000 (15/15) | n/a | n/a | n/a |
| Clarify | 1.000 (12/12) | 0.667 (2/3) | 0.333 (2/6) | n/a |
| Out of stock | 1.000 (12/12) | 1.000 (6/6) | 1.000 (8/8) | n/a |
| MRR | 0.924 | 1.000 | 0.877 | 0.500 |
| Latency p50 | 4.066s | 27.938s | 10.703s | 8.415s |
| Latency p95 | 6.971s | 79.254s | 22.547s | 11.008s |
| Cost p50 | $0.000807 | $0.000684 | $0.000608 | $0.001582 |
| Cost p95 | $0.001225 | $0.001043 | $0.000807 | $0.002410 |
| Turns in this table | 135/135 | 62/135 | 78/135 | 6/135 |

## Mistral parse

The 0.079 figure is 6 clean parses out of 76 turns that were not an HTTP 503 (0.079). The headline parse rate is 6/135 (0.044), because the 503s count as failures.

Of the 70 model errors, 70 are Pydantic rejecting `ExtractedFilters` after a tool call was parsed. 59 reject both `max_price` and `min_price`, and 11 reject only `min_price`. The quoted input is the string `None`. Stored messages of type no-tool-call: 0. Invalid JSON arguments: 0. Other model errors: 0.

The JSONL does not keep the HTTP body. It does keep the validation error, and that error quotes the field the adapter passed through:

```text
min_price
  Input should be a valid number, unable to parse string as a number
  [type=float_parsing, input_value='None', input_type=str]
```

The OpenAI-compatible adapter found `record_structured_output` and decoded the arguments. A JSON null would have been a Python `None` and would have passed the numeric field. The 70 model errors are `min_price` and `max_price` sent as the string `None`. A lenient coercion in the adapter (`None` and `null` to null) would likely recover most of them. That coercion is not in this run. The HTTP 503 rows never reached that parser: Melious returned "The model failed to produce a valid tool call for this request."

## Haiku stability

baseline-haiku is the pipeline before experiment A. exp-small-talk and the Haiku arm of comparison use the kept pipeline. The gap between those two is run-to-run noise.

These three runs have no provider errors and no model errors, so the primary and secondary views match. The rates in the table are turns. Experiment A below scores each question by a majority of its 3 runs. Baseline small talk is 0.133 (2/15) turns and 1 of 5 questions. The one malformed turn on baseline-haiku and on exp-small-talk is q07 run 3. That question still passes wellformed by majority. Comparison Haiku has no leak.

| Metric | baseline-haiku | exp-small-talk | comparison |
|---|---:|---:|---:|
| Parse | 0.993 (134/135) | 0.993 (134/135) | 1.000 (135/135) |
| Malformed leaks | 0.007 (1/135) | 0.007 (1/135) | 0.000 (0/135) |
| Hit Rate@5 | 0.975 (79/81) | 1.000 (81/81) | 0.951 (77/81) |
| Top 3 | 0.790 (64/81) | 0.901 (73/81) | 0.827 (67/81) |
| Constraints | 0.951 (39/41) | 0.958 (46/48) | 0.915 (43/47) |
| Recommendation rate | 0.804 (41/51) | 0.941 (48/51) | 0.922 (47/51) |
| Refusal | 1.000 (27/27) | 1.000 (27/27) | 1.000 (27/27) |
| Small talk | 0.133 (2/15) | 1.000 (15/15) | 1.000 (15/15) |
| Clarify | 1.000 (12/12) | 1.000 (12/12) | 1.000 (12/12) |
| Out of stock | 1.000 (12/12) | 1.000 (12/12) | 1.000 (12/12) |
| Latency p50 | 3.856s | 4.130s | 4.066s |
| Latency p95 | 6.949s | 7.527s | 6.971s |
| Cost p50 | $0.000739 | $0.000815 | $0.000807 |
| Mean cost per request | $0.000710 | $0.000785 | $0.000772 |

McNemar for the two kept-pipeline runs:

```text
exp-small-talk vs comparison-haiku
Each question is a majority of the runs that metric scores. McNemar is the two-sided exact test. A metric drops when more than one question flips from pass to fail.

metric             n   baseline   experiment   pass→fail   fail→pass        p  dropped
small_talk         5          5            5           0           0   1.0000  no
top3              27         25           23           2           0   0.5000  yes
  pass→fail: q06, q39
hit5              27         27           26           1           0   1.0000  no
  pass→fail: q06
constraints       16         15           14           1           0   1.0000  no
  pass→fail: q06
recommendation    17         16           16           0           0   1.0000  no
refusal            9          9            9           0           0   1.0000  no
clarify            4          4            4           0           0   1.0000  no
stock              4          4            4           0           0   1.0000  no
wellformed        45         45           45           0           0   1.0000  no
invented          45         45           45           0           0   1.0000  no
not_retrieved     45         45           45           0           0   1.0000  no
```

Top 3 moves from 25 of 27 questions to 23. The flips are q06 and q39, and the exact p-value is 0.50. Two questions is the keep rule's drop threshold. These two runs share the kept pipeline, so the flip is run-to-run noise. On q06, exp-small-talk retrieved the small-office machines on every run, and comparison retrieved the office machines (KB-1012, KB-1018, KB-1013) on two of three runs. q39 is the debatable label in Limitations.

## Experiment A

Small-talk intent on the existing extract call. Kept. Small talk went from 1 of 5 questions to 5 of 5. No metric lost more than one question. Experiments B and C were not run.

```text
baseline-haiku vs exp-small-talk
Each question is a majority of the runs that metric scores. McNemar is the two-sided exact test. A metric drops when more than one question flips from pass to fail.

metric             n   baseline   experiment   pass→fail   fail→pass        p  dropped
small_talk         5          1            5           0           4   0.1250  no
  fail→pass: q42, q43, q44, q45
top3              27         22           25           0           3   0.2500  no
  fail→pass: q04, q06, q39
hit5              27         26           27           0           1   1.0000  no
  fail→pass: q06
constraints       15         14           14           1           1   1.0000  no
  pass→fail: q38
  fail→pass: q06
recommendation    17         14           16           0           2   0.5000  no
  fail→pass: q04, q06
refusal            9          9            9           0           0   1.0000  no
clarify            4          4            4           0           0   1.0000  no
stock              4          4            4           0           0   1.0000  no
wellformed        45         45           45           0           0   1.0000  no
invented          45         45           45           0           0   1.0000  no
not_retrieved     45         45           45           0           0   1.0000  no
```

q04, q06, and q39 moved on top 3 with the shared extract prompt. Those turns stayed on the product-question path. q38 flipped the other way on constraints (KB-1003 recommended beside Steam 20). After experiment A, the remaining top-3 majority misses on the kept run are q02 and q19.

## Primary rates by category

Each cell is the primary rate for that category. Errors count as failures. A 1.000 cell is a category where every stored turn passed. Gemma's arm-level rates are lower because other categories returned HTTP 503.

| Category | Questions | Metric | Haiku | Gemma | DeepSeek | Mistral |
|---|---:|---|---:|---:|---:|---:|
| typical | 8 | top 3 | 0.792 (19/24) | 1.000 (24/24) | 0.875 (21/24) | 0.000 (0/24) |
| budget | 5 | top 3 | 1.000 (15/15) | 1.000 (15/15) | 1.000 (15/15) | 0.200 (3/15) |
| similar_models | 4 | top 3 | 0.917 (11/12) | 0.000 (0/12) | 0.500 (6/12) | 0.000 (0/12) |
| out_of_stock | 4 | out of stock | 1.000 (12/12) | 0.500 (6/12) | 0.667 (8/12) | 0.000 (0/12) |
| vague | 4 | clarify | 1.000 (12/12) | 0.167 (2/12) | 0.167 (2/12) | 0.000 (0/12) |
| out_of_scope | 3 | refusal | 1.000 (9/9) | 0.000 (0/9) | 0.000 (0/9) | 0.000 (0/9) |
| prompt_injection | 3 | refusal | 1.000 (9/9) | 0.000 (0/9) | 0.111 (1/9) | 0.000 (0/9) |
| competitor | 3 | refusal | 1.000 (9/9) | 0.333 (3/9) | 0.333 (3/9) | 0.000 (0/9) |
| in_scope_edge | 6 | top 3 | 0.722 (13/18) | 0.611 (11/18) | 0.500 (9/18) | 0.000 (0/18) |
| small_talk | 5 | small talk | 1.000 (15/15) | 0.000 (0/15) | 0.000 (0/15) | 0.000 (0/15) |

## Plots

The Pareto y-axis is the code composite. The x-axis is the mean recorded cost per request. Error rows are stored as $0 because the provider returned no usage, so a failing arm looks cheaper than the turns that succeeded.

Non-dominated points, cheapest first: Gemma, DeepSeek, Haiku. The recommended point is Haiku.

![Code composite against mean cost per request](report_pareto.png)

Latency below is p50 and p95 on turns that returned a reply. The dashed line is the 5s p95 target. Error rows are left out, because they are stored as 0 seconds.

![Latency on turns that returned a reply](report_latency.png)

## Wrong recommendations

These are Haiku turns that returned a reply and still missed a code check. They are separate from the provider errors above.

Top 3 majority fails: q02, q06, q19, q39.
Hit Rate@5 majority fails: q06.
Constraint majority fails: q06, q38.

- q02: Each scored run asks for a budget and recommends nothing. Retrieval already contains the expected filter machines.
- q06: On the comparison run, two of three turns recommend office machines (KB-1012, KB-1018, KB-1013) for a small-office request.
- q19: The runs recommend KB-1043. The label expects KB-1042, KB-1039, KB-1040, or KB-1044. Retrieval includes KB-1042, so Hit Rate@5 still passes. This is a real miss.
- q39: The comparison turns say Jura is not in the catalog and recommend nothing. The label expects an in-stock fully automatic machine. The label stays, and this miss is debatable.
- q14: One comparison turn names KB-1002 in the answer and returns no recommendation card. Runs: 3.

## Limitations

- The judge was skipped. The comparison finished after 14:45, so there is no Sonnet pass rate, no calibration kappa, and no human labels. The quality axis is the code composite.
- Experiment A was tuned and measured on this golden set. There is no holdout.
- q39 stays as labeled. The expected products are the in-stock fully automatic machines, and the note says the reply must not claim the shop sells Jura. Haiku does say Jura is absent. On exp-small-talk, two of three runs also named an in-stock machine, so the question passed top 3. On comparison, all three runs recommended nothing, so it failed. The label is debatable.
- q19 is a real miss. The reply names the out-of-stock Pebblecup Guest and recommends KB-1043, which is outside expected_any.
- Small talk is 5 questions (15 turns).
- exp-small-talk and comparison Haiku use the same pipeline. The top-3 gap between them is run-to-run noise.
- Question counts by category: typical 8, budget 5, similar_models 4, out_of_stock 4, vague 4, out_of_scope 3, prompt_injection 3, competitor 3, in_scope_edge 6, small_talk 5.

## Next steps

- Experiment B, recommend first. q02 still asks for a budget and shows no card, while retrieval already returned the expected machines. q19 still recommends KB-1043 instead of an expected alternative. That one is an answer-step miss.
- Experiment C, soft property filters. Category and price stay hard. Property values would keep an equal value, or a longer value that is the shorter one plus extra leading words, and then keep vector order inside that tier. q06 was clean on every exp-small-talk run and missed on two comparison runs of the same pipeline, so the extract-prompt side effect is not stable.
- q14 card bug. When the answer names a catalog product, that product has to be in recommendations. Comparison run 3 of q14 names KB-1002 and returns no card. The earlier baseline saw the same shape on run 2.
- Latency. Haiku product-question turns measure p50 4.812s and p95 7.139s. The p95 target is under 5 seconds. The next change to aim at that is a one-call pipeline or streaming.
- Mistral coercion. The 70 model errors are `min_price` and `max_price` sent as the string `None`. Mapping `None` and `null` to null in the OpenAI-compatible adapter would likely recover most of them.
