# Folio 3.5 evaluation

## Reserved human and AI pairs

The model and scoring rule were fixed before the first analysis of these pairs. Each title contributed one human and one AI example. Accuracy counts correct human and AI decisions divided by all passages, including any that received no score. A score of at least 90% counts as a flag. This is an evaluation threshold, not a probability of authorship.

| Sample | Passages | 3.4 accuracy | 3.5 accuracy | AI flagged | Human flagged | No score |
|---|---:|---:|---:|---:|---:|---:|
| AI-GA academic abstracts | 500 | 56.6% | 97.6% | 240 / 250 | 2 / 250 | 0 |
| RAID book summaries | 500 | 97.8% | 99.8% | 249 / 250 | 0 / 250 | 0 |
| RAID research abstracts | 462 | 100.0% | 100.0% | 231 / 231 | 0 / 231 | 0 |
| Reddit | 300 | 63.7% | 63.7% | 43 / 150 | 1 / 150 | 2 |
| Recipes | 300 | 78.3% | 78.3% | 88 / 150 | 3 / 150 | 0 |
| Reviews | 300 | 98.3% | 98.3% | 145 / 150 | 0 / 150 | 0 |
| Encyclopedia | 300 | 83.0% | 83.3% | 101 / 150 | 1 / 150 | 0 |
| News | 300 | 89.0% | 89.0% | 118 / 150 | 1 / 150 | 0 |

We reserved 1,500 target passages and 1,500 passages in five additional fields. We split by title, compared opening words with earlier Folio material, then checked an additional 3,677,728 source rows against the first 110 alphanumeric characters of each passage. After scoring, we excluded both texts in every pair with a matching opening. The table excludes 38 passages. No score was used for exclusion. Related authors, rewritten passages and material in pretraining cannot be ruled out.

The [AI-GA dataset](https://github.com/panagiotisanagnostou/AI-GA/tree/05918a598540cecfe2ba4e8284ac7c7c066701ab) contains biomedical abstracts. The [paired RAID collection](https://huggingface.co/datasets/danielfein/raid-balanced-paired/tree/d9383ef5fdb27ea954e69d73eb5ce2bb11b0dd6f) compares human and GPT-4 passages. The candidate learned from different pairs in these collections. These results measure performance on held-out examples within those sources. The sources and generators were familiar. The two abstract tests do not establish performance on all academic fields.

## Earlier AI-only challenges

| AI writing | 3.4 flagged | 3.5 flagged | 3.5 detection rate |
|---|---:|---:|---:|
| Recent results sections | 17 / 29 | 23 / 29 | 79.3% |
| Unfamiliar book summaries | 83 / 149 | 97 / 149 | 65.1% |
| Unfamiliar abstracts | 93 / 136 | 118 / 136 | 86.8% |

These older passages influenced development and contain no human comparison group. Detection rate is the fraction of AI labels flagged. None of these three older challenges reached 90%. Treat the result as experimental.

## Earlier English scoring benchmark

The table below uses direct English scoring on 10,668 examples across 20 subject groups. It reuses earlier evaluation material. Some examples informed the guard settings. These counts should not be added to the new test totals.

| Subject | AI flagged 3.4 | AI flagged 3.5 | Human flagged 3.4 | Human flagged 3.5 |
|---|---:|---:|---:|---:|
| Research ML | 236 / 240 | 238 / 240 | 0 / 240 | 0 / 240 |
| Research biomedical | 239 / 240 | 239 / 240 | 0 / 240 | 0 / 240 |
| Creative writing | 194 / 200 | 194 / 200 | 1 / 200 | 1 / 200 |
| Research FPGA | 63 / 64 | 63 / 64 | 0 / 64 | 0 / 64 |
| Research other | 233 / 240 | 234 / 240 | 0 / 240 | 0 / 240 |
| news.ycombinator.com | 182 / 200 | 182 / 200 | 0 / 200 | 0 / 200 |
| Arts reviews | 184 / 200 | 184 / 200 | 3 / 200 | 3 / 200 |
| Science | 175 / 200 | 175 / 200 | 1 / 200 | 1 / 200 |
| stackoverflow.com | 169 / 200 | 169 / 200 | 5 / 200 | 5 / 200 |
| linkedin.com | 183 / 200 | 183 / 200 | 3 / 200 | 3 / 200 |
| Computer science | 195 / 200 | 195 / 200 | 0 / 200 | 0 / 200 |
| medium.com | 197 / 200 | 197 / 200 | 3 / 200 | 3 / 200 |
| bbc.co.uk | 183 / 200 | 183 / 200 | 1 / 200 | 1 / 200 |
| Other web | 1741 / 1779 | 1741 / 1779 | 8 / 1779 | 8 / 1779 |
| twitter.com | 121 / 200 | 121 / 200 | 7 / 200 | 7 / 200 |
| gutenberg.org | 189 / 200 | 189 / 200 | 1 / 200 | 1 / 200 |
| Games | 185 / 200 | 185 / 200 | 1 / 200 | 1 / 200 |
| Discussion | 145 / 200 | 145 / 200 | 2 / 200 | 2 / 200 |
| Research hardware | 118 / 122 | 118 / 122 | 0 / 122 | 0 / 122 |
| towardsdatascience.com | 49 / 49 | 49 / 49 | 0 / 49 | 0 / 49 |

## Limits and interpretation

The supplementary English models use word and character patterns. All English subjects use the same decision rule. The adjustment can raise a previous score and cannot correct an earlier false alarm. The model still misses unfamiliar writing and can falsely flag human prose. The ten additional languages were not retrained. Do not use the score by itself to make decisions about a person.

Training data attribution includes Theocharopoulos et al., [Detection of Fake Generated Scientific Abstracts](https://doi.org/10.1109/BigDataService58306.2023.00011), and the paired RAID collection linked above. See README for the earlier model sources and setup. Verify upstream redistribution terms before publishing model files.
