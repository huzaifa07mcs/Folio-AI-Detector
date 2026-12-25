# Folio 3.7 preview

The release target is at least 90% AI detection in every category on new sources, fewer false flags on human writing and no regression in other fields. **Release on hold.**


## New sources

| Sample | 3.6 AI flags | 3.7 AI flags | 3.6 human flags | 3.7 human flags | No score (AI / human) |
|---|---|---|---|---|---|
| Biomedical abstracts | 61/100 (61.0%) | 61/100 (61.0%) | 1/100 (1.0%) | 1/100 (1.0%) | 0 / 0 |
| arXiv abstracts | 90/100 (90.0%) | 90/100 (90.0%) | 0/100 (0.0%) | 0/100 (0.0%) | 0 / 0 |
| JSTOR abstracts | 94/100 (94.0%) | 94/100 (94.0%) | 2/100 (2.0%) | 2/100 (2.0%) | 0 / 0 |
| NLPeer abstracts | 88/100 (88.0%) | 88/100 (88.0%) | 4/100 (4.0%) | 4/100 (4.0%) | 0 / 0 |
| GPT-Neo results excerpts | 12/150 (8.0%) | 15/150 (10.0%) | 11/119 (9.2%) | 11/119 (9.2%) | 1 / 0 |
| GPT-Neo medical excerpts | 8/150 (5.3%) | 8/150 (5.3%) | 0/150 (0.0%) | 0/150 (0.0%) | 0 / 0 |
| FABLES book summaries | 115/130 (88.5%) | 115/130 (88.5%) | — | — | 0 / 0 |
| Ghostbuster stories | 40/150 (26.7%) | 54/150 (36.0%) | 0/2 (0.0%) | 0/2 (0.0%) | 0 / 0 |
| Template-based abstracts | 58/150 (38.7%) | 58/150 (38.7%) | 4/141 (2.8%) | 4/141 (2.8%) | 0 / 0 |

## New passages from familiar sources

| Sample | 3.6 AI flags | 3.7 AI flags | 3.6 human flags | 3.7 human flags | No score (AI / human) |
|---|---|---|---|---|---|
| Research abstracts | 223/347 (64.3%) | 342/347 (98.6%) | 0/347 (0.0%) | 0/347 (0.0%) | 0 / 0 |
| Biomedical abstracts | 27/103 (26.2%) | 103/103 (100.0%) | 3/103 (2.9%) | 3/103 (2.9%) | 0 / 0 |
| Chapter summaries | 4/9 (44.4%) | 5/9 (55.6%) | 0/9 (0.0%) | 0/9 (0.0%) | 0 / 0 |
| Short stories | 1/256 (0.4%) | 241/256 (94.1%) | 0/256 (0.0%) | 0/256 (0.0%) | 0 / 0 |
| Biomedical results | 5/61 (8.2%) | 22/61 (36.1%) | 5/61 (8.2%) | 6/61 (9.8%) | 39 / 2 |

## Reading these numbers

A score of 0.90 or higher counts as a flag. Each rate uses all passages of the indicated label, including abstentions. An abstention is neither a flag nor a correct human classification. A low false flag count alone can hide missed AI writing. These are source-specific detection rates and cannot establish authorship or the proportion written by AI.

In the familiar-source results sample, 39 of 61 AI passages received no score. All 22 scored AI passages were flagged. The full-sample detection rate remains 22/61. The short inputs are a practical limitation.

The model was frozen before scoring the new samples. File fingerprints for both test batches, the model and scoring code are in the private research workspace. The second batch added SciHRA after inspection of the OpenAlex synthetic samples showed unusually repetitive phrasing. Both batches used identical weights and scoring logic. No thresholds were adjusted using these outcomes.

## Prior cases used during development

| Sample | 3.6 AI flags | 3.7 AI flags | 3.6 human flags | 3.7 human flags |
|---|---|---|---|---|
| Research abstracts | 101/150 | 149/150 | 1/150 | 1/150 |
| Biomedical abstracts | 42/150 | 149/150 | 0/150 | 0/150 |
| Chapter summaries | 76/150 | 135/150 | 14/150 | 15/150 |
| Short stories | 3/150 | 147/150 | 0/150 | 0/150 |
| Biomedical results | 18/117 | 106/117 | 8/117 | 2/117 |

The earlier five samples had 23 human flags in 717 passages with 3.6 and 18 with 3.7. The chapter false alarm rate increased to 10%. The three original AI-only challenges retained 27/29 academic results, 135/149 book summaries and 125/136 research abstracts. These are development measurements. Prior test passages were excluded from new fitting by opening text. Other chapters from some earlier titles were available for fitting.

## Other fields

The earlier 18,008-row regression collection showed three fewer human flags on RAID book summaries. Two more AI passages were detected, one in creative writing and one in the Gutenberg category. The additional 9,949-row review includes shortened excerpts. Rechecking potential changes through the backend identified one new detection on a 32-word AI excerpt and no additional human flags. These checks compare flag decisions. Individual percentages can change below the cutoff. Samples overlap and cannot prove equal performance across all subjects.

## Data and limitations

The extension uses 7,144 new paired training passages or excerpts, plus existing controls and earlier training materials. Word and character classifiers add evidence for English prose. A separate clinical results check can lower an otherwise high score when evidence conflicts. All domains use one automatic rule. The ten other language models are unchanged.

- [SciHRA-Detect](https://github.com/mithuGit/SciHRA-Detect) supplied matched original and fully generated abstracts. AI revisions were excluded. Up to 100 pairs were selected per source after screening.
- [FABLES](https://github.com/mungg/FABLES) supplied five model summaries per book for 26 books. This test has no human controls. The observations share titles.
- [Ghostbuster WritingPrompts](https://huggingface.co/datasets/acmc/ghostbuster_wp) supplied GPT and Claude fiction. Just two sampled human passages survived screening. Their false alarm rate is uninformative. Prompt overlap with earlier sources is possible.
- [GPT-Neo PubMed](https://huggingface.co/datasets/rachel6603/gptneo-pubmed-abstracts) supplied generated continuations and human passages. The excerpt test used interior sentences. The results check used text following a results heading and can include truncated values or fragments. These samples were drawn separately by label. This is an exploratory stress test.
- [OpenAlex synthetic abstracts](https://huggingface.co/datasets/ashfakurarju/hum-ai-abstract) supplied separately sampled examples. All 150 AI texts contained the same stock expression, making generalization uncertain.
- Familiar sources were [scientific content](https://github.com/Ma-Yongqiang/Differentiation-Analysis-of-Scientific-Content-Generation), [contrastive stories](https://huggingface.co/datasets/schonsense/human_ai_story_contrastive_v4), [GPT-BookSum](https://huggingface.co/datasets/ZachW/GPT-BookSum) and [BookSum](https://huggingface.co/datasets/kmfoda/booksum). The new split grouped papers, book IDs and prompt hashes. Some results sections are shorter than Folio's scoring minimum. Results and full abstracts can come from the same held-out paper.

We screened normalized openings of up to 110 alphanumeric characters against available earlier source material. Prefix matches were excluded. This cannot detect all reused prompts, underlying papers, paraphrases or training overlap. Few held-out books remained. The datasets differ in length, subject and generator. Avoid pooling them into a single accuracy claim.
