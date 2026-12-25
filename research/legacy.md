# Folio 3.5 · AI writing detector

Folio checks writing in 11 languages locally and shows one AI writing score. The score measures resemblance to the training examples. It cannot establish authorship, identify the share of words produced by AI, or prove misconduct.

See the [release audit](AUDIT.md) for false alarms, missed AI writing and length tests. This software is experimental.

## Source preview

This repository contains the local inference service, UI, tests, model reports and training code. It excludes trained coefficients, raw data and Windows dependencies. You need a matching Folio 3.5 model bundle for scoring and the integration tests. There is no public model download in this preview.

With Python 3.13 and an existing trusted Folio 3.5 Windows ZIP, run these commands from the extracted source root in PowerShell. The importer verifies the coefficients against the bundled reports.

~~~powershell
python import_models.py "path\to\Folio-3.5-Windows.zip"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m backend.launch
~~~

The server binds to localhost. Use Ctrl+C to stop it. Paste continuous prose of at least 32 words or 64 Chinese text units. Uploaded TXT, DOCX and text PDF files are limited to 2 MiB, 50,000 characters and 40 PDF pages. OCR is outside the app.

## Training notes

Train only in a separate copy. Fitting replaces the model files and the reference checksums. Install PyArrow in addition to the runtime dependencies. Place DetectRL-X binary_general_128_open.json at ../languages/general.json and SemEval Task 8 subtask A multilingual train and development parquet files at ../languages/train.parquet and ../languages/dev.parquet. Run python -m ml.training.languages followed by python -m ml.training.german. For the cross-domain classifier, place paired_train.parquet, paired_validation.parquet, paired_test.parquet, v2_train_labeled.parquet, v2_holdout_labeled.parquet, v2_holdout_unseen_model_labeled.parquet, abstracts.csv and academic.parquet in the parent directory. These correspond to the linked VoightKampffLabs, ITAIS, Sivesind and Academic Text sources. Use matching source versions. With the earlier English coefficients installed, run the following from the project root.

~~~powershell
python -m ml.data.technical ..
python -m ml.training.prepare33
python -m ml.training.cross
python -m ml.training.diversity
python -m ml.training.combine
~~~

For the 3.4 supplementary model, the preparation code also expects the previous evaluation inputs. Provide the TextSightAI human and AI JSONL files in the parent folder and the pre-2022 FPGA control list in work/technical/pmc.json with a rows array of identifier and text pairs. These inputs exclude benchmark texts from fitting. Run python -m ml.data.medical_controls to fetch the historical reference data and python -m ml.training.evidence to fit. Live search results can change. The 16 passages in synthetic_results.txt are fabricated examples.

For the 3.5 additional models, place [AI-GA](https://github.com/panagiotisanagnostou/AI-GA/tree/05918a598540cecfe2ba4e8284ac7c7c066701ab) ai-ga-dataset.csv and [RAID pairs](https://huggingface.co/datasets/danielfein/raid-balanced-paired/tree/d9383ef5fdb27ea954e69d73eb5ce2bb11b0dd6f/pairs) train-00000-of-00001.parquet under work/check35 as academic.csv and pairs.parquet. Use the prior data preparations above. Results35.txt contains additional fictional writing samples, not scientific findings. Review the hashes in artifacts/paired/report.json before comparing runs.

~~~powershell
python -X utf8 -m ml.training.split35
python -X utf8 -m ml.training.paired35
python -X utf8 -m ml.training.contrast35
python -X utf8 -m ml.training.export35
~~~

Regenerate evaluation counts for changed models before distribution. The bundled report describes the shipped model. The earlier English C++ trainer and preprocessing code are included for reference. Its prepared input shards and complete preprocessing pipeline are unavailable in this archive, so full reproduction of the English training run remains incomplete.

## Language coverage

Version 3.5 adds word and character models trained with matched human and AI passages. The same scoring rule applies to every English subject. [Held-out comparisons](AUDIT.md) cover both successes and failures. The three new paired samples exceeded 90% accuracy. All three earlier AI-only challenges still fell below 90% detection. Unfamiliar styles, technical prose and mixed authorship can yield misleading scores. The new signal only raises scores and cannot correct earlier false alarms.

A shared classifier learns word patterns, punctuation, function words and word endings. It uses 180,664 balanced training examples from diverse subjects. Folio combines that signal with the earlier English score using a logistic model. There is no topic selector. The other ten languages use the previous models.

Folio produces one score automatically. Use continuous prose in English, Urdu, Arabic, Chinese, Bulgarian, Indonesian, French, German, Russian, Portuguese or Spanish. Chinese units count each Han character, Latin alphanumeric group or remaining nonspace symbol. Mixed languages, code, tables, technical terminology and short samples can give misleading results. Language identification uses the beginning of the passage.

Short English passages and the other ten languages use character and word patterns learned from 61,936 additional labeled excerpts. Folio averages window scores on longer passages. English gradually blends the short and long models from 64 to 96 words. German blends in a document classifier between 64 and 128 words. That classifier uses 750 additional German development passages for fitting and 250 for calibration from the linked SemEval data. These estimates measure resemblance to samples, and neither the scores nor differences between them establish authorship.

The new models use [DetectRL-X](https://huggingface.co/datasets/WUJUNCHAO/DetectRL-X/tree/cab73b0b0178e52fe148239bb8d1e1e4727a9d6b/Binary) for news, fiction, academic, web, SEO and encyclopedia writing, plus [SemEval Task 8](https://huggingface.co/datasets/d0rj/SemEval2024-task8/tree/509a1a6a33f9ee7b0c48f9d27334086d3d8905c4/subtaskA_multilingual) for Urdu, Bulgarian and Indonesian. The latter uses a seeded row split with randomly paired classes. DetectRL-X uses provider test examples. Matching minimum-length prefixes were filtered. Calibration and test examples were kept apart from fitting. Authors and topics may recur. Scores may reflect data source differences.

### Earlier component tests on short excerpts

Counts use a 90% threshold with the language supplied. They exclude routing errors and do not measure performance on full documents or new generators.

| Language | Fit excerpts | Length | AI flagged | Human flagged |
|---|---:|---:|---:|---:|
| en | 6000 | 32 | 410 / 600 | 9 / 600 |
| ur | 3930 | 32 | 537 / 580 | 0 / 580 |
| ar | 6000 | 32 | 427 / 600 | 7 / 600 |
| zh | 6000 | 64 | 346 / 600 | 6 / 600 |
| bg | 6000 | 32 | 365 / 600 | 28 / 600 |
| id | 4006 | 32 | 551 / 590 | 20 / 590 |
| fr | 6000 | 32 | 424 / 600 | 14 / 600 |
| de | 6000 | 32 | 413 / 600 | 4 / 600 |
| ru | 6000 | 32 | 335 / 600 | 6 / 600 |
| pt | 6000 | 32 | 386 / 600 | 14 / 600 |
| es | 6000 | 32 | 418 / 600 | 6 / 600 |

## Earlier English component for longer passages

The earlier model uses a linear classifier trained on **10,000,000 non-overlapping 64-word excerpts** from 2,493,037 source records. Training included 5,279,264 human-labeled and 4,720,736 AI-labeled excerpts. Some machine labels include rewrites. A record is a dataset row and several rows can come from the same author or article.

The trainer excluded matching 24-word prefixes, filtered duplicate passage hashes, and used class-weighted logistic updates on words and word pairs. It reserved 28,201 first-window examples for calibration. Folio averages overlapping windows and calibrates the result using 6,761 examples from a separate validation split, with 2,239 more for checking that choice. This is a pattern score. It cannot establish authorship.

## Sources and credits

- [VoightKampffLabs, slop-detect-dataset-v6](https://huggingface.co/datasets/VoightKampffLabs/slop-detect-dataset-v6/tree/2cacb746dc7d2c7c7061142b06465ae291f057a9), human and mirror rows, CC BY 4.0. Excerpts were filtered and tokenized.
- [AI Text Detection Pile](https://huggingface.co/datasets/kevknowscode/ai-text-detection-pile), [GPTTrace](https://huggingface.co/datasets/nakas/gpttrace-text-train), [ITAIS](https://huggingface.co/datasets/vstalingrady/itais), [MAGE](https://huggingface.co/datasets/yaful/MAGE) and [GRADTEX](https://huggingface.co/datasets/elisabeth-pl-pl/GRADTEX).
- [Academic Text](https://huggingface.co/datasets/SES-Lab-OTH/Academic-Text-arxiv-gpt-gemini), [Sivesind research abstracts](https://huggingface.co/datasets/NicolaiSivesind/ChatGPT-Research-Abstracts) and [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3).
- [Parallel continuations](https://huggingface.co/datasets/ephipi/human-ai-parallel-detection), [TextSightAI](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026) and [Europe PMC](https://europepmc.org/) for evaluation.
- DM Sans is included under the SIL Open Font License in frontend/dm-sans-OFL.txt. Third-party software, data and model distribution rights are separate from the project's source license. Check upstream terms before redistributing.
