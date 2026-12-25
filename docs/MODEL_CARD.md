# English beta model

Folio v0.1.0-beta estimates resemblance to generated English writing. It is intended for experimentation and error analysis. Avoid high-stakes use, authorship verification and interpreting the score as a percentage of generated words.

## Training

The [pinned dataset](https://huggingface.co/datasets/VoightKampffLabs/slop-detect-dataset-v6/tree/2cacb746dc7d2c7c7061142b06465ae291f057a9/data) provides human documents and generated variants. We retained human and mirror records. Mirrors were generated from summaries and keywords. Edits and translations were excluded. The provider splits by original document. Within each split Folio takes the first eligible rows per source and label, so file ordering can bias results. Equal class counts do not imply matched titles.

Folio normalizes Unicode and whitespace and removes URL, phone and email patterns. For training and the source benchmark it uses up to 6,000 normalized characters and requires 32 words. It filters identical normalized samples by digest. The classifier uses binary hashed token unigrams and bigrams with numeric normalization, a linear support vector machine and logistic calibration. The shipped file stores float32 coefficients and a bias. The app scores the full accepted input, up to 50,000 characters.

| Split | Rows | Use |
|---|---:|---|
| Train | 43,200 | Fit the classifier |
| Validation | 7,200 | Map margins to scores |
| Test | 9,600 | Measure flags at 0.90 |

See the [machine-readable results](../model/report.json) for all 12 sources. Each source contributed 400 passages per class to the test. The field `pairs` is the number per class. AI detections ranged from 241/400 on Twitter to 400/400 on CC News.

## Transfer to scientific writing

We also scored 100 human and 100 fully generated abstracts per group from [SciHRA-Detect by Mithusan Naguleswaran](https://github.com/mithuGit/SciHRA-Detect). We used the original and generated columns from the earlier Folio audit sample, excluding revisions. These results measure the public beta. Different data sources can share topics. Screening opening text cannot rule out all overlap.

| Source | AI flagged | Human flagged |
|---|---:|---:|
| arXiv | 52/100 | 0/100 |
| JSTOR | 64/100 | 0/100 |
| NLPeer | 44/100 | 0/100 |
| PubMed | 22/100 | 0/100 |

Both tables describe direct scoring with the language supplied. The UI also filters short, repetitive, non-English and code-like inputs. Zero observed false positives in a sample does not establish a zero error rate. Edited, mixed, short and specialized writing can score unpredictably.

## Rebuild

In a separate checkout with Python 3.13, install the runtime requirements and PyArrow. Download train.parquet, validation.parquet and test.parquet from the pinned data directory above into `data/`. The training script verifies the source digests and replaces the two model output files. Allow several GB of RAM.

~~~sh
python -m pip install -r requirements.txt
python -m pip install pyarrow
python train.py data
python -m unittest discover -s tests -v
~~~

Floating point results can vary across platforms. Review evaluation changes before sharing a rebuilt model.

## Evaluate another collection

Use UTF-8 JSONL with one object per line. Provide a source name, the passage and a label of 0 for human or 1 for AI. Keep private samples outside version control. Run `python benchmark.py data/examples.jsonl`. The script reports counts per source, including length skips. A missing count means zero. Keep test authors, topics and document families separate from fitting and report human false alarms alongside AI detection.
