# Folio 3.3 evaluation

Folio returns a single resemblance score. It cannot measure how many words came from AI. Avoid using it to decide authorship, grade work or penalize writers.

All tables count a score of 90% or higher as a flag for comparison. Higher counts in the two human columns mean more false alarms. Dashes mean that class was absent.

## End-to-end comparisons

The app analyzed 2,298 English passages of at least 100 words in the ten-domain sample, using automatic language detection and input checks. Two received no score. The following rows after the subtotal are separate challenges. Books and abstracts from a generator held out by the data provider test generalization. The six EEG examples have invented measurements. Older FPGA abstracts serve as human controls by date.

| Sample | AI flagged 3.2 | AI flagged 3.3 | Human flagged 3.2 | Human flagged 3.3 |
|---|---:|---:|---:|---:|
| Ten domains | 785 / 1169 | 1135 / 1169 | 28 / 1127 | 14 / 1127 |
| raid_abstracts | 77 / 136 | 67 / 136 | — | — |
| raid_books | 74 / 149 | 61 / 149 | — | — |
| EEG probes | 0 / 6 | 4 / 6 | — | — |
| FPGA controls | — | — | 0 / 300 | 0 / 300 |
| AI academic | 1 / 29 | 1 / 29 | — | — |
| AI encyclopedic | 6 / 27 | 23 / 27 | — | — |

## English scoring benchmark

These 10,668 examples include 5,334 passages per class. English was supplied directly to compare the classifiers without input screening. The subtotal includes every row below it in this table. No topic label enters scoring. Arts reviews cover books, films, music and instruments. The research labels use keyword groups and include both genuine abstracts and cropped paper excerpts. The research samples are not all matched by article.

| Sample | AI flagged 3.2 | AI flagged 3.3 | Human flagged 3.2 | Human flagged 3.3 |
|---|---:|---:|---:|---:|
| English benchmark | 3128 / 5334 | 4981 / 5334 | 45 / 5334 | 36 / 5334 |
| Arts reviews | 75 / 200 | 184 / 200 | 2 / 200 | 3 / 200 |
| Computer science | 102 / 200 | 195 / 200 | 0 / 200 | 0 / 200 |
| Creative writing | 140 / 200 | 194 / 200 | 1 / 200 | 1 / 200 |
| Discussion | 31 / 200 | 145 / 200 | 2 / 200 | 2 / 200 |
| Games | 53 / 200 | 185 / 200 | 4 / 200 | 1 / 200 |
| Other web | 1123 / 1779 | 1741 / 1779 | 13 / 1779 | 8 / 1779 |
| Research FPGA | 58 / 64 | 63 / 64 | 0 / 64 | 0 / 64 |
| Research ML | 228 / 240 | 236 / 240 | 0 / 240 | 0 / 240 |
| Research biomedical | 238 / 240 | 239 / 240 | 0 / 240 | 0 / 240 |
| Research hardware | 112 / 122 | 118 / 122 | 0 / 122 | 0 / 122 |
| Research other | 223 / 240 | 233 / 240 | 0 / 240 | 0 / 240 |
| Science | 90 / 200 | 175 / 200 | 1 / 200 | 1 / 200 |
| bbc.co.uk | 110 / 200 | 183 / 200 | 4 / 200 | 1 / 200 |
| gutenberg.org | 169 / 200 | 189 / 200 | 1 / 200 | 1 / 200 |
| linkedin.com | 56 / 200 | 183 / 200 | 3 / 200 | 3 / 200 |
| medium.com | 156 / 200 | 197 / 200 | 1 / 200 | 3 / 200 |
| news.ycombinator.com | 54 / 200 | 182 / 200 | 2 / 200 | 0 / 200 |
| stackoverflow.com | 70 / 200 | 169 / 200 | 7 / 200 | 5 / 200 |
| towardsdatascience.com | 37 / 49 | 49 / 49 | 0 / 49 | 0 / 49 |
| twitter.com | 3 / 200 | 121 / 200 | 4 / 200 | 7 / 200 |

## Additional controls and length checks

The first three rows are human-labeled external samples. Prefix checks reuse 300 documents from the benchmark at each length. These checks use the English scorer directly.

| Sample | AI flagged 3.2 | AI flagged 3.3 | Human flagged 3.2 | Human flagged 3.3 |
|---|---:|---:|---:|---:|
| human-pmc-esl | — | — | 1 / 183 | 1 / 183 |
| human-wikipedia-pre2022 | — | — | 8 / 155 | 5 / 155 |
| pd-literature | — | — | 0 / 306 | 0 / 306 |
| prefix100 | 111 / 150 | 137 / 150 | 8 / 150 | 6 / 150 |
| prefix32 | 40 / 150 | 110 / 150 | 13 / 150 | 16 / 150 |
| prefix64 | 40 / 150 | 122 / 150 | 5 / 150 | 5 / 150 |
| prefix99 | 110 / 150 | 136 / 150 | 8 / 150 | 6 / 150 |

## Interpretation and reproducibility

The new linear classifier learned from 90,332 examples per class with equal class counts within each source group. The training, calibration and test splits had no exact duplicate passages across splits after preparation. The new classifier used 9,654 calibration rows. The score combiner also used 8,520 supplementary examples at one tenth weight because the earlier English classifier may have encountered them.

The ten-domain comparison and English benchmark draw on overlapping sources. The earlier classifier used some of the same academic collections, and some test sets guided model selection. These are regression comparisons. They do not establish performance on independent authors, new generators or arbitrary papers. The recent academic sample is especially difficult. Edited writing, mixed languages, formulas and short passages can produce misleading scores. Other language models are unchanged.

See README for source links. Raw documents are excluded from the release. Review third-party terms before redistributing models or dependencies.
