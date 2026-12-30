<div align="center">

<img src="frontend/folio-logo.svg" width="164" alt="Folio">

# Folio AI Detector

**An experimental English writing detector that runs on your computer.**

[![CI](https://github.com/huzaifa07mcs/Folio-AI-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/huzaifa07mcs/Folio-AI-Detector/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.13-2563eb)](https://www.python.org/downloads/)
[![Code license](https://img.shields.io/badge/code-MIT-087965)](LICENSE)
[![Beta](https://img.shields.io/badge/release-0.1.0--beta-b45309)](https://github.com/huzaifa07mcs/Folio-AI-Detector/releases/tag/v0.1.0-beta)

[Windows setup](#run-on-windows) · [Local API](#local-api) · [Model card](docs/MODEL_CARD.md) · [Contribute](CONTRIBUTING.md) · [Roadmap](docs/ROADMAP.md)

</div>

Paste a passage or open a TXT, DOCX or text-based PDF. Folio returns one score for the document and keeps your writing on your device. The English model ships with the project. No account, cloud API key or GPU is required.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/dark.png">
  <img src="docs/folio.png" alt="Folio checking its built-in sample in the local browser interface">
</picture>

**Try the built-in example.** The library story was written by AI, yet it scored only 0.7% in our test. A low score can miss generated writing. A high score can flag a human author. Never use Folio alone to judge a person, grade work or allege misconduct.

## Run on Windows

1. Install [Python 3.13 x64](https://www.python.org/downloads/windows/) with the Python launcher.
2. [Download the beta ZIP](https://github.com/huzaifa07mcs/Folio-AI-Detector/archive/refs/tags/v0.1.0-beta.zip) and extract it to a writable folder.
3. Double-click **START.bat**. The first launch downloads Python dependencies into a local virtual environment. Later runs work offline.
4. Open [Folio](http://127.0.0.1:8765/) if your browser does not open automatically. Choose **Try sample text**, then **Check for AI**. Press Ctrl+C in the console to stop.

Close an older Folio session before starting. If port 8765 is occupied, set `$env:FOLIO_PORT = "8768"` in PowerShell and run `.\START.bat` there.

## Run from source

~~~sh
git clone https://github.com/huzaifa07mcs/Folio-AI-Detector.git
cd Folio-AI-Detector
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m backend.launch
~~~

Use continuous English prose of 32 words or more. The limits are 50,000 characters, 2 MiB per upload and 40 PDF pages. Scanned PDFs need OCR first. Use **Ctrl+Enter** to run a check and **Esc** to leave the expanded editor.

## Local API

With Folio running, open [the health endpoint](http://127.0.0.1:8765/api/v1/health) to check the local service. To analyze a UTF-8 text file from PowerShell, run this in the folder containing `passage.txt`.

```powershell
$body = @{ text = Get-Content -Raw -Encoding UTF8 passage.txt } | ConvertTo-Json
$result = Invoke-RestMethod -Uri 'http://127.0.0.1:8765/api/v1/analyze' -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
$result | Select-Object status, ai_likelihood, warnings
```

Check `status` before displaying a score. For `analyzed`, multiply `ai_likelihood` by 100 to show a percentage. For `abstained`, show the warnings and leave the score blank. Treating a missing value as zero would make an unsupported passage look like a confident result.

## What the score means

The percentage measures how closely the passage resembles the examples used to train Folio. It cannot identify the author or estimate what fraction of the text came from a model.

| Evaluation at a 90% cutoff | AI passages flagged | Human passages flagged |
|---|---:|---:|
| Held-out texts from the training collection | 4,312 / 4,800 (89.8%) | 12 / 4,800 (0.25%) |
| Separate academic abstracts from SciHRA | 182 / 400 (45.5%) | 0 / 400 (0%) |

These tests measure the bundled English classifier directly. The application can also decline to score a passage. Results vary by source and generator. [Read the evaluation and training instructions](docs/MODEL_CARD.md).

## Inside the repository

| Path | Purpose |
|---|---|
| [frontend](frontend) | Browser interface, light and dark themes, local font |
| [backend](backend) | Loopback-only FastAPI service and document extraction |
| [model](model) | Public English coefficients and checksum |
| [train.py](train.py) and [benchmark.py](benchmark.py) | Rebuild the model and evaluate your own labeled passages |
| [research](research) | Earlier multilingual research, separate from the beta |

## Privacy and contributions

The app processes documents in memory. It keeps feedback counts for the current session and saves your theme preference in the browser. Keep the service on localhost. See the [security policy](SECURITY.md) for reporting concerns.

We welcome reproducible failure cases, accessibility improvements and evaluations across writing styles. Read the [contribution guide](CONTRIBUTING.md) before submitting data.

## License

Huzaifa's original source code is available under the [MIT license](LICENSE). The [English model](model/LICENSE.md) is distributed under CC BY 4.0 with attribution to VoightKampffLabs. DM Sans uses the [SIL Open Font License](frontend/dm-sans-OFL.txt). [Third-party notices](NOTICE.md) cover data and dependencies.
