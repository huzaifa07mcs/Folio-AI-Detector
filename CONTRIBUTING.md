# Contributing to Folio

Start with the [setup guide](README.md#run-from-source). Fork the repository, create a topic branch and keep each pull request focused. Be respectful of contributors and of writers whose work is being evaluated.

## Check your change

Run these commands from the root of your checkout with the virtual environment active. Node.js is only needed for the JavaScript syntax check.

~~~sh
python -m pip check
python -m unittest discover -s tests -v
node --check frontend/folio.js
~~~

For interface changes, try the built-in sample, a short passage and a file upload. Check keyboard navigation and light and dark themes. Use synthetic text in screenshots.

For model changes, follow the [model card](docs/MODEL_CARD.md). Describe provenance and licensing, protect test splits and include previous and new detection, false flag and abstention counts. Never submit private documents, credentials, unlicensed corpora or serialized Python objects.

Report ordinary bugs using the issue templates. Follow [SECURITY.md](SECURITY.md) for sensitive findings.
