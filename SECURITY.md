# Security and data handling

Treat every uploaded PDF, archive and serialized model as untrusted. Use a disposable workspace with limited privileges. Do not load unknown pickle or joblib files. Keep TeX restricted and use a trusted local cache. Automated document checks do not guarantee safe parsing.

The shared backend parses files found by a folder scan in a [separate process](src/exampredict/ingest/pdf_worker.py). It has time, memory, size and page limits, cannot start processes or write to user files, and receives no credentials from the environment. If the limits cannot be set, nothing is parsed. On Linux and macOS, do not run it as root, because the process limit does not apply to root. This is not a complete sandbox. A compromised parser could still read user files and use the network. The older ingestion commands still parse documents in the main process, so give them only files you trust.

Keep source files outside the checkout. Extraction caches, filenames, notes, labels, model weights, manifests and generated documents may reveal private data even when originals are absent. Ignore rules cannot protect tracked files or remove history.

Use an isolated PostgreSQL instance and unique temporary credentials. Never point tests at a personal or production database. Do not reuse the sample service for durable storage.

## Reporting

Use GitHub private vulnerability reporting if enabled. Otherwise ask the maintainer for a private channel without sharing sensitive details. Include a minimal synthetic reproduction, affected revision and expected impact. Never attach credentials, real course documents, personal paths, full database URLs or unredacted logs.

If material is exposed, stop publishing, revoke exposed credentials, identify affected revisions and coordinate remediation privately. Retain required notices. A clean scan does not establish ownership or permission to publish.
