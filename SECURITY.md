# Security and data handling

Treat every uploaded PDF, archive and serialized model as untrusted. Use a disposable workspace with limited privileges. Do not load unknown pickle or joblib files. Keep TeX restricted and use a trusted local cache. Automated document checks do not guarantee safe parsing.

Keep source files outside the checkout. Extraction caches, filenames, notes, labels, model weights, manifests and generated documents may reveal private data even when originals are absent. Ignore rules cannot protect tracked files or remove history.

Use an isolated PostgreSQL instance and unique temporary credentials. Never point tests at a personal or production database. Do not reuse the sample service for durable storage.

## Reporting

Use GitHub private vulnerability reporting if enabled. Otherwise ask the maintainer for a private channel without sharing sensitive details. Include a minimal synthetic reproduction, affected revision and expected impact. Never attach credentials, real course documents, personal paths, full database URLs or unredacted logs.

If material is exposed, stop publishing, revoke exposed credentials, identify affected revisions and coordinate remediation privately. Retain required notices. A clean scan does not establish ownership or permission to publish.
