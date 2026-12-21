# Predict Your Exam

Predict Your Exam is a local Python backend for studying how topics recur in exams and building checked practice papers. It keeps two questions separate. How often did a topic appear in earlier exams? How much emphasis does it receive in the material available today?

The repository includes a synthetic course you can run without a database, academic documents or an API key. The demo checks document processing and repeatability. It makes no claim about prediction accuracy.

## Run the demo

Use Python 3.12 and Git. From the repository root, create a virtual environment and activate it with the command for your shell.

```sh
python -m venv .venv
# macOS or Linux
. .venv/bin/activate
# Windows PowerShell instead
# .\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q -s tests/integration/test_demo.py
```

[The synthetic fixture](tests/unit/course_synth.py) builds nine sources in a temporary directory, including a script, exercise sheets, answers, scanned notes and a mock paper. [The integration test](tests/integration/test_demo.py) registers the course and processes the files twice. It compares identifiers, content hashes and classifications across runs. A mock paper must remain a practice document.

Explore the two command lines and test the modelling and generation components independently.

```sh
exampredict --help
exampredict backtest protocol
python -m exampredict.course --help
python -m exampredict.course practice --help
python -m pytest -q tests/unit/test_ml.py tests/unit/test_temporal.py
python -m pytest -q tests/unit/test_course_practice.py
python -m pytest -ra tests/unit tests/integration/test_demo.py
```

Use an editable installation. The CLI resolves configuration relative to the source checkout. Keep Git metadata available for provenance checks. Full PDF layout tests require a local Tectonic executable and cached TeX resources. Check the skip summary when comparing environments.

## Architecture

| Layer | Responsibility | Implementation |
| --- | --- | --- |
| Intake | Inventory files, check archives, hash inputs, extract PDF text and segment tasks | [ingest](src/exampredict/ingest), [extract](src/exampredict/extract), [segment](src/exampredict/segment) |
| Annotation | Combine weighted rules with character n-gram TF-IDF from other exams, flag conflicts for review | [autoannotate](src/exampredict/autoannotate) |
| Data engineering | Construct topic rows using only observations before the cutoff, track labels and dataset snapshots | [features](src/exampredict/features), [db](src/exampredict/db) |
| Statistical analysis | Compare occurrence estimates, point allocations and rankings | [baselines](src/exampredict/baselines), [ml](src/exampredict/ml), [evaluation](src/exampredict/evaluation) |
| Forecasts | Record scenarios, input versions and result checksums | [predict.py](src/exampredict/predict.py), [prospective.py](src/exampredict/prospective.py) |
| Course workspaces | Track sources, revisions, reviews, topic coverage and available evidence per course | [course](src/exampredict/course) |
| Practice generation | Plan topic budgets, select task families, validate solutions and render papers | [generator](src/exampredict/generator), [capabilities](src/exampredict/capabilities) |

The Mathematics 1 CLI uses a specialised profile and PostgreSQL for persisted records. The course CLI uses a file workspace. Both reuse PDF processing. The course engine can describe relative emphasis without authenticated past exams. Its historical practice-paper view remains descriptive. It has no automatic sparse versus rich history model selection.

## Modelling decisions

The Mathematics 1 profile uses a beta-binomial estimate for topic occurrence and mean unconditional point shares for allocation. Missing annotations are kept distinct from known absences. A historical ranking can be compared with rankings augmented by curriculum evidence and deduplicated notes. [Fusion weights](config/prediction/fusion_v1.yaml) are engineering assumptions. The resulting relevance score is not a calibrated probability.

The comparison models are logistic regression, a shallow decision tree, empirical Bayes and a constrained non-negative blend of share estimates. NumPy, pandas, SciPy and scikit-learn support the numerical pipeline. Each chronological fold reconstructs features from eligible training exams and fits preprocessing there. When the data cannot support a fit, the model records a fallback.

Rolling-origin evaluation compares methods on the same held-out exams. Precision and recall at K measure topic selection, coverage measures captured points, NDCG measures ranking and Brier score evaluates occurrence estimates. The [final evaluation](src/exampredict/evaluation/final.py) also checks sensitivity to semesters and uncertain labels. Exploratory results remain provisional.

## Practice papers

A blueprint constrains scope, points and task selection. Mathematics generators use symbolic checks with SymPy. Computer science capabilities include finite automata, regular languages, relations and logic. The course workflow checks the frozen Git revision before generating a paper. LaTeX and Tectonic provide typesetting. PyMuPDF supports extraction and simplified rendering in the original mathematics generator. Automated checks cannot certify pedagogical quality.

## Optional disposable PostgreSQL tests

Use Docker Compose with the supplied test service only. Start in a fresh shell without inherited database settings. Copy `.env.example` to `.env` and fill in a unique random password. The test service binds loopback port 55439 and uses volatile storage. Stopping it discards its data.

```sh
docker compose up -d --wait db
alembic upgrade head
python -m pytest -ra tests/integration/test_db.py
docker compose down
```

The schema and connectivity checks can run on an empty database. Tests requiring loaded documents skip there. SQLAlchemy, psycopg and Alembic provide persistence and migrations.

## Distribution boundaries

This checkout excludes institutional documents, personal records, fitted models, experiment outputs, private targets and historical database contents. The Mathematics 1 profile keeps its technical identifiers and format constraints. Its example exam dates, document names, evidence links and originality fingerprints are synthetic. They do not provide a training corpus or verify originality against an institution’s exams. Running a full historical forecast requires your own authorised data, annotations and matching profile. The demo does not perform that forecast. There is no automatic handwriting transcription.

See [contributing](CONTRIBUTING.md) for release adaptations and checks and [security](SECURITY.md) for handling private data. This project is licensed under the [GNU AGPLv3](LICENSE). Third-party notices remain applicable.


Copyright (c) 2026 Elie Erich Mengi.

PyMuPDF is used under the GNU AGPLv3. Third-party license obligations remain applicable.
