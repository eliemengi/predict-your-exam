# Predict Your Exam

Predict Your Exam is a local Python backend for studying how topics recur in exams and building checked practice papers. It keeps two questions separate. How often did a topic appear in earlier exams? How much emphasis does it receive in the material available today?

Three course modules are implemented: Mathematics 1, Theoretical Computer Science 1 and Technical Computer Science 1. They share one backend for materials, teaching scope, evaluation and models. The repository contains the code and invented examples. It contains no exam papers, no fitted models and no evaluation results.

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
python -m pytest -q tests/unit/test_coursemodel.py tests/unit/test_digital_families.py
python -m pytest -ra tests/unit tests/integration/test_demo.py
```

Use an editable installation. The CLI resolves configuration relative to the source checkout. Keep Git metadata available for provenance checks. Full PDF layout tests require a local Tectonic executable and cached TeX resources. Check the skip summary when comparing environments.

## The three modules

| Module | What the code provides | What you must supply |
| --- | --- | --- |
| Mathematics 1 | Midterm and final examination pipelines, a versioned teaching scope and 43 task forms for the final. Results are recomputed by a second method. Proof and explanation texts are templates. | Your own exams, labels and exercise sheets |
| Theoretical Computer Science 1 | 31 task families: automata, grammars, pushdown automata, regular and context-free languages, relations and logic. 21 have an exact independent checker, 2 are checked up to a fixed word length and 8 use proof templates with certified conditions. | A private course store with segmented past papers |
| Technical Computer Science 1 | 41 task families: number formats, Boolean algebra, Karnaugh maps, circuits, flip-flops, counters, state machines and a small processor. An independent checker reads the printed task and drawing in every family. | A private course store with segmented past papers |

Mathematics 1 is registered in [config/courses](config/courses). The two computer science modules have no entry in this checkout, because their course data are private. You attach a course by creating `data/courses/<course_id>/`, which Git ignores. It holds the course entry, the teaching scope, the corpus and the settings, including the task-family registry (`extended` or `digital`). [corpus.py](src/exampredict/coursemodel/corpus.py) describes the corpus format, and the [synthetic course](tests/unit/coursemodel_synth.py) in the tests is a complete example.

```sh
exampredict backend courses
exampredict backend show math1_hka
exampredict final scope --mode covered
# With your own course store:
exampredict backend evaluate <course_id>
exampredict backend train <course_id>
exampredict course-exam self-test <course_id>
```

A practice paper is built only for a label and seed declared in advance and from a committed checkout. Predicting a target exam needs a separate authorisation in its configuration.

## Architecture

| Layer | Responsibility | Implementation |
| --- | --- | --- |
| Intake | Inventory files, check archives, hash inputs, extract PDF text and segment tasks | [ingest](src/exampredict/ingest), [extract](src/exampredict/extract), [segment](src/exampredict/segment) |
| Annotation | Combine weighted rules with character n-gram TF-IDF from other exams, flag conflicts for review | [autoannotate](src/exampredict/autoannotate) |
| Data engineering | Construct topic rows using only observations before the cutoff, track labels and dataset snapshots | [features](src/exampredict/features), [db](src/exampredict/db) |
| Statistical analysis | Compare occurrence estimates, point allocations and rankings | [baselines](src/exampredict/baselines), [ml](src/exampredict/ml), [evaluation](src/exampredict/evaluation) |
| Forecasts | Record scenarios, input versions and result checksums | [predict.py](src/exampredict/predict.py), [prospective.py](src/exampredict/prospective.py) |
| Course workspaces | Track sources, revisions, reviews, topic coverage and available evidence per course | [course](src/exampredict/course) |
| Shared backend | Register courses and materials, store versioned scopes, runs and models behind one interface | [backend](src/exampredict/backend) |
| Course models | Evaluate and fit models on segmented past papers of any course, plan and build practice papers | [coursemodel](src/exampredict/coursemodel) |
| Final examination | Corpus, topic signals, evaluation and scope for the Mathematics 1 final | [finalexam](src/exampredict/finalexam), [studyscope.py](src/exampredict/studyscope.py) |
| Practice generation | Plan topic budgets, select task families, validate solutions and render papers | [generator](src/exampredict/generator), [capabilities](src/exampredict/capabilities) |

The Mathematics 1 CLI uses a specialised profile and PostgreSQL for persisted records. The course CLI uses a file workspace. Both reuse PDF processing. The shared backend stores its records as append-only files. Migration 0005 adds matching tables, and `exampredict db-import <course_id>` copies a course into them. The course engine can describe relative emphasis without authenticated past exams. Its historical practice-paper view remains descriptive. It has no automatic sparse versus rich history model selection.

## Modelling decisions

### Midterm profile

The Mathematics 1 profile uses a beta-binomial estimate for topic occurrence and mean unconditional point shares for allocation. Missing annotations are kept distinct from known absences. A historical ranking can be compared with rankings augmented by curriculum evidence and deduplicated notes. [Fusion weights](config/prediction/fusion_v1.yaml) are engineering assumptions. The resulting relevance score is not a calibrated probability.

The comparison models are logistic regression, a shallow decision tree, empirical Bayes and a constrained non-negative blend of share estimates. NumPy, pandas, SciPy and scikit-learn support the numerical pipeline. Each chronological fold reconstructs features from eligible training exams and fits preprocessing there. When the data cannot support a fit, the model records a fallback.

Rolling-origin evaluation compares methods on the same held-out exams. Precision and recall at K measure topic selection, coverage measures captured points, NDCG measures ranking and Brier score evaluates occurrence estimates. The [final evaluation](src/exampredict/evaluation/final.py) also checks sensitivity to semesters and uncertain labels. Exploratory results remain provisional.

### Final examination and course models

The newer pipelines estimate two things from past papers: the share of points per topic and whether a topic occurs. The course models also evaluate task families. Four kinds of method compete on the same chronological folds.

- **Baselines** are uniform shares, plain means, recency-weighted means and occurrence rates.
- **Statistical models** are empirical Bayes estimates, priors from older examiners and models of how tasks are reused after several terms.
- **Machine learning models** are logistic regression, a shallow decision tree, a constrained blend of share estimates and a stacked model that learns the weights of simple estimates.
- **Curriculum evidence** adds the topic mix of exercise sheets dated before the exam.

A [protocol file](config/evaluation/course_backtest_v3.yaml) fixes candidates, hyperparameters, folds and the selection rule. The default is a simple mean. A challenger replaces it only if it is better by a fixed margin, wins enough folds and is not worse on older papers. A method that cannot be tested on older papers must win more folds. The latest paper is a temporal test. It is reported and never used for a choice.

### What the models cannot do

- A course usually offers only a few papers by its current examiner. Differences between methods are uncertain, and intervals over folds only describe spread. They are not significance tests.
- With so little data a simple mean can match or beat the learned models. The selection rule therefore keeps the simple method unless the evidence is clear. Using machine learning here is not a claim of better accuracy.
- Topic labels start as proposals. Results stay provisional until a person verifies the labels.
- The output describes past papers. Occurrence values are smoothed frequencies, not calibrated probabilities, and a practice paper is not a forecast of the next exam.
- This repository publishes no accuracy figures, because the data behind them are private and cannot be reproduced here.

## Practice papers

A blueprint constrains scope, points and task selection. Mathematics generators use symbolic checks with SymPy. The computer science task families are grouped in two registries, [extended](src/exampredict/capabilities/extended.py) and [digital](src/exampredict/capabilities/digital). The course workflow checks the frozen Git revision before generating a paper. LaTeX and Tectonic provide typesetting. PyMuPDF supports extraction and simplified rendering in the original mathematics generator. Each paper shows how its tasks were checked. A bounded check is not a proof of language equality, and a proof template is not a verified proof. Automated checks cannot certify pedagogical quality.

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

This checkout excludes institutional documents, personal records, fitted models, experiment outputs, private targets and historical database contents. The Mathematics 1 profile keeps its technical identifiers and format constraints. Its example exam dates, teaching units, document names, evidence links and originality fingerprints are synthetic. They do not provide a training corpus or verify originality against an institution’s exams. Running a full historical forecast requires your own authorised data, annotations and matching profile. The demo does not perform that forecast. There is no automatic handwriting transcription. An optional OCR draft for printed scans uses the Windows text recognition and needs human review.

See [contributing](CONTRIBUTING.md) for release adaptations and checks and [security](SECURITY.md) for handling private data. This project is licensed under the [GNU AGPLv3](LICENSE). Third-party notices remain applicable.


Copyright (c) 2026 Elie Erich Mengi.

PyMuPDF is used under the GNU AGPLv3. Third-party license obligations remain applicable.
