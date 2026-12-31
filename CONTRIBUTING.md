# Contributing

Start with the editable installation and synthetic demo in the README. Keep changes small and use invented inputs. Preserve unknown labels, temporal cutoffs, split definitions and the distinction between an authentic exam and a practice document. Never commit private regression outputs.

## Local safeguards

Review the hooks and Python tools before enabling them. Verify your existing Git name and email locally. Use only a human identity that you have confirmed for publication. In Git Bash or a POSIX shell, run the following from the repository root.

```sh
git config --local pye.name "$(git config --get user.name)"
git config --local pye.email "$(git config --get user.email)"
git config --local pye.python "$(python -c 'import sys; print(sys.executable)')"
git config --local core.hooksPath .githooks
python tools/check_hooks.py
```

Git does not enable checkout hooks automatically. The local release policy pins both author and committer to the confirmed maintainer identity. It blocks attribution trailers and checks the entire ancestry of outgoing commits. Only direct commit references are accepted. Coordinate any external contribution with the maintainer before integrating history. Preserve third-party notices. Do not bypass these checks.

## Before submitting

1. Run the synthetic tests and review skips. Use only the disposable database described in the README for database checks.
2. Stage explicit paths, inspect the diff locally and run `python tools/scan.py`. The scanner reads the index. Extend its allowed paths deliberately when introducing a file type.
3. Run `gitleaks dir --redact .` in a clean release tree. Review any finding privately. Run `python -m pip_audit --local --skip-editable` after installing pip-audit in the test environment.
4. Explain data provenance, changed assumptions and regression coverage. Avoid posting raw failure logs containing paths or extracted content.

## Public profile adaptations

The Mathematics 1 examples use six fictional exam records. The course and module keys remain stable for compatibility. Dates, document names, task references, lecture mappings, descriptive styles and method evidence are example inputs. The page numbers do not refer to published PDFs. The examples exercise the distinction between reported scope and documentary proof. No source was consulted to confirm those simulated events.

The four practice prompts for nonregularity, automaton construction, modular powers and statement evaluation have independent wording. The generator still applies the same mathematical checks, scoring rules and layout constraints. Different evidence and example seeds can produce different tasks. The originality registry checks only a small, reproducible set of invented parameters listed in its comments. Supply an authorised registry for actual overlap checks.

Keep shared methods consistent across registry versions. When a target example changes, archive its LF-normalised bytes under the matching eight-character SHA-256 prefix. Run the synthetic tests before distributing the profile.

- The database loader starts with an empty list of personal teaching assignments. Target examples omit names and use a placeholder record. Two sanitised snapshots replace private target history. The legacy hash in the feature loader and its trackability fixture refer to the public snapshot.
- Instructor-format evidence is represented by example entries. A generic German proof label replaces private phrasing in the registry, reports and matching UTF-8 test fixtures. Development-session references were removed from comments and docstrings. The statistical and generator algorithms are unchanged.
- The final-examination profile uses invented exam dates, unit titles, publication dates and a placeholder evaluation run. The examiner is unset. Era names such as `current_a` and `legacy_a` and the fold names in the protocols are placeholders for your own corpus. The heading map for exercise sheets contains generic subject terms.
- Prompts of the final-examination task forms that were close to source material have independent wording. Parameters, solutions, scoring and checks are unchanged.
- Theoretical and Technical Computer Science 1 are included as code only. Their course entries, corpora, labels, scopes, models and generated papers stay in the private store. The tests use a synthetic course.
- Development notes and decision records stay in the private repository. Evaluation protocols omit remarks about the private corpora. Their parameters and selection rules are unchanged.
- The private inventory and nine corpus-dependent integration modules remain outside this distribution. Existing unit and database tests are retained. The demo adds a separate synthetic integration test. Some legacy commands require a matching inventory, source documents, annotations, frozen results or an external renderer.
- The Compose project, service settings and storage are isolated from persistent installations. The repository adds release checks and documentation. No private Git objects or forecasts are needed for the demo.

The project is licensed under the GNU AGPLv3. Do not assume permission to redistribute materials.
