# Contributing

## Development setup

Use Python 3.11, 3.12, or 3.13. Create and activate a virtual environment, then
install the package and development tools:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
pre-commit install
```

Run local checks before opening a pull request:

```powershell
ruff check .
ruff format --check .
python -m pytest
bandit -c pyproject.toml -r src
pip-audit
pre-commit run --all-files
```

## Branching and pull requests

Use short-lived branches from `main`, named with a type prefix such as
`feature/`, `fix/`, `docs/`, `chore/`, `security/`, or `hotfix/`, followed by a
concise kebab-case description. Open pull requests against `main` and follow
the repository's review and required-check rules. See the
[GitHub branching strategy](./docs/architecture/branching-strategy.md) for
branch examples, release tags, and recommended repository settings.

Write commit subjects in conventional-commit style —
`<type>(<scope>): <imperative summary>` (for example
`feat(M12#3): declarative template handlers + compile_agent compiler`,
`fix(R1): derive __version__ from distribution metadata`, or
`ci(R2): run live pgvector integration test in CI`): use a type from
`feat`, `fix`, `docs`, `ci`, `chore`, `security`, `refactor`, or `test`,
keep the subject imperative and concise, and put the rationale in the
commit/PR body. The convention is followed by example and review, not
by tooling enforcement (Appendix C R10).

Add focused tests for behavior changes. Integration tests that require Pinecone
or a model server must be explicitly marked and must not run in the default
credential-free CI workflow.

## Change and security expectations

- Keep task workflows registered, typed, bounded, and independently testable.
- Do not add credentials, private corpora, model files, or generated artifacts.
- Update the architecture documentation when a boundary or operational contract
  changes.
- Keep pull requests narrow; document migration, data-retention, and rollback
  behavior where relevant.
- Releases are published from protected `vX.Y.Z` tags only after CI checks pass.

Repository administrators should require pull requests, CODEOWNERS review, the
CI matrix, Security, and CodeQL checks on the default branch. Block force pushes
and branch deletion, enable Dependabot security updates, and restrict creation
of `v*` release tags to maintainers. These repository-level rules cannot be
enforced by workflow files alone.
