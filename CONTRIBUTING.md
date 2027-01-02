# Contributing

Thank you for contributing to Ovid Core.
The [code of conduct](CODE_OF_CONDUCT.md) applies to all project spaces.

## Before you start

Search existing issues before you create an issue.
Open an issue before you make a large change or add a public contract.
Report a vulnerability as the [security policy](SECURITY.md) describes, not in a public issue.
Keep each pull request focused on one change.

Read [AGENTS.md](AGENTS.md) before you write code.
It contains the architecture, the code rules and the rules for the plugin API.

## Development setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
uv installs Python 3.14 and all dependencies.

```bash
git clone https://github.com/EzyGang/ovid-core.git
cd ovid-core
uv sync
```

## Make a change

Create a branch from `main`.
Follow the existing code and test patterns.
Keep provider runtime types inside the adapters, and keep application policy in the application.
Update the pages in `docs/content` when public behavior changes.

### Tests

Add a test for each new behavior and each corrected defect.
Test the behavior that a user of the library can see.
The tests must keep 100% branch coverage.
Do not weaken a check, a threshold or an assertion to make a change pass.

Run one test file while you work:

```bash
uv run pytest --no-cov src/tests/<domain>/<test file>
```

### Public API

Each name that an application can import from `ovid_core` is public, unless its name or its module starts with an underscore.
Describe each change of a public name, signature or stored format in the pull request.
The plugin API v1 accepts only compatible changes.
The [plugin page](docs/content/api/plugins.md) lists its names and rules.

## Validate the change

Format the code:

```bash
uv run task ruff
```

Run all completion checks:

```bash
uv run task checks
uv run task tests
uv run task docs-build
uv build
```

`uv run task checks` runs Ruff, ty, Vulture and [Aposlop](https://github.com/EzyGang/aposlop).

## Open a pull request

Explain the problem, the solution and the validation results.
Link the related issue when one exists.

A pull request requires the configured checks and one approval.
The branch must be up to date with `main`.
The author must resolve all review conversations.
