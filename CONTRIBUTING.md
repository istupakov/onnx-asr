# Contributing

[![uv](https://img.shields.io/badge/uv-package%20manager-blue?logo=uv)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/badge/Ruff-lint%20%26%20format-blue?logo=ruff)](https://github.com/astral-sh/ruff)
[![mypy](https://img.shields.io/badge/mypy-strict-blue)](https://mypy-lang.org/)
[![pytest](https://img.shields.io/badge/pytest-tests-blue?logo=pytest)](https://docs.pytest.org/)

- Use [Issues](https://github.com/istupakov/onnx-asr/issues) for reproducible bugs and requests for features or model support. For bugs, include your `onnx-asr` version, steps to reproduce, and, if relevant, the model and ONNX Runtime execution provider.
- Use [Discussions](https://github.com/istupakov/onnx-asr/discussions) for usage questions (Q&A) and to share your models or benchmark results (Show and tell).
- Pull requests are welcome. Consider discussing the change in an issue before starting work. In your PR, explain what changed, why, and how you verified it.
- Include tests for major new features.
- Automated, bulk-submitted, or contribution-farming PRs may be closed without review.

Before opening a pull request, Ruff lint and formatting checks, mypy, and the onnx-asr tests must pass. Run these commands from the repository root:

```sh
uv run --extra cpu ruff check
uv run --extra cpu ruff format --check
uv run --extra cpu mypy .
uv run --extra cpu pytest tests/onnx_asr
```

In VS Code, `uv: build` formats the code, clears notebook outputs, runs lint and type checks, and builds the package. The optional `uv: pytest CPU` task runs the full test suite with coverage. Both are available via **Tasks: Run Task** (see [workspace tasks](.vscode/tasks.json)).

Only maintainers update project configuration, development tooling, and CI. If you have a suggestion in these areas, please open an issue rather than a PR.

Report vulnerabilities privately as described in the [security policy](SECURITY.md).
