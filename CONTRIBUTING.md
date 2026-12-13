# Contributing

- Use [Issues](https://github.com/istupakov/onnx-asr/issues) for reproducible bugs and requests for features or model support. For bugs, include your `onnx-asr` version, steps to reproduce, and, if relevant, the model and ONNX Runtime execution provider.
- Use [Discussions](https://github.com/istupakov/onnx-asr/discussions) for usage questions (Q&A) and to share your models or benchmark results (Show and tell).
- Pull requests are welcome. Consider discussing the change in an issue before starting work. In your PR, explain what changed, why, and how you verified it.
- Include tests for major new features.
- Automated, bulk-submitted, or contribution-farming PRs may be closed without review.

Before opening a PR, consider running `uv: build` for formatting, lint, type checks, and packaging, and `uv: pytest CPU` for tests. Both are available via **Tasks: Run Task** in VS Code (see [workspace tasks](.vscode/tasks.json)).

Only maintainers update project configuration, development tooling, and CI. If you have a suggestion in these areas, please open an issue rather than a PR.

Report vulnerabilities privately as described in the [security policy](SECURITY.md).
