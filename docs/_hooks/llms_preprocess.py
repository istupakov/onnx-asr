# Zensical loads this standalone hook by file path.
# ruff: noqa: INP001
"""Prepare API parameter tables for Zensical's Markdown export."""

import re

_PARAMETER_HEADING = re.compile(
    r"(?P<cell><td>\s*)<h(?P<level>[1-6])"
    r"(?P<attrs>[^>]*\bdoc-heading-parameter\b[^>]*)>"
    r"(?P<body>.*?)</h(?P=level)>",
    re.DOTALL,
)


def preprocess(html: str, output: str) -> str:
    """Make parameter names inline in the Markdown export only."""
    if output != "reference/index.md":
        return html

    # GFM table cells cannot contain headings. Keep the parameter name and its markup.
    return _PARAMETER_HEADING.sub(r"\g<cell><span\g<attrs>>\g<body></span>", html)
