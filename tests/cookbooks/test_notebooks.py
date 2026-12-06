"""The cookbooks are shipped already run: every notebook has real outputs and nothing a reader should not see."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

COOKBOOKS = Path(__file__).resolve().parents[2] / "cookbooks"
NOTEBOOKS = sorted(COOKBOOKS.glob("*.ipynb"))
PRIVATE = re.compile(r"(?i:/users/)|/home/|/private/|/tmp/|hf_[A-Za-z0-9]{20,}|Traceback \(most recent")


def cells(path: Path) -> list[dict]:
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    return notebook["cells"]


def text_of(cell: dict) -> str:
    parts = ["".join(cell["source"])]
    for output in cell.get("outputs", []):
        parts.append("".join(output.get("text", [])))
        for kind, value in output.get("data", {}).items():
            if kind.startswith("text/"):
                parts.append("".join(value))
    return "\n".join(parts)


def test_there_are_cookbooks() -> None:
    assert len(NOTEBOOKS) >= 7


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_opens_with_the_badges_and_a_title(path: Path) -> None:
    first = cells(path)[0]
    source = "".join(first["source"])
    assert first["cell_type"] == "markdown"
    assert source.count("/brand/badges/") == 6
    assert re.search(r"^# \S", source, re.M), "the first cell has no title"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_was_run_and_shows_figures(path: Path) -> None:
    code = [c for c in cells(path) if c["cell_type"] == "code"]
    outputs = [o for c in code for o in c.get("outputs", [])]
    assert all(c.get("execution_count") for c in code), "a code cell was not run"
    assert not [o for o in outputs if o["output_type"] == "error"], "a cell ended in an error"
    assert not [o for o in outputs if o.get("name") == "stderr"], "a cell wrote warnings"
    assert sum("image/png" in o.get("data", {}) for o in outputs) >= 2
    assert path.stat().st_size < 1_500_000


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_shows_nothing_private(path: Path) -> None:
    for number, cell in enumerate(cells(path)):
        found = PRIVATE.search(text_of(cell))
        assert not found, f"cell {number}: {found.group(0)!r}"


def test_readme_lists_every_notebook() -> None:
    readme = (COOKBOOKS / "README.md").read_text()
    for path in NOTEBOOKS:
        assert f"]({path.name})" in readme, path.name


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_links_between_notebooks_resolve(path: Path) -> None:
    for cell in cells(path):
        if cell["cell_type"] == "markdown":
            for target in re.findall(r"\]\((\d\d_[a-z_]+\.ipynb)\)", "".join(cell["source"])):
                assert (COOKBOOKS / target).is_file(), f"{path.name} links to {target}"
