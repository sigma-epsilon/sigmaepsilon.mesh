"""
The notebooks of the documentation run without errors (#184).

They are slow, so they are left out by default. Run them with

    uv run pytest tests/test_docs_notebooks.py -m notebooks -n 4

On CI, a notebook is run again once if it loses the connection to the virtual
display (`RenderWindowUnavailable`), see `.circleci/config.yml`.

A notebook that imports a package that isn't installed is skipped.
"""

import ast
import importlib.util
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

DOCS = Path(__file__).parents[1] / "docs" / "source"
NOTEBOOKS = sorted(
    p for p in DOCS.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts
)


def _missing_imports(nb: nbformat.NotebookNode) -> list[str]:
    names = set()
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        source = "\n".join(
            line for line in cell.source.splitlines() if not line.startswith(("%", "!"))
        )
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names.add(node.module.split(".")[0])
    return sorted(n for n in names if importlib.util.find_spec(n) is None)


@pytest.mark.notebooks
@pytest.mark.parametrize(
    "path", NOTEBOOKS, ids=[str(p.relative_to(DOCS)) for p in NOTEBOOKS]
)
def test_notebook_runs(path: Path):
    nb = nbformat.read(path, as_version=4)
    missing = _missing_imports(nb)
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")
    client = NotebookClient(
        nb, timeout=600, resources={"metadata": {"path": str(path.parent)}}
    )
    client.execute()
