"""
Runs the Python examples of the migration guide, ``docs/source/migration.rst``, so
that every example works with the installed version.
"""

import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np

GUIDE = Path(__file__).parents[1] / "docs" / "source" / "migration.rst"

RUNNER = """
import sys, traceback, types
from pathlib import Path

import numpy as np

failed = []
for i, code in enumerate(Path(sys.argv[1]).read_text().split("\\n#<block>\\n")):
    # every block is the main module of a script of its own
    module = types.ModuleType("__main__")
    sys.modules["__main__"] = module
    try:
        exec(compile(code, f"<block {i}>", "exec"), module.__dict__)
    except Exception:
        failed.append(i)
        traceback.print_exc()
sys.exit(1 if failed else 0)
"""


def python_blocks(text: str) -> list[str]:
    """The bodies of the ``code-block:: python`` directives of a reST text."""
    blocks = []
    pattern = re.compile(r"^\.\. code-block:: python\n\n((?:[ \t]+.*\n|\n)+)", re.M)
    for match in pattern.finditer(text):
        blocks.append(textwrap.dedent(match.group(1)))
    return blocks


def test_the_guide_has_examples():
    assert len(python_blocks(GUIDE.read_text())) >= 5


def test_the_examples_run(tmp_path: Path):
    blocks = python_blocks(GUIDE.read_text())
    script = tmp_path / "blocks.py"
    script.write_text("\n#<block>\n".join(blocks))
    runner = tmp_path / "runner.py"
    runner.write_text(RUNNER)
    # each example in a namespace of its own, in a process of its own, so that the
    # classes they define don't meet the labels of the other tests
    result = subprocess.run(
        [sys.executable, str(runner), str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_the_results_of_the_subtree_example():
    # the values given in the comments of the example of "Methods on a subtree"
    (code,) = [b for b in python_blocks(GUIDE.read_text()) if "mesh.volume()" in b]
    namespace: dict = {}
    exec(code, namespace)
    mesh = namespace["mesh"]
    assert mesh.id.tolist() == [0, 1, 2, 3]
    assert list(mesh.celltypes()) == ["H8", "H8", "L2", "L2"]
    lengths = mesh.lengths()
    assert np.isnan(lengths[:2]).all() and np.allclose(lengths[2:], 1.0)
    assert np.isclose(mesh.volume(), 2.02)
    assert [len(row) for row in mesh.cells_coords()] == [8, 8, 2, 2]
