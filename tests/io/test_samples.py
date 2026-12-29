"""
The sample files of every past schema version of `sigmaepsilon.mesh` load, with the
migrations of today, as the mesh they were written from. The files are written by
``tests/data/make_samples.py``.
"""

import importlib.util
from pathlib import Path

import pytest

import sigmaepsilon.mesh
from sigmaepsilon.mesh import PolyData

from .compare import assert_same_mesh

DATA = Path(__file__).parents[1] / "data"
SAMPLES = sorted(DATA.glob("mesh_schema_v*.*"))


def _make_samples():
    spec = importlib.util.spec_from_file_location("make_samples", DATA / "make_samples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_there_are_samples_of_the_installed_version():
    version = sigmaepsilon.mesh.__schema_version__
    names = {path.name for path in SAMPLES}
    assert {f"mesh_schema_v{version}.npz", f"mesh_schema_v{version}.h5"} <= names


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_a_sample_loads(path):
    if path.suffix == ".h5":
        pytest.importorskip("h5py")
    assert_same_mesh(_make_samples().sample_mesh(), PolyData.load(path))


def test_samples_are_never_written_again():
    with pytest.raises(FileExistsError, match="never rewritten"):
        _make_samples().main()
