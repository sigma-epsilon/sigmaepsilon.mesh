"""
The file formats: chosen by suffix, a full round trip each, and the checks of a file
before it is read.
"""

import json
import zipfile

import numpy as np
import pytest

from sigmaepsilon.mesh import LineData, PolyData
from sigmaepsilon.mesh.io import backends
from sigmaepsilon.mesh.io.backends import (
    StorageBackend,
    backend_for,
    register_backend,
    suffixes,
)
from sigmaepsilon.mesh.io.backends.hdf5 import Hdf5Backend
from sigmaepsilon.mesh.io.backends.npz import DESCRIPTION

from .compare import assert_same_mesh
from .meshes import EXAMPLES, line_mesh, nested_mesh

h5py = pytest.importorskip("h5py")

SUFFIXES = [".npz", ".h5", ".hdf5"]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_round_trip(tmp_path, name, suffix):
    mesh = EXAMPLES[name]()
    path = tmp_path / f"model{suffix}"
    mesh.save(path)
    assert_same_mesh(mesh, PolyData.load(path))
    assert [p.name for p in tmp_path.iterdir()] == [path.name]  # no temporary file


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_the_classes_asked_for(tmp_path, suffix):
    path = tmp_path / f"model{suffix}"
    line_mesh().save(path)
    assert type(PolyData.load(path)) is LineData
    nested_mesh().save(path)  # replaces the file
    with pytest.raises(TypeError, match="not a LineData"):
        LineData.load(path)
    assert type(PolyData.load(path, resolve="base")) is PolyData


def test_the_functions_of_the_module(tmp_path):
    path = tmp_path / "model.npz"
    backends.save(line_mesh(), path)
    assert type(backends.load(path)) is LineData
    assert type(backends.load(path, PolyData, resolve="base")) is LineData


def test_suffixes_are_compared_case_insensitively(tmp_path):
    path = tmp_path / "model.NPZ"
    line_mesh().save(path)
    assert backend_for(path).name == "npz"
    assert type(PolyData.load(str(path))) is LineData
    assert backend_for("a.HDF5").name == "hdf5"


def test_a_name_without_a_known_suffix_raises(tmp_path):
    with pytest.raises(ValueError, match="has no suffix"):
        line_mesh().save(tmp_path / "model")
    with pytest.raises(ValueError, match="No format is registered for the suffix '.vtk'"):
        PolyData.load(tmp_path / "model.vtk")
    assert not list(tmp_path.iterdir())


class TestRegistration:
    class Fake(StorageBackend):
        name = "fake"
        suffixes = (".npz",)

        def write(self, path, d, **options):  # pragma: no cover
            pass

        def read(self, path, build):  # pragma: no cover
            pass

    def test_a_suffix_belongs_to_one_format(self):
        with pytest.raises(ValueError, match="belongs to the format 'npz'"):
            register_backend(self.Fake())

    @pytest.mark.parametrize("suffix", ["npz2", ".Fake"])
    def test_suffixes_start_with_a_dot_in_lower_case(self, suffix, monkeypatch):
        monkeypatch.setattr(self.Fake, "suffixes", (suffix,))
        with pytest.raises(ValueError, match="must start with a dot"):
            register_backend(self.Fake())

    def test_registering_the_same_format_again(self, monkeypatch):
        monkeypatch.setattr(backends, "_backends", dict(backends._backends))
        npz = backend_for("a.npz")
        assert register_backend(npz) is npz
        assert suffixes() == [".h5", ".hdf5", ".npz"]
        assert sorted(backends.backends()) == ["hdf5", "npz"]


def test_a_missing_dependency_names_the_extra(tmp_path, monkeypatch):
    monkeypatch.setattr(Hdf5Backend, "available", False)
    with pytest.raises(ImportError, match=r"sigmaepsilon.mesh\[hdf5\]"):
        line_mesh().save(tmp_path / "model.h5")
    with pytest.raises(ImportError, match="needs h5py"):
        PolyData.load(tmp_path / "model.h5")


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_missing_file(tmp_path, suffix):
    with pytest.raises(FileNotFoundError):
        PolyData.load(tmp_path / f"missing{suffix}")


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_file_of_another_kind(tmp_path, suffix):
    path = tmp_path / f"other{suffix}"
    path.write_bytes(b"not a mesh")
    with pytest.raises(ValueError, match="is not a sigmaepsilon.mesh file"):
        PolyData.load(path)


class TestNpz:
    def test_an_archive_without_a_description(self, tmp_path):
        path = tmp_path / "other.npz"
        np.savez(path, x=np.zeros(3))
        with pytest.raises(ValueError, match="it has no description"):
            PolyData.load(path)

    def test_a_single_array(self, tmp_path):
        path = tmp_path / "other.npz"
        with open(path, "wb") as file:
            np.save(file, np.zeros(3))
        with pytest.raises(ValueError, match="not a NumPy archive"):
            PolyData.load(path)

    def test_the_format_marker_is_checked_first(self, tmp_path):
        path = tmp_path / "other.npz"
        description = json.dumps({"blocks": []}).encode()
        np.savez(path, **{DESCRIPTION: np.frombuffer(description, dtype=np.uint8)})
        with pytest.raises(ValueError, match="no format marker"):
            PolyData.load(path)

    def test_a_description_that_isnt_json(self, tmp_path):
        path = tmp_path / "other.npz"
        np.savez(path, **{DESCRIPTION: np.frombuffer(b"\xff{", dtype=np.uint8)})
        with pytest.raises(ValueError, match="is not a sigmaepsilon.mesh file"):
            PolyData.load(path)

    def test_one_member_per_array(self, tmp_path):
        path = tmp_path / "model.npz"
        mesh = nested_mesh()
        mesh.save(path)
        with zipfile.ZipFile(path) as archive:
            names = {n.removesuffix(".npy") for n in archive.namelist()}
        assert names == {DESCRIPTION, *mesh.to_dict()["arrays"]}

    def test_compression(self, tmp_path):
        mesh = nested_mesh()
        mesh.save(tmp_path / "plain.npz")
        mesh.save(tmp_path / "small.npz", compress=True)
        assert (tmp_path / "small.npz").stat().st_size < (
            tmp_path / "plain.npz"
        ).stat().st_size
        assert_same_mesh(mesh, PolyData.load(tmp_path / "small.npz"))

    def test_a_failed_write_leaves_no_file(self, tmp_path, monkeypatch):
        def fail(*args, **kwargs):
            raise RuntimeError("disk full")

        monkeypatch.setattr(np, "savez", fail)
        with pytest.raises(RuntimeError, match="disk full"):
            nested_mesh().save(tmp_path / "model.npz")
        assert not list(tmp_path.iterdir())

    def test_an_array_that_is_missing(self, tmp_path):
        path = tmp_path / "model.npz"
        mesh = nested_mesh()
        d = mesh.to_dict()
        d["arrays"].pop("blocks/0/point/core/x")
        backend_for(path).write(path, d)
        with pytest.raises(ValueError, match="'blocks/0/point/core/x' is missing"):
            PolyData.load(path)


class TestHdf5:
    def test_layout(self, tmp_path):
        path = tmp_path / "model.h5"
        mesh = nested_mesh()
        mesh.save(path)
        with h5py.File(path, "r") as file:
            assert file.attrs["format"] == "sigmaepsilon.mesh"
            description = json.loads(file.attrs["description"])
            assert description["blocks"][2]["path"] == ["Solids", "Part1"]
            x = file["blocks/0/point/core/x"]
            assert x.chunks[1:] == x.shape[1:]
            assert x.compression == "gzip"
            force = file["blocks/4/cell/data/force"]  # uniform, a single value
            assert force.shape == () and force.chunks is None

    def test_no_compression(self, tmp_path):
        path = tmp_path / "model.h5"
        nested_mesh().save(path, compression=None)
        with h5py.File(path, "r") as file:
            assert file["blocks/0/point/core/x"].compression is None

    def test_chunks_along_the_item_axis(self, monkeypatch, tmp_path):
        from sigmaepsilon.mesh.io.backends import hdf5

        monkeypatch.setattr(hdf5, "CHUNK_BYTES", 48)  # two points of 3 floats
        path = tmp_path / "model.h5"
        mesh = nested_mesh()
        mesh.save(path)
        with h5py.File(path, "r") as file:
            assert file["blocks/0/point/core/x"].chunks == (2, 3)
        assert_same_mesh(mesh, PolyData.load(path))

    def test_a_file_without_the_format_marker(self, tmp_path):
        path = tmp_path / "other.h5"
        with h5py.File(path, "w") as file:
            file["x"] = np.zeros(3)
        with pytest.raises(ValueError, match="no format marker"):
            PolyData.load(path)

    def test_a_file_without_a_description(self, tmp_path):
        path = tmp_path / "other.h5"
        with h5py.File(path, "w") as file:
            file.attrs["format"] = "sigmaepsilon.mesh"
            file.attrs["format_version"] = 1
        with pytest.raises(ValueError, match="it has no description"):
            PolyData.load(path)

    def test_an_array_that_is_missing(self, tmp_path):
        path = tmp_path / "model.h5"
        nested_mesh().save(path)
        with h5py.File(path, "a") as file:
            del file["blocks/0/point/core/x"]
        with pytest.raises(ValueError, match="'blocks/0/point/core/x' is missing"):
            PolyData.load(path)

    def test_a_failed_write_leaves_no_file(self, tmp_path):
        mesh = PolyData()
        mesh.config.meta["tool"] = {"a": 1}
        d = mesh.to_dict()
        d["arrays"]["bad"] = np.array([object()], dtype=object)
        with pytest.raises(TypeError):
            backend_for("model.h5").write(tmp_path / "model.h5", d)
        assert not list(tmp_path.iterdir())
