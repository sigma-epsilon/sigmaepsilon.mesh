"""
Comparison of meshes, field by field, spec by spec, frame by frame and config by
config, for the round trips of the description and of the file formats.
"""

import numpy as np

from sigmaepsilon.mesh import PolyData


def _assert_same_fields(a, b, where: str) -> None:
    sa, sb = a._store, b._store
    assert len(a) == len(b), where
    keys = [k for k in sa.keys() if sa.spec(k[1], k[0]).persist and k != (True, "id")]
    assert sorted(keys) == sorted(sb.keys()), where
    for core, name in keys:
        assert sa.spec(name, core) == sb.spec(name, core), (where, name)
        assert sa.is_uniform(name, core) == sb.is_uniform(name, core), (where, name)
        va = sa.read(name, core, resolve=False)
        vb = sb.read(name, core, resolve=False)
        assert va.dtype == vb.dtype, (where, name)
        assert np.array_equal(va, vb), (where, name)
    oa, ob = a.__dict__.get("_opaque_", {}), b.__dict__.get("_opaque_", {})
    assert sorted(oa) == sorted(ob), where
    for name in oa:
        assert oa[name]["spec"] == ob[name]["spec"], (where, name)
        assert np.array_equal(oa[name]["value"], ob[name]["value"]), (where, name)


def _assert_same_frame(a, b, where: str) -> None:
    if a is None or b is None:
        assert a is b, where
        return
    assert type(a) is type(b), where
    assert np.array_equal(a.axes, b.axes), where
    assert getattr(a, "_name", None) == getattr(b, "_name", None), where
    oa, ob = getattr(a, "_origo", None), getattr(b, "_origo", None)
    assert (oa is None) == (ob is None), where
    if oa is not None:
        assert np.array_equal(oa, ob), where


def assert_same_mesh(a: PolyData, b: PolyData) -> None:
    """Asserts that two meshes hold the same blocks, data and configuration."""
    blocks_a = list(a.blocks(inclusive=True, deep=True))
    blocks_b = list(b.blocks(inclusive=True, deep=True))
    depth_a, depth_b = len(a.address), len(b.address)
    assert [x.address[depth_a:] for x in blocks_a] == [
        x.address[depth_b:] for x in blocks_b
    ]
    for x, y in zip(blocks_a, blocks_b):
        where = str(x.address)
        assert type(x) is type(y), where
        assert x.config == y.config, where
        assert x.config.local_values() == y.config.local_values(), where
        assert (x.pointdata is None) == (y.pointdata is None), where
        if x.pointdata is not None:
            assert type(x.pointdata) is type(y.pointdata), where
            _assert_same_fields(x.pointdata, y.pointdata, where)
            _assert_same_frame(x.pointdata._frame, y.pointdata._frame, where)
        assert (x.celldata is None) == (y.celldata is None), where
        if x.celldata is not None:
            cx, cy = x.celldata, y.celldata
            assert type(cx) is type(cy), where
            _assert_same_fields(cx, cy, where)
            fx, fy = cx._frames_, cy._frames_
            assert (fx is None) == (fy is None), where
            if fx is not None:
                assert fx.form == fy.form, where
                assert np.array_equal(fx.axes, fy.axes), where
                if fx.index is not None:
                    assert np.array_equal(fx.index, fy.index), where
            # the cells refer to the same points
            assert np.array_equal(cx.source_coords(), cy.source_coords()), where
