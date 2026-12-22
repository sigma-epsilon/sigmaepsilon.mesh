"""
Section 2.3 of the data model proposal: attribute access falls through to
Awkward, and assigning an undeclared attribute doesn't store data.

P3.4 makes both warn with `FutureWarning`, and P8.1 makes both raise
``AttributeError``.
"""

import awkward as ak
import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData

pytestmark = pytest.mark.audit("2.3")


def test_cell_block_falls_through_to_awkward(mixed_mesh: PolyData):
    cells = mixed_mesh["Solids"].celldata

    # CellData -> awkward.Array, with a warning
    with pytest.warns(FutureWarning, match="attribute of the Awkward record"):
        assert isinstance(cells.layout, ak.contents.Content)
    with pytest.warns(FutureWarning, match="attribute of the Awkward record"):
        assert cells.ndim == 1


def test_user_field_is_read_as_an_attribute_with_a_warning(mixed_mesh: PolyData):
    pd = mixed_mesh.pointdata
    pd["temperature"] = np.ones(len(pd))

    with pytest.warns(FutureWarning, match=r"use `PointData.data\['temperature'\]`"):
        assert np.all(pd.temperature == 1.0)


def test_undeclared_attribute_is_not_stored_as_data(mixed_mesh: PolyData):
    pd = mixed_mesh.pointdata

    with pytest.warns(FutureWarning, match="undeclared attribute"):
        pd.temperature = np.ones(len(pd))

    assert "temperature" in pd.__dict__
    assert "temperature" not in pd.data
    assert "temperature" not in pd.to_dataframe().columns.get_level_values(0)
