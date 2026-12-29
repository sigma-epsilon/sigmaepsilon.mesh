"""
Section 2.3 of the data model proposal: attribute access falls through to
Awkward, and assigning an undeclared attribute doesn't store data.

P3.4 made both warn with `FutureWarning`, and P8.1 makes both raise
``AttributeError``.
"""

import numpy as np
import pytest

from sigmaepsilon.mesh import PolyData

pytestmark = pytest.mark.audit("2.3")


def test_cell_block_has_no_awkward_attributes(mixed_mesh: PolyData):
    cells = mixed_mesh["Solids"].celldata

    with pytest.raises(AttributeError):
        cells.layout
    with pytest.raises(AttributeError):
        cells.ndim


def test_user_field_is_not_an_attribute(mixed_mesh: PolyData):
    pd = mixed_mesh.pointdata
    pd["temperature"] = np.ones(len(pd))

    with pytest.raises(AttributeError):
        pd.temperature
    assert np.all(pd.data["temperature"] == 1.0)


def test_undeclared_attribute_raises(mixed_mesh: PolyData):
    pd = mixed_mesh.pointdata

    with pytest.raises(AttributeError, match=r"data\['pressure'\] = value"):
        pd.pressure = np.ones(len(pd))

    assert "pressure" not in pd.__dict__
    assert "pressure" not in pd.data
