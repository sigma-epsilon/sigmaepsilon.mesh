"""
Section 2.2 of the data model proposal: subclasses can't reliably extend the
attribute map, because ``ABCMeta_AkWrapper`` merged ``_attr_map_`` so that the
base class won.

The bug is fixed by P2.3: ``DataMeta`` merges the maps with the subclass winning.
"""

import pytest

from sigmaepsilon.mesh.data.celldata import CellData

pytestmark = [
    pytest.mark.audit("2.2"),
    # the classes here declare attribute maps on purpose, deprecated since 3.7
    pytest.mark.filterwarnings(
        r"ignore:.*_attr_map_. is deprecated:DeprecationWarning"
    ),
]


def test_subclass_entry_of_attribute_map_wins():
    # what solid.fem's CellData declares
    class FemLikeCellData(CellData):
        _attr_map_ = {"activity": "_activity_"}

    assert FemLikeCellData._attr_map_["activity"] == "_activity_"


def test_inherited_entries_are_kept():
    class Base(CellData):
        _attr_map_ = {"mark": "_mark_"}

    class Derived(Base):
        _attr_map_ = {"other": "_other_"}

    assert Derived._attr_map_ == {
        **CellData._attr_map_,
        "mark": "_mark_",
        "other": "_other_",
    }
    assert "mark" not in CellData._attr_map_
    assert "other" not in Base._attr_map_


def test_override_wins_in_a_diamond():
    class Left(CellData):
        pass

    class Right(CellData):
        _attr_map_ = {"activity": "_activity_"}

    class Bottom(Left, Right):
        pass

    # Left only inherits the entry, Right declares it
    assert Bottom._attr_map_["activity"] == "_activity_"
