"""
Example meshes for the round trips of the description and of the file formats: one
of each kind of block, frame form, field location and configuration value.
"""

import numpy as np

from sigmaepsilon.mesh import CartesianFrame, LineData, PointData, PolyData, TriMesh
from sigmaepsilon.mesh import grid
from sigmaepsilon.mesh.cells import H8, L2, Q4, T3
from sigmaepsilon.mesh.data.blockconfig import Style
from sigmaepsilon.mesh.data.fields import FieldSpec
from sigmaepsilon.mesh.utils.space import frames_of_surfaces


def nested_mesh() -> PolyData:
    """Solids, plates and beams under shared points, and a block with own points."""
    frame = CartesianFrame(dim=3)
    coords, topology = grid(size=(2, 1, 1), shape=(2, 2, 2), eshape="H8")
    mesh = PolyData(pointdata=PointData(x=coords, frame=frame))
    mesh.pointdata.data["temperature"] = np.linspace(0, 1, len(coords))
    velocity = FieldSpec(kind="array", shape=(3,))
    mesh.pointdata.data.set("velocity", np.zeros(3), spec=velocity)  # uniform
    mesh.config.attrs.material = "steel"
    mesh.config.style.opacity = 0.5
    mesh.config.meta["tool"] = {"run": 3, "tags": ["a", "b"]}

    solids = H8(topology=topology, frames=frame)
    solids.data["damage"] = np.arange(len(topology), dtype=float)
    solids.data.set("nodal", np.ones((len(topology), 8)), location="node")
    solids.data.set(
        "gauss",
        np.ones((len(topology), 2, 3)),
        location="master",
        at=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    mesh["Solids", "Part1"] = PolyData(celldata=solids)
    mesh["Solids"].config.style.color = "red"
    mesh["Solids"].config.backend_styles["pyvista"] = Style(line_width=2.0)
    mesh["Solids"].config.named_styles["print"] = Style(color="black")

    faces = topology[:, :4]
    plates = Q4(topology=faces, frames=frames_of_surfaces(coords, faces[:, :3]), t=0.1)
    mesh["Plates"] = PolyData(celldata=plates)

    lines = topology[:, [0, 1, 2]].reshape(-1, 2)[:4]
    axes = np.stack([np.eye(3), np.eye(3)[[1, 2, 0]]])
    beams = L2(topology=lines, frames=axes, frame_index=np.array([0, 1, 0, 1]))
    beams.data["force"] = 1.5  # uniform
    mesh["Beams"] = LineData(celldata=beams)
    mesh["Beams"].config.attrs.A = 0.01

    own = np.array([[0.0, 0, 5], [1, 0, 5], [0, 1, 5]])
    tri = T3(topology=np.array([[0, 1, 2]]), frames=frame)
    mesh["Cap"] = TriMesh(pointdata=PointData(x=own, frame=frame), celldata=tri)
    return mesh


def line_mesh() -> LineData:
    """A line mesh as the root, with frames given per cell and activity."""
    points = PointData(x=np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]]))
    axes = np.stack([np.eye(3), np.eye(3)])
    cells = L2(
        topology=np.array([[0, 1], [1, 2]]),
        frames=axes,
        activity=np.array([True, False]),
    )
    return LineData(points, cells)


def empty_mesh() -> PolyData:
    """A root without data and groups without cells."""
    mesh = PolyData()
    mesh["A", "B"] = PolyData()
    mesh["A"].config.attrs.set("not a name", 1)
    return mesh


EXAMPLES = {"nested": nested_mesh, "line": line_mesh, "empty": empty_mesh}
