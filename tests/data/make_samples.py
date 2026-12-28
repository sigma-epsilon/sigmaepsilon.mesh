"""
Writes the sample files of the schema versions of `sigmaepsilon.mesh`, one file per
version and format: ``mesh_schema_v<version>.npz`` and ``.h5``.

Run it once when the schema version of the package is raised, and commit the new
files next to the old ones; the old files are never written again, so the tests in
``tests/io/test_samples.py`` load every past version with the migrations of today:

    uv run python tests/data/make_samples.py
"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def sample_mesh():
    """
    A small mesh with one of each: nested blocks, own points, the three forms of
    frames, uniform fields, user fields of every location and a configuration.
    """
    # pylint: disable=import-outside-toplevel
    from sigmaepsilon.mesh import CartesianFrame, LineData, PointData, PolyData
    from sigmaepsilon.mesh.cells import H8, L2, Q4, T3
    from sigmaepsilon.mesh.data.blockconfig import Style

    frame = CartesianFrame(dim=3)
    x = np.array(
        [[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    )
    mesh = PolyData(pointdata=PointData(x=x, frame=frame))
    mesh.pointdata.data["temperature"] = np.arange(8, dtype=float)
    mesh.config.attrs.material = "steel"
    mesh.config.meta["sample"] = {"version": 1}

    solids = H8(topology=np.arange(8).reshape(1, 8), frames=frame)
    solids.data.set("nodal", np.ones((1, 8)), location="node")
    solids.data.set("gauss", np.full((1, 1), 2.0), location="master", at=[[0.0, 0, 0]])
    mesh["Solids", "Cube"] = PolyData(celldata=solids)
    mesh["Solids"].config.style.color = "red"
    mesh["Solids"].config.backend_styles["pyvista"] = Style(line_width=2.0)

    faces = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    plates = Q4(topology=faces, frames=np.stack([np.eye(3), np.eye(3)]), t=0.1)
    mesh["Plates"] = PolyData(celldata=plates)

    axes = np.stack([np.eye(3), np.eye(3)[[1, 2, 0]]])
    beams = L2(
        topology=np.array([[0, 4], [1, 5], [2, 6]]),
        frames=axes,
        frame_index=np.array([0, 1, 0]),
        activity=np.array([True, False, True]),
    )
    beams.data["force"] = 1.5
    mesh["Beams"] = LineData(celldata=beams)
    mesh["Beams"].config.attrs.A = 0.01

    cap = PointData(x=np.array([[0.0, 0, 2], [1, 0, 2], [0, 1, 2]]), frame=frame)
    mesh["Cap"] = PolyData(pointdata=cap, celldata=T3(topology=np.array([[0, 1, 2]])))
    return mesh


def main() -> None:
    import sigmaepsilon.mesh  # pylint: disable=import-outside-toplevel

    version = sigmaepsilon.mesh.__schema_version__
    mesh = sample_mesh()
    for suffix in (".npz", ".h5"):
        path = HERE / f"mesh_schema_v{version}{suffix}"
        if path.exists():
            raise FileExistsError(f"{path} exists; sample files are never rewritten")
        mesh.save(path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
