import unittest
import os
import numpy as np

from sigmaepsilon.mesh import PolyData, PointData, triangulate
from sigmaepsilon.mesh.cells import T3, Q4, H8
from sigmaepsilon.mesh.data.trimesh import TriMesh
from sigmaepsilon.mesh.grid import grid
from sigmaepsilon.mesh.space import StandardFrame
from sigmaepsilon.math.logical import isclose


class TestIO(unittest.TestCase):
    def test_db_io(self):
        """
        1) Creates a compound volume, measures its volume, writes
        all the data to several parquet files, reads back in and measures
        the volume again. It is also checked if the topology has
        tight and zeroed indexing.
        2) Writes all pointdata and celldata to two files by merging
        block data.
        """
        A = StandardFrame(dim=3)
        coords, topo, _ = triangulate(size=(100, 100), shape=(10, 10))
        pd = PointData(x=coords, frame=A)
        cd = T3(topology=topo, t=1.0)
        tri = TriMesh(pd, cd)

        coords, topo = grid(size=(100, 100), shape=(10, 10), eshape="Q4")
        pd = PointData(x=coords, frame=A)
        cd = Q4(topology=topo, frames=A, t=1.0)
        grid2d = PolyData(pd, cd)

        coords, topo = grid(size=(100, 100, 20), shape=(8, 6, 2), eshape="H8")
        pd = PointData(x=coords, frame=A)
        cd = H8(topology=topo, frames=A)
        grid3d = PolyData(pd, cd)

        mesh = PolyData()
        mesh["tri", "T3"] = tri.move(np.array([0.0, 0.0, -50]))
        mesh["grids", "Q4"] = grid2d.move(np.array([0.0, 0.0, 150]))
        mesh["grids", "H8"] = grid3d

        mesh["tri", "T3"].pointdata["values"] = np.full(tri.coords().shape[0], 5.0)
        mesh["grids", "Q4"].pointdata["values"] = np.full(
            grid2d.coords().shape[0], 10.0
        )
        mesh["grids", "H8"].pointdata["values"] = np.full(
            grid3d.coords().shape[0], -5.0
        )

        volume = mesh.volume()

        mesh["tri", "T3"].pointdata.to_parquet("pdT3.parquet")
        mesh["grids", "Q4"].pointdata.to_parquet("pdQ4.parquet")
        mesh["grids", "H8"].pointdata.to_parquet("pdH8.parquet")
        mesh["tri", "T3"].celldata.to_parquet("cdT3.parquet")
        mesh["grids", "Q4"].celldata.to_parquet("cdQ4.parquet")
        mesh["grids", "H8"].celldata.to_parquet("cdH8.parquet")
        paths = [
            "pdT3.parquet",
            "pdQ4.parquet",
            "pdH8.parquet",
            "cdT3.parquet",
            "cdQ4.parquet",
            "cdH8.parquet",
        ]

        mesh = PolyData()
        pdT3 = PointData.from_parquet("pdT3.parquet")
        cdT3 = T3.from_parquet("cdT3.parquet")
        mesh["tri", "T3"] = PolyData(pdT3, cdT3)
        pdQ4 = PointData.from_parquet("pdQ4.parquet")
        cdQ4 = Q4.from_parquet("cdQ4.parquet")
        mesh["grids", "Q4"] = PolyData(pdQ4, cdQ4)
        pdH8 = PointData.from_parquet("pdH8.parquet")
        cdH8 = H8.from_parquet("cdH8.parquet")
        mesh["grids", "H8"] = PolyData(pdH8, cdH8)

        self.assertTrue(isclose(volume, mesh.volume(), atol=1e-5, rtol=None))

        mesh.to_standard_form()
        t = mesh.topology().to_numpy()
        t0 = mesh.coords().shape[0]
        imin = np.min(t)
        t1 = np.max(t) - imin + 1
        self.assertEqual(t0, t1)
        self.assertEqual(imin, 0)

        ## PART 2
        mesh.to_parquet("mesh_pd.parquet", "mesh_cd.parquet")
        paths.extend(["mesh_pd.parquet", "mesh_cd.parquet"])
        mesh.to_dataframe()
        mesh["grids", "H8"].celldata.to_dataframe()
        mesh["grids", "H8"].celldata.to_akarray()
        mesh["grids", "H8"].celldata.to_akrecord()

        for path in paths:
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    unittest.main()
