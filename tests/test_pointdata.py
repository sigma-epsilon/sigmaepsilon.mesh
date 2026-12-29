# -*- coding: utf-8 -*-
import numpy as np
import unittest
from awkward import Array

from sigmaepsilon.core.testing import SigmaEpsilonTestCase
from sigmaepsilon.math.linalg import FrameLike
from sigmaepsilon.mesh import CartesianFrame, PointData, triangulate


class TestPointData(SigmaEpsilonTestCase):
    def test_pointdata(self):
        A = CartesianFrame(dim=3)
        coords = triangulate(size=(10, 10), shape=(10, 10))[0]
        pd = PointData(x=coords)
        self.assertIsInstance(pd.frame, FrameLike)
        pd = PointData(x=coords, frame=A)
        self.assertIsInstance(pd.frame, FrameLike)
        nP = len(pd)

        pd.activity = np.ones((nP), dtype=bool)
        self.assertTrue(pd.has_activity)
        self.assertRaises(TypeError, setattr, pd, "activity", "a")
        self.assertRaises(
            TypeError, setattr, pd, "activity", np.ones((nP), dtype=float)
        )
        self.assertRaises(
            ValueError, setattr, pd, "activity", np.ones((nP, 2), dtype=bool)
        )
        self.assertRaises(
            ValueError, setattr, pd, "activity", np.ones((nP - 1), dtype=bool)
        )

        # the ids are computed in a mesh, they can't be set
        self.assertRaises(AttributeError, setattr, pd, "id", np.arange(nP))
        self.assertFalse(pd.has_id)

        pd.x = coords
        self.assertTrue(pd.has_x)
        self.assertRaises(TypeError, setattr, pd, "x", "_")
        self.assertRaises(ValueError, setattr, pd, "x", np.zeros((3, 3, 3)))

        self.assertIsInstance(pd.x, np.ndarray)
        self.assertRaises(KeyError, pd.__getitem__, "x")

    def test_core_keywords(self):
        x = np.zeros((3, 3))
        pd = PointData(x=x, activity=True)
        self.assertEqual(list(pd.core), ["x", "activity"])
        self.assertTrue(pd.core.is_uniform("activity"))
        self.assertTrue(np.all(pd.activity))
        self.assertIsNone(pd.id)


class TestPointDataMagicFunctions(SigmaEpsilonTestCase):
    def test_contains(self):
        A = CartesianFrame(dim=3)
        coords, *_ = triangulate(size=(100, 100), shape=(4, 4))
        pd = PointData(x=coords, frame=A)
        # `in` looks at the user fields, like `pd[...]`
        self.assertNotIn("x", pd)
        self.assertIn("x", pd.core)

        x = np.array([[0.0, 0.0, 0.0]], dtype=float)
        pd = PointData(x=x)
        pd["random_data"] = [1.0]
        self.assertIn("random_data", pd)
        self.assertFalse("__" in pd)

    def test_setitem(self):
        x = np.array([[0.0, 0.0, 0.0]], dtype=float)
        pd = PointData(x=x)
        pd["random_data"] = [1.0]

        with self.assertRaises(ValueError) as cm:
            pd["random_data"] = [0.0, 0.0]
        self.assertIn("got shape (2,)", cm.exception.args[0])

        x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
        pd = PointData(x=x)
        with self.assertRaises(ValueError):
            pd["random_data"] = [[0.0], [0.0, 0.0]]

        with self.assertRaises(TypeError) as cm:
            pd["random_data"] = "_"
        self.assertIn("dtype <U1", cm.exception.args[0])

        with self.assertRaises(TypeError) as cm:
            pd[0] = "_"
        self.assertEqual(cm.exception.args[0], "field names are strings, got int")

    def test_getitem(self):
        x = np.array([[0.0, 0.0, 0.0]], dtype=float)
        pd = PointData(x=x)
        pd["random_data"] = [1.0]

        self.assertTrue(len(pd["random_data"]) == 1)
        self.assertRaises(KeyError, pd.__getitem__, "x")
        self.assertRaises(TypeError, pd.__getitem__, 0)

    def test_hasattr(self):
        x = np.array([[0.0, 0.0, 0.0]], dtype=float)
        pd = PointData(x=x)
        pd["random_data"] = [1.0]

        self.assertTrue(hasattr(pd, "x"))
        self.assertFalse(hasattr(pd, "random_data"))

    def test_getattr(self):
        x = np.array([[10.0, 110.0, 50.0]], dtype=float)
        pd = PointData(x=x)
        random_data = [66.0]
        pd["random_data"] = random_data
        random_data = np.array(random_data)

        self.assertTrue(np.allclose(getattr(pd, "x"), x))
        self.assertTrue(np.allclose(pd.data["random_data"], random_data))
        self.assertRaises(AttributeError, getattr, pd, "random_data")
        self.assertTrue(np.allclose(pd["random_data"], random_data))


class TestPointDataExports(SigmaEpsilonTestCase):
    def setUp(self) -> None:
        x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
        pd = PointData(x=x)
        pd["random_data"] = [[0.0], [0.0]]
        pd["random_data_2"] = [[0.0, 1.0], [0.0, 1.0]]
        self.pointdata = pd

    def test_to_numpy(self):
        self.assertIsInstance(self.pointdata.to_numpy("random_data_2"), np.ndarray)

    def test_to_ak(self):
        arr = self.pointdata.to_ak()
        self.assertIsInstance(arr, Array)
        arr = self.pointdata.to_ak(fields=["random_data"])
        self.assertIsInstance(arr, Array)

        arr = self.pointdata.to_ak(asarray=True)
        self.assertIsInstance(arr, Array)
        arr = self.pointdata.to_ak(asarray=True, fields=["random_data"])
        self.assertIsInstance(arr, Array)

    def test_to_akarray(self):
        arr = self.pointdata.to_akarray()
        self.assertIsInstance(arr, Array)
        arr[0]["random_data"]

        arr = self.pointdata.to_akarray(fields=["random_data"])
        self.assertIsInstance(arr, Array)

    def test_to_akrecord(self):
        arr = self.pointdata.to_akrecord()
        self.assertIsInstance(arr, Array)
        arr[0]["random_data"]

        arr = self.pointdata.to_akrecord(fields=["random_data"])
        self.assertIsInstance(arr, Array)

    def test_to_dict(self):
        d = self.pointdata.to_dict()
        self.assertIsInstance(d, dict)
        self.assertIn("random_data", d)
        self.assertEqual(len(d), len(self.pointdata.fields))

        d = self.pointdata.to_dict(fields=["random_data"])
        self.assertIsInstance(d, dict)
        self.assertIn("random_data", d)
        self.assertEqual(len(d), 1)

    def test_to_list(self):
        res = self.pointdata.to_list()
        self.assertIsInstance(res, list)
        self.assertEqual(len(res), len(self.pointdata))
        self.assertIsInstance(res[0], dict)
        self.assertIn("random_data", res[0])

        res = self.pointdata.to_list(fields=["random_data"])
        self.assertIsInstance(res, list)
        self.assertEqual(len(res), len(self.pointdata))
        self.assertIsInstance(res[0], dict)
        self.assertIn("random_data", res[0])
        self.assertEqual(len(res[0]), 1)


if __name__ == "__main__":
    unittest.main()
