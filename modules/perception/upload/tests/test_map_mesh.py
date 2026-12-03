"""`map_mesh`: a reprojection's map and its forward direction at the mesh's nodes, read between and past them as the
GPU reads them; on plain CPU tensors."""

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from modules.camera import FlatLens, PerspectiveReprojection, Reprojection, cylindrical_view

from ..map_mesh import MESH_STEP, mesh_at, mesh_nodes, source_mesh, straight_mesh


def shifted(size: tuple[int, int], shift: float) -> Reprojection:
    """A reprojection that moves the picture right by `shift` of the frame's width."""
    lens = np.array([[100.0, 0.0, size[0] / 2.0], [0.0, 100.0, size[1] / 2.0], [0.0, 0.0, 1.0]])
    view = lens.copy()
    view[0, 2] += shift * size[0]
    return PerspectiveReprojection(FlatLens(lens), size, view, source_size=size)


def warped(image: torch.Tensor, reprojection: Reprojection) -> torch.Tensor:
    """`image` (1, C, H, W) through the map, as the uploader's torch path draws it."""
    height, width = image.shape[2], image.shape[3]
    mesh = torch.from_numpy(source_mesh(reprojection, (width, height)))
    grid_v, grid_u = torch.meshgrid((torch.arange(height) + 0.5) / height, (torch.arange(width) + 0.5) / width,
                                    indexing='ij')
    source = mesh_at(mesh, grid_u, grid_v)
    return F.grid_sample(image, (source[..., :2] / source[..., 2:] * 2.0 - 1.0).unsqueeze(0).float(), align_corners=False)


class MapMeshTest(unittest.TestCase):
    def test_the_nodes_hold_the_edges_at_most_a_step_apart(self) -> None:
        us, vs = mesh_nodes((100, 33))
        self.assertEqual((us[0], us[-1], vs[0], vs[-1]), (0.0, 1.0, 0.0, 1.0))
        self.assertLessEqual(float(np.diff(us).max()) * 100, MESH_STEP)
        self.assertLessEqual(float(np.diff(vs).max()) * 33, MESH_STEP)

    def test_no_shift_keeps_the_frame(self) -> None:
        image = torch.arange(12.0).reshape(1, 1, 3, 4)
        self.assertTrue(torch.allclose(warped(image, shifted((4, 3), 0.0)), image, atol=1e-3))

    def test_a_shift_right_moves_the_picture_right(self) -> None:
        image = torch.zeros(1, 1, 1, 4)
        image[0, 0, 0, 1] = 1.0
        self.assertAlmostEqual(float(warped(image, shifted((4, 1), 0.25))[0, 0, 0, 2]), 1.0, places=3)

    def test_a_perspective_of_a_flat_frame_reads_exact_between_nodes(self) -> None:
        reprojection = PerspectiveReprojection.fitted(
            FlatLens(np.array([[538.0, 0.0, 450.0], [0.0, 538.0, 360.0], [0.0, 0.0, 1.0]])), (900, 720), tilt=-45.0)
        points = torch.from_numpy(np.random.default_rng(0).uniform(0.0, 1.0, (500, 2)))
        forward = mesh_at(torch.from_numpy(straight_mesh(reprojection, (900, 720))).double(), points[:, 0], points[:, 1])
        expected = reprojection.straight_points(points.numpy() * (900, 720)) / (900, 720)
        np.testing.assert_allclose((forward[:, :2] / forward[:, 2:3]).numpy(), expected, atol=1e-6)
        np.testing.assert_allclose(forward[:, 3].numpy(), reprojection.source_depth_scale(points.numpy() * (900, 720)),
                                   atol=1e-6)
        source = mesh_at(torch.from_numpy(source_mesh(reprojection, (900, 720))).double(), points[:, 0], points[:, 1])
        expected = reprojection.source_points(points.numpy() * (900, 720)) / (900, 720)
        np.testing.assert_allclose((source[:, :2] / source[:, 2:3]).numpy(), expected, atol=1e-6)

    def test_a_cylindrical_map_reads_close_between_nodes(self) -> None:
        reprojection = cylindrical_view(
            FlatLens(np.array([[538.0, 0.0, 450.0], [0.0, 538.0, 360.0], [0.0, 0.0, 1.0]])), (900, 720), tilt=-25.0)
        points = torch.from_numpy(np.random.default_rng(0).uniform(0.0, 1.0, (500, 2)))
        source = mesh_at(torch.from_numpy(source_mesh(reprojection, (900, 720))).double(), points[:, 0], points[:, 1])
        expected = reprojection.source_points(points.numpy() * (900, 720))
        np.testing.assert_allclose((source[:, :2] / source[:, 2:3]).numpy() * (900, 720), expected, atol=0.05)
        forward = mesh_at(torch.from_numpy(straight_mesh(reprojection, (900, 720))).double(), points[:, 0], points[:, 1])
        np.testing.assert_allclose(forward[:, 3].numpy(), reprojection.source_depth_scale(points.numpy() * (900, 720)),
                                   atol=1e-4)

    def test_past_the_outer_nodes_the_slope_goes_on(self) -> None:
        forward = torch.from_numpy(straight_mesh(shifted((64, 48), 0.25), (64, 48)))
        outside = mesh_at(forward, torch.tensor([-0.1, 1.1]), torch.tensor([0.5, 0.5]))
        np.testing.assert_allclose((outside[:, 0] / outside[:, 2]).numpy(), [0.15, 1.35], atol=1e-5)


if __name__ == '__main__':
    unittest.main()
