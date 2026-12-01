"""A frame's reprojection as the GPU samples it: its map, the camera frame's uv each straight uv reads, and its forward
direction, the straight uv and the depth scale each camera frame's uv goes to, each at a mesh of nodes `MESH_STEP` px
apart, the frame's edges on nodes. The uv are homogeneous, (u·w, v·w, w), as the reprojection gives them
(`Reprojection.map_homogeneous`): read bilinearly between nodes and divided by w after, a perspective view of a flat
frame comes out exact, as a homography does; any other reads as a mesh does on the OAK's Warp node. Past the outer
nodes the read carries the outer cell's slope on. `MESH_AT` is the CUDA read, `mesh_at` the torch one; the meshes go
to the GPU once per reprojection (`MeshCache`)."""

import math
from typing import Callable

import numpy as np
import torch

from modules.camera import Reprojection

MESH_STEP: int = 8          # px between nodes: what is no homography bends little across a cell

# The CUDA read of a mesh (mesh_h, mesh_w, channels) at uv, bilinear, the outer cells' slope past the edges.
MESH_AT: str = r"""
__device__ void mesh_at(const float* mesh, int mesh_w, int mesh_h, int channels, float u, float v, float* out) {
    float gx = u * (mesh_w - 1), gy = v * (mesh_h - 1);
    int i = min(max((int)floorf(gx), 0), mesh_w - 2), j = min(max((int)floorf(gy), 0), mesh_h - 2);
    float ax = gx - i, ay = gy - j;
    const float* p00 = mesh + (j * mesh_w + i) * channels;
    const float* p10 = p00 + channels;
    const float* p01 = p00 + mesh_w * channels;
    const float* p11 = p01 + channels;
    for (int c = 0; c < channels; ++c) {
        out[c] = (1.0f - ay) * ((1.0f - ax) * p00[c] + ax * p10[c]) + ay * ((1.0f - ax) * p01[c] + ax * p11[c]);
    }
}
"""


def mesh_nodes(size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The nodes' u and v for a frame of `size`: the edges on nodes, at most `MESH_STEP` px apart."""
    return (np.linspace(0.0, 1.0, math.ceil(size[0] / MESH_STEP) + 1),
            np.linspace(0.0, 1.0, math.ceil(size[1] / MESH_STEP) + 1))


def source_mesh(reprojection: Reprojection, source_size: tuple[int, int]) -> np.ndarray:
    """The map at the straight image's nodes: the camera frame's homogeneous uv each reads, float32
    (mesh_h, mesh_w, 3)."""
    us, vs = mesh_nodes(reprojection.size)
    width, height = reprojection.size
    mesh: np.ndarray = reprojection.map_homogeneous(us * width, vs * height)
    return (mesh / np.array([source_size[0], source_size[1], 1.0])).astype(np.float32)


def straight_mesh(reprojection: Reprojection, source_size: tuple[int, int]) -> np.ndarray:
    """The forward direction at the camera frame's nodes: the homogeneous straight uv each goes to and its depth
    scale, float32 (mesh_h, mesh_w, 4)."""
    us, vs = mesh_nodes(source_size)
    mesh: np.ndarray = reprojection.forward_homogeneous(us * source_size[0], vs * source_size[1])
    return (mesh / np.array([reprojection.size[0], reprojection.size[1], 1.0, 1.0])).astype(np.float32)


def mesh_at(mesh: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`MESH_AT` in torch: `mesh` (mesh_h, mesh_w, C) at uv of any shape, (..., C)."""
    mesh_h, mesh_w = mesh.shape[0], mesh.shape[1]
    gx, gy = u * (mesh_w - 1), v * (mesh_h - 1)
    i: torch.Tensor = torch.floor(gx).clamp(0, mesh_w - 2)
    j: torch.Tensor = torch.floor(gy).clamp(0, mesh_h - 2)
    ax, ay = (gx - i)[..., None], (gy - j)[..., None]
    i0, j0 = i.long(), j.long()
    p00, p10 = mesh[j0, i0], mesh[j0, i0 + 1]
    p01, p11 = mesh[j0 + 1, i0], mesh[j0 + 1, i0 + 1]
    return (1.0 - ay) * ((1.0 - ax) * p00 + ax * p10) + ay * ((1.0 - ax) * p01 + ax * p11)


class MeshCache:
    """Each camera's mesh on a device, made again only for another reprojection or size; to a GPU the copy goes from
    pinned memory, queued on the current stream, so a new tilt does not wait for the GPU's queue."""

    def __init__(self, make: Callable[[Reprojection, tuple[int, int]], np.ndarray]) -> None:
        self._make: Callable[[Reprojection, tuple[int, int]], np.ndarray] = make
        self._meshes: dict[int, tuple[Reprojection, tuple[int, int], torch.Tensor]] = {}

    def get(self, cam_id: int, reprojection: Reprojection, source_size: tuple[int, int],
            device: torch.device) -> torch.Tensor:
        """The camera's mesh for `reprojection` of a camera frame of `source_size`, on `device`."""
        if device.type == 'cuda' and device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        cached = self._meshes.get(cam_id)
        if cached is None or cached[0] is not reprojection or cached[1] != source_size or cached[2].device != device:
            host: torch.Tensor = torch.from_numpy(self._make(reprojection, source_size))
            on_device: torch.Tensor = (host.pin_memory().to(device, non_blocking=True) if device.type == 'cuda'
                                       else host.to(device))
            cached = (reprojection, source_size, on_device)
            self._meshes[cam_id] = cached
        return cached[2]
