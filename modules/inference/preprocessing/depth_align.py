"""The camera's depth moved onto the color frame's view on the GPU: what `DepthAlign` does in GL. `align_staged`, the
uploader's, runs it as two CUDA kernels compiled at runtime (`SOURCE`, `cuda_kernels`); `align` is the same in torch
ops, which run on the CPU too, the reference the tests and the harness hold the kernels to.

Every depth pixel goes to its point in space (`to_ray`, at its distance), into the color frame (`to_uv`), through the
reprojection's forward direction (its straight mesh, `map_mesh`) and the mirror, and lands on the 2x2 grid cells around
it; where two land on one cell the nearest is kept, and a cell nothing lands on is 0. The value is the depth the straight
image keeps, the point's depth along the color camera's axis times the reprojection's depth scale of the same ray
(`video.z * scale`), as a level camera would have measured it. Rows run down, as in the frame. `to_ray` and `to_uv` are `modules.camera.depth_projection`'s, the size `aligned_depth_size`.
`scripts/depth_align_check.py` compares it with the GL shader on recorded frames.

The depth pixel's confidence moves with it. The minimum is taken on one key a landing point: its depth's float bits
with 255 − its confidence in the lowest 8 (`key`), so the nearest point brings its own confidence in the one pass and,
of two equally near, the surer wins; the depth keeps 15 bits of its float's 23, under 0.1 mm at 3 m. The result is
(H, W, 2): meters, and the confidence 0 to 1; 0 and 0 where nothing lands; a confidence of 1 where the frame has none.
"""

import ctypes
import logging

import numpy as np
import torch

from modules.camera import Reprojection, mounted_size

from .cuda_kernels import CudaKernelError, CudaKernels
from .map_mesh import MESH_AT, MeshCache, mesh_at, straight_mesh

logger = logging.getLogger(__name__)

BLOCK: tuple[int, int] = (16, 16)

CONFIDENCE_BITS: int = 0xFF                 # a key's lowest 8 bits: 255 − the confidence
DEPTH_BITS: int = ~CONFIDENCE_BITS          # the rest: the depth's float bits
EMPTY_KEY: int = 0x7FFFFFFF                 # above every positive float's bits: nothing landed
SURE: int = 255                             # the confidence of a frame that has none

# The GL `DepthAlign` shader's two stages as CUDA kernels. SPLAT runs over the depth pixels: each goes to its point
# in space, into the color frame, through the reprojection's straight mesh and the mirror, and lands on the 2x2 cells around it, the
# nearest kept by an atomic minimum on its key (positive floats order as their bits do). RESOLVE runs over the cells:
# what landed becomes meters and its confidence, the rest 0, and the minimum is emptied for the next frame. Rows run down.
SOURCE: str = MESH_AT + r"""
struct Geometry {
    float to_ray[9];        // row-major 3x3: a depth pixel to its ray at unit depth
    float to_uv[12];        // row-major 3x4: a point to the color frame's homogeneous uv
    const float* mesh;      // the straight mesh (mesh_h, mesh_w, 4): uv to homogeneous straight uv and depth scale; 0: level as it is
    int mesh_w, mesh_h;
    int depth_width, depth_height, out_width, out_height, mirror;
};

#define EMPTY 0xFFFFFFFFu
#define CONFIDENCE_BITS 0xFFu

extern "C" __global__ void splat(const unsigned short* depth, const unsigned char* confidence, unsigned int* nearest, Geometry g) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.depth_width || y >= g.depth_height) return;
    int i = y * g.depth_width + x;
    float meters = depth[i] / 1000.0f;
    if (meters <= 0.0f) return;
    const float* r = g.to_ray;
    float px = meters * (r[0] * x + r[1] * y + r[2]);
    float py = meters * (r[3] * x + r[4] * y + r[5]);
    float pz = meters * (r[6] * x + r[7] * y + r[8]);
    const float* m = g.to_uv;
    float vx = m[0] * px + m[1] * py + m[2] * pz + m[3];
    float vy = m[4] * px + m[5] * py + m[6] * pz + m[7];
    float vz = m[8] * px + m[9] * py + m[10] * pz + m[11];
    if (vz <= 0.0f) return;
    float u = vx / vz, v = vy / vz, scale = 1.0f;
    if (g.mesh != 0) {
        float straight[4];      // homogeneous uv and the depth scale
        mesh_at(g.mesh, g.mesh_w, g.mesh_h, 4, u, v, straight);
        if (straight[2] <= 0.0f || straight[3] <= 0.0f) return;
        u = straight[0] / straight[2];
        v = straight[1] / straight[2];
        scale = straight[3];
    }
    if (g.mirror) u = 1.0f - u;
    unsigned int key = (__float_as_uint(vz * scale) & ~CONFIDENCE_BITS) | (CONFIDENCE_BITS - confidence[i]);
    int cx = (int)floorf(u * g.out_width - 0.5f);
    int cy = (int)floorf(v * g.out_height - 0.5f);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int tx = cx + dx, ty = cy + dy;
            if (tx >= 0 && ty >= 0 && tx < g.out_width && ty < g.out_height) {
                atomicMin(&nearest[ty * g.out_width + tx], key);
            }
        }
    }
}

extern "C" __global__ void resolve(unsigned int* nearest, float2* aligned, Geometry g) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= g.out_width || y >= g.out_height) return;
    int i = y * g.out_width + x;
    unsigned int key = nearest[i];
    aligned[i] = key == EMPTY ? make_float2(0.0f, 0.0f)
        : make_float2(__uint_as_float(key & ~CONFIDENCE_BITS), (CONFIDENCE_BITS - (key & CONFIDENCE_BITS)) / 255.0f);
    nearest[i] = EMPTY;
}
"""


class _Geometry(ctypes.Structure):
    """`SOURCE`'s `Geometry`, passed to the kernels by value."""
    _fields_ = [('to_ray', ctypes.c_float * 9), ('to_uv', ctypes.c_float * 12), ('mesh', ctypes.c_void_p),
                ('mesh_w', ctypes.c_int), ('mesh_h', ctypes.c_int), ('depth_width', ctypes.c_int), ('depth_height', ctypes.c_int), ('out_width', ctypes.c_int),
                ('out_height', ctypes.c_int), ('mirror', ctypes.c_int)]


def _geometry(to_ray: np.ndarray, to_uv: np.ndarray, mesh: torch.Tensor | None, mirror: bool,
              depth_size: tuple[int, int], size: tuple[int, int]) -> _Geometry:
    def floats(matrix: np.ndarray, count: int):
        return (ctypes.c_float * count)(*np.asarray(matrix, dtype=np.float32).ravel().tolist())
    mesh_h, mesh_w = (0, 0) if mesh is None else (mesh.shape[0], mesh.shape[1])
    return _Geometry(floats(to_ray, 9), floats(to_uv, 12), None if mesh is None else mesh.data_ptr(), mesh_w, mesh_h,
                     depth_size[0], depth_size[1], size[0], size[1], int(mirror))


def _grid(width: int, height: int) -> tuple[int, int]:
    return ((width + BLOCK[0] - 1) // BLOCK[0], (height + BLOCK[1] - 1) // BLOCK[1])


CORNER_OFFSETS: np.ndarray = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])     # the 2x2 cells around a point: x, y


def depth_meters(depth: torch.Tensor) -> torch.Tensor:
    """uint16 millimeters (H, W) as float32 meters; 0 stays 0, no depth."""
    return depth.to(torch.float32) / 1000.0


class DepthAligner:
    """`align` keeps what does not change from frame to frame: each depth pixel's ray, made once per lens and
    size, the matrices on the GPU, made again only when a different array is passed, and the reprojection's straight
    mesh, made again only for another reprojection."""

    def __init__(self) -> None:
        self._rays: tuple[int, tuple[int, int], torch.device, torch.Tensor] | None = None     # to_ray's id, size, device: rays (3, N)
        self._matrices: dict[str, tuple[int, torch.Tensor]] = {}
        self._meshes: MeshCache = MeshCache(straight_mesh)
        # `align_staged`'s kernels, the depth frame on the GPU and the cells' minimum, kept empty between frames
        self._kernels: CudaKernels = CudaKernels(SOURCE, ('splat', 'resolve'), 'DepthAligner')
        self._kernels_failed: bool = False
        self._source: torch.Tensor | None = None
        self._confidence: torch.Tensor | None = None
        self._nearest: torch.Tensor | None = None
        # without the kernels, `align` as a CUDA graph: what it was captured for, the graph, its two inputs and its output
        self._captured: tuple[tuple, torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def _matrix(self, name: str, matrix: np.ndarray, device: torch.device) -> torch.Tensor:
        cached: tuple[int, torch.Tensor] | None = self._matrices.get(name)
        if cached is None or cached[0] != id(matrix) or cached[1].device != device:
            cached = (id(matrix), torch.as_tensor(np.asarray(matrix, dtype=np.float32), device=device))
            self._matrices[name] = cached
        return cached[1]

    def _ray_grid(self, to_ray: np.ndarray, size: tuple[int, int], device: torch.device) -> torch.Tensor:
        if self._rays is None or self._rays[0] != id(to_ray) or self._rays[1] != size or self._rays[2] != device:
            width, height = size
            ys, xs = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                                    torch.arange(width, device=device, dtype=torch.float32), indexing='ij')
            pixels: torch.Tensor = torch.stack((xs.reshape(-1), ys.reshape(-1), torch.ones(height * width, device=device)))
            self._rays = (id(to_ray), size, device, self._matrix('to_ray', to_ray, device) @ pixels)
        return self._rays[3]

    def _mesh(self, reprojection: Reprojection | None, device: torch.device) -> torch.Tensor | None:
        """The reprojection's straight mesh on `device`, from the color frame it straightens; None for none."""
        if reprojection is None:
            return None
        return self._meshes.get(0, reprojection, mounted_size(reprojection.size, reprojection.mount), device)

    def align(self, depth: torch.Tensor, confidence: torch.Tensor | None, to_ray: np.ndarray, to_uv: np.ndarray,
              reprojection: Reprojection | None, mirror: bool, size: tuple[int, int]) -> torch.Tensor:
        """`depth` (H, W) meters, 0 for none, and its `confidence` (H, W) 0 to 255 (None: 255), on the depth camera's
        view, as (height, width, 2) = (*`size[::-1]`, 2), meters and the confidence 0 to 1, on the color frame's view,
        queued on the current stream."""
        device: torch.device = depth.device
        height, width = depth.shape
        out_w, out_h = size
        meters: torch.Tensor = depth.reshape(-1)
        rays: torch.Tensor = self._ray_grid(to_ray, (width, height), device)
        uv_m: torch.Tensor = self._matrix('to_uv', to_uv, device)
        mesh: torch.Tensor | None = self._mesh(reprojection, device)

        video: torch.Tensor = torch.addmm(uv_m[:, 3:], uv_m[:, :3], rays * meters)                     # (3, N)
        vz: torch.Tensor = video[2]
        ahead: torch.Tensor = vz > 0.0
        u: torch.Tensor = torch.where(ahead, video[0] / vz, 0.0)       # a point behind: a place that is a number
        v: torch.Tensor = torch.where(ahead, video[1] / vz, 0.0)
        valid: torch.Tensor = (meters > 0.0) & ahead
        level: torch.Tensor = vz
        if mesh is not None:
            straight: torch.Tensor = mesh_at(mesh, u, v)        # homogeneous uv and the depth scale
            valid = valid & (straight[:, 2] > 0.0) & (straight[:, 3] > 0.0)
            w: torch.Tensor = torch.where(valid, straight[:, 2], 1.0)
            u, v = straight[:, 0] / w, straight[:, 1] / w
            level = vz * straight[:, 3]
        if mirror:
            u = 1.0 - u
        level = torch.where(valid, level, 1.0)     # a point that lands nowhere: a key that is a number
        u = torch.where(valid, u, 0.0)     # and a cell index that is one
        v = torch.where(valid, v, 0.0)
        unsure: torch.Tensor | int = 0 if confidence is None else SURE - confidence.reshape(-1).to(torch.int32)
        key: torch.Tensor = (level.contiguous().view(torch.int32) & DEPTH_BITS) | unsure

        # The four cells around each point at once, (4, N): a kernel per step, not per step and corner
        corners: torch.Tensor = self._matrix('corners', CORNER_OFFSETS, device)      # (4, 2)
        tx: torch.Tensor = torch.floor(u * out_w - 0.5) + corners[:, :1]
        ty: torch.Tensor = torch.floor(v * out_h - 0.5) + corners[:, 1:]
        inside: torch.Tensor = valid & (tx >= 0) & (ty >= 0) & (tx < out_w) & (ty < out_h)
        indices: torch.Tensor = (ty.clamp(0, out_h - 1) * out_w + tx.clamp(0, out_w - 1)).to(torch.int64)
        values: torch.Tensor = torch.where(inside, key, EMPTY_KEY)
        nearest: torch.Tensor = torch.full((out_h * out_w,), EMPTY_KEY, device=device, dtype=torch.int32)
        nearest.scatter_reduce_(0, indices.reshape(-1), values.reshape(-1), reduce='amin')
        empty: torch.Tensor = nearest == EMPTY_KEY
        aligned_meters: torch.Tensor = (nearest & DEPTH_BITS).view(torch.float32)
        aligned_confidence: torch.Tensor = (SURE - (nearest & CONFIDENCE_BITS)).to(torch.float32) / SURE
        aligned: torch.Tensor = torch.stack((aligned_meters, aligned_confidence), dim=-1)
        return torch.where(empty[:, None], 0.0, aligned).reshape(out_h, out_w, 2)

    def align_staged(self, staged: torch.Tensor, confidence: torch.Tensor | None, to_ray: np.ndarray, to_uv: np.ndarray,
                     reprojection: Reprojection | None, mirror: bool, size: tuple[int, int],
                     kernels: bool = True) -> torch.Tensor:
        """`staged`, the depth frame's uint16 millimeters (H, W), and its `confidence`, uint8 (H, W) or None, each in a
        pinned buffer, aligned as `align` does, queued on the current stream; the result is a tensor of its own. With
        `kernels`, as copies and two CUDA kernels compiled at runtime (`SOURCE`), the GL shader's two stages; without,
        or where they cannot be compiled (logged once), as `align` captured in a CUDA graph, its hundred small kernels
        launched as one."""
        if kernels and not self._kernels_failed:
            try:
                return self._align_kernels(staged, confidence, to_ray, to_uv, reprojection, mirror, size)
            except (CudaKernelError, OSError):
                logger.exception("DepthAligner: the CUDA kernels failed; the depth is aligned by torch ops from now on")
                self._kernels_failed = True
        return self._align_graph(staged, confidence, to_ray, to_uv, reprojection, mirror, size)

    def _staged_confidence(self, target: torch.Tensor, confidence: torch.Tensor | None) -> None:
        """The frame's confidence copied into `target` on the GPU, or 255 where the frame has none."""
        if confidence is None:
            target.fill_(SURE)
        else:
            target.copy_(confidence, non_blocking=True)

    def _align_kernels(self, staged: torch.Tensor, confidence: torch.Tensor | None, to_ray: np.ndarray, to_uv: np.ndarray,
                       reprojection: Reprojection | None, mirror: bool, size: tuple[int, int]) -> torch.Tensor:
        """SPLAT: each depth pixel lands on its 2x2 cells with an atomic minimum on its key; RESOLVE: the cells become
        meters and the confidence and are emptied for the next frame."""
        stream: torch.cuda.Stream = torch.cuda.current_stream()
        height, width = staged.shape
        out_w, out_h = size
        if self._source is None or self._source.shape != staged.shape:
            self._source = torch.empty(staged.shape, dtype=torch.int16, device='cuda')     # the millimeters' bits, read as unsigned
            self._confidence = torch.empty(staged.shape, dtype=torch.uint8, device='cuda')
        assert self._confidence is not None
        if self._nearest is None or self._nearest.numel() != out_w * out_h:
            self._nearest = torch.full((out_h * out_w,), -1, dtype=torch.int32, device='cuda')     # empty: all bits set
        self._source.copy_(staged.view(torch.int16), non_blocking=True)
        self._staged_confidence(self._confidence, confidence)
        aligned: torch.Tensor = torch.empty((out_h, out_w, 2), dtype=torch.float32, device='cuda')
        geometry: _Geometry = _geometry(to_ray, to_uv, self._mesh(reprojection, aligned.device), mirror, (width, height),
                                        size)
        self._kernels.launch('splat', _grid(width, height), BLOCK, [ctypes.c_void_p(self._source.data_ptr()),
                             ctypes.c_void_p(self._confidence.data_ptr()), ctypes.c_void_p(self._nearest.data_ptr()), geometry],
                             stream)
        self._kernels.launch('resolve', _grid(out_w, out_h), BLOCK, [ctypes.c_void_p(self._nearest.data_ptr()),
                             ctypes.c_void_p(aligned.data_ptr()), geometry], stream)
        return aligned

    def _align_graph(self, staged: torch.Tensor, confidence: torch.Tensor | None, to_ray: np.ndarray, to_uv: np.ndarray,
                     reprojection: Reprojection | None, mirror: bool, size: tuple[int, int]) -> torch.Tensor:
        """`align` as one CUDA graph, captured once per lens, reprojection and size, with the depth and the confidence
        its inputs, which waits for the GPU once; its output is copied out, as the next frame writes it again."""
        key: tuple = (id(to_ray), id(to_uv), id(reprojection), mirror, size, tuple(staged.shape), staged.dtype)
        if self._captured is None or self._captured[0] != key:
            self._capture(key, staged, to_ray, to_uv, reprojection, mirror, size)
        assert self._captured is not None
        _, graph, source, source_confidence, aligned = self._captured
        source.copy_(staged, non_blocking=True)
        self._staged_confidence(source_confidence, confidence)
        graph.replay()
        return aligned.clone()

    def _capture(self, key: tuple, staged: torch.Tensor, to_ray: np.ndarray, to_uv: np.ndarray,
                 reprojection: Reprojection | None, mirror: bool, size: tuple[int, int]) -> None:
        self._captured = None
        source: torch.Tensor = torch.zeros(staged.shape, dtype=staged.dtype, device='cuda')
        source_confidence: torch.Tensor = torch.full(staged.shape, SURE, dtype=torch.uint8, device='cuda')
        stream: torch.cuda.Stream = torch.cuda.current_stream()
        warm_up: torch.cuda.Stream = torch.cuda.Stream()
        warm_up.wait_stream(stream)
        with torch.cuda.stream(warm_up):            # the rays, the matrices and the kernels made before the capture
            for _ in range(2):
                self.align(depth_meters(source), source_confidence, to_ray, to_uv, reprojection, mirror, size)
        stream.wait_stream(warm_up)
        graph: torch.cuda.CUDAGraph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode='thread_local'):      # the other threads' GPU work goes on
            aligned: torch.Tensor = self.align(depth_meters(source), source_confidence, to_ray, to_uv, reprojection, mirror, size)
        self._captured = (key, graph, source, source_confidence, aligned)
