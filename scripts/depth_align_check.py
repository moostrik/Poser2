"""Does the torch depth alignment (`modules.perception.upload.depth_align`) give what the GL `DepthAlign` gives?

Takes depth frames of a recording with their recorded alignment, mirrored as the replay mirrors it, runs each through
both, level and straightened by the recorded tilt (and once by a steeper one), and compares them pixel for pixel; then
times both on the GPU. Expected: equal to the 15 bits of the float the depth keeps beside its confidence, and a handful
of border pixels taking a neighbor's depth where that rounding moves a landing point across a pixel edge.

    python scripts/depth_align_check.py [RECORDING] [--frames 40]
"""
import argparse
import sys
import time
from pathlib import Path
from typing import cast

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from OpenGL.GL import GL_NEAREST, GL_R32F, GL_R32UI, GL_RED, GL_FLOAT, GL_TEXTURE_2D, glBindTexture, glFinish, glGetTexImage  # noqa: E402

import monitor_harness as mh  # noqa: E402
from modules.camera import (DEPTH_TRACK, READINGS_TRACK, CameraTrackInfo, DepthAlignment, FrameType, Reprojection,  # noqa: E402
                           TiltCorrection, aligned_depth_size, codes_depth, depth_projection, line_readings)
from modules.recording import Captures, LineTrack, read_captures, read_line_track  # noqa: E402
from modules.gl import Image, Texture  # noqa: E402
from modules.perception import DepthAligner, depth_meters  # noqa: E402
from modules.perception.upload.map_mesh import straight_mesh  # noqa: E402
from modules.perception.upload.shaders import DepthAlign  # noqa: E402
from modules.video import PixelFormat, StreamReader  # noqa: E402

RECORDINGS = Path('apps/deep_flow/data/recordings')


def depth_frames(chunk: Path, count: int, step_mm: int) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    reader = StreamReader(0, FrameType.DEPTH, lambda _c, _t, codes, _chunk, _i: frames.append(codes_depth(codes, step_mm)) if len(frames) < count else None,
                          False, fps=1000.0, stream=DEPTH_TRACK, pixel_format=PixelFormat.GRAY12)
    reader.load(str(chunk), 0, 0, count)
    while not reader.is_loaded():
        time.sleep(0.01)
    reader.play()
    while reader.is_playing():
        time.sleep(0.01)
    reader.stop()
    reader.join()
    return frames


def gl_align(shader: DepthAlign, source: Image, mesh: Image, nearest: Texture, aligned: Texture, depth: np.ndarray,
             to_ray: np.ndarray, to_uv: np.ndarray, reprojection: Reprojection | None) -> np.ndarray:
    source.set_image(depth)
    source.update()
    if reprojection is not None:
        mesh.set_image(straight_mesh(reprojection, reprojection.size))
        mesh.update()
    shader.use(source, nearest, aligned, to_ray, to_uv, mesh if reprojection is not None else None, False)
    glFinish()
    glBindTexture(GL_TEXTURE_2D, aligned.tex_id)
    data = cast(bytes, glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT))
    glBindTexture(GL_TEXTURE_2D, 0)
    return np.frombuffer(data, np.float32).reshape(aligned.height, aligned.width)[::-1]     # texture rows run up


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('recording', nargs='?', default='20261111-123241')
    parser.add_argument('--frames', type=int, default=40)
    args = parser.parse_args()
    chunk = RECORDINGS / args.recording / '0_000.mkv'
    captures: Captures = read_captures(chunk)
    assert captures.info is not None, 'the recording has no captures'
    info = CameraTrackInfo.of({header.name: header for header in captures.info.pictures})
    assert info.alignment is not None and info.size is not None, 'the recording has no depth alignment'
    recorded: LineTrack | None = read_line_track(chunk, READINGS_TRACK)
    frames = depth_frames(chunk, args.frames, info.step_mm)
    depth_size = (frames[0].shape[1], frames[0].shape[0])
    alignment: DepthAlignment = info.alignment
    intrinsics = info.intrinsics
    to_ray, to_uv = depth_projection(alignment, depth_size)
    size = aligned_depth_size(depth_size, alignment)

    window = mh.context()
    shader = DepthAlign()
    shader.allocate()
    source = Image(interpolation=GL_NEAREST)
    mesh = Image(interpolation=GL_NEAREST)
    nearest = Texture(interpolation=GL_NEAREST)
    nearest.allocate(size[0], size[1], GL_R32UI)
    DepthAlign.clear(nearest)
    aligned = Texture(interpolation=GL_NEAREST)
    aligned.allocate(size[0], size[1], GL_R32F)

    aligner = DepthAligner()
    print(f'{args.recording}: depth {depth_size}, aligned {size}, {len(frames)} frames, mirror {info.mirror}')
    worst = 0

    # A full confidence: the GL shader takes none
    confidence = torch.full((depth_size[1], depth_size[0]), 255, dtype=torch.uint8)
    staged_confidence, gpu_confidence = confidence.pin_memory(), confidence.cuda()

    def ours(path: str, frame: np.ndarray, reprojection: Reprojection | None) -> np.ndarray:
        if path == 'kernels':
            return aligner.align_staged(torch.from_numpy(frame).pin_memory(), staged_confidence, to_ray, to_uv, reprojection, False, size)[..., 0].cpu().numpy()
        return aligner.align(depth_meters(torch.from_numpy(frame.astype(np.int32)).cuda()), gpu_confidence, to_ray, to_uv, reprojection, False, size)[..., 0].cpu().numpy()

    for path in ('torch', 'kernels'):
        for label, extra in (('level', None), ('recorded tilt', 0.0), ('tilt + 15 deg', 15.0)):
            differing, rounding, largest, landed = 0, 0.0, 0.0, 0
            for i, frame in enumerate(frames):
                reprojection: Reprojection | None = None
                if extra is not None:
                    readings = line_readings(recorded.samples[i]) if recorded is not None and i < len(recorded.samples) else None
                    tilt = readings.tilt if readings is not None else 0.0
                    roll = readings.roll if readings is not None else 0.0
                    correction = TiltCorrection(True)
                    correction.update(tilt + extra, roll, intrinsics, info.size)
                    reprojection = correction.reprojection
                meters = frame.astype(np.float32) / 1000.0
                want = gl_align(shader, source, mesh, nearest, aligned, meters, to_ray, to_uv, reprojection)
                got = ours(path, frame, reprojection)
                diff = np.abs(got - want)
                border = diff > 0.001                   # a neighbor's depth, not a rounding
                differing += int(border.sum())
                both = (want > 0.0) & (got > 0.0) & ~border
                if both.any():
                    rounding = max(rounding, float((diff[both] / want[both]).max()))
                largest = max(largest, float(diff.max()))
                landed += int((want > 0.0).sum())
            print(f'{path:7} {label:14}: {differing} of {landed} pixels with depth differ by over 1 mm over {len(frames)} frames '
                  f'(largest {largest:.4f} m); the rest within {rounding:.1e} of the depth')
            worst = max(worst, differing)

    # GPU time per frame, each alone: torch from meters on the GPU; the kernels from the pinned millimeters, the copy included
    meters_np = frames[0].astype(np.float32) / 1000.0
    tensor = depth_meters(torch.from_numpy(frames[0].astype(np.int32)).cuda())
    staged = torch.from_numpy(frames[0]).pin_memory()
    timings: dict[str, float] = {}
    for path, run in (('torch', lambda: aligner.align(tensor, gpu_confidence, to_ray, to_uv, None, False, size)),
                      ('kernels', lambda: aligner.align_staged(staged, staged_confidence, to_ray, to_uv, None, False, size))):
        for _ in range(10):
            run()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(200):
            run()
        end.record()
        torch.cuda.synchronize()
        timings[path] = start.elapsed_time(end) / 200
    for _ in range(10):
        gl_align(shader, source, mesh, nearest, aligned, meters_np, to_ray, to_uv, None)
    t0 = time.perf_counter()
    for _ in range(200):
        shader.use(source, nearest, aligned, to_ray, to_uv, None, False)
    glFinish()
    gl_ms = (time.perf_counter() - t0) * 1000.0 / 200
    print(f"per frame: torch {timings['torch']:.3f} ms, kernels {timings['kernels']:.3f} ms (GPU, with the copy), GL {gl_ms:.3f} ms (wall, the shader alone)")
    return 1 if worst > 5 * args.frames else 0      # more than a few border pixels a frame is a real difference


if __name__ == '__main__':
    sys.exit(main())
