"""An inference frame: one camera's moment, its image and what the models found in it, in one piece.

As the pose `Frame` carries its features, an inference frame carries its results keyed by their type: `frame[Poses]`
never raises, and a type the frame does not carry reads as its empty one (no players). Which types an app's frames
carry is the app's: `InferenceFrameSync` is made with them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Iterable, Self, TypeAlias, TypeVar, cast

from modules.pose import FrameDict

from .preprocessing import GpuDepth, GpuImage, crop

if TYPE_CHECKING:
    from .segmentation import ImageDict


@dataclass(frozen=True)
class InferenceResult:
    """What one model, or the depth's upload, gives for one camera's image captured at `timestamp`; `missing` when it
    did not run on it (dropped before), which carries nothing."""
    cam_id: int
    timestamp: float
    missing: bool = False

    @classmethod
    def empty(cls, cam_id: int, timestamp: float) -> Self:
        """The result of a moment that has none: no players."""
        return cls(cam_id, timestamp)

    @classmethod
    def missed(cls, cam_id: int, timestamp: float) -> Self:
        """The result of a moment it did not run on."""
        return cls(cam_id, timestamp, True)


def _by_camera(poses: FrameDict) -> dict[int, tuple[float, FrameDict]]:
    """The poses by camera, each camera's with its image's capture time."""
    by_cam: dict[int, FrameDict] = {}
    for track_id, pose in poses.items():
        by_cam.setdefault(pose.cam_id, {})[track_id] = pose
    return {cam_id: (max(pose.timestamp for pose in cam_poses.values()), cam_poses) for cam_id, cam_poses in by_cam.items()}


@dataclass(frozen=True)
class Depth(InferenceResult):
    """The depth uploaded with the image; a frame of an app with depth waits for it."""
    depth: GpuDepth | None = None

    @classmethod
    def of(cls, depth: GpuDepth) -> Depth:
        return cls(depth.cam_id, depth.timestamp, False, depth)


@dataclass(frozen=True)
class Poses(InferenceResult):
    """The poses of the image's players, by track id."""
    poses: FrameDict = field(default_factory=dict)

    @classmethod
    def by_camera(cls, poses: FrameDict, missing: bool = False) -> list[Poses]:
        """A pipeline stage's poses as one result per camera, each stamped with its image's capture time; `missing`
        for the stage's missing poses (a moment dropped before), which carry none."""
        return [cls(cam_id, t, True) if missing else cls(cam_id, t, False, cam_poses)
                for cam_id, (t, cam_poses) in _by_camera(poses).items()]


@dataclass(frozen=True)
class Masks(InferenceResult):
    """The segmentation's masks of the image's players, by track id."""
    masks: ImageDict = field(default_factory=dict)

    @classmethod
    def by_camera(cls, poses: FrameDict, masks: ImageDict) -> list[Masks]:
        """The segmentation's masks as one result per camera, each found by the pose it was cut for; a camera whose
        poses have no masks (a batch that did not run) as missing."""
        results: list[Masks] = []
        for cam_id, (t, cam_poses) in _by_camera(poses).items():
            cam_masks: ImageDict = {track_id: masks[track_id] for track_id in cam_poses if track_id in masks}
            results.append(cls(cam_id, t, False, cam_masks) if cam_masks else cls(cam_id, t, True))
        return results


@dataclass(frozen=True)
class Crops(InferenceResult):
    """The crop step's crops of the image's players, by track id, written."""
    crops: crop.CropImageDict = field(default_factory=dict)

    @classmethod
    def by_camera(cls, poses: FrameDict, crops: crop.CropImageDict) -> list[Crops]:
        """The crop step's finished crops as one result per camera, each found by its pose; a camera whose poses have
        no crops (a set dropped before) as missing."""
        results: list[Crops] = []
        for cam_id, (t, cam_poses) in _by_camera(poses).items():
            cam_crops: crop.CropImageDict = {track_id: crops[track_id] for track_id in cam_poses if track_id in crops}
            results.append(cls(cam_id, t, False, cam_crops) if cam_crops else cls(cam_id, t, True))
        return results


R = TypeVar('R', bound=InferenceResult)


class InferenceFrame:
    """One camera's moment: its image on the GPU, captured at `timestamp` (`CameraFrame.timestamp`), and its results
    by type."""

    __slots__ = ('_cam_id', '_timestamp', '_image', '_results')

    def __init__(self, image: GpuImage, results: Iterable[InferenceResult] = (), timestamp: float | None = None) -> None:
        object.__setattr__(self, '_cam_id', image.cam_id)
        object.__setattr__(self, '_timestamp', image.timestamp if timestamp is None else timestamp)
        object.__setattr__(self, '_image', image)
        object.__setattr__(self, '_results', {type(result): result for result in results})

    @property
    def cam_id(self) -> int:
        return self._cam_id

    @property
    def timestamp(self) -> float:
        return self._timestamp

    @property
    def image(self) -> GpuImage:
        return self._image

    def __getitem__(self, kind: type[R]) -> R:
        """The result of that type; its empty one when the frame does not carry it."""
        result: InferenceResult | None = self._results.get(kind)
        return cast(R, result) if result is not None else kind.empty(self._cam_id, self._timestamp)

    def __contains__(self, kind: type) -> bool:
        return kind in self._results

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("InferenceFrame is immutable")

    def __repr__(self) -> str:
        return f"InferenceFrame(cam={self._cam_id}, t={self._timestamp:.4f}, results=[{', '.join(t.__name__ for t in self._results)}])"


InferenceFrameCallback: TypeAlias = Callable[[InferenceFrame], None]
