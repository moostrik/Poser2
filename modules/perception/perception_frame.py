"""A perception frame: one camera's moment, its image and what the models found in it, in one piece.

As the pose `Frame` carries its features, a perception frame carries its results keyed by their type: `frame[Poses]`
never raises, and a type the frame does not carry reads as its empty one (no players). Which types an app's frames
carry is the app's: `PerceptionFrameJoin` is made with them."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, Iterable, Self, TypeAlias, TypeVar, cast

import numpy as np

from modules.camera import CameraMasks
from modules.pose import FrameDict, Points2D
from modules.pose import replace as replace_frame

from . import crop
from .upload import GpuDepth, GpuImage

if TYPE_CHECKING:
    from .segmentation import ImageDict


@dataclass(frozen=True)
class PerceptionResult:
    """What one model, or the depth's upload, gives for one camera's image captured at `timestamp`; one comes for
    every image. A model's result holds None for an image it did not run on (off, or not its turn), and none for one
    with nobody in it. A result dropped before carries its players with their data None or NaN (a depth None, a mask
    None, a pose's points NaN)."""
    cam_id: int
    timestamp: float

    @classmethod
    def empty(cls, cam_id: int, timestamp: float) -> Self:
        """The result of a moment that has none: no players."""
        return cls(cam_id, timestamp)

    def dropped(self) -> Self:
        """This result with its data None or NaN, as it goes on when dropped."""
        return self


def _by_camera(poses: FrameDict | None, timestamps: dict[int, float]) -> list[tuple[int, float, FrameDict | None]]:
    """Each camera of the set with its image's capture time and its poses: none with nobody in it, None for all when
    the set was not run."""
    return [(cam_id, timestamp, None if poses is None else {track_id: pose for track_id, pose in poses.items() if pose.cam_id == cam_id})
            for cam_id, timestamp in timestamps.items()]


@dataclass(frozen=True)
class Depth(PerceptionResult):
    """The depth uploaded with the image; a frame of an app with depth waits for it."""
    depth: GpuDepth | None = None

    @classmethod
    def of(cls, depth: GpuDepth) -> Depth:
        """The uploader's depth; a dropped one carries its depth None."""
        return cls(depth.cam_id, depth.timestamp, depth if depth.depth is not None else None)

    def dropped(self) -> Depth:
        return replace(self, depth=None)


@dataclass(frozen=True)
class Poses(PerceptionResult):
    """The poses of the image's players, by track id; None where the pose model did not run."""
    poses: FrameDict | None = field(default_factory=dict)

    @classmethod
    def by_camera(cls, poses: FrameDict | None, timestamps: dict[int, float]) -> list[Poses]:
        """A pose set as one result per camera of the set (a `PoseSetCallback`'s), each stamped with its image's
        capture time."""
        return [cls(cam_id, t, cam_poses) for cam_id, t, cam_poses in _by_camera(poses, timestamps)]

    def dropped(self) -> Poses:
        if self.poses is None:
            return self
        return replace(self, poses={track_id: replace_frame(pose, {Points2D: Points2D.create_dummy()})
                                    for track_id, pose in self.poses.items()})


@dataclass(frozen=True)
class Masks(PerceptionResult):
    """The segmentation's masks of the image's players, by track id; None where the segmentation skipped the image (not
    its turn), none with nobody in it or the segmentation off, a player's mask None where its batch was dropped."""
    masks: ImageDict | None = field(default_factory=dict)

    @classmethod
    def by_camera(cls, poses: FrameDict | None, masks: ImageDict, timestamps: dict[int, float]) -> list[Masks]:
        """The segmentation's set as one result per camera of the set, each found by the pose it was cut for."""
        return [cls(cam_id, t, None if cam_poses is None else {track_id: masks[track_id] for track_id in cam_poses if track_id in masks})
                for cam_id, t, cam_poses in _by_camera(poses, timestamps)]

    def dropped(self) -> Masks:
        if self.masks is None:
            return self
        return replace(self, masks={track_id: replace(image, mask=None, foreground=None, ready=None)
                                    for track_id, image in self.masks.items()})


@dataclass(frozen=True)
class FrameMasks(PerceptionResult):
    """The camera's player masks of the image, as it found them, unfiltered: `image` uint8 (h, w) over the frame, each
    pixel the slot of the player it shows (`NO_SLOT` none), in the straight image; `slots` the players found in it. One
    comes for every image the camera's detector ran on; `image` None without a mask, or dropped."""
    image: np.ndarray | None = None
    slots: frozenset[int] = frozenset()

    @classmethod
    def of(cls, masks: CameraMasks) -> FrameMasks:
        """The camera's masks of one frame, as they came."""
        return cls(masks.cam_id, masks.timestamp, masks.image, masks.slots)

    def mask(self, slot: int) -> np.ndarray | None:
        """The player `slot`'s mask over the frame, uint8 255 where it is, else 0; None where the frame has no mask or
        the player is not in it."""
        if self.image is None or slot not in self.slots:
            return None
        return (self.image == slot).view(np.uint8) * np.uint8(255)

    def dropped(self) -> FrameMasks:
        return replace(self, image=None)


@dataclass(frozen=True)
class Crops(PerceptionResult):
    """The crop step's crops of the image's players, by track id, written; None where they were not cut, a player's
    crop None where its image was dropped."""
    crops: crop.CropImageDict | None = field(default_factory=dict)

    @classmethod
    def by_camera(cls, poses: FrameDict | None, crops: crop.CropImageDict, timestamps: dict[int, float]) -> list[Crops]:
        """The crop step's finished set (a `crop.SetCallback`'s) as one result per camera of the set, each found by
        its pose."""
        return [cls(cam_id, t, None if cam_poses is None else {track_id: crops[track_id] for track_id in cam_poses if track_id in crops})
                for cam_id, t, cam_poses in _by_camera(poses, timestamps)]

    def dropped(self) -> Crops:
        if self.crops is None:
            return self
        return replace(self, crops={track_id: replace(image, crop=None, ready=None) for track_id, image in self.crops.items()})


R = TypeVar('R', bound=PerceptionResult)


class PerceptionFrame:
    """One camera's moment: its image on the GPU, captured at `timestamp` (`CameraFrame.timestamp`), and its results
    by type."""

    __slots__ = ('_cam_id', '_timestamp', '_image', '_results')

    def __init__(self, image: GpuImage, results: Iterable[PerceptionResult] = (), timestamp: float | None = None) -> None:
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
        result: PerceptionResult | None = self._results.get(kind)
        return cast(R, result) if result is not None else kind.empty(self._cam_id, self._timestamp)

    def __contains__(self, kind: type) -> bool:
        return kind in self._results

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("PerceptionFrame is immutable")

    def __repr__(self) -> str:
        return f"PerceptionFrame(cam={self._cam_id}, t={self._timestamp:.4f}, results=[{', '.join(t.__name__ for t in self._results)}])"


PerceptionFrameCallback: TypeAlias = Callable[[PerceptionFrame], None]
