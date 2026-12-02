"""The join of the segmentation's crops and the camera's player masks of their images."""

from collections.abc import Callable
from typing import TypeAlias

from modules.camera import CameraMasks
from modules.pose import FrameDict

from ..preprocessing import crop

Joined: TypeAlias = tuple[FrameDict, crop.CropImageDict, dict[int, CameraMasks | None]]    # the poses, their crops, each camera's masks; None missing

SAME_CAPTURE: float = 1e-4              # s: two stamps of one capture differ by less
MASKS_KEPT: int = 16                    # masks kept per camera for crops that come after them


class MaskJoin:
    """Puts each batch of crops together with the masks of its images, by camera and capture time, and hands the
    batches on in the order they came: a batch waits for its masks, and the newer ones wait behind it. Each camera's
    masks come in capture order, so a mask still missing once a newer one of its camera came never comes, nor does one
    once `keep` batches wait: the batch goes on with it None, counted (`on_missing`). Masks may come before their crops;
    the newest `MASKS_KEPT` of each camera are kept. Not thread safe: its owner's thread calls it."""

    def __init__(self, keep: int = 4, on_missing: Callable[[int], None] | None = None) -> None:
        self.keep: int = keep
        self.on_missing: Callable[[int], None] | None = on_missing
        self._batches: list[tuple[FrameDict, crop.CropImageDict]] = []
        self._masks: dict[int, list[CameraMasks]] = {}      # per camera, in capture order

    def put_batch(self, poses: FrameDict, crops: crop.CropImageDict) -> list[Joined]:
        """A batch of crops; the batches that go out after it, in order."""
        self._batches.append((poses, crops))
        return self._release()

    def put_masks(self, masks: CameraMasks) -> list[Joined]:
        """A camera's masks of one frame; the batches that go out after them, in order."""
        kept: list[CameraMasks] = self._masks.setdefault(masks.cam_id, [])
        kept.append(masks)
        del kept[:-MASKS_KEPT]
        return self._release()

    def _find(self, cam_id: int, timestamp: float) -> tuple[CameraMasks | None, bool]:
        """The masks of a camera's capture, and whether they may still come."""
        kept: list[CameraMasks] = self._masks.get(cam_id, [])
        for masks in kept:
            if abs(masks.timestamp - timestamp) < SAME_CAPTURE:
                return masks, False
        return None, not kept or kept[-1].timestamp < timestamp

    def _release(self) -> list[Joined]:
        out: list[Joined] = []
        while self._batches:
            poses, crops = self._batches[0]
            captures: dict[int, float] = {pose.cam_id: pose.timestamp for pose in poses.values()}
            found: dict[int, CameraMasks | None] = {}
            waits: bool = False
            for cam_id, timestamp in captures.items():
                found[cam_id], may_come = self._find(cam_id, timestamp)
                waits = waits or (found[cam_id] is None and may_come)
            if waits and len(self._batches) <= self.keep:
                break
            self._batches.pop(0)
            missing: int = sum(1 for masks in found.values() if masks is None)
            if missing and self.on_missing is not None:
                self.on_missing(missing)
            for cam_id, timestamp in captures.items():             # the older ones serve no later batch
                self._masks[cam_id] = [m for m in self._masks.get(cam_id, []) if m.timestamp > timestamp - SAME_CAPTURE]
            out.append((poses, crops, found))
        return out
