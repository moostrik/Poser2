"""Finding a Vimba camera and setting it up through the vendored binding: the camera, its user set and packet size,
and why it could not be had (`NoCamera`); `VIMBA_ERROR` says why the binding did not load."""

import logging
import time
from dataclasses import dataclass
from typing import Any

from modules.utils import Waker

try:
    from vendor.vimbapython import Vimba, FrameStatus, AllocationMode, VimbaCameraError, VimbaFeatureError
    VIMBA_ERROR: str | None = None      # why the binding did not load; None when it did
except Exception as e:                  # the Vimba SDK is not installed on this machine
    VIMBA_ERROR = str(e)

logger = logging.getLogger(__name__)

COMMAND_TIMEOUT: float = 5.0    # s a camera command may take before the setup gives up
COMMAND_POLL: float = 0.001     # s between two looks at whether a command is done


@dataclass
class CameraSetup:
    """What the camera was set up with at open: the region of interest its user set holds and the
    packet size the path accepted."""
    packet_size: int
    width: int
    height: int
    offset_x: int
    offset_y: int

    @property
    def region(self) -> str:
        return f'{self.width}x{self.height} at {self.offset_x},{self.offset_y}'


class NoCamera(Exception):
    """The camera was not found or could not be set up; the message says why."""


def get_camera(serial: str | None) -> Any:
    """The Vimba camera with the serial, or the first one found; raises NoCamera when there is none."""
    with Vimba.get_instance() as vimba:
        cams = vimba.get_all_cameras()
        if not cams:
            raise NoCamera('no camera found')

        if serial:
            try:
                return vimba.get_camera_by_id(serial)

            except VimbaCameraError:
                logger.warning('Vimba camera %s not found, taking the first', serial)

        return cams[0]


def wait_done(command: Any, waker: Waker, name: str) -> None:
    """Until the camera has run `command`; NoCamera at a stop (the waker set) or after COMMAND_TIMEOUT."""
    deadline: float = time.perf_counter() + COMMAND_TIMEOUT
    while not command.is_done():
        if time.perf_counter() > deadline:
            raise NoCamera(f'{name} not done after {COMMAND_TIMEOUT:.0f} s')
        if waker.wait(time.perf_counter() + COMMAND_POLL):
            raise NoCamera(f'stopped during {name}')


def setup_camera(camera: Any, user_set: str | None, waker: Waker) -> CameraSetup:
    """Load the user set and let the camera take the largest packet the path accepts; returns that
    packet size with the region of interest the set holds. Raises NoCamera when the camera can't be
    opened or set up, or the waker is set during it."""
    with Vimba.get_instance():
        try:
            with camera:
                if user_set:
                    try:
                        feature = camera.get_feature_by_name('UserSetSelector')
                        feature.set(user_set)
                        cmd = camera.get_feature_by_name('UserSetLoad')
                        cmd.run()
                        wait_done(cmd, waker, 'UserSetLoad')
                    except VimbaFeatureError:
                        raise NoCamera(f'camera [{camera.get_id()}] failed to load {user_set} from flash')

                # after the user set: it holds a packet size of its own and would put that back
                try:
                    camera.GVSPAdjustPacketSize.run()
                    wait_done(camera.GVSPAdjustPacketSize, waker, 'GVSPAdjustPacketSize')
                except (AttributeError, VimbaFeatureError):
                    raise NoCamera(f'camera [{camera.get_id()}] could not set its packet size')

                def read(name: str) -> int:
                    return int(camera.get_feature_by_name(name).get())

                return CameraSetup(read('GevSCPSPacketSize'), read('Width'), read('Height'), read('OffsetX'), read('OffsetY'))
        except NoCamera:
            raise
        except Exception as e:
            raise NoCamera(f'could not access the camera (already in use?): {e}')
