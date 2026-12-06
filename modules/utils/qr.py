"""A QR code as an image, every module whole pixels, with the standard's quiet zone."""

import cv2
import numpy as np

QUIET_MODULES: int = 4      # white modules around the code: scanners need them (the QR standard's quiet zone)


def qr_image(text: str, size: int) -> np.ndarray:
    """The QR code of `text` with its quiet zone, black on white, as a BGR image of at most `size` pixels
    square: every module is a whole number of pixels, so the code stays sharp."""
    params = cv2.QRCodeEncoder.Params()
    params.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    modules: np.ndarray = cv2.QRCodeEncoder.create(params).encode(text)
    # OpenCV adds a narrower border of its own: crop to the code, then add the standard one
    dark = np.argwhere(modules < 128)
    (top, left), (bottom, right) = dark.min(axis=0), dark.max(axis=0) + 1
    modules = np.pad(modules[top:bottom, left:right], QUIET_MODULES, constant_values=255)
    scale: int = max(1, size // modules.shape[0])
    image: np.ndarray = np.kron(modules, np.ones((scale, scale), np.uint8))
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def quiet_px(image: np.ndarray) -> int:
    """The width of a QR image's white border (`qr_image`): the code itself starts this far in."""
    return int(np.argmax(image.min(axis=(1, 2)) < 255))
