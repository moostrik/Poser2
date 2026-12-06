"""The QR code: it scans back, every module is whole pixels, and its quiet zone is white."""

import unittest

import cv2

from modules.utils import QUIET_MODULES, qr_image, quiet_px

URL: str = "https://oostrik.net/smile"


class TestQr(unittest.TestCase):
    def test_the_code_scans_back_to_the_url(self):
        image = qr_image(URL, 240)
        self.assertEqual(cv2.QRCodeDetector().detectAndDecode(image)[0], URL)

    def test_whole_pixels_per_module_within_the_size(self):
        image = qr_image(URL, 240)
        self.assertEqual(image.shape[0], image.shape[1])
        self.assertLessEqual(image.shape[0], 240)
        self.assertGreater(image.shape[0], 240 * 0.8)
        self.assertEqual(image.shape[2], 3)
        self.assertTrue((image[:8] == 255).all())       # the quiet zone is white

    def test_quiet_px_is_the_white_border(self):
        image = qr_image(URL, 500)
        quiet = quiet_px(image)
        self.assertEqual(quiet % QUIET_MODULES, 0)
        self.assertTrue((image[:quiet] == 255).all())
        self.assertTrue((image[quiet] < 255).any())


if __name__ == "__main__":
    unittest.main()
