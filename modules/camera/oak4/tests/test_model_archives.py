"""The archives an app's camera pipeline loads from the models folder. Runs on a depthai 3 install."""

import unittest

from modules.camera.oak4.stages.models import ARCHIVES, MODELS


class ModelArchivesTest(unittest.TestCase):
    def test_each_archive_is_in_the_models_folder(self) -> None:
        for archive in ARCHIVES:
            self.assertTrue((MODELS / archive).is_file(), archive)


if __name__ == '__main__':
    unittest.main()
