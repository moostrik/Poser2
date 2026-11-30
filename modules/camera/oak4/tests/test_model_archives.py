"""The archives each model chain names, which `build_pipeline` loads for its chain. Runs on a depthai 3 install."""

import unittest

from modules.camera import ModelChain
from modules.camera.oak4.models import model_archives, PERSON_DETECTOR_ARCHIVE, POSE_ARCHIVE, RTMPOSE_ARCHIVES
from modules.pose import PoseModel


class ModelArchivesTest(unittest.TestCase):
    def test_each_chain_names_its_archives(self) -> None:
        for model in PoseModel:
            self.assertEqual(model_archives(ModelChain.OFF, model), (None, None))
            self.assertEqual(model_archives(ModelChain.ONE_MODEL, model), (POSE_ARCHIVE, None))
            self.assertEqual(model_archives(ModelChain.TWO_MODELS, model), (RTMPOSE_ARCHIVES[model], PERSON_DETECTOR_ARCHIVE))
            self.assertEqual(model_archives(ModelChain.DETECTOR, model), (None, PERSON_DETECTOR_ARCHIVE))

    def test_each_pose_model_has_an_archive_of_its_own(self) -> None:
        self.assertEqual(len(set(RTMPOSE_ARCHIVES.values())), len(PoseModel))


if __name__ == '__main__':
    unittest.main()
