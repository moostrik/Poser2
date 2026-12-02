"""The archives each model chain names, which `build_pipeline` loads for its chain. Runs on a depthai 3 install."""

import unittest

from modules.camera import ModelChain
from modules.camera.oak4.models import DETECTOR_ARCHIVES, DetectorModel, model_archives, require_detector, RTMPOSE_ARCHIVES
from modules.pose import PoseModel


class ModelArchivesTest(unittest.TestCase):
    def test_each_chain_names_its_archives(self) -> None:
        for model in PoseModel:
            for detector in DetectorModel:
                self.assertEqual(model_archives(ModelChain.OFF, model, detector), (None, None))
                self.assertEqual(model_archives(ModelChain.TWO_MODELS, model, detector),
                                 (RTMPOSE_ARCHIVES[model], DETECTOR_ARCHIVES[detector]))
                self.assertEqual(model_archives(ModelChain.DETECTOR, model, detector), (None, DETECTOR_ARCHIVES[detector]))

    def test_each_model_has_an_archive_of_its_own(self) -> None:
        self.assertEqual(len(set(RTMPOSE_ARCHIVES.values())), len(PoseModel))
        self.assertEqual(len(set(DETECTOR_ARCHIVES.values())), len(DetectorModel))

    def test_the_segmentation_detector_runs_in_the_two_model_chain_only(self) -> None:
        require_detector(ModelChain.TWO_MODELS, DetectorModel.YOLO26N_SEG)
        require_detector(ModelChain.TWO_MODELS, DetectorModel.YOLO26N)
        for chain in (ModelChain.OFF, ModelChain.DETECTOR):
            require_detector(chain, DetectorModel.YOLO26N)
            with self.assertRaisesRegex(ValueError, 'YOLO26N_SEG runs in model_chain TWO_MODELS only'):
                require_detector(chain, DetectorModel.YOLO26N_SEG)


if __name__ == '__main__':
    unittest.main()
