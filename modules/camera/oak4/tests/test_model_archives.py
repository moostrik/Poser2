"""The archives each model pipeline names, which `build_pipeline` loads for its model pipeline. Runs on a depthai 3 install."""

import unittest
from pathlib import Path

from modules.camera.oak4.models import PIPELINES, ModelPipeline

MODELS: Path = Path('data/models')


class ModelArchivesTest(unittest.TestCase):
    def test_every_pipeline_but_off_names_its_archives(self) -> None:
        self.assertEqual(set(PIPELINES), set(ModelPipeline) - {ModelPipeline.OFF})

    def test_the_pose_pipelines_pose_and_the_mask_pipelines_mask(self) -> None:
        self.assertEqual({model_pipeline for model_pipeline in ModelPipeline if model_pipeline.poses},
                         {ModelPipeline.POSES_L, ModelPipeline.POSES_M, ModelPipeline.POSES_MASKS_L, ModelPipeline.POSES_MASKS_M})
        self.assertEqual({model_pipeline for model_pipeline, models in PIPELINES.items() if models.masks},
                         {ModelPipeline.POSES_MASKS_L, ModelPipeline.POSES_MASKS_M})

    def test_each_archive_is_in_the_models_folder(self) -> None:
        for model_pipeline, models in PIPELINES.items():
            for archive in (models.detector, models.pose):
                if archive is not None:
                    self.assertTrue((MODELS / archive).is_file(), f'{model_pipeline.name}: {archive}')


if __name__ == '__main__':
    unittest.main()
