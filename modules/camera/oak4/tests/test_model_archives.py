"""The archives each model chain names, which `build_pipeline` loads for its chain. Runs on a depthai 3 install."""

import unittest
from pathlib import Path

from modules.camera.oak4.models import CHAINS, ModelChain

MODELS: Path = Path('data/models')


class ModelArchivesTest(unittest.TestCase):
    def test_every_chain_but_off_names_its_archives(self) -> None:
        self.assertEqual(set(CHAINS), set(ModelChain) - {ModelChain.OFF})

    def test_the_pose_chains_pose_and_the_mask_chains_mask(self) -> None:
        self.assertEqual({chain for chain in ModelChain if chain.poses},
                         {ModelChain.POSES_L, ModelChain.POSES_M, ModelChain.POSES_MASKS_L, ModelChain.POSES_MASKS_M})
        self.assertEqual({chain for chain, models in CHAINS.items() if models.masks},
                         {ModelChain.POSES_MASKS_L, ModelChain.POSES_MASKS_M})

    def test_each_archive_is_in_the_models_folder(self) -> None:
        for chain, models in CHAINS.items():
            for archive in (models.detector, models.pose):
                if archive is not None:
                    self.assertTrue((MODELS / archive).is_file(), f'{chain.name}: {archive}')


if __name__ == '__main__':
    unittest.main()
