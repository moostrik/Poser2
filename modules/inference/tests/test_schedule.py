"""The schedule of the inference stage's models: the sets the crop step cuts and the sets the person detector runs, by
their intervals and the detector's offset, and the OC-SORT tracker behind the detector, which hears nothing of a set the
detector skips. The stage's job is called on the test's thread, with the detector's stub model (ONNX Runtime's CUDA
provider)."""

import os
import tempfile
import unittest

import torch

from modules.inference import CropExtractor, CropExtractorSettings, Inference, InferenceSettings
from modules.inference.person import PersonDetector, PersonDetectorSettings, Resolution
from modules.inference.person.tests.test_person_detector import MODEL_FILE, uploaded, write_stub_model
from modules.inference.pose.pose_set import PoseSetCallbackMixin
from modules.tracker import OcSortTracker

from .wait import wait_for

SETS: int = 6


class FakePoses(PoseSetCallbackMixin):
    """A producer of poses."""


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class ScheduleTest(unittest.TestCase):
    def setUp(self) -> None:
        folder: str = tempfile.mkdtemp()
        write_stub_model(os.path.join(folder, MODEL_FILE))
        self.settings = PersonDetectorSettings(onnx_path=folder)
        self.settings.initialize()
        self.detector = PersonDetector(self.settings, Resolution.R512X448)
        tracker = OcSortTracker(0)
        self.heard: list[tuple[float, int]] = []                # each message's capture time and its track's age
        tracker.add_tracklet_callback(lambda message: self.heard.append((message.timestamp, message.tracklets[0].age)))
        self.detector.add_detection_callback(tracker.submit_detection)
        self.detector.start()
        self.assertTrue(wait_for(lambda: self.detector.is_ready))

        self.crop_settings = CropExtractorSettings()
        self.crop_settings.initialize()
        crops = CropExtractor((self.crop_settings, 192, 256))
        self.cut: list[float] = []
        crops.add_set_callback(lambda frames, images, timestamps: self.cut.append(timestamps[0]))
        self.inference = Inference(InferenceSettings(), 1, crops, FakePoses(), self.detector)

    def tearDown(self) -> None:
        self.detector.stop()

    def run_sets(self, dropped: int | None = None) -> None:
        """Sets 0 to `SETS` - 1, each captured at its number; set `dropped` has no image."""
        for index in range(SETS):
            timestamp = float(index)
            image = uploaded(0, 448, 512, timestamp)
            heard: int = len(self.heard)
            due: bool = self.detector.is_due(index) and index != dropped
            if index == dropped:
                self.inference._run(({0: None}, {0: timestamp}, None))
            else:
                self.inference._run(({0: image.image}, {0: timestamp}, image.ready))
            if due:
                self.assertTrue(wait_for(lambda: len(self.heard) > heard))      # run before the next one comes

    def test_the_intervals_and_the_offset_say_which_sets_each_model_runs(self) -> None:
        for interval, offset, crop_interval, detected, cut in (
                (1, 0, 1, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]),
                (1, 1, 1, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]),
                (1, 0, 2, [0, 1, 2, 3, 4, 5], [0, 2, 4]),
                (2, 0, 2, [0, 2, 4], [0, 2, 4]),
                (2, 1, 2, [1, 3, 5], [0, 2, 4]),
                (2, 1, 1, [1, 3, 5], [0, 1, 2, 3, 4, 5])):
            with self.subTest(interval=interval, offset=offset, crop_interval=crop_interval):
                self.tearDown()
                self.setUp()
                self.settings.interval, self.settings.offset = interval, offset
                self.crop_settings.interval = crop_interval
                self.run_sets()
                self.detector.stop()                        # what is still on its way has arrived
                # a message a run and no other: a skipped set is no miss, and does not age the track
                self.assertEqual(self.heard, [(float(index), age) for age, index in enumerate(detected, 1)])
                self.assertEqual(self.cut, [float(index) for index in cut])

    def test_a_dropped_set_counts_so_the_turns_stay_apart(self) -> None:
        self.settings.interval, self.settings.offset, self.crop_settings.interval = 2, 1, 2
        self.run_sets(dropped=1)
        self.detector.stop()
        self.assertEqual([timestamp for timestamp, _ in self.heard], [3.0, 5.0])
        self.assertEqual(self.cut, [0.0, 2.0, 4.0])


if __name__ == '__main__':
    unittest.main()
