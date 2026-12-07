"""The segmenter's queue on its own thread, with a fake model: a batch replaced while the model runs is
counted and reaches no callback; the batches it ran reach the callbacks from its thread; every player's memory is
cleared each `reset_interval` batches while `reset_enabled`, kept with its birth through a dropped image, and let go
with its id."""

import threading
import unittest

import torch

from modules.perception import PersonSegmenterModel, Runtime, ScheduledRunnerSettings, crop, segmentation
from modules.pose import BBox, Frame
from modules.perception.segmentation.recurrent_state import RecurrentState
from modules.utils import Rect


class States(dict):
    """The segmenter's recurrent states, its clears counted."""
    resets: int = 0

    def clear(self) -> None:
        self.resets += 1
        super().clear()


class FakeModel:
    """The segmenter's model steps without a GPU: its `_infer`, blocking until released."""
    def __init__(self) -> None:
        self.running = threading.Event()
        self.release = threading.Event()

    def infer(self, images: list[torch.Tensor], track_ids: list[int], births: list[float | None],
              ready: torch.cuda.Event | None) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]:
        self.running.set()
        self.release.wait(2.0)
        n = len(images)
        return torch.zeros((n, 1, 1)), torch.zeros((n, 3, 1, 1)), WRITTEN


WRITTEN = torch.cuda.Event()      # the model's event, recorded after its last step


def crop_image() -> crop.Image:
    return crop.Image(crop=torch.zeros(1))


class SegmenterTest(unittest.TestCase):
    def test_a_batch_replaced_while_the_model_runs_is_counted_and_goes_on_with_its_masks_none(self) -> None:
        settings = segmentation.PersonSegmenterSettings(reset_interval=2)
        settings.runner.runtime = Runtime.ONNX
        settings.initialize()
        segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, settings, 1, (6, 8), 1)
        runner = FakeModel()
        states = States()
        segmenter.setup = lambda stream: None
        segmenter._infer = runner.infer
        segmenter._states = states
        told: list[tuple[list[int], str]] = []
        done = threading.Event()

        events: list[object] = []
        empty: list[list[bool]] = []

        def on_masks(poses, masks, timestamps) -> None:
            told.append((sorted(masks), threading.current_thread().name))
            events.extend(image.ready for image in masks.values() if image.mask is not None)
            empty.append([image.mask is None for image in masks.values()])
            if len(told) == 3:
                done.set()

        segmenter.add_segmentation_callback(on_masks)
        segmenter.start()
        try:
            for _ in range(200):
                if segmenter.is_ready:
                    break
                threading.Event().wait(0.01)
            frame = Frame(track_id=0, cam_id=0, timestamp=1.0, features={BBox: BBox.from_rect(Rect(0.0, 0.0, 1.0, 1.0))})
            segmenter.submit({0: frame}, {0: crop_image()}, {0: 1.0})           # runs
            self.assertTrue(runner.running.wait(2.0))
            segmenter.submit({1: frame}, {1: crop_image()}, {0: 1.0})           # waits
            segmenter.submit({2: frame}, {2: crop_image()}, {0: 1.0})           # replaces it
            runner.release.set()
            self.assertTrue(done.wait(2.0))
        finally:
            segmenter.stop()

        self.assertEqual(segmenter.runner.dropped, 1)
        self.assertEqual([ids for ids, _ in told], [[0], [1], [2]])     # the replaced one in its place
        self.assertEqual(empty, [[False], [True], [False]])                # its player's mask None
        self.assertTrue(all(name == 'PersonSegmenter' for _, name in told))
        self.assertTrue(events and all(event is WRITTEN for event in events))    # every image carries the runner's event
        self.assertEqual(states.resets, 1)                     # at the second batch


    def test_a_failed_run_is_counted_and_goes_on_once_with_its_masks_none(self) -> None:
        settings = segmentation.PersonSegmenterSettings()
        settings.runner.runtime = Runtime.ONNX
        settings.initialize()
        segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, settings, 1, (6, 8), 1)

        def fail(images, track_ids, births, ready) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]:
            raise ValueError("fails")
        segmenter.setup = lambda stream: None
        segmenter._infer = fail
        told: list = []
        segmenter.add_segmentation_callback(lambda poses, masks, timestamps: told.append(masks))
        segmenter.start()
        try:
            with self.assertLogs('modules.utils.stage', 'ERROR'):
                segmenter.submit({0: Frame(track_id=0, cam_id=0, timestamp=1.0)}, {0: crop_image()}, {0: 1.0})
                self.assertTrue(segmenter.runner.settle())
        finally:
            segmenter.stop()
        self.assertEqual((len(told), told[0][0].mask, segmenter.runner.dropped), (1, None, 1))


class MemoryTest(unittest.TestCase):
    """Each player's memory, run on the segmenter's thread's step (`_process`) with a model that keeps it."""

    def setUp(self) -> None:
        self.settings = segmentation.PersonSegmenterSettings(reset_interval=1)
        self.settings.runner.runtime = Runtime.ONNX
        self.settings.initialize()
        self.settings.reset_enabled = False
        self.segmenter = segmentation.PersonSegmenter(PersonSegmenterModel.RVM, self.settings, 2, (6, 8), 1)
        self.segmenter._infer = self.infer
        self.segmenter.runner.put = lambda key, item: self.segmenter.process({key: item})     # run at once, on this thread
        self.remembered: list[dict[int, float | None]] = []     # per run: the births of the memories it went on from
        self.told: list[tuple[set[int] | None, dict[int, float]]] = []     # per set: the players answered, None not run
        self.segmenter.add_segmentation_callback(
            lambda poses, masks, timestamps: self.told.append((None if poses is None else set(masks), timestamps)))

    def infer(self, images: list[torch.Tensor], track_ids: list[int], births: list[float | None],
              ready: torch.cuda.Event | None) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]:
        states = self.segmenter._states
        self.remembered.append({t: states[t].created_at for t in track_ids if t in states})
        for t, birth in zip(track_ids, births):
            states[t] = RecurrentState(birth, *(torch.zeros(1) for _ in range(4)))
        n = len(images)
        return torch.zeros((n, 1, 1)), torch.zeros((n, 3, 1, 1)), WRITTEN

    def run_batch(self, crops: dict[int, float | None], players: set[int] | None = None) -> None:
        """One batch: a crop per player in `crops` born at its value, None for a dropped image; `players` the poses,
        those of `crops` by default."""
        ids: set[int] = set(crops) if players is None else players
        poses = {t: Frame(track_id=t, cam_id=0, timestamp=1.0) for t in ids}
        images = {t: crop.Image(crop=torch.zeros(1) if birth is not None else None, created_at=birth) for t, birth in crops.items()}
        self.segmenter.submit(poses, images, {0: 1.0})

    def test_a_new_birth_on_the_id_starts_from_zero(self) -> None:
        self.run_batch({0: 1.0})
        self.run_batch({0: 1.0})
        self.run_batch({0: 2.0})
        self.assertEqual(self.remembered, [{}, {0: 1.0}, {}])

    def test_a_dropped_image_keeps_the_memory(self) -> None:
        self.run_batch({0: 1.0})
        self.run_batch({0: None})        # its image dropped
        self.run_batch({0: 1.0})
        self.assertEqual(self.remembered, [{}, {0: 1.0}])

    def test_an_id_no_longer_among_the_poses_lets_it_go(self) -> None:
        self.run_batch({0: 1.0, 1: 1.0})
        self.run_batch({1: 1.0})
        self.run_batch({0: 1.0, 1: 1.0})
        self.assertEqual(self.remembered, [{}, {1: 1.0}, {1: 1.0}])

    def test_a_set_off_its_turn_is_answered_none_and_keeps_the_memory(self) -> None:
        self.run_batch({0: 1.0})
        self.segmenter.submit(None, {}, {0: 2.0, 1: 2.0})         # not its turn
        self.run_batch({0: 1.0})
        self.assertEqual(self.remembered, [{}, {0: 1.0}])
        self.assertEqual(self.told, [({0}, {0: 1.0}), (None, {0: 2.0, 1: 2.0}), ({0}, {0: 1.0})])

    def test_off_it_answers_no_masks_and_lets_the_memories_go(self) -> None:
        self.run_batch({0: 1.0})
        self.settings.enabled = False
        self.run_batch({0: 1.0})
        self.settings.enabled = True
        self.run_batch({0: 1.0})
        self.assertEqual(self.remembered, [{}, {}])
        self.assertEqual(self.told, [({0}, {0: 1.0}), (set(), {0: 1.0}), ({0}, {0: 1.0})])

    def test_the_reset_clears_it_only_when_enabled(self) -> None:
        self.run_batch({0: 1.0})
        self.run_batch({0: 1.0})
        self.settings.reset_enabled = True
        self.run_batch({0: 1.0})
        self.assertEqual(self.remembered, [{}, {0: 1.0}, {}])


class ModelFileTest(unittest.TestCase):
    def test_the_runtime_picks_the_file_each_in_its_own_folder(self) -> None:
        settings = ScheduledRunnerSettings(onnx_path='onnx_folder', engine_path='engine_folder')
        self.assertEqual(settings.model_file(PersonSegmenterModel.RVM.card.name), 'engine_folder/rvm_mobilenetv3_640x480_fp16.trt')
        settings.runtime = Runtime.ONNX
        self.assertEqual(settings.model_file(PersonSegmenterModel.RVM.card.name), 'onnx_folder/rvm_mobilenetv3_640x480_fp16.onnx')


class CropSizeTest(unittest.TestCase):
    def test_the_crop_is_the_sources_rows_at_three_to_four(self) -> None:
        self.assertEqual(segmentation.crop_size(800), (600, 800))
        self.assertEqual(segmentation.crop_size(720), (540, 720))
        self.assertEqual(segmentation.crop_size(1072), (804, 1072))


if __name__ == '__main__':
    unittest.main()
