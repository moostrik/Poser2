"""The suppression before the tracker, as its Script runs it. Runs on a depthai 3 install, without a device."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from modules.camera.oak4.stages.nms import DETECTIONS, GROUPED, KEPT, SETTINGS, nms_script, pack_overlap, suppress


def detection(label: int, confidence: float, x0: float, y0: float, x1: float, y1: float) -> SimpleNamespace:
    return SimpleNamespace(label=label, confidence=confidence, xmin=x0, ymin=y0, xmax=x1, ymax=y1)


class SuppressTest(unittest.TestCase):
    def test_a_less_confident_overlapping_box_is_kept_as_the_more_confident(self) -> None:
        boxes = [(0, 0.8, 0.0, 0.0, 1.0, 0.9), (0, 0.9, 0.0, 0.0, 1.0, 1.0), (0, 0.7, 2.0, 2.0, 3.0, 3.0)]
        self.assertEqual(suppress(boxes, 0.5), [1, 1, 2])

    def test_an_overlap_at_the_threshold_keeps_both(self) -> None:
        boxes = [(0, 0.9, 0.0, 0.0, 2.0, 1.0), (0, 0.8, 1.0, 0.0, 3.0, 1.0)]     # overlap 1/3
        self.assertEqual(suppress(boxes, 1 / 3), [0, 1])
        self.assertEqual(suppress(boxes, 0.3), [0, 0])

    def test_boxes_of_two_labels_never_suppress_each_other(self) -> None:
        self.assertEqual(suppress([(0, 0.9, 0.0, 0.0, 1.0, 1.0), (1, 0.95, 0.0, 0.0, 1.0, 1.0)], 0.5), [0, 1])


class NmsScriptTest(unittest.TestCase):
    def run_script(self, detections: list[SimpleNamespace], setting: bytes | None) -> dict[str, list]:
        sent: dict[str, list] = {KEPT: [], GROUPED: []}
        message = MagicMock()
        message.detections = detections
        setting_message = MagicMock(**{'getData.return_value': setting}) if setting is not None else None
        node = MagicMock()
        node.inputs = {DETECTIONS: MagicMock(**{'get.side_effect': [message, StopIteration]}),
                       SETTINGS: MagicMock(**{'tryGet.return_value': setting_message})}
        node.outputs = {name: MagicMock(**{'send.side_effect': lambda m, name=name: sent[name].append(m)}) for name in sent}
        exec(nms_script(0.5), {'node': node, 'ImgDetections': lambda: MagicMock()})
        node.error.assert_called_once()             # the end of the fed messages
        return sent

    def test_the_tracker_gets_the_kept_and_the_host_each_one_s_group(self) -> None:
        sent = self.run_script([detection(0, 0.8, 0.0, 0.0, 1.0, 0.9), detection(0, 0.9, 0.0, 0.0, 1.0, 1.0)], None)
        self.assertEqual([d.confidence for d in sent[KEPT][0].detections], [0.9])
        self.assertEqual([d.label for d in sent[GROUPED][0].detections], [1, 1])

    def test_the_overlap_sent_replaces_the_one_built_in(self) -> None:
        boxes = [detection(0, 0.9, 0.0, 0.0, 2.0, 1.0), detection(0, 0.8, 1.0, 0.0, 3.0, 1.0)]     # overlap 1/3
        self.assertEqual(len(self.run_script(boxes, None)[KEPT][0].detections), 2)
        boxes = [detection(0, 0.9, 0.0, 0.0, 2.0, 1.0), detection(0, 0.8, 1.0, 0.0, 3.0, 1.0)]
        self.assertEqual(len(self.run_script(boxes, pack_overlap(0.3))[KEPT][0].detections), 1)


if __name__ == '__main__':
    unittest.main()
