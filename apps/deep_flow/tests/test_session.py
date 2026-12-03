"""The recording session: the recorder owns its start, stop and split."""

import unittest

from apps.deep_flow.settings import Settings


class SessionTest(unittest.TestCase):
    def test_recordings_split_every_minute_by_default(self) -> None:
        self.assertEqual(Settings().setup.camera.recorder.split_seconds, 60.0)


if __name__ == '__main__':
    unittest.main()
