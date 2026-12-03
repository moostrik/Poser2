"""The recording session: the recorder owns its start and stop, and a recording is one chunk."""

import unittest

from apps.deep_flow.settings import Settings


class SessionTest(unittest.TestCase):
    def test_a_recording_is_not_cut_into_chunks(self) -> None:
        self.assertFalse(hasattr(Settings().setup.camera.recorder, "chunks"))


if __name__ == '__main__':
    unittest.main()
