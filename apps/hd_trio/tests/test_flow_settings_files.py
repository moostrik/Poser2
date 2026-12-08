"""hd_trio's flow presets load into its flow's settings without an unknown key."""

import json
import unittest
from pathlib import Path

from apps.hd_trio.settings import FlowSettings

ROOT: Path = Path(__file__).resolve().parents[3]
FLOW_FILES: list[Path] = [ROOT / 'apps' / 'hd_trio' / 'data' / 'presets' / 'FlowSettings' / name for name in ('studio.json', 'umu.json')]


class FlowSettingsFileTest(unittest.TestCase):
    """A flow file's stages load into `FlowSettings` with nothing left over."""

    def test_flow_files_load(self) -> None:
        for flow_file in FLOW_FILES:
            with self.subTest(flow_file=flow_file.name):
                settings: FlowSettings = FlowSettings()
                with self.assertNoLogs('modules.settings.base_settings', level='WARNING'):
                    settings.update_from_dict(json.loads(flow_file.read_text(encoding='utf-8')))


if __name__ == '__main__':
    unittest.main()
