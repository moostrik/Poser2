"""Every length in a flow setting's description is in L, the flow's domain's shorter side (FLOW.md's "The domain
and L"): a speed in L/s, an acceleration in L/s², a viscosity in L²/s, never in widths."""

import re
import unittest

from modules.flow import BridgeFiltersSettings, BridgeSettings, CompositeSettings, DensityColorSettings, \
    DepthVelocitySettings, Fluid2DSettings, Fluid3DSettings, LucasKanadeFlow2DSettings, LucasKanadeFlow3DSettings, \
    LucasKanadeFlowSettings, VelocityBandpassSettings, VelocityLowpassSettings, VelocityPeakSettings
from modules.settings import BaseSettings, Field

SETTINGS: list[type[BaseSettings]] = [
    BridgeFiltersSettings, BridgeSettings, CompositeSettings, DensityColorSettings, DepthVelocitySettings,
    Fluid2DSettings, Fluid3DSettings, LucasKanadeFlow2DSettings, LucasKanadeFlow3DSettings, LucasKanadeFlowSettings,
    VelocityBandpassSettings, VelocityLowpassSettings, VelocityPeakSettings,
]

# A length in widths: "widths", "width/s", "per width", "as deep as it is wide"
WIDTH_UNIT = re.compile(r"\bwidths\b|\bwidth\s*/\s*s|\bwidth per\b|\bper (?:image |view |box )?width\b|as it is wide",
                        re.IGNORECASE)


def fields(settings: BaseSettings, at: tuple[str, ...] = ()) -> dict[tuple[str, ...], Field]:
    """Every field of `settings` by its path."""
    found: dict[tuple[str, ...], Field] = {at + (name,): field for name, field in settings.fields.items()}
    for name, child in settings.children.items():
        found.update(fields(child, at + (name,)))
    return found


class TestLengthUnits(unittest.TestCase):

    def test_no_length_in_widths(self) -> None:
        for settings_class in SETTINGS:
            for path, field in fields(settings_class()).items():
                with self.subTest(setting=f"{settings_class.__name__}.{'.'.join(path)}"):
                    self.assertIsNone(WIDTH_UNIT.search(field.description or ''), field.description)


if __name__ == '__main__':
    unittest.main()
