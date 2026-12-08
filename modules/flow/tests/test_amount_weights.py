"""An amount's presence: the readings' speeds over the reference speed, against the fluid's gain it replaces."""

import unittest

from modules.flow import AmountMixSettings, READINGS, amount_weights


def presence(mix: AmountMixSettings, speeds: dict[str, float], mask: float = 0.0) -> float:
    """The bridge's sum at `amount_weights`, the mask at its share, capped at 1."""
    weights: dict[str, float] = amount_weights(mix)
    return min(sum(weights[name] * speeds[name] for name in READINGS) + mix.mask * mask, 1.0)


class AmountWeightsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.mix = AmountMixSettings()
        self.mix.trail = 1.0
        self.mix.bow = 0.05

    def test_reference_speed_saturates(self) -> None:
        self.mix.reference_speed = 0.5
        speeds = {name: 0.0 for name in READINGS}
        speeds['trail'] = 0.5
        self.assertAlmostEqual(presence(self.mix, speeds), 1.0)
        speeds['trail'] = 0.25
        self.assertAlmostEqual(presence(self.mix, speeds), 0.5)

    def test_one_over_the_gain_keeps_the_amount(self) -> None:
        for gain in (1.0, 5.0, 5.42, 10.0):
            self.mix.reference_speed = 1.0 / gain
            for speed in (0.0, 0.03, 0.1, 0.2, 0.5, 2.3):
                speeds = {name: speed for name in READINGS}
                before: float = min(gain * sum(getattr(self.mix, name) * speed for name in READINGS), 1.0)
                self.assertAlmostEqual(presence(self.mix, speeds), before)

    def test_mask_is_not_divided(self) -> None:
        self.mix.reference_speed = 0.2
        self.mix.mask = 0.3
        speeds = {name: 0.0 for name in READINGS}
        self.assertAlmostEqual(presence(self.mix, speeds, mask=1.0), 0.3)


if __name__ == '__main__':
    unittest.main()
