"""Tests for the Vimba sensor control against a fake camera (no Vimba)."""

import time
import unittest

from modules.camera.vimba import VimbaCameraSettings
from modules.camera.vimba.control import SensorControl


class FakeFeature:
    def __init__(self, camera: 'FakeCamera', name: str, value, range_=None) -> None:
        self.camera = camera
        self.name = name
        self.value = value
        self.range = range_

    def get(self):
        if self.name in self.camera.unreadable:
            raise RuntimeError('<VmbError.Resources: -14>')
        if self.name == 'BalanceRatioAbs':
            return self.camera.ratios[self.camera.features['BalanceRatioSelector'].value]
        return self.value

    def get_range(self):
        return self.range

    def set(self, value) -> None:
        if self.name in self.camera.refuses:
            raise RuntimeError('timeout')
        self.camera.writes.append((self.name, value))
        if self.name == 'BalanceRatioAbs':
            self.camera.ratios[self.camera.features['BalanceRatioSelector'].value] = value
        else:
            self.value = value


class FakeCamera:
    def __init__(self, without: tuple[str, ...] = ()) -> None:
        self.writes: list[tuple[str, object]] = []
        self.refuses: set[str] = set()      # features whose write fails for now
        self.unreadable: set[str] = set()   # features whose read fails for now (the camera is away)
        self.ratios: dict[str, float] = {'Red': 1.0, 'Blue': 1.0}
        self.features: dict[str, FakeFeature] = {}
        for name, value, range_ in (
            ('AcquisitionFrameRateAbs', 20.0, (0.01, 30.3)),
            ('GainAuto', 'Off', None), ('GainAutoTarget', 50, (0, 100)), ('GainAutoMax', 15.0, (0.0, 30.0)),
            ('Gain', 0.0, (0.0, 30.0)),
            ('ExposureAuto', 'Off', None), ('ExposureAutoTarget', 50, (0, 100)), ('ExposureAutoMax', 15000, (12, 84577817)),
            ('ExposureTimeAbs', 33000.0, (12.0, 84577817.0)),
            ('Saturation', 1.0, (0.0, 2.0)), ('Hue', 0.0, (-40.0, 40.0)), ('Gamma', 1.0, (0.45, 1.5)),
            ('BalanceWhiteAuto', 'Off', None), ('BalanceRatioSelector', 'Red', None),
            ('BalanceRatioAbs', 1.0, (0.8, 3.0)),
        ):
            if name not in without:
                self.features[name] = FakeFeature(self, name, value, range_)

    def get_feature_by_name(self, name: str) -> FakeFeature:
        if name not in self.features:
            raise KeyError(name)
        return self.features[name]

    def written(self, name: str) -> list:
        return [v for n, v in self.writes if n == name]


class TestSensorControl(unittest.TestCase):
    def setUp(self):
        self.settings = VimbaCameraSettings()
        self.settings.initialize()
        self.control = SensorControl(self.settings)
        self.camera = FakeCamera()

    def tearDown(self):
        self.control.close()

    def test_sends_everything_once_then_only_what_changed(self):
        self.settings.balance_red = 1.5
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('GainAuto'), ['Off'])
        self.assertEqual(self.camera.written('AcquisitionFrameRateAbs'), [30.0])     # `fps`
        self.assertEqual(self.camera.written('Saturation'), [1.0])
        self.assertEqual(self.camera.written('BalanceWhiteAuto'), ['Off'])
        self.assertEqual(self.camera.ratios, {'Red': 1.5, 'Blue': 1.0})

        self.camera.writes.clear()
        self.control.update(self.camera)
        self.assertEqual(self.camera.writes, [])

        self.settings.saturation = 1.2
        self.control.update(self.camera)
        self.assertEqual(self.camera.writes, [('Saturation', 1.2)])

    def test_the_auto_target_goes_to_exposure_and_gain(self):
        self.settings.target_brightness = 30
        self.settings.exposure_max = 20000.0
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('ExposureAutoTarget'), [30])
        self.assertEqual(self.camera.written('GainAutoTarget'), [30])
        written = self.camera.written('ExposureAutoMax')
        self.assertEqual(written, [20000])
        self.assertIsInstance(written[0], int)      # the feature's own number type

    def test_gain_and_exposure_are_the_cameras_while_auto_is_on(self):
        self.settings.auto_gain = True
        self.settings.auto_exposure = True
        self.settings.gain = 6.0
        self.settings.exposure = 10000.0
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('GainAuto'), ['Continuous'])
        self.assertEqual(self.camera.written('ExposureAuto'), ['Continuous'])
        self.assertEqual(self.camera.written('Gain'), [])
        self.assertEqual(self.camera.written('ExposureTimeAbs'), [])

        self.assertEqual((self.settings.gain_used, self.settings.exposure_used), (0.0, 33000.0))   # what the camera uses
        self.assertEqual((self.settings.gain, self.settings.exposure), (6.0, 10000.0))              # the user's

        self.settings.auto_gain = False
        self.settings.auto_exposure = False
        self.settings.gain = 6.0
        self.settings.exposure = 10000.0
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('Gain'), [6.0])
        self.assertEqual(self.camera.written('ExposureTimeAbs'), [10000.0])

    def test_auto_off_sends_what_auto_left(self):
        self.settings.auto_gain = True
        self.control.update(self.camera)
        self.camera.features['Gain'].value = 7.26
        self.control._read_next = 0.0
        self.control.update(self.camera)
        self.settings.auto_gain = False                     # the value in use becomes the setting
        self.assertEqual(self.settings.gain, 7.3)
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('Gain'), [7.3])

    def test_without_auto_the_fields_keep_what_was_set(self):
        self.settings.gain = 6.0
        self.control.update(self.camera)
        self.camera.features['Gain'].value = 5.5          # the camera rounds it, say
        self.control._read_next = 0.0
        self.control.update(self.camera)
        self.assertEqual(self.settings.gain, 6.0)

    def test_the_values_in_use_follow_the_camera_and_leave_the_settings(self):
        self.settings.auto_gain = True
        self.settings.auto_exposure = True
        self.settings.auto_balance = True
        saved = self.settings.to_dict()
        self.control.update(self.camera)
        self.assertEqual(self.settings.exposure_used, 33000.0)
        self.camera.features['Gain'].value = 7.26
        self.control._read_next = 0.0
        self.control.update(self.camera)
        self.assertEqual(self.settings.gain_used, 7.3)

        self.camera.ratios = {'Red': 1.61, 'Blue': 2.04}
        self.control._read_next = 0.0
        self.control.update(self.camera)
        self.assertEqual((self.settings.balance_red_used, self.settings.balance_blue_used), (1.61, 2.04))
        self.assertEqual(self.settings.to_dict(), saved)            # a settings file sees no change

    def test_the_frame_rate_and_the_dropped_frames_are_counted(self):
        self.control.update(self.camera)
        for i in range(16):
            self.control.count_frame(i / 30.0)
        for _ in range(3):
            self.control.count_frame(time.perf_counter(), False)    # incomplete: skipped
        self.control._read_next = 0.0
        self.control.update(self.camera)
        self.control.rates.update(15 / 30.0)
        self.assertAlmostEqual(self.settings.readings.video_fps, 30.0, delta=0.5)
        self.assertEqual(self.control._drop_warning.total, 3)

    def test_the_age_is_that_of_the_last_frame(self):
        for arrival in (0.0, 0.02, 0.14):
            self.control.count_frame(arrival)
        self.control.rates.update(0.14)
        self.assertEqual(self.settings.readings.video_age, 0.0)
        self.control.rates.update(10.14)
        self.assertEqual(self.settings.readings.video_age, 10.0)

    def test_clamps_to_the_range_of_the_feature(self):
        self.settings.gamma = 3.0
        self.settings.balance_blue = 0.5
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('Gamma'), [1.5])
        self.assertEqual(self.camera.ratios['Blue'], 0.8)

    def test_a_missing_feature_is_skipped(self):
        camera = FakeCamera(without=('Hue', 'BalanceRatioAbs'))
        self.settings.hue = 10.0
        self.control.update(camera)
        self.assertEqual(camera.written('Saturation'), [1.0])
        self.settings.hue = 20.0
        self.settings.balance_red = 2.0
        self.control.update(camera)
        self.assertEqual(camera.written('Hue'), [])
        self.assertEqual(camera.ratios['Red'], 1.0)

    def test_a_refused_write_is_tried_again_and_does_not_switch_the_feature_off(self):
        self.camera.refuses = {'Hue', 'BalanceRatioSelector'}
        self.settings.hue = 10.0
        with self.assertLogs('modules.camera.vimba.control', 'WARNING') as logs:
            self.control.update(self.camera)
            self.control.update(self.camera)                 # not again before the next read interval
        self.assertEqual(self.camera.written('Hue'), [])
        self.assertEqual(len([line for line in logs.output if 'Hue' in line]), 1)   # logged once
        self.assertEqual(self.control._missing, set())

        self.camera.refuses = set()                         # the camera takes it again
        self.control._retry = {key: 0.0 for key in self.control._retry}
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('Hue'), [10.0])
        self.settings.balance_red = 2.0
        self.control.update(self.camera)
        self.assertEqual(self.camera.ratios['Red'], 2.0)

    def test_a_read_that_keeps_failing_is_logged_once(self):
        self.settings.auto_balance = True                   # the ratios are read back
        self.control.update(self.camera)
        self.camera.unreadable = {'BalanceRatioAbs'}
        with self.assertLogs('modules.camera.vimba.control', 'WARNING') as logs:
            for _ in range(10):                             # twenty reads: five seconds of a camera that is away
                self.control._read_next = 0.0
                self.control.update(self.camera)
        self.assertEqual(len(logs.output), 1)
        self.assertIn('BalanceRatioAbs not readable', logs.output[0])

        self.camera.unreadable = set()                      # back, then away again: logged again
        self.control._read_next = 0.0
        self.control.update(self.camera)
        self.camera.unreadable = {'BalanceRatioAbs'}
        with self.assertLogs('modules.camera.vimba.control', 'WARNING') as logs:
            self.control._read_next = 0.0
            self.control.update(self.camera)
        self.assertEqual(len(logs.output), 1)

    def test_auto_owns_the_ratios_and_the_panel_takes_them_back(self):
        self.settings.auto_balance = True
        self.camera.ratios = {'Red': 1.7, 'Blue': 2.1}
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('BalanceWhiteAuto'), ['Continuous'])
        self.assertEqual(self.camera.written('BalanceRatioAbs'), [])
        self.assertEqual((self.settings.balance_red_used, self.settings.balance_blue_used), (1.7, 2.1))

        self.settings.auto_balance = False                  # the ratios in use become the settings
        self.assertEqual((self.settings.balance_red, self.settings.balance_blue), (1.7, 2.1))
        self.settings.balance_red = 2.0
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('BalanceWhiteAuto'), ['Continuous', 'Off'])
        self.assertEqual(self.camera.ratios['Red'], 2.0)

    def test_set_white_balance_measures_once_and_stores_the_ratios(self):
        self.control.update(self.camera)
        VimbaCameraSettings.measure_balance.fire(self.settings)
        self.control.update(self.camera)
        self.assertEqual(self.camera.features['BalanceWhiteAuto'].value, 'Once')

        # still measuring: the panel's ratios are not sent
        self.settings.balance_red = 2.5
        self.control.update(self.camera)
        self.assertEqual(self.camera.ratios['Red'], 1.0)

        # the camera is done
        self.camera.ratios = {'Red': 1.83, 'Blue': 2.41}
        self.camera.features['BalanceWhiteAuto'].value = 'Off'
        self.control.update(self.camera)
        self.assertEqual(self.settings.balance_red, 1.83)
        self.assertEqual(self.settings.balance_blue, 2.41)

        self.camera.writes.clear()
        self.control.update(self.camera)
        self.assertEqual(self.camera.written('BalanceRatioAbs'), [])


if __name__ == '__main__':
    unittest.main()
