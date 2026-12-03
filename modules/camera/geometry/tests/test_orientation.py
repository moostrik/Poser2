"""Gravity to angles, and a board's IMU reading into the camera's frame: pure functions, no device. The mount readout that smooths them into the readings is the OAKs'
(`modules/camera/oak_device/tests/test_mount_readout.py`); the verdicts on the readings are the cameras' health's
(`modules/camera/tests/test_camera_health.py`).
"""

import math
import unittest

from modules.camera.geometry import calibrated_orientation, orientation_from_gravity, imu_to_camera, unroll_imu_frame

BOARD_ROLL: float = -90.0       # ° a quarter turn, the OAK-D's `IMU_BOARD_ROLL`

def gravity(tilt: float, roll: float) -> tuple[float, float, float]:
    """The gravity vector a camera at this tilt and roll would see, in its own frame.

    Built forwards from the rotations rather than from the formula under test: tilt about x,
    then roll about z, applied to the level reading (0, 1, 0).
    """
    t, r = math.radians(tilt), math.radians(roll)
    x, y, z = 0.0, 1.0, 0.0
    y, z = y * math.cos(t), -y * math.sin(t)            # pitch up about x
    x, y = x * math.cos(r) + y * math.sin(r), y * math.cos(r) - x * math.sin(r)
    return (x, y, z)


class TestOrientationFromGravity(unittest.TestCase):
    def test_level_camera(self) -> None:
        tilt, roll = orientation_from_gravity(0.0, 1.0, 0.0)
        self.assertAlmostEqual(tilt, 0.0, places=9)
        self.assertAlmostEqual(roll, 0.0, places=9)

    def test_aimed_at_the_sky(self) -> None:
        tilt, roll = orientation_from_gravity(0.0, 0.0, -1.0)
        self.assertAlmostEqual(tilt, 90.0, places=9)

    def test_pure_tilt_reports_no_roll(self) -> None:
        for angle in (-20.0, 0.0, 12.0, 16.0, 45.0):
            tilt, roll = orientation_from_gravity(*gravity(angle, 0.0))
            self.assertAlmostEqual(tilt, angle, places=6, msg=f'tilt {angle}')
            self.assertAlmostEqual(roll, 0.0, places=6, msg=f'tilt {angle}')

    def test_pure_roll_reports_no_tilt(self) -> None:
        for angle in (-30.0, 0.0, 20.0, 75.0):
            tilt, roll = orientation_from_gravity(*gravity(0.0, angle))
            self.assertAlmostEqual(tilt, 0.0, places=6, msg=f'roll {angle}')
            self.assertAlmostEqual(roll, angle, places=6, msg=f'roll {angle}')

    def test_the_two_axes_stay_separable_when_combined(self) -> None:
        """The property the whole readout exists for: a mount error is attributable to one axis
        or the other, instead of arriving as one number the panorama already cannot decompose."""
        for tilt_in in (-15.0, 0.0, 12.0, 16.0):
            for roll_in in (-10.0, 0.0, 5.0, 25.0):
                tilt, roll = orientation_from_gravity(*gravity(tilt_in, roll_in))
                self.assertAlmostEqual(tilt, tilt_in, places=6, msg=f'{tilt_in}/{roll_in}')
                self.assertAlmostEqual(roll, roll_in, places=6, msg=f'{tilt_in}/{roll_in}')

    def test_magnitude_does_not_matter(self) -> None:
        """The accelerometer reports m/s^2, not a unit vector, and is never scaled on the way in."""
        base = orientation_from_gravity(*gravity(16.0, 5.0))
        scaled = orientation_from_gravity(*(c * 9.81 for c in gravity(16.0, 5.0)))
        self.assertAlmostEqual(base[0], scaled[0], places=9)
        self.assertAlmostEqual(base[1], scaled[1], places=9)

    def test_a_dead_sensor_reads_nan_not_zero(self) -> None:
        tilt, roll = orientation_from_gravity(0.0, 0.0, 0.0)
        self.assertTrue(math.isnan(tilt) and math.isnan(roll))


class TestCalibratedOrientation(unittest.TestCase):
    def test_the_alignment_comes_off_both_and_the_rotation_off_the_roll(self) -> None:
        tilt, roll = calibrated_orientation(14.0, 182.0, 1.0, 0.5, 180.0)
        self.assertEqual(tilt, 13.0)
        self.assertAlmostEqual(roll, 1.5)

    def test_at_alignment_0_the_tilt_is_as_read(self) -> None:
        self.assertEqual(calibrated_orientation(14.0, 2.0, 0.0, 0.0, 0.0), (14.0, 2.0))


class TestImuToCamera(unittest.TestCase):
    def test_identity_and_missing_pass_through(self) -> None:
        v = (0.1, 0.9, -0.2)
        identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        self.assertEqual(imu_to_camera(v, identity), v)
        self.assertEqual(imu_to_camera(v, None), v)
        self.assertEqual(imu_to_camera(v, []), v)

    def test_a_known_rotation(self) -> None:
        """90 degrees about z: x <- -y, y <- x."""
        quarter = [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
        x, y, z = imu_to_camera((0.0, 1.0, 0.0), quarter)
        self.assertAlmostEqual(x, -1.0, places=9)
        self.assertAlmostEqual(y, 0.0, places=9)
        self.assertAlmostEqual(z, 0.0, places=9)


def as_imu(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    """What a board with the IMU a quarter turn about the optical axis reports for a camera-frame gravity vector:
    `Rz(+90)` of the camera frame, the turn `unroll_imu_frame` undoes."""
    x, y, z = vector
    return (-y, x, z)


class TestUnrollImuFrame(unittest.TestCase):
    def test_a_level_camera_reads_minus_ninety_before_correction(self) -> None:
        _, roll = orientation_from_gravity(*as_imu(gravity(0.0, 0.0)))
        self.assertAlmostEqual(roll, -90.0, places=6)

    def test_tilt_survives_the_turn_uncorrected(self) -> None:
        """A rotation about z leaves gz alone and hypot(gx, gy) invariant."""
        for angle in (0.0, 12.0, 16.0, 25.0):
            tilt, _ = orientation_from_gravity(*as_imu(gravity(angle, 0.0)))
            self.assertAlmostEqual(tilt, angle, places=6, msg=f'tilt {angle}')

    def test_correction_recovers_the_camera_frame(self) -> None:
        for tilt_in in (0.0, 12.0, 16.0):
            for roll_in in (-3.0, 0.0, 3.0, 7.5):
                tilt, roll = orientation_from_gravity(*unroll_imu_frame(as_imu(gravity(tilt_in, roll_in)), BOARD_ROLL))
                self.assertAlmostEqual(tilt, tilt_in, places=6, msg=f'{tilt_in}/{roll_in}')
                self.assertAlmostEqual(roll, roll_in, places=6, msg=f'{tilt_in}/{roll_in}')

    def test_a_real_tripod_roll_is_not_swallowed(self) -> None:
        """What is left after the quarter turn is the actual roll."""
        _, roll = orientation_from_gravity(*unroll_imu_frame(as_imu(gravity(12.0, 4.0)), BOARD_ROLL))
        self.assertAlmostEqual(roll, 4.0, places=6)

    def test_no_offset_is_the_identity(self) -> None:
        v = (0.1, 0.9, -0.2)
        for component, expected in zip(unroll_imu_frame(v, board_roll=0.0), v):
            self.assertAlmostEqual(component, expected, places=9)


if __name__ == '__main__':
    unittest.main()
