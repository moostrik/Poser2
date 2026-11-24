"""Tests for the panoramic tracker: seam hysteresis, dead-zone handling,
cross-camera linking, same-camera re-acquisition, device id reuse, emission of lost worlds,
player slot assignment and reuse, and the rig's parallax correction."""

import math
import time
import unittest
from dataclasses import replace

from modules.camera import CameraResolution, CameraTracklet, CameraTracklets, TrackingStatus, delivered_height, frame_coverage, \
    frame_window, mode_size, warp_mesh_points
from modules.tracker import (
    PanoramicTracker, PanoramicTrackerSettings, PanoramicAnnotation, Rejection,
    Tracklet, TrackletDict, camera_bearing, camera_local_to_azimuth, focus_distance,
    row_from_elevation, row_model, wrap180,
)
from modules.tracker.panoramic.players import PlayerSlots
from modules.tracker.panoramic.rig import Rig, _MAX_HEIGHT, height_is_measured
from modules.tracker.panoramic.rig_sync import HANDS_HEIGHT, reach_radius
from modules.utils import Rect


# fov 110 / target 90 -> `fov_overlap` 10 deg of offset, and a 20 deg band of each camera's field
# that its neighbour also sees. With the default seam settings (dead_zone 5, link_angle 8,
# link_height 0.15, hysteresis 0.9): no births at local angle <= 5 or >= 105; a second opinion
# exists at <= 20 or >= 90; two cameras' observations are one person within 8 deg of world
# azimuth and 0.15 of the larger measured height.
FOV = 110.0


def stamps(seconds_ago: float = 0.0) -> dict[str, float]:
    """A tracklet's three times, `seconds_ago` before now."""
    t: float = time.perf_counter() - seconds_ago
    return {'timestamp': t, 'created_at': t, 'last_active': t}


def make_tracklet(cam_id: int, device_id: int, local_angle: float, *,
                  status: TrackingStatus = TrackingStatus.TRACKED,
                  height: float = 0.5, age: int = 10, top: float = 0.1) -> Tracklet[None]:
    width = 0.1
    center_x = local_angle / FOV
    roi = Rect(x=center_x - width / 2.0, y=top, width=width, height=height)
    return Tracklet(cam_id=cam_id, status=status, roi=roi,
                    device_id=device_id, device_age=age, **stamps())


class PanoramicTrackerCase(unittest.TestCase):
    """Drives the tracker synchronously via _add_tracklet/_update_and_notify;
    the background thread is never started."""

    def setUp(self) -> None:
        self.settings = PanoramicTrackerSettings(fov=FOV)
        # These tests are about identity — hysteresis, linking, id reuse — not about where on the
        # floor anyone stands, and `make_tracklet`'s boxes put the feet wherever their `top` and
        # `height` land. Open the far edge as wide as it goes so the floor position never decides
        # them; the far-edge filter has its own tests (`TestFarEdge`). At camera radius 0, the zone moves
        # nothing else here: the overlap band is the bare field at any zone.
        self.settings.rig.zone_max_radius = 15.0
        self.tracker = PanoramicTracker(self.settings, max_players=8, num_cams=4, flip_v=[False] * 4)
        self.emitted: list[TrackletDict[PanoramicAnnotation]] = []
        self.tracker.add_tracklet_callback(self.emitted.append)

    def person(self, cam_id: int, device_id: int, local_angle: float, *,
               height_m: float = 1.8, distance: float = 3.0,
               status: TrackingStatus = TrackingStatus.TRACKED, age: int = 10,
               feet_off_floor: float = 0.0) -> Tracklet[None]:
        """A tracklet whose box reads back as a `height_m` person `distance` m out.

        Built from the row model the tracker itself published, so the gates are exercised on the
        metres they are written in rather than on hand-picked frame fractions. `feet_off_floor`
        lifts the whole box by that many metres — a jump, which the floor-plane model cannot
        represent and so reads as someone smaller and further away.
        """
        p = self.settings.rig
        horizon_row, focal_rows = row_model(p.angle_bottom, p.angle_top)
        lift: float = focal_rows * feet_off_floor / distance
        bottom: float = horizon_row + focal_rows * p.camera_height / distance - lift
        box_h: float = focal_rows * height_m / distance
        return make_tracklet(cam_id, device_id, local_angle, status=status, age=age,
                             height=box_h, top=bottom - box_h)

    def submit(self, *tracklets: Tracklet[None]) -> TrackletDict[PanoramicAnnotation]:
        for t in tracklets:
            self.tracker._add_tracklet(t)
        self.tracker._update_and_notify(time.perf_counter())
        return self.emitted[-1]


class TestCallbackOrder(PanoramicTrackerCase):
    def test_tracklet_callbacks_run_in_registration_order(self) -> None:
        calls: list[int] = []
        recorders = [(lambda _tracklets, i=i: calls.append(i)) for i in range(16)]
        for recorder in recorders:
            self.tracker.add_tracklet_callback(recorder)
        self.tracker.add_tracklet_callback(recorders[1])          # registered twice: called once, first position
        self.submit(make_tracklet(0, 1, 50.0))
        self.assertEqual(calls, list(range(16)))

    def test_a_failing_callback_does_not_stop_the_others(self) -> None:
        def failing(_payload: object) -> None:
            raise RuntimeError('fails')

        observations: list[list[Tracklet[PanoramicAnnotation]]] = []
        self.tracker.add_tracklet_callback(failing)
        self.tracker.add_observation_callback(failing)
        self.tracker.add_observation_callback(observations.append)
        with self.assertLogs('modules.utils.broadcast', level='ERROR'):
            out = self.submit(make_tracklet(0, 1, 50.0))
        self.assertEqual(set(out), {0})
        self.assertEqual(len(observations[-1]), 1)


class TestDeviceIdReuse(PanoramicTrackerCase):
    """The device tracker hands out the smallest free id, so a departed person's number goes
    straight to the next arrival — while our observation of the departed person is still LOST
    and still anchoring seam crossings. Identity must come from where a person is, never from
    the number the device happens to be using."""

    def test_reused_id_elsewhere_does_not_inherit_the_world(self) -> None:
        self.submit(make_tracklet(0, 1, 50.0))
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        # The device drops the track: its id 1 is now free.
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.REMOVED))
        # A different person appears 30 deg away and the device hands them id 1 again.
        out = self.submit(make_tracklet(0, 1, 80.0))
        self.assertEqual(self.tracker.observations.world_of(0, 1), 1)   # a NEW world, not 0
        self.assertEqual(set(out.keys()), {0, 1})                    # the old one still anchors

    def test_reacquired_in_place_under_the_same_id_keeps_the_world(self) -> None:
        # The other half: the device losing and re-finding the same person must not split them.
        self.submit(make_tracklet(0, 1, 50.0))
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.REMOVED))
        out = self.submit(make_tracklet(0, 1, 52.0))
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_reacquired_in_place_under_a_new_id_keeps_the_world(self) -> None:
        # `UNIQUE_ID` on the device would make every re-acquisition look like this.
        self.submit(make_tracklet(0, 1, 50.0))
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.REMOVED))
        out = self.submit(make_tracklet(0, 7, 51.0))
        self.assertEqual(self.tracker.observations.world_of(0, 7), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_relink_is_bounded_by_angle_alone(self) -> None:
        # The reason a person was dropped is usually that something changed about their box, so a
        # re-acquisition asks only "is this the same place": `reacquire_angle`, no height gate.
        self.submit(self.person(0, 1, 50.0, height_m=1.8, distance=3.0))
        self.submit(self.person(0, 1, 50.0, status=TrackingStatus.REMOVED))
        out = self.submit(self.person(0, 2, 52.0, height_m=1.2, distance=1.8))
        self.assertEqual(self.tracker.observations.world_of(0, 2), 0)   # same world
        self.assertEqual(set(out.keys()), {0})

    def test_relink_refused_beyond_the_reacquire_angle(self) -> None:
        self.settings.reacquire_angle = 5.0
        self.submit(self.person(0, 1, 50.0))
        self.submit(self.person(0, 1, 50.0, status=TrackingStatus.REMOVED))
        out = self.submit(self.person(0, 2, 60.0))
        self.assertEqual(self.tracker.observations.world_of(0, 2), 1)   # too far: a new world
        self.assertEqual(set(out.keys()), {0, 1})

    def test_lost_anchor_still_links_across_a_seam_after_its_id_is_reused(self) -> None:
        # The reason a REMOVED observation keeps anchoring at all: the far camera has to be able
        # to pick a person up after the near camera has given up on them.
        self.submit(make_tracklet(0, 1, 98.0))                       # seam person, world 0
        self.submit(make_tracklet(0, 1, 98.0, status=TrackingStatus.REMOVED))
        self.submit(make_tracklet(0, 1, 40.0))                       # id 1 reused mid-field
        out = self.submit(make_tracklet(1, 1, 8.0))                  # cam1 sees the seam person
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)   # links to the anchor
        self.assertIn(0, out)

    def test_a_new_observation_is_a_new_observation(self) -> None:
        # Host-owned ids: reusing a device number must not reuse our record of it.
        self.submit(make_tracklet(0, 1, 50.0))
        first = self.tracker.observations.live(0, 1)
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.REMOVED))
        self.submit(make_tracklet(0, 1, 52.0))
        second = self.tracker.observations.live(0, 1)
        assert first is not None and second is not None
        self.assertNotEqual(first.obs_id, second.obs_id)

    # The old anchor retiring must not take the live index of whoever holds its device id now. Last
    # seen 1.5 s ago: remembered at `lost_timeout` 2.0; lowering it to 1.0 stands in for time passing.

    def test_re_found_under_the_same_id_survives_the_old_anchor_retiring(self) -> None:
        self.submit(replace(make_tracklet(0, 1, 50.0), last_active=time.perf_counter() - 1.5))
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.REMOVED))
        self.submit(make_tracklet(0, 1, 52.0))                       # the same person, id 1 again
        self.settings.lost_timeout = 1.0
        self.submit()                                                # the old anchor retires
        out = self.submit(make_tracklet(0, 1, 52.0))
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_someone_else_on_the_id_survives_the_old_anchor_retiring(self) -> None:
        self.submit(replace(make_tracklet(0, 1, 50.0), last_active=time.perf_counter() - 1.5))
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.REMOVED))
        self.submit(make_tracklet(0, 1, 80.0))                       # a different person, id 1
        self.settings.lost_timeout = 1.0
        self.submit()
        out = self.submit(make_tracklet(0, 1, 80.0))
        self.assertEqual(self.tracker.observations.world_of(0, 1), 1)
        self.assertEqual(set(out.keys()), {1})


class TestEmitsWhatItRemembers(PanoramicTrackerCase):
    """The tracker emits every world it still remembers, stale or not, until `lost_timeout`: how old
    a box may be before it stops counting is the consumer's call (pose's `detection_timeout`)."""

    def test_a_stale_world_is_still_emitted_and_keeps_anchoring(self) -> None:
        stale = replace(make_tracklet(0, 1, 50.0), last_active=time.perf_counter() - 1.0)
        out = self.submit(stale)
        self.assertEqual(set(out.keys()), {0})                         # 1.0 s < lost_timeout 2.0
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)

    def test_a_forgotten_world_is_not_emitted(self) -> None:
        # Last seen 1.5 s ago: remembered at 2.0. Lowering `lost_timeout` below that stands in for
        # time passing; the tick that retires the world must not emit it one last time.
        out = self.submit(replace(make_tracklet(0, 1, 50.0), last_active=time.perf_counter() - 1.5))
        self.assertEqual(set(out.keys()), {0})
        self.settings.lost_timeout = 1.2
        self.tracker._update_and_notify(time.perf_counter())
        self.assertEqual(self.emitted[-1], {})

    def test_a_fresh_world_is_emitted(self) -> None:
        out = self.submit(make_tracklet(0, 1, 50.0))
        self.assertEqual(set(out.keys()), {0})


class TestObservationChannel(PanoramicTrackerCase):
    """The unfused view the calibration display needs: one entry per camera that can see a
    person, where the primary channel gives one entry per person."""

    def setUp(self) -> None:
        super().setUp()
        self.observed: list[list[Tracklet[PanoramicAnnotation]]] = []
        self.tracker.add_observation_callback(self.observed.append)

    def test_a_seam_person_appears_once_per_camera(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))
        out = self.submit(make_tracklet(1, 1, 8.0))
        self.assertEqual(set(out.keys()), {0})                        # fused: one person
        obs = self.observed[-1]
        self.assertEqual(len(obs), 2)                                 # unfused: two cameras
        self.assertEqual({o.cam_id for o in obs}, {0, 1})
        self.assertEqual({o.world_id for o in obs}, {0})                    # both carry the same world
        for o in obs:
            assert isinstance(o.annotation, PanoramicAnnotation)
            self.assertGreater(o.annotation.distance, 0.0)            # the label the view shows

    def test_each_camera_keeps_its_own_opinion(self) -> None:
        # What makes the display a calibration tool: each camera's own reading survives the
        # fusion instead of being replaced by the winner's. Here the two agree, because the
        # geometry is consistent — cam0's local 98 and cam1's local 8 are the same azimuth 88.
        # A disagreement is precisely what a wrong `fov`, `tilt` or `camera_radius` produces, and
        # what the stitched view draws as a ghost.
        self.submit(make_tracklet(0, 1, 98.0))
        self.submit(make_tracklet(1, 1, 8.0))
        by_cam = {o.cam_id: o for o in self.observed[-1]}
        self.assertEqual(set(by_cam), {0, 1})
        for cam_id, expected_local in ((0, 98.0), (1, 8.0)):
            ann = by_cam[cam_id].annotation
            assert isinstance(ann, PanoramicAnnotation)
            self.assertAlmostEqual(ann.local_angle, expected_local, places=5)
            self.assertAlmostEqual(ann.world_angle, 88.0, places=5)


class TestPrimaryHysteresis(PanoramicTrackerCase):

    def test_a_lost_primary_hands_over_at_once_and_the_new_one_is_held(self) -> None:
        # Person at the cam0/cam1 seam: cam0 edge distance 12, cam1 edge distance 8
        out = self.submit(make_tracklet(0, 1, 98.0))
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(out[0].cam_id, 0)

        out = self.submit(make_tracklet(1, 1, 8.0))
        self.assertEqual(set(out.keys()), {0})  # linked into the same world
        self.assertEqual(out[0].cam_id, 0)      # cam0 stays primary

        # A person a camera still sees must never be emitted as LOST (pose would time them out),
        # so the primary losing them hands over at once, hysteresis or not.
        out = self.submit(make_tracklet(0, 1, 98.0, status=TrackingStatus.LOST))
        self.assertEqual(out[0].cam_id, 1)
        self.assertTrue(out[0].is_active)

        # cam0 is back, and better placed by the ratio — but inside `seam.hold` after a forced
        # handover the new primary stays, so a one-frame flicker costs one switch, not two.
        out = self.submit(make_tracklet(0, 1, 98.0), make_tracklet(1, 1, 8.0))
        self.assertEqual(out[0].cam_id, 1)

    def test_after_the_hold_hysteresis_may_hand_back(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))
        self.submit(make_tracklet(1, 1, 8.0))
        self.submit(make_tracklet(0, 1, 98.0, status=TrackingStatus.LOST))   # handed to cam1
        self.settings.seam.hold = 0.0                                          # the hold has passed
        out = self.submit(make_tracklet(0, 1, 98.0), make_tracklet(1, 1, 8.0))
        self.assertEqual(out[0].cam_id, 0)                                   # 12 >= 8 / 0.9

    def test_a_hysteresis_handover_starts_no_hold(self) -> None:
        # The ratio already keeps an active-to-active switch from bouncing; the hold is only for a
        # handover the ratio did not decide.
        self.submit(make_tracklet(0, 1, 98.0))
        self.submit(make_tracklet(1, 1, 8.0))
        out = self.submit(make_tracklet(0, 1, 104.0), make_tracklet(1, 1, 14.0))
        self.assertEqual(out[0].cam_id, 1)                                   # 14 >= 6 / 0.9
        out = self.submit(make_tracklet(0, 1, 98.0), make_tracklet(1, 1, 8.0))
        self.assertEqual(out[0].cam_id, 0)                                   # 12 >= 8 / 0.9, at once

    def test_nobody_active_emits_the_most_recent_view(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))
        self.submit(make_tracklet(1, 1, 8.0))
        out = self.submit(make_tracklet(0, 1, 98.0, status=TrackingStatus.LOST),
                          make_tracklet(1, 1, 8.0, status=TrackingStatus.LOST))
        self.assertEqual(set(out.keys()), {0})
        self.assertFalse(out[0].is_active)

    def crossed_to_the_edge(self) -> None:
        """One person: cam0 firmly in frame (local 95, edge 15), cam1 linked at local 10 and then
        walked to cam1's edge sliver at local 2 — inside the dead zone (5), weightless."""
        self.submit(make_tracklet(0, 1, 95.0))
        self.submit(make_tracklet(0, 1, 95.0), make_tracklet(1, 1, 10.0))
        out = self.submit(make_tracklet(0, 1, 95.0), make_tracklet(1, 1, 2.0))
        self.assertEqual(out[0].cam_id, 0)

    def test_an_edge_sliver_does_not_take_over_from_a_view_that_missed_a_frame(self) -> None:
        # Journal capture 20261019-183605, t+5.44: cam3's view is not counted for a frame while cam2's
        # exit sliver is; the sliver must not become the box pose gets.
        self.crossed_to_the_edge()
        out = self.submit(make_tracklet(0, 1, 95.0, status=TrackingStatus.LOST),
                          make_tracklet(1, 1, 2.0))
        self.assertEqual(out[0].cam_id, 0)                          # held, LOST
        self.assertFalse(out[0].is_active)
        out = self.submit(make_tracklet(0, 1, 95.0), make_tracklet(1, 1, 2.0))
        self.assertEqual(out[0].cam_id, 0)                          # back, and no hold was started
        self.assertTrue(out[0].is_active)

    def test_an_edge_sliver_stands_in_once_the_held_view_is_retired(self) -> None:
        self.crossed_to_the_edge()
        # cam0 last seen 1.5 s ago, then LOST: held at `lost_timeout` 2.0; lowering it below that
        # stands in for time passing, and the sliver is all that is left.
        self.submit(replace(make_tracklet(0, 1, 95.0), last_active=time.perf_counter() - 1.5))
        out = self.submit(make_tracklet(0, 1, 95.0, status=TrackingStatus.LOST), make_tracklet(1, 1, 2.0))
        self.assertEqual(out[0].cam_id, 0)
        self.settings.lost_timeout = 1.2
        out = self.submit(make_tracklet(1, 1, 2.0))
        self.assertEqual(out[0].cam_id, 1)
        self.assertTrue(out[0].is_active)

    def test_a_sliver_that_walks_in_takes_over_from_a_lost_view(self) -> None:
        self.crossed_to_the_edge()
        out = self.submit(make_tracklet(0, 1, 95.0, status=TrackingStatus.LOST),
                          make_tracklet(1, 1, 8.0))                 # edge 8 > dead zone: carries weight
        self.assertEqual(out[0].cam_id, 1)

    def test_crossing_hands_off_once_hysteresis_cleared(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))
        out = self.submit(make_tracklet(1, 1, 8.0))
        self.assertEqual(out[0].cam_id, 0)

        # Walk towards cam1: cam0 edge distance 6, cam1 edge distance 14;
        # 14 >= 6 / 0.9 clears the hysteresis ratio.
        out = self.submit(make_tracklet(0, 1, 104.0), make_tracklet(1, 1, 14.0))
        self.assertEqual(set(out.keys()), {0})  # same world id across the seam
        self.assertEqual(out[0].cam_id, 1)

    def test_competitor_below_hysteresis_does_not_take_over(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))
        out = self.submit(make_tracklet(1, 1, 8.0))
        # cam1 edge distance 8 < cam0 edge distance 12 / 0.9
        self.assertEqual(out[0].cam_id, 0)


class TestDeadZone(PanoramicTrackerCase):

    def test_existing_observation_refreshed_inside_dead_zone(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))
        out = self.submit(make_tracklet(0, 1, 107.0))  # inside the dead zone
        self.assertEqual(out[0].cam_id, 0)
        annotation = out[0].annotation
        self.assertIsInstance(annotation, PanoramicAnnotation)
        assert isinstance(annotation, PanoramicAnnotation)
        self.assertAlmostEqual(annotation.local_angle, 107.0, places=5)

    def test_new_observation_rejected_inside_dead_zone(self) -> None:
        out = self.submit(make_tracklet(0, 7, 107.0))
        self.assertEqual(out, {})


class TestCrossCameraLinking(PanoramicTrackerCase):

    def test_links_to_lost_anchor(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))
        self.submit(make_tracklet(0, 1, 98.0, status=TrackingStatus.LOST))
        out = self.submit(make_tracklet(1, 1, 8.0))
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)

    def test_one_person_seen_from_two_distances_passes_the_height_gate(self) -> None:
        # The point of gating on metres. Two cameras at a seam are at genuinely different
        # distances from the same person, so their box heights in pixels differ by tens of
        # percent while the measured heights agree exactly.
        near = self.person(0, 1, 98.0, height_m=1.8, distance=2.0)
        far = self.person(1, 1, 8.0, height_m=1.8, distance=3.5)
        self.assertGreater(near.roi.height, far.roi.height * 1.5)   # the pixels disagree a lot
        self.submit(near)
        out = self.submit(far)
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)

    def test_height_gate_rejects_a_genuinely_different_person(self) -> None:
        # Same azimuth, 1.2 m against 1.8 m: 0.33 apart, past the 0.15 gate.
        self.submit(self.person(0, 1, 98.0, height_m=1.8, distance=2.5))
        out = self.submit(self.person(1, 1, 8.0, height_m=1.2, distance=2.5))
        self.assertEqual(set(out.keys()), {0, 1})  # link refused -> new world

    def test_the_height_gate_is_a_fraction_of_the_larger_height(self) -> None:
        # Normalised like `height_filter`: 0.15 means 15 % of the larger height. Either side of it,
        # so a gate read as a percentage (0.15 %) or scaled twice would fail one of the two.
        self.settings.seam.link_height = 0.15
        self.assertTrue(self.tracker.seams._heights_match(1.8, 1.8 * 0.86))     # 0.14 apart: one person
        self.assertFalse(self.tracker.seams._heights_match(1.8, 1.8 * 0.84))    # 0.16 apart: two

    def test_a_jumper_links_on_azimuth_alone(self) -> None:
        # Feet off the floor breaks the one assumption the height measurement rests on, so the
        # reading is not a measurement and must not be allowed to veto a link the azimuth
        # supports — a person is never harder to re-find than mid-jump. A 0.3 m jump: enough to
        # wreck the height, while the feet still read inside this fixture's open far edge.
        self.submit(self.person(0, 1, 98.0, height_m=1.8, distance=2.5))
        jumper = self.person(1, 1, 8.0, height_m=1.8, distance=2.5, feet_off_floor=0.3)
        out = self.submit(jumper)
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)
        annotation = self.tracker.observations.live(1, 1)
        assert annotation is not None and isinstance(annotation.annotation, PanoramicAnnotation)
        # It really is a bad reading, not a lucky one that happened to fall inside the gate.
        self.assertFalse(height_is_measured(annotation.annotation.height)
                         and abs(annotation.annotation.height - 1.8) < 0.15 * 1.8)

    def test_a_clipped_box_links_on_azimuth_alone(self) -> None:
        # One camera's box is cut by the frame edge: its height is not a measurement, so it must
        # not veto a link the azimuth supports — the seam case, where the nearer camera clips
        # first and its wrong-but-plausible reading would otherwise refuse the join.
        self.submit(self.person(0, 1, 98.0, height_m=1.8, distance=2.5))
        whole = self.person(1, 1, 8.0, height_m=1.8, distance=2.5)
        clipped = replace(whole, roi=replace(whole.roi, height=1.0 - whole.roi.y))  # feet cut off
        out = self.submit(clipped)
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)

    def test_a_late_counted_crossing_links_past_the_band(self) -> None:
        # The overlap band is geometry for the panorama, not a gate (the journal measured a fast
        # crossing first counted 0.4° inside it — one tick later and no link would have been
        # tried). A new track counted past the band still links when an anchor is within
        # `seam.link_angle`.
        self.submit(make_tracklet(0, 1, 108.0))                       # azimuth 98, near the seam
        self.submit(make_tracklet(0, 1, 108.0, status=TrackingStatus.LOST))
        out = self.submit(make_tracklet(1, 1, 25.0))                  # azimuth 105: past the band
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_a_mid_field_birth_far_from_any_anchor_stays_a_birth(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))                        # azimuth 88
        out = self.submit(make_tracklet(1, 1, 55.0))                  # azimuth 135: nobody near
        self.assertEqual(self.tracker.observations.world_of(1, 1), 1)
        self.assertEqual(set(out.keys()), {0, 1})

    def test_an_exit_sliver_cannot_veto_the_link(self) -> None:
        # The journal-captured crossing (diagnosis 20261019-171644, marks 3/4 at link_angle 25):
        # the exiting camera's last boxes are border slivers whose height reads short, and that
        # garbage vetoed the link. A box touching a side edge is not a measurement, so the link
        # lands on azimuth alone.
        exiting = self.person(0, 1, 105.0, height_m=1.2, distance=2.5)   # reads 1.2 vs 1.8: vetoes
        width: float = 2.0 * (1.0 - 105.0 / FOV)                         # right edge on the border
        exiting = replace(exiting, roi=replace(exiting.roi, x=105.0 / FOV - width / 2.0, width=width))
        self.submit(exiting)
        out = self.submit(self.person(1, 1, 15.0, height_m=1.8, distance=2.5))
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_a_view_whose_feet_read_past_the_far_edge_links_once_they_land(self) -> None:
        """The far-edge filter's trade at a seam. Feet 0.45 m up, with the lens at 0.5 m, sit just
        below eye level and read about 21 m out — past even this fixture's open edge — so the second
        camera's view is not counted mid-jump. Nobody is lost: the first camera still carries the
        person, and the view links the moment the feet are back on the floor."""
        self.submit(self.person(0, 1, 98.0, height_m=1.8, distance=2.5))
        out = self.submit(self.person(1, 1, 8.0, height_m=1.8, distance=2.5, feet_off_floor=0.45))
        self.assertEqual(set(out.keys()), {0})                         # still emitted, from cam 0
        self.assertIsNone(self.tracker.observations.world_of(1, 1))       # the view is not seen
        self.submit(self.person(1, 1, 8.0, height_m=1.8, distance=2.5))
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)     # landed: linked

    def test_two_people_inside_the_overlap_stay_two_worlds(self) -> None:
        # 12 deg of world azimuth apart, both inside the cam0/cam1 overlap band (20 deg in from
        # each field edge here): past `link_angle` 8, so the two cameras' views must not be
        # fused, and the collapse net must not repair it either.
        self.settings.seam.link_angle = 8.0
        self.submit(self.person(0, 1, 96.0))         # world angle 86
        out = self.submit(self.person(1, 2, 18.0))   # world angle 98
        self.assertEqual(set(out.keys()), {0, 1})
        self.assertEqual(self.tracker.observations.world_of(1, 2), 1)

    def test_two_people_fuse_at_a_loose_link_angle(self) -> None:
        # The other half of the same fixture: the gate, not the geometry, is what kept them
        # apart — which is what makes the settings file's 20.5 worth shrinking on the rig.
        self.settings.seam.link_angle = 20.5
        self.submit(self.person(0, 1, 96.0))
        out = self.submit(self.person(1, 2, 18.0))
        self.assertEqual(set(out.keys()), {0})

    def test_ambiguous_link_picks_nearest_angle(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))   # world 0 at world angle 88
        self.submit(make_tracklet(0, 2, 104.0))  # world 1 at world angle 94 (past `same_cam_angle`)
        # New cam1 observation at world angle 91.5 matches both worlds within
        # reach; it must link to the nearest (world 1), and the collapse net
        # must not merge world 0 into it afterwards (its mutual nearest match
        # is its own-world partner, not world 0's observation).
        out = self.submit(make_tracklet(1, 1, 11.5))
        self.assertEqual(self.tracker.observations.world_of(1, 1), 1)
        self.assertEqual(set(out.keys()), {0, 1})

    def test_collapse_repairs_simultaneous_arrivals(self) -> None:
        # Two observations of the same person arrive in the same batch: linking
        # cannot happen at ingest for the second one only if it arrives first,
        # so force the split by submitting both as brand-new in one tick.
        self.tracker._add_tracklet(self.person(0, 1, 98.0, height_m=1.2, distance=2.5))
        self.tracker._add_tracklet(self.person(1, 1, 8.0, height_m=1.8, distance=2.5))
        # 33% apart in height kept them apart; now both read the same and the
        # per-tick collapse merges the younger world into the older.
        self.tracker._add_tracklet(self.person(0, 1, 98.0, height_m=1.8, distance=2.5))
        self.tracker._update_and_notify(time.perf_counter())
        out = self.emitted[-1]
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)

    def test_collapse_of_equal_age_keeps_the_lower_world_id(self) -> None:
        t: float = time.perf_counter()

        def at_t(tracklet: Tracklet[None]) -> Tracklet[None]:
            return replace(tracklet, timestamp=t, created_at=t, last_active=t)

        self.tracker._add_tracklet(at_t(self.person(1, 1, 8.0, height_m=1.8, distance=2.5)))     # world 0
        self.tracker._add_tracklet(at_t(self.person(0, 1, 98.0, height_m=1.2, distance=2.5)))    # world 1
        self.tracker._add_tracklet(at_t(self.person(0, 1, 98.0, height_m=1.8, distance=2.5)))
        self.tracker._update_and_notify(t)
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)


class TestPrimaryTie(PanoramicTrackerCase):
    def test_a_tie_in_edge_distance_goes_to_the_lower_obs_id(self) -> None:
        # Both views 10 deg from their field edge, at the same azimuth (90): one world, a tie.
        out = self.submit(make_tracklet(1, 1, 10.0), make_tracklet(0, 1, 100.0))
        self.assertEqual(len(self.tracker.observations.world_ids()), 1)
        self.assertEqual(out[0].cam_id, 1)                  # the first observation, obs_id 0


class TestSameCameraIdentity(PanoramicTrackerCase):
    """Within one camera, two readings close together are one person: a LOST anchor re-found within
    `reacquire_angle`, or a second active track within `same_cam_angle` — the device does not
    always de-duplicate (NMS double boxes, a re-acquired person's old id coming back). Farther
    apart they are two people, and `split_worlds` repairs a joined pair that separates."""

    def annotated(self, tracklet: Tracklet[None]) -> Tracklet[PanoramicAnnotation]:
        return tracklet.annotated(self.tracker.rig.annotate(tracklet.roi, tracklet.cam_id))

    def test_a_duplicate_box_joins_its_world(self) -> None:
        # NMS passed two boxes on one body: the second device id births a world, and the same
        # tick's collapse merges it on the fresh boxes — one world, one emitted pose, and the
        # ghost never reaches the primary channel.
        self.submit(make_tracklet(0, 1, 50.0))
        out = self.submit(make_tracklet(0, 2, 52.0))
        self.assertEqual(self.tracker.observations.world_of(0, 2), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_a_birth_against_stale_data_heals_in_its_tick(self) -> None:
        # The journal-captured incident (diagnosis 20261019-160906): the camera goes quiet, the
        # stored view goes stale at 53°, then one batch carries the duplicate at 39.6° and the
        # real track at 42.5°. The intake never matches simultaneous tracks, so the duplicate
        # births a world — and the collapse merges it the same tick, on this tick's boxes.
        self.submit(make_tracklet(0, 1, 53.0))
        out = self.submit(make_tracklet(0, 2, 39.6), make_tracklet(0, 1, 42.5))
        self.assertEqual(self.tracker.observations.world_of(0, 2), 0)
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_non_overlapping_neighbours_inside_the_angle_stay_two_worlds(self) -> None:
        # Two narrow boxes 4° apart: within `same_cam_angle`, but disjoint — a duplicate sits on
        # the body it duplicates, so no overlap means two people, and the collapse stays out.
        first = make_tracklet(0, 1, 50.0)
        first = replace(first, roi=replace(first.roi, x=50.0 / FOV - 0.015, width=0.03))
        second = make_tracklet(0, 2, 54.0)
        second = replace(second, roi=replace(second.roi, x=54.0 / FOV - 0.015, width=0.03))
        self.submit(first)
        out = self.submit(second)
        self.assertEqual(self.tracker.observations.world_of(0, 2), 1)
        self.assertEqual(set(out.keys()), {0, 1})

    def test_two_people_beyond_the_gate_stay_two_worlds(self) -> None:
        self.submit(make_tracklet(0, 1, 50.0))
        out = self.submit(make_tracklet(0, 2, 58.0))
        self.assertEqual(self.tracker.observations.world_of(0, 2), 1)
        self.assertEqual(set(out.keys()), {0, 1})

    def test_a_seam_link_skips_a_world_this_camera_already_sees(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))                        # azimuth 88: world 0
        self.submit(make_tracklet(1, 1, 8.0))                         # the same person in cam 1
        out = self.submit(make_tracklet(1, 2, 14.0))                  # someone else, 6° along: past
        self.assertEqual(self.tracker.observations.world_of(1, 2), 1)  # `same_cam_angle`, and the
        self.assertEqual(set(out.keys()), {0, 1})                     # link skips the seen world

    def test_a_re_acquisition_skips_a_world_re_found_elsewhere(self) -> None:
        self.submit(make_tracklet(0, 1, 50.0))
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.REMOVED))   # a LOST anchor at 50
        self.submit(make_tracklet(0, 2, 51.0))                        # re-found: world 0
        self.submit(make_tracklet(0, 2, 60.0))                        # ...and walks away
        self.submit(make_tracklet(0, 3, 54.0))                        # someone else near the anchor
        self.assertEqual(self.tracker.observations.world_of(0, 2), 0)
        self.assertEqual(self.tracker.observations.world_of(0, 3), 1)

    def test_a_lost_anchor_whose_track_returns_stays_one_person(self) -> None:
        # The comeback race, the doubling `same_cam_angle` exists for: A is LOST but the device
        # still holds the track; C passes close by under a new id and re-acquires A's world. When
        # A's id comes back next to C, the two active views are one person seen twice.
        self.submit(make_tracklet(0, 1, 50.0))                        # A: world 0
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.LOST))
        self.submit(make_tracklet(0, 2, 53.0))                        # C: re-acquires world 0
        self.assertEqual(self.tracker.observations.world_of(0, 2), 0)
        out = self.submit(make_tracklet(0, 1, 50.0), make_tracklet(0, 2, 53.0))
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        self.assertEqual(self.tracker.observations.world_of(0, 2), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_a_joined_pair_that_separates_splits_into_two_people(self) -> None:
        # The other half of the gate: once the two views walk apart — past the split's 1.5× the
        # collapse gate, so a pair at the gate does not flap — they were two people after all,
        # and the younger moves to a world of its own.
        self.submit(make_tracklet(0, 1, 50.0))
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.LOST))
        self.submit(make_tracklet(0, 2, 53.0))                        # joins world 0
        self.submit(make_tracklet(0, 1, 50.0), make_tracklet(0, 2, 53.0))
        out = self.submit(make_tracklet(0, 1, 45.0), make_tracklet(0, 2, 58.0))  # 13° apart
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        self.assertEqual(self.tracker.observations.world_of(0, 2), 1)
        self.assertEqual(set(out.keys()), {0, 1})

    def test_a_re_acquisition_whose_old_track_ends_is_not_split(self) -> None:
        # The device handing a person a new id while the old one is still LOST: the old one ends.
        self.submit(make_tracklet(0, 1, 50.0))
        self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.LOST))
        self.submit(make_tracklet(0, 2, 51.0))
        out = self.submit(make_tracklet(0, 1, 50.0, status=TrackingStatus.REMOVED), make_tracklet(0, 2, 51.0))
        self.assertEqual(self.tracker.observations.world_of(0, 2), 0)
        self.assertEqual(set(out.keys()), {0})

    def test_worlds_this_camera_sees_apart_are_never_collapsed(self) -> None:
        # Cam 1's view (azimuth 89) sits in the world of cam 0's person at 84, and is the mutual
        # nearest match of cam 0's person at 92 — a pair the cross-camera collapse would merge.
        # The two cam-0 people are 8° apart, past `same_cam_angle`, so the same-camera collapse
        # stays out of it too.
        observations = self.tracker.observations
        observations.add(self.annotated(make_tracklet(0, 1, 102.0)))
        world: int | None = observations.add(self.annotated(make_tracklet(0, 2, 94.0)))
        observations.add(self.annotated(make_tracklet(1, 1, 9.0)), world_id=world)
        self.submit()
        self.assertNotEqual(observations.world_of(0, 1), observations.world_of(0, 2))


class TestSplitWorlds(PanoramicTrackerCase):
    """A seam link can join the wrong pair when two people arrive together; the world is split again
    once its views stop agreeing, and the detached view rejoins its own person."""

    def test_a_wrong_seam_merge_repairs_itself_when_the_two_separate(self) -> None:
        self.submit(make_tracklet(0, 1, 96.0))              # A, azimuth 86: world 0
        self.submit(make_tracklet(1, 1, 9.0))               # B seen by cam 1 first, azimuth 89: joins A
        self.submit(make_tracklet(0, 2, 102.0))             # B counted by cam 0, 6° past A: not a
        observations = self.tracker.observations            # duplicate, and cam 0 already sees world 0
        self.assertEqual(observations.world_of(1, 1), 0)    # the wrong merge
        self.assertEqual(observations.world_of(0, 2), 1)

        # A walks away to azimuth 70; B stays put in both cameras.
        self.submit(make_tracklet(0, 1, 80.0), make_tracklet(1, 1, 9.0), make_tracklet(0, 2, 102.0))
        self.assertEqual(observations.world_of(0, 1), 0)                        # A keeps their world
        self.assertNotEqual(observations.world_of(1, 1), 0)                     # B's cam-1 view left it
        self.assertEqual(observations.world_of(1, 1), observations.world_of(0, 2))   # and rejoined B

    def test_the_repair_runs_with_every_slot_in_use(self) -> None:
        # The repair needs a fresh world for the detached view; world ids are unbounded, so a full
        # roster cannot block it: B keeps a slot through the split (their rejoined world inherits
        # it), and A's azimuth stops blending B's cam-1 view.
        self.tracker = PanoramicTracker(self.settings, max_players=2, num_cams=4, flip_v=[False] * 4)
        self.tracker.add_tracklet_callback(self.emitted.append)
        self.submit(make_tracklet(0, 1, 96.0))              # A: world 0, slot 0
        self.submit(make_tracklet(1, 1, 9.0))               # B seen by cam 1 first: wrongly joins A
        self.submit(make_tracklet(0, 2, 102.0))             # B counted by cam 0: the last slot
        observations = self.tracker.observations
        self.assertEqual(observations.world_of(1, 1), 0)    # the wrong merge, with nothing free

        out = self.submit(make_tracklet(0, 1, 80.0), make_tracklet(1, 1, 9.0), make_tracklet(0, 2, 102.0))
        self.assertEqual(observations.world_of(0, 1), 0)                        # A keeps their world
        self.assertEqual(observations.world_of(1, 1), observations.world_of(0, 2))   # B is whole again
        self.assertEqual(set(out.keys()), {0, 1})                               # both still emitted
        self.assertEqual((observations.players.in_use, observations.players.waiting), (2, 0))

    def test_views_that_drift_within_the_margin_stay_together(self) -> None:
        self.submit(make_tracklet(0, 1, 96.0))              # azimuth 86
        self.submit(make_tracklet(1, 1, 8.0))               # azimuth 88: world 0
        self.submit(make_tracklet(0, 1, 94.0), make_tracklet(1, 1, 14.0))   # 84 and 94: 10° apart
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)


class TestPlayerSlots(unittest.TestCase):

    def test_slots_are_assigned_in_order(self) -> None:
        slots = PlayerSlots(4)
        for world in range(3):
            slots.add(world)
        self.assertEqual([slots.slot_of(w) for w in range(3)], [0, 1, 2])

    def test_freed_slots_are_reused_as_late_as_possible(self) -> None:
        slots = PlayerSlots(4)
        for world in range(3):
            slots.add(world)
        slots.remove(0)
        slots.remove(1)
        # Freed slots go to the back: the never-used 3 is handed out before 0 and 1 come around
        for world in range(3, 6):
            slots.add(world)
        self.assertEqual([slots.slot_of(w) for w in (3, 4, 5)], [3, 0, 1])

    def test_exhaustion_waits_instead_of_refusing(self) -> None:
        slots = PlayerSlots(1)
        slots.add(0)
        slots.add(1)
        self.assertIsNone(slots.slot_of(1))
        self.assertEqual((slots.in_use, slots.waiting), (1, 1))

    def test_a_freed_slot_goes_to_the_oldest_waiter(self) -> None:
        slots = PlayerSlots(1)
        for world in range(3):
            slots.add(world)
        slots.remove(0)
        self.assertEqual(slots.slot_of(1), 0)
        self.assertIsNone(slots.slot_of(2))

    def test_a_waiter_that_leaves_is_forgotten(self) -> None:
        slots = PlayerSlots(1)
        for world in range(3):
            slots.add(world)
        slots.remove(1)                       # the first waiter leaves before being served
        slots.remove(0)
        self.assertEqual(slots.slot_of(2), 0)
        self.assertEqual((slots.in_use, slots.waiting), (1, 0))

    def test_merge_keeps_the_survivors_slot(self) -> None:
        slots = PlayerSlots(2)
        slots.add(0)
        slots.add(1)
        slots.merge(0, 1)                     # both slotted: the survivor's stays, the other frees
        self.assertEqual(slots.slot_of(0), 0)
        self.assertIsNone(slots.slot_of(1))
        slots.add(2)
        self.assertEqual(slots.slot_of(2), 1)

    def test_merge_inherits_a_slot_for_a_waiting_survivor(self) -> None:
        slots = PlayerSlots(1)
        slots.add(0)
        slots.add(1)                          # waiting
        slots.merge(1, 0)                     # the waiter survives (older observations): inherits
        self.assertEqual(slots.slot_of(1), 0)
        self.assertEqual((slots.in_use, slots.waiting), (1, 0))

    def test_merge_of_two_waiters_is_bookkeeping_only(self) -> None:
        slots = PlayerSlots(1)
        for world in range(3):
            slots.add(world)
        slots.merge(1, 2)
        self.assertEqual(slots.waiting, 1)
        slots.remove(0)
        self.assertEqual(slots.slot_of(1), 0)


# Rig geometry for the parallax tests: 4 cameras, fov 127, lens 0.36 m out and 0.5 m up.
PARALLAX_FOV = 127.0
TARGET_FOV = 90.0
CAMERA_RADIUS = 0.36
CAMERA_HEIGHT = 0.5
# The tracked zone, deliberately WIDER than the studio settings file's R 1.5 – R 3.5. It was chosen when
# the distance was clamped to the zone, to keep that clamp clear of the frame's own nearest
# readable row; the clamp is gone, and the geometry tests below only ever read distances, so the
# zone now matters to them only through the overlap band and the parallax depth.
ZONE_MIN_RADIUS = 1.0
ZONE_MAX_RADIUS = 4.0
# The delivered frame: P800 aimed up 16 on the sensor's full reach (1152 rows), the ideal lens.
# Rows are tangents of elevation below the horizon row (`FrameWindow`), so a depression angle
# is a row through `row_from_elevation`, never `0.5 + angle / vfov`.
ROWS = 1152
WINDOW = frame_window((1280, 800), (1280, ROWS), 1280, PARALLAX_FOV, 16.0)
HORIZON_ROW = WINDOW.horizon_px / (ROWS - 1)
FOCAL_ROWS = WINDOW.focal / (ROWS - 1)


def feet_row(distance: float) -> float:
    """The normalised row where the feet of someone `distance` m out meet the floor."""
    depression = math.degrees(math.atan(CAMERA_HEIGHT / distance))
    return row_from_elevation(-depression, HORIZON_ROW, FOCAL_ROWS)


def head_row(height_m: float, distance: float) -> float:
    """The normalised row of the top of someone `height_m` tall, `distance` m out."""
    elevation = math.degrees(math.atan((height_m - CAMERA_HEIGHT) / distance))
    return row_from_elevation(elevation, HORIZON_ROW, FOCAL_ROWS)


def synth_observation(cam_id: int, world_azimuth: float, radius: float,
                      person_height: float | None = None) -> tuple[Rect, float]:
    """Build the ROI a camera on the rig would report for a person standing at
    ``world_azimuth`` degrees, ``radius`` m from the rig center. Returns the ROI and the true
    camera->person distance.

    Inverts the tracker's own projection so the parallax correction can be checked against
    ground truth. The frame is cylindrical and level, so the column is the bearing, linearly,
    and the row is the tangent of the elevation — and the box *bottom* is where the feet meet
    the floor, which is the only thing the distance estimate reads.

    ``person_height`` puts the box *top* on the head of a person that tall, which is what the
    height estimate reads; without it the box keeps a fixed fraction of the frame, which is
    what the parallax tests want.
    """
    fov_overlap = (PARALLAX_FOV - TARGET_FOV) / 2.0
    facing = TARGET_FOV * cam_id + PARALLAX_FOV / 2.0 - fov_overlap  # world angle the camera faces
    cx = CAMERA_RADIUS * math.cos(math.radians(facing))
    cy = CAMERA_RADIUS * math.sin(math.radians(facing))
    px = radius * math.cos(math.radians(world_azimuth))
    py = radius * math.sin(math.radians(world_azimuth))
    dx, dy = px - cx, py - cy
    distance = math.hypot(dx, dy)
    bearing = math.degrees(math.atan2(dy, dx))
    theta = (bearing - facing + 180.0) % 360.0 - 180.0  # offset from camera facing
    local_angle = theta + PARALLAX_FOV / 2.0
    # Feet on the floor, CAMERA_HEIGHT below the lens: a depression angle, hence a row.
    bottom = feet_row(distance)
    width = 0.05
    center_x = local_angle / PARALLAX_FOV
    height = 0.4 if person_height is None else bottom - head_row(person_height, distance)
    return Rect(x=center_x - width / 2.0, y=bottom - height, width=width, height=height), distance


class TestOverlapBand(unittest.TestCase):
    """The band `angle_in_overlap` tests, derived at the tracked zone's far edge.

    It used to be `cam_fov - target_fov`, the band two cameras share at *infinite* distance, which
    flagged 58% of every camera's field and widened a mark's field 12° of azimuth
    before the person was anywhere near a seam. Deriving it at the zone's outer circle is the
    tightest choice that still never under-reports anywhere people are tracked — and under-reporting
    is the failure that matters, because it splits one person into two worlds at a seam.
    """

    def make_rig(self, camera_radius: float = CAMERA_RADIUS,
                      zone: tuple[float, float] = (1.5, 3.5)) -> Rig:
        g = Rig(cam_fov=PARALLAX_FOV, target_fov=TARGET_FOV)
        g.set_camera_radius(camera_radius)
        g.set_zone(*zone)
        return g

    def test_the_rig_band(self) -> None:
        # R 0.36 camera radius, R 1.5 – R 3.5 zone, 127 deg fields on 90 deg sectors.
        g = self.make_rig()
        self.assertAlmostEqual(g.overlap_band, 28.3, delta=0.05)     # local angle: the threshold
        # The same threshold in azimuth, at the depth the marks are drawn on — which is what the
        # panorama's overlap lines use, so a mark's field changes width exactly on the line.
        self.assertAlmostEqual(g.overlap_azimuth, 31.0, delta=0.05)
        # Wider than the local band, because a nearer depth pulls a bearing toward the camera's
        # own axis and so away from the seam the band is measured from.
        self.assertGreater(g.overlap_azimuth, g.overlap_band)

    def test_zero_camera_radius_is_the_bare_field_at_any_zone(self) -> None:
        # With the cameras at the center there is no depth question left to ask, so the band is
        # exact and the whole derivation collapses. This is why the FOV-110 fixtures above, which
        # leave `camera_radius` at 0, are untouched by any of this.
        for zone in ((1.5, 3.5), (1.0, 50.0), (0.5, 0.75)):
            with self.subTest(zone=zone):
                g = self.make_rig(camera_radius=0.0, zone=zone)
                self.assertAlmostEqual(g.overlap_band, PARALLAX_FOV - TARGET_FOV, places=9)
                self.assertAlmostEqual(g.overlap_azimuth, PARALLAX_FOV - TARGET_FOV, places=9)

    def test_it_widens_with_the_zone_and_approaches_the_bare_field(self) -> None:
        bands = [self.make_rig(zone=(0.5, r)).overlap_band for r in (1.5, 2.25, 3.5, 20.0)]
        self.assertEqual(bands, sorted(bands))
        self.assertLess(bands[-1], PARALLAX_FOV - TARGET_FOV)        # never reaches infinity
        self.assertGreater(bands[-1], 33.0)                          # but gets close

    def test_nothing_is_shared_once_the_sectors_stop_meeting(self) -> None:
        # Below about R 1.0 a camera pushed 0.36 m outward no longer reaches its neighbour's
        # sector at all — the reason the zone has a floor.
        g = self.make_rig(zone=(0.5, 1.0))
        self.assertEqual(g.overlap_band, 0.0)
        self.assertEqual(g.overlap_azimuth, 0.0)
        self.assertFalse(g.angle_in_overlap(PARALLAX_FOV / 2.0))

    def test_an_observation_between_the_two_bands_is_no_longer_flagged(self) -> None:
        """The behaviour change, stated as the case that moved. A column 30 deg in from the field
        edge was inside the old infinite-distance band (37) and is outside the R 3.5 one (28.3), so
        the tracker no longer believes a second camera can see it — and it cannot: at R 3.5 the
        shared band really is 26.4 deg of azimuth."""
        g = self.make_rig()
        local: float = PARALLAX_FOV - 30.0
        self.assertTrue(local > PARALLAX_FOV - (PARALLAX_FOV - TARGET_FOV))   # inside the old band
        self.assertFalse(g.angle_in_overlap(local))                           # outside the new one
        self.assertTrue(g.angle_in_overlap(PARALLAX_FOV - 20.0))              # still flagged nearer

    def test_the_drawn_line_is_exactly_where_the_flag_flips(self) -> None:
        """What `overlap_azimuth` exists for. The panorama draws two verticals per seam at
        ±`overlap_azimuth`/2 and switches a mark's field width on `angle_in_overlap`. Those are
        the same threshold, but one is a local angle and the other a strip position, and a local
        angle has no single azimuth — project it at the wrong depth and the line sits
        where nothing happens. Pinned here because the two live in different files."""
        g = self.make_rig()
        line: float = g.target_fov - g.overlap_azimuth / 2.0
        # The last local angle still inside the flag, carried to the strip the way a mark is.
        flips: float = camera_local_to_azimuth(g.cam_fov - g.overlap_band, 0, g.cam_fov,
                                               g.target_fov, g._camera_radius, g.parallax_radius)
        self.assertAlmostEqual(line, flips, places=9)
        # And it is genuinely a different place from the far-edge projection it used to be.
        far_edge: float = camera_local_to_azimuth(g.cam_fov - g.overlap_band, 0, g.cam_fov,
                                                  g.target_fov, g._camera_radius,
                                                  g._max_radius)
        self.assertGreater(abs(far_edge - flips), 1.0)

    def test_a_max_below_the_min_collapses_rather_than_inverting(self) -> None:
        g = self.make_rig(zone=(1.5, 1.0))
        self.assertAlmostEqual(g._min_radius, 1.5, places=9)
        self.assertAlmostEqual(g._max_radius, 1.5, places=9)


class TestRigParallax(unittest.TestCase):

    def make_rig(self, camera_radius: float = CAMERA_RADIUS,
                      zone: tuple[float, float] = (ZONE_MIN_RADIUS, ZONE_MAX_RADIUS)) -> Rig:
        g = Rig(cam_fov=PARALLAX_FOV, target_fov=TARGET_FOV)
        g.set_camera_radius(camera_radius)
        g.set_camera_height(CAMERA_HEIGHT)
        g.set_zone(*zone)
        g.set_window(WINDOW, ROWS)
        return g

    def test_recovers_true_azimuth_on_the_corrected_cylinder(self) -> None:
        # The correction assumes ONE depth — `parallax_radius`, derived from the zone — so that
        # is where it is exact. A person standing on it is recovered to the degree from either
        # side of the seam, which is the property the whole fusion rests on.
        g = self.make_rig()
        radius: float = g.parallax_radius
        for cam_id in (0, 1):
            roi, _distance = synth_observation(cam_id, world_azimuth=90.0, radius=radius)
            _local, world, _dist = g.calc_angle(roi, cam_id)
            self.assertAlmostEqual(world, 90.0, delta=0.05,
                                   msg=f"cam {cam_id} did not recover 90 deg on the cylinder")

    def test_off_the_cylinder_the_error_is_bounded_and_symmetric(self) -> None:
        """Away from the assumed depth each camera errs, and — because they see the person on
        opposite sides of their own axes — in opposite directions, so the *seam disagreement* is
        twice one camera's error. It has to stay inside `link_angle` everywhere in the zone, or a
        crossing splits. Bounded, and zero on the cylinder.

        On the STUDIO zone (R 1.5 – R 3.5), because that is the configuration whose bound is quoted
        in TRACKER.md — the surrounding fixture uses a wider R 1 – R 4, and a wider zone
        necessarily has a worse worst case (14.4° at R 1 – R 4, which is the honest cost of
        claiming that much floor)."""
        g = self.make_rig(zone=(1.5, 3.5))
        self.assertAlmostEqual(g.parallax_radius, 2.1, places=9)
        worst: float = 0.0
        for radius in (1.5, 2.0, g.parallax_radius, 3.0, 3.5):
            with self.subTest(radius=radius):
                reported = []
                for cam_id in (0, 1):
                    roi, _d = synth_observation(cam_id, world_azimuth=90.0, radius=radius)
                    reported.append(g.calc_angle(roi, cam_id)[1])
                gap: float = abs(reported[1] - reported[0])
                worst = max(worst, gap)
                # Each camera is off by half the gap, and they straddle the truth.
                self.assertAlmostEqual((reported[0] + reported[1]) / 2.0, 90.0, delta=0.1)
                if abs(radius - g.parallax_radius) < 1e-6:
                    self.assertLess(gap, 0.1)       # exact on the cylinder
        self.assertLess(worst, 6.8, f'seam disagreement {worst:.2f} deg over R 1.5 – R 3.5')

    def test_the_azimuth_ignores_the_box_bottom(self) -> None:
        """The point of taking the measured distance out. The device's box bottom sits below the
        feet, which is why `estimate_distance` reads short — and while that number fed the parallax
        triangle, the bias moved every person's *bearing*, in opposite directions at a seam. Now
        the same person with the box bottom dragged anywhere reports the same azimuth."""
        g = self.make_rig()
        for cam_id in (0, 1):
            roi, _d = synth_observation(cam_id, world_azimuth=90.0, radius=2.0)
            angles, distances = [], []
            for delta in (0.0, 0.05, 0.15, 0.4):        # box bottom dragged down the frame
                dragged = replace(roi, height=roi.height + delta)
                _local, world, distance = g.calc_angle(dragged, cam_id)
                angles.append(world)
                distances.append(distance)
            self.assertAlmostEqual(max(angles), min(angles), places=9,
                                   msg=f'cam {cam_id} azimuth still moves with the box bottom')
            # ... while the reported metres do move, which is what makes this a real test.
            self.assertGreater(max(distances) - min(distances), 0.2)

    def test_uncorrected_model_disagrees_at_seam(self) -> None:
        # Sanity check that the correction is actually doing something: with
        # parallax disabled the two cameras disagree by several degrees.
        g = self.make_rig(camera_radius=0.0)
        roi0, _ = synth_observation(0, world_azimuth=90.0, radius=2.0)
        roi1, _ = synth_observation(1, world_azimuth=90.0, radius=2.0)
        _l0, world0, _d0 = g.calc_angle(roi0, 0)
        _l1, world1, _d1 = g.calc_angle(roi1, 1)
        self.assertGreater(abs(world0 - world1), 5.0)

    def test_disabled_matches_raw_model(self) -> None:
        g = self.make_rig(camera_radius=0.0)
        roi = Rect(x=0.6, y=0.1, width=0.05, height=0.5)
        local, world, _dist = g.calc_angle(roi, 2)
        fov_overlap = (PARALLAX_FOV - TARGET_FOV) / 2.0
        expected = (TARGET_FOV * 2 + local - fov_overlap) % 360.0
        self.assertAlmostEqual(world, expected, places=6)

    def test_column_to_azimuth_is_the_box_center_chain(self) -> None:
        # A keypoint's column goes through the same projection as a box center, so the two are
        # comparable — the premise of shifting a pose's azimuth by their difference.
        g = self.make_rig()
        for cam_id in range(4):
            for x in (0.1, 0.5, 0.93):
                roi = Rect(x=x - 0.02, y=0.1, width=0.04, height=0.5)
                with self.subTest(cam_id=cam_id, x=x):
                    self.assertAlmostEqual(g.column_to_azimuth(cam_id, x), g.calc_angle(roi, cam_id)[1],
                                           places=9)

    def test_column_to_azimuth_center_is_the_camera_axis(self) -> None:
        g = self.make_rig()
        for cam_id in range(4):
            self.assertAlmostEqual(g.column_to_azimuth(cam_id, 0.5), TARGET_FOV * (cam_id + 0.5), places=9)

    def test_estimate_distance_reads_the_feet_not_the_height(self) -> None:
        # The whole point of the floor-plane model: arms up, legs pulled up and bending over all
        # change a box's height and none of them move the feet, so the estimate must not care.
        g = self.make_rig()
        bottom = feet_row(2.0)
        base = g.estimate_distance(Rect(y=bottom - 0.4, height=0.4))
        self.assertAlmostEqual(base, 2.0, places=6)
        for height in (0.1, 0.25, 0.6):
            with self.subTest(height=height):
                self.assertAlmostEqual(g.estimate_distance(Rect(y=bottom - height, height=height)),
                                       base, places=9)

    def test_estimate_distance_matches_the_floor_geometry(self) -> None:
        g = self.make_rig()
        for want in (1.5, 2.0, 3.0, 3.9):
            with self.subTest(distance=want):
                got = g.estimate_distance(Rect(y=feet_row(want) - 0.4, width=0.05, height=0.4))
                self.assertAlmostEqual(got, want, places=6)

    def test_the_bottom_row_is_the_nearest_readable_distance(self) -> None:
        # The window is pinned at the sensor's bottom reach, so feet on the last row are as close
        # as the frame can read: camera_height / tan(-elevation_bottom), 1.14 m at P800 and tilt 16.
        g = self.make_rig()
        nearest = CAMERA_HEIGHT / math.tan(math.radians(-WINDOW.elevation_bottom))
        self.assertAlmostEqual(g.estimate_distance(Rect(y=0.6, height=0.4)), nearest, places=6)
        self.assertAlmostEqual(nearest, 1.14, delta=0.01)

    def test_feet_not_on_this_floor_read_infinitely_far(self) -> None:
        g = self.make_rig()
        # Feet at or above the horizon: nobody standing on this floor.
        self.assertEqual(g.estimate_distance(Rect(y=HORIZON_ROW - 0.5, height=0.5)), math.inf)
        self.assertEqual(g.estimate_distance(Rect(y=0.0, height=0.5)), math.inf)

    def test_estimate_distance_is_not_clamped_to_the_zone(self) -> None:
        # The point of removing the clamp: someone well past the far edge reads where they are, so
        # the far-edge filter can see them and the panorama can show them.
        g = self.make_rig()
        for want in (5.0, 8.0, 12.0):
            with self.subTest(distance=want):
                got = g.estimate_distance(Rect(y=feet_row(want) - 0.2, width=0.05, height=0.2))
                self.assertAlmostEqual(got, want, places=6)

    def test_estimate_distance_uses_boxes_that_leave_the_frame(self) -> None:
        # The device extrapolates the extent of a partly-visible person and nothing clamps it on
        # the way in, so `bottom` past 1.0 is kept, not thrown away. It is monotonic across the frame
        # edge — closer feet, closer person — and stays a positive distance however far it runs.
        g = self.make_rig()
        near_edge = g.estimate_distance(Rect(y=0.55, height=0.44))     # bottom 0.99, in frame
        at_edge = g.estimate_distance(Rect(y=0.6, height=0.4))         # bottom 1.00, at the edge
        past_edge = g.estimate_distance(Rect(y=0.7, height=0.4))       # bottom 1.10, extrapolated
        absurd = g.estimate_distance(Rect(y=1.5, height=0.5))          # bottom 2.00
        self.assertGreater(near_edge, at_edge)
        self.assertGreater(at_edge, past_edge)
        self.assertGreater(past_edge, absurd)
        self.assertGreater(absurd, 0.0)

    def test_a_box_may_start_above_the_frame(self) -> None:
        # A tall person close in: head extrapolated above the top. Only the bottom is read, so
        # the estimate is unaffected by how far above 0 the box starts.
        g = self.make_rig()
        cut = g.estimate_distance(Rect(y=-0.3, height=1.2))            # bottom 0.9
        whole = g.estimate_distance(Rect(y=0.5, height=0.4))           # bottom 0.9
        self.assertAlmostEqual(cut, whole, places=9)
        self.assertTrue(math.isfinite(cut))                            # a real reading


class TestSeamBirths(unittest.TestCase):
    """What `seam.dead_zone` costs, on the real rig's geometry rather than a round fov.

    The zone exists so that nobody is created twice on a seam: a brand-new observation inside it
    is refused, and the person is picked up by whichever camera has them well inside its field.
    Close in, both cameras have them near an edge and neither will start them — a deliberate
    choice, since half a person tracked from one edge is worse than no person — and this is the
    test that pins where that boundary actually falls.
    """

    def setUp(self) -> None:
        self.settings = PanoramicTrackerSettings(fov=PARALLAX_FOV)
        self.settings.rig.camera_radius = CAMERA_RADIUS
        self.settings.rig.camera_height = CAMERA_HEIGHT
        self.settings.seam.dead_zone = 6.5
        self.tracker = PanoramicTracker(self.settings, max_players=8, num_cams=4, flip_v=[False] * 4)
        # The fixture's own frame, as in `TestRigParallax`: P800 up 16 on the full reach.
        self.tracker.rig.set_window(WINDOW, ROWS)
        self.emitted: list[TrackletDict[PanoramicAnnotation]] = []
        self.tracker.add_tracklet_callback(self.emitted.append)

    def arrive(self, radius: float) -> TrackletDict:
        """Both cameras' first sight of a person standing on the cam0/cam1 seam."""
        for cam_id in (0, 1):
            roi, _distance = synth_observation(cam_id, world_azimuth=90.0, radius=radius)
            self.tracker._add_tracklet(
                Tracklet(cam_id=cam_id, status=TrackingStatus.TRACKED, roi=roi,
                         device_id=1, device_age=10, **stamps()))
        self.tracker._update_and_notify(time.perf_counter())
        return self.emitted[-1]

    def test_no_birth_on_a_seam_inside_the_dead_zone(self) -> None:
        # R 1.35, the inner edge of the play zone: 5.4 deg from both field edges, inside 6.5.
        self.assertEqual(self.arrive(1.35), {})

    def test_one_world_born_once_outside_it(self) -> None:
        # R 1.75: 8.8 deg from both edges. The first camera starts the person and the second
        # links into the same world rather than creating a second one.
        out = self.arrive(1.75)
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)
        self.assertEqual(self.tracker.observations.world_of(1, 1), 0)


class RigTrackerCase(unittest.TestCase):
    """A tracker on the rig's geometry (R 0.36 camera radius, R 1.5 – R 3.5 zone) with the fixture's own
    frame, so a synthesised box puts the feet where the person really stands. No tests of its own."""

    AXIS: float = 45.0            # camera 0's optical axis, in world azimuth

    def setUp(self) -> None:
        self.settings = PanoramicTrackerSettings(fov=PARALLAX_FOV)
        self.settings.rig.camera_radius = CAMERA_RADIUS
        self.settings.rig.camera_height = CAMERA_HEIGHT
        self.settings.lost_timeout = 2.0
        self.tracker = PanoramicTracker(self.settings, max_players=8, num_cams=4, flip_v=[False] * 4)
        self.tracker.rig.set_window(WINDOW, ROWS)
        self.emitted: list[TrackletDict[PanoramicAnnotation]] = []
        self.observed: list[list[Tracklet[PanoramicAnnotation]]] = []
        self.tracker.add_tracklet_callback(self.emitted.append)
        self.tracker.add_observation_callback(self.observed.append)

    def seen(self, radius: float, device_id: int = 1, seconds_ago: float = 0.0,
             status: TrackingStatus = TrackingStatus.TRACKED, age: int = 10,
             height: float | None = None, azimuth: float | None = None) -> TrackletDict:
        """Camera 0 sees someone at `radius`, on its own axis unless `azimuth` says otherwise
        (a second person must stand past `same_cam_angle`, or they read as the first one seen
        twice), last detected `seconds_ago`. `height` overrides the box's height (frame
        fraction), keeping its bottom on the feet."""
        roi, _distance = synth_observation(0, world_azimuth=self.AXIS if azimuth is None else azimuth,
                                           radius=radius)
        if height is not None:
            roi = replace(roi, y=roi.y + roi.height - height, height=height)
        self.tracker._add_tracklet(Tracklet(cam_id=0, status=status, roi=roi, device_id=device_id,
                                            device_age=age, **stamps(seconds_ago)))
        self.tracker._update_and_notify(time.perf_counter())
        return self.emitted[-1]


class TestFarEdge(RigTrackerCase):
    """Past `zone_max_radius` a person is not seen: handled exactly like a missed detection."""

    def test_the_edge_is_a_radius_not_a_camera_distance(self) -> None:
        """A camera sits `camera_radius` out toward the person, so it reads them nearer than their
        radius: on its axis at R 3.6 it reads 3.24 m, which a camera-distance test against 3.5
        would wrongly accept."""
        g = self.tracker.rig
        on_axis: float = PARALLAX_FOV / 2.0
        self.assertTrue(g.beyond_zone(on_axis, 3.6 - CAMERA_RADIUS))
        self.assertFalse(g.beyond_zone(on_axis, 3.4 - CAMERA_RADIUS))
        self.assertTrue(g.beyond_zone(on_axis, math.inf))            # feet not on this floor

    def test_a_new_arrival_past_the_edge_is_not_started(self) -> None:
        self.assertEqual(self.seen(4.0), {})
        self.assertIsNone(self.tracker.observations.world_of(0, 1))
        self.assertEqual(set(self.seen(3.0).keys()), {0})             # inside: started

    def test_a_brief_excursion_changes_nothing_visible(self) -> None:
        # A jump, or feet hidden for a moment: LOST, but still emitted (and posed, inside pose's
        # `detection_timeout`).
        self.seen(3.0)
        out = self.seen(4.0)
        self.assertEqual(set(out.keys()), {0})
        observation = self.tracker.observations.live(0, 1)
        assert observation is not None
        self.assertEqual(observation.status, TrackingStatus.LOST)

    def test_walking_out_does_not_restart_the_clock(self) -> None:
        """The trap the store's `latest` argument exists for: the observation follows the person
        out (so the panorama does too), but its `last_active` stays where they were last inside."""
        self.seen(3.0, seconds_ago=1.5)
        before = self.tracker.observations.live(0, 1)
        assert before is not None
        out = self.seen(4.0)
        after = self.tracker.observations.live(0, 1)
        assert after is not None and isinstance(after.annotation, PanoramicAnnotation)
        self.assertEqual(after.last_active, before.last_active)
        self.assertAlmostEqual(after.annotation.distance, 4.0 - CAMERA_RADIUS, delta=0.01)
        self.assertEqual(set(out.keys()), {0})                         # remembered: 1.5 s < lost_timeout

    def test_someone_who_stays_out_is_forgotten(self) -> None:
        # Last inside 1.5 s ago: alive at that tick (< lost_timeout 2.0). Lowering the timeout
        # below 1.5 before the outside frame stands in for time passing. Without the filter that
        # frame would refresh `last_active` and keep them; with it, the old clock retires them.
        self.seen(3.0, seconds_ago=1.5)
        self.assertEqual(self.tracker.observations.world_ids(), [0])
        self.settings.lost_timeout = 1.2
        self.seen(4.0)
        self.assertEqual(self.tracker.observations.world_ids(), [])

    def test_stepping_back_in_keeps_the_same_person(self) -> None:
        self.seen(3.0)
        self.seen(4.0)
        out = self.seen(3.2)
        self.assertEqual(set(out.keys()), {0})
        observation = self.tracker.observations.live(0, 1)
        assert observation is not None
        self.assertEqual(observation.status, TrackingStatus.TRACKED)
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)

    def test_past_the_edge_blocks_reacquisition(self) -> None:
        # The device drops the person and re-finds them under a new id, but past the edge: not them
        # yet. Back inside, the same world picks them up.
        self.seen(3.0)
        self.seen(3.0, status=TrackingStatus.REMOVED)
        self.seen(4.0, device_id=2)
        self.assertIsNone(self.tracker.observations.world_of(0, 2))
        self.seen(3.0, device_id=3)
        self.assertEqual(self.tracker.observations.world_of(0, 3), 0)


class TestRejectedDetections(RigTrackerCase):
    """Every detection a filter rejects is published on the observation channel with its reason —
    so the panorama can draw it — and never on the primary channel poses come from."""

    def rejected(self) -> dict[Rejection, int]:
        """The reasons on the latest observation channel, counted."""
        counts: dict[Rejection, int] = {}
        for t in self.observed[-1]:
            assert isinstance(t.annotation, PanoramicAnnotation)
            if t.annotation.rejected is not None and t.world_id < 0:
                counts[t.annotation.rejected] = counts.get(t.annotation.rejected, 0) + 1
        return counts

    def test_each_filter_rejects_with_its_reason_off_the_primary_channel(self) -> None:
        cases = {
            Rejection.YOUNG: dict(radius=3.0, age=self.settings.age_filter),
            Rejection.SMALL: dict(radius=3.0, height=self.settings.height_filter / 2.0),
            Rejection.PAST_EDGE: dict(radius=4.0),
        }
        for reason, kwargs in cases.items():
            with self.subTest(reason=reason):
                self.setUp()
                out = self.seen(**kwargs)
                self.assertEqual(out, {})                                  # nobody is emitted
                self.assertEqual(self.rejected(), {reason: 1})             # the strip sees why
                self.assertEqual(self.tracker.observations.world_ids(), [])

    def test_a_new_arrival_in_the_dead_zone_is_rejected(self) -> None:
        # Both cameras' first sight of someone on a seam close in: both inside the dead zone.
        self.settings.seam.dead_zone = 6.5
        for cam_id in (0, 1):
            roi, _d = synth_observation(cam_id, world_azimuth=90.0, radius=1.35)
            self.tracker._add_tracklet(Tracklet(cam_id=cam_id, status=TrackingStatus.TRACKED, roi=roi,
                                                device_id=1, device_age=10, **stamps()))
        self.tracker._update_and_notify(time.perf_counter())
        self.assertEqual(self.emitted[-1], {})
        self.assertEqual(self.rejected(), {Rejection.DEAD_ZONE: 2})

    def test_it_leaves_the_channel_once_accepted_or_ended(self) -> None:
        self.seen(3.0, age=self.settings.age_filter)              # young
        self.assertEqual(self.rejected(), {Rejection.YOUNG: 1})
        self.seen(3.0)                                           # old enough: a person
        self.assertEqual(self.rejected(), {})
        self.assertEqual(self.tracker.observations.world_ids(), [0])
        self.seen(4.0, device_id=2)                                 # someone else, past the edge
        self.assertEqual(self.rejected(), {Rejection.PAST_EDGE: 1})
        self.seen(4.0, device_id=2, status=TrackingStatus.REMOVED)  # the device lets them go
        self.assertEqual(self.rejected(), {})

    def test_a_camera_that_stops_reporting_does_not_leave_it_behind(self) -> None:
        # Last reported 1.5 s ago: still kept at `lost_timeout` 2.0. Lowering it below that stands in
        # for time passing with no further report from the camera — no LOST, no REMOVED.
        self.seen(4.0, seconds_ago=1.5)
        self.assertEqual(self.rejected(), {Rejection.PAST_EDGE: 1})
        self.settings.lost_timeout = 1.2
        self.tracker._update_and_notify(time.perf_counter())
        self.assertEqual(self.rejected(), {})

    def test_off_means_off(self) -> None:
        self.settings.zone_filter = False
        out = self.seen(4.0)
        self.assertEqual(set(out.keys()), {0})                   # tracked like anyone
        self.assertEqual(self.rejected(), {})
        for t in self.observed[-1]:
            assert isinstance(t.annotation, PanoramicAnnotation)
            self.assertIsNone(t.annotation.rejected)

    def test_a_tracked_person_past_the_edge_carries_the_rejection_on_their_own_mark(self) -> None:
        self.seen(3.0)
        self.seen(4.0)
        observation = self.tracker.observations.live(0, 1)
        assert observation is not None and isinstance(observation.annotation, PanoramicAnnotation)
        self.assertEqual(observation.annotation.rejected, Rejection.PAST_EDGE)
        self.assertEqual(self.rejected(), {})                    # one mark, not a second gray line
        self.seen(3.0)
        observation = self.tracker.observations.live(0, 1)
        assert observation is not None and isinstance(observation.annotation, PanoramicAnnotation)
        self.assertIsNone(observation.annotation.rejected)       # back inside: no rejection

    def test_a_tracked_person_whose_box_shrinks_goes_lost_on_their_own_mark(self) -> None:
        # The same as walking out: LOST, the clock not restarted, rejection kept — not frozen as TRACKED
        # beside a gray duplicate.
        self.seen(3.0, seconds_ago=0.5)
        before = self.tracker.observations.live(0, 1)
        self.seen(3.0, height=self.settings.height_filter / 2.0)
        after = self.tracker.observations.live(0, 1)
        assert before is not None and after is not None
        assert isinstance(after.annotation, PanoramicAnnotation)
        self.assertEqual(after.status, TrackingStatus.LOST)
        self.assertEqual(after.last_active, before.last_active)
        self.assertEqual(after.annotation.rejected, Rejection.SMALL)
        self.assertEqual(self.rejected(), {})

    def test_full_player_slots_are_not_a_rejection(self) -> None:
        self.tracker = PanoramicTracker(self.settings, max_players=1, num_cams=4, flip_v=[False] * 4)
        self.tracker.rig.set_window(WINDOW, ROWS)
        self.tracker.add_tracklet_callback(self.emitted.append)
        self.tracker.add_observation_callback(self.observed.append)
        self.seen(3.0)                                           # takes the only slot
        with self.assertNoLogs('modules.tracker.panoramic', level='WARNING'):
            out = self.seen(3.0, device_id=2, azimuth=self.AXIS + 10.0)   # tracked and waiting, not refused
        self.assertEqual(self.rejected(), {})
        self.assertEqual(self.tracker.observations.world_ids(), [0, 1])
        self.assertEqual(set(out.keys()), {0})                   # but only the slotted one is emitted


class TestPlayerSlotLifecycle(RigTrackerCase):
    """World ids are unbounded identity; the player slots 0..max_players-1 are what the primary
    channel emits, stamped as the tracklet's id. A slot is held for life, LOST included; a freed
    slot goes to the oldest waiter, who first emits the tick after the leaver's world is removed."""

    def capped(self, max_players: int) -> None:
        self.tracker = PanoramicTracker(self.settings, max_players=max_players, num_cams=4, flip_v=[False] * 4)
        self.tracker.rig.set_window(WINDOW, ROWS)
        self.tracker.add_tracklet_callback(self.emitted.append)
        self.tracker.add_observation_callback(self.observed.append)

    def player_of(self, device_id: int) -> int | None:
        """The slot stamped on the observation channel for camera 0's device track `device_id`."""
        for t in self.observed[-1]:
            if t.device_id == device_id:
                assert isinstance(t.annotation, PanoramicAnnotation)
                return t.track_id
        self.fail(f"device track {device_id} not on the observation channel")

    def test_a_waiter_gets_the_slot_a_leaver_frees(self) -> None:
        self.capped(1)
        self.seen(3.0, seconds_ago=1.5)                          # person 1: world 0, the only slot
        self.seen(3.0, device_id=2, azimuth=self.AXIS + 10.0)       # person 2: world 1, waiting
        self.assertEqual(self.player_of(1), 0)
        self.assertIsNone(self.player_of(2))
        self.assertEqual((self.settings.players, self.settings.waiting), (1, 1))

        # Person 1's track ends; lowering `lost_timeout` below their last report stands in for
        # time passing until the tracker forgets them (the pattern of the camera-gone-quiet test).
        self.seen(3.0, status=TrackingStatus.REMOVED, seconds_ago=1.5)
        self.settings.lost_timeout = 1.2
        out = self.seen(3.0, device_id=2, azimuth=self.AXIS + 10.0)   # the tick that forgets person 1
        self.assertEqual(out, {})                                # no overlap on the freed slot
        out = self.seen(3.0, device_id=2, azimuth=self.AXIS + 10.0)   # the next tick emits the waiter
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(out[0].track_id, 0)                         # stamped with the slot...
        self.assertEqual(self.tracker.observations.world_of(0, 2), 1)   # ...the world id stays 1
        self.assertEqual((self.settings.players, self.settings.waiting), (1, 0))

    def test_a_lost_person_keeps_their_slot(self) -> None:
        self.capped(1)
        self.seen(3.0)                                           # person 1: the only slot
        self.seen(3.0, device_id=2, azimuth=self.AXIS + 10.0)       # person 2 waits
        self.seen(3.0, status=TrackingStatus.LOST)               # person 1 missed, still remembered
        self.assertEqual(self.player_of(1), 0)                   # LOST holds the slot
        self.assertIsNone(self.player_of(2))
        out = self.seen(3.0)                                     # and is still emitted on it
        self.assertEqual(set(out.keys()), {0})
        self.assertEqual(self.tracker.observations.world_of(0, 1), 0)


class TestWorldAzimuth(PanoramicTrackerCase):
    """The emitted azimuth blends the world's views, LOST ones too, each weighted by its distance
    from its own field edge less the dead zone (5° here), so it does not step when the primary
    changes camera and a weightless edge view never defines it alone."""

    def azimuth(self, out: TrackletDict[PanoramicAnnotation], world_id: int = 0) -> float:
        annotation = out[world_id].annotation
        assert isinstance(annotation, PanoramicAnnotation)
        return annotation.world_angle

    def test_a_single_view_is_emitted_as_seen(self) -> None:
        self.assertEqual(self.azimuth(self.submit(make_tracklet(0, 1, 50.0))), 40.0)

    def test_only_weightless_views_fall_back_to_the_primary(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))
        out = self.submit(make_tracklet(0, 1, 107.0))             # refreshed into the dead zone
        self.assertAlmostEqual(self.azimuth(out), 97.0, delta=0.05)

    def crossed_to_the_edge(self) -> None:
        """One person, cam0 deep (local 95: azimuth 85, weight 10) and cam1 linked at local 10
        (azimuth 90), then walked to cam1's edge sliver at local 2 (azimuth 82, weight 0)."""
        self.submit(make_tracklet(0, 1, 95.0))
        self.submit(make_tracklet(0, 1, 95.0), make_tracklet(1, 1, 10.0))
        self.submit(make_tracklet(0, 1, 95.0), make_tracklet(1, 1, 2.0))

    def test_a_lost_deep_view_outweighs_an_active_edge_sliver(self) -> None:
        # Journal capture 20261019-182322, t+19.59: the deep view misses a frame and only the sliver
        # is active — the bearing must not move back across the seam, whichever view is emitted.
        self.crossed_to_the_edge()
        out = self.submit(make_tracklet(0, 1, 95.0, status=TrackingStatus.LOST),
                          make_tracklet(1, 1, 2.0))
        self.assertEqual(set(out.keys()), {0})
        self.assertAlmostEqual(self.azimuth(out), 85.0, delta=0.05)

    def test_both_lost_still_blends_by_weight(self) -> None:
        # Same capture, t+20.15: nobody active, the sliver the more recently seen — the weighted
        # view still sets the bearing.
        self.crossed_to_the_edge()
        self.submit(make_tracklet(0, 1, 95.0, status=TrackingStatus.LOST), make_tracklet(1, 1, 2.0))
        out = self.submit(make_tracklet(1, 1, 2.0, status=TrackingStatus.LOST))
        self.assertEqual(set(out.keys()), {0})
        self.assertFalse(out[0].is_active)
        self.assertAlmostEqual(self.azimuth(out), 85.0, delta=0.05)

    def test_two_views_are_weighted_by_distance_from_their_field_edge(self) -> None:
        self.submit(make_tracklet(0, 1, 98.0))                                  # azimuth 88, weight 12 - 5
        out = self.submit(make_tracklet(0, 1, 98.0), make_tracklet(1, 1, 14.0))  # azimuth 94, weight 14 - 5
        self.assertAlmostEqual(self.azimuth(out), (88.0 * 7.0 + 94.0 * 9.0) / 16.0, delta=0.05)

    def test_views_either_side_of_zero_blend_across_it(self) -> None:
        self.submit(make_tracklet(3, 1, 98.0))                                  # azimuth 358, edge 12
        out = self.submit(make_tracklet(3, 1, 98.0), make_tracklet(0, 1, 12.0))  # azimuth 2, edge 12
        self.assertLess(abs(wrap180(self.azimuth(out))), 0.01)


class TestNoStepAtHandover(RigTrackerCase):
    """On the real rig, off the parallax depth, the two cameras disagree by the seam residual. Walking
    across the seam, the emitted azimuth must move with the person, not jump when the primary changes."""

    def test_walking_across_a_seam_at_the_zone_edge(self) -> None:
        emitted: list[float] = []
        primaries: set[int] = set()
        for azimuth in range(70, 111):
            for cam_id in (0, 1):
                roi, _distance = synth_observation(cam_id, float(azimuth), 3.4, person_height=1.8)
                # Out of a camera's field the device reports the track LOST, as the ObjectTracker does.
                in_field: bool = 0.0 < roi.x + roi.width / 2.0 < 1.0
                self.tracker._add_tracklet(Tracklet(
                    cam_id=cam_id, roi=roi, device_id=1, device_age=10,
                    status=TrackingStatus.TRACKED if in_field else TrackingStatus.LOST, **stamps()))
            self.tracker._update_and_notify(time.perf_counter())
            out = self.emitted[-1]
            self.assertEqual(set(out.keys()), {0})
            annotation = out[0].annotation
            assert isinstance(annotation, PanoramicAnnotation)
            emitted.append(annotation.world_angle)
            primaries.add(out[0].cam_id)
        self.assertEqual(primaries, {0, 1})                     # the primary did change camera
        steps = [abs(wrap180(b - a)) for a, b in zip(emitted, emitted[1:])]
        self.assertLess(max(steps), 2.0, f'largest step {max(steps):.2f}°')


class TestLifecycle(unittest.TestCase):

    def test_stop_before_start_does_not_raise(self) -> None:
        PanoramicTracker(PanoramicTrackerSettings(fov=FOV), max_players=1, num_cams=4, flip_v=[False] * 4).stop()

    def test_stop_ends_the_thread_at_once(self) -> None:
        tracker = PanoramicTracker(PanoramicTrackerSettings(fov=FOV), max_players=1, num_cams=4, flip_v=[False] * 4)
        tracker.start()
        start: float = time.perf_counter()
        tracker.stop()
        self.assertLess(time.perf_counter() - start, 0.05)
        self.assertFalse(tracker.is_alive())

    def test_a_camera_message_is_queued_as_it_came(self) -> None:
        tracker = PanoramicTracker(PanoramicTrackerSettings(fov=FOV), max_players=1, num_cams=4, flip_v=[False] * 4)
        message = CameraTracklets(0, 1.0, [CameraTracklet(0, 7, TrackingStatus.TRACKED, Rect(0.4, 0.2, 0.1, 0.5), 3, 1.0)])
        tracker.submit_cam_tracklets(message)
        self.assertIs(tracker._input_queue.get_nowait(), message)      # converted on the tracker's thread, not the camera's


class TestFlipV(unittest.TestCase):
    """A camera whose warp flips its frame top to bottom delivers each row's picture at the mirrored
    row; the row model is the unflipped frame's, so the rig turns that camera's boxes over first."""

    def test_a_flipped_camera_reads_the_same_elevation(self) -> None:
        settings = PanoramicTrackerSettings(fov=FOV)
        plain = PanoramicTracker(settings, max_players=1, num_cams=4, flip_v=[False] * 4)
        flipped = PanoramicTracker(settings, max_players=1, num_cams=4, flip_v=[True, False, False, False])
        src = mode_size(False, settings.resolution)
        rows: int = delivered_height(False, settings.resolution, FOV, settings.tilt, settings.lens_fov,
                                     (settings.lens_center_x, settings.lens_center_y))

        def column(flip_v: bool) -> list[tuple[float, float]]:
            """The source pixel each delivered row of the center column reads."""
            mesh = warp_mesh_points(src, (src[0], rows), src[0], FOV, settings.tilt, flip_v=flip_v,
                                    mesh_w=3, mesh_h=rows)
            return [mesh[row * 3 + 1] for row in range(rows)]

        # A feet row below the horizon, and the delivered row of the flipped frame that shows it.
        feet_row: int = round(0.85 * (rows - 1))
        seen: tuple[float, float] = column(False)[feet_row]
        flipped_column = column(True)
        flipped_row: int = min(range(rows), key=lambda r: math.dist(flipped_column[r], seen))
        self.assertEqual(flipped_row, rows - 1 - feet_row)

        height: float = 0.3
        bottom: float = feet_row / (rows - 1)
        box = Rect(x=0.45, y=bottom - height, width=0.1, height=height)
        # In the flipped frame the feet are the box's top edge, on `flipped_row`.
        flipped_box = Rect(x=0.45, y=flipped_row / (rows - 1), width=0.1, height=height)
        want = plain.rig.annotate(box, 0)
        got = flipped.rig.annotate(flipped_box, 0)
        self.assertTrue(math.isfinite(want.distance) and math.isfinite(want.height))
        self.assertAlmostEqual(got.distance, want.distance, places=9)
        self.assertAlmostEqual(got.height, want.height, places=9)
        # A camera without the flip reads the box as delivered.
        self.assertAlmostEqual(flipped.rig.annotate(box, 1).distance, want.distance, places=9)

    def test_a_flip_v_per_camera(self) -> None:
        with self.assertRaises(ValueError):
            PanoramicTracker(PanoramicTrackerSettings(fov=FOV), max_players=1, num_cams=4, flip_v=[False] * 3)


class TestRigHeight(unittest.TestCase):
    """A person's height is a pure pixel ratio on cylindrical rows: camera_height times the box
    height over the rows from the horizon down to the feet. No focal, no field, no distance."""

    def make_rig(self) -> Rig:
        g = Rig(cam_fov=PARALLAX_FOV, target_fov=TARGET_FOV)
        g.set_camera_height(CAMERA_HEIGHT)
        g.set_zone(ZONE_MIN_RADIUS, ZONE_MAX_RADIUS)
        g.set_window(WINDOW, ROWS)
        return g

    def box(self, height_m: float, distance: float) -> Rect:
        bottom: float = feet_row(distance)
        return Rect(x=0.5, y=head_row(height_m, distance), width=0.05,
                    height=bottom - head_row(height_m, distance))

    def test_recovers_the_height_at_every_distance(self) -> None:
        g = self.make_rig()
        for want in (1.5, 1.8, 2.0):
            for distance in (1.5, 2.0, 3.0, 5.0, 7.0):
                with self.subTest(height=want, distance=distance):
                    self.assertAlmostEqual(g.estimate_height(self.box(want, distance)), want, places=6)

    def test_is_independent_of_distance(self) -> None:
        # The pixel box shrinks with distance; the metres must not move. This is what a gate on
        # pixel box heights could not do, and why `seam.link_height` is a fraction of these.
        g = self.make_rig()
        near: Rect = self.box(1.8, 2.0)
        far: Rect = self.box(1.8, 6.0)
        self.assertGreater(near.height, far.height * 2.0)           # the pixels differ a lot
        self.assertAlmostEqual(g.estimate_height(near), g.estimate_height(far), places=6)

    def test_reads_reach_when_the_arms_go_up(self) -> None:
        # The box top is the highest pixel, so this is overhead reach, not stature — the number
        # the tilt table is chosen around.
        g = self.make_rig()
        for distance in (2.0, 4.0):
            with self.subTest(distance=distance):
                self.assertAlmostEqual(g.estimate_height(self.box(1.8, distance)), 1.8, places=6)
                self.assertAlmostEqual(g.estimate_height(self.box(2.2, distance)), 2.2, places=6)

    def test_no_reading_when_the_feet_are_not_on_this_floor(self) -> None:
        g = self.make_rig()
        self.assertTrue(math.isnan(g.estimate_height(Rect(y=0.0, height=HORIZON_ROW))))  # feet on the horizon
        self.assertTrue(math.isnan(g.estimate_height(Rect(y=0.0, height=0.2))))          # and above it

    def test_no_reading_for_a_box_that_barely_clears_the_horizon(self) -> None:
        # Feet a pixel below the horizon divide by almost nothing; `_MAX_HEIGHT` bounds validity —
        # it sits above any height a person can measure, so only a mangled box reaches it.
        g = self.make_rig()
        one_px: float = 1.0 / (ROWS - 1)
        self.assertTrue(math.isnan(g.estimate_height(Rect(y=0.1, height=HORIZON_ROW - 0.1 + one_px))))
        self.assertGreater(_MAX_HEIGHT, 2.4)                # a tall person with both arms up

    def test_feet_on_the_bottom_row_read_no_reading(self) -> None:
        # The frame's nearest readable row is also where a closer person's box is cut off, and the
        # two cannot be told apart — so the bottom row is not a measurement (`_CLIP_MARGIN`), and
        # the seam veto cannot fire on it.
        g = self.make_rig()
        nearest: float = CAMERA_HEIGHT / math.tan(math.radians(-WINDOW.elevation_bottom))
        self.assertTrue(math.isnan(g.estimate_height(self.box(1.8, nearest))))

    def test_a_clipped_box_has_no_reading(self) -> None:
        # A box cut by the frame edge reads plausible and wrong — hidden feet make a 1.8 m person
        # read well under their height, inside every gate — so an edge box reads NaN, which
        # `height_is_measured` rejects.
        g = self.make_rig()
        whole: Rect = self.box(1.8, 2.0)
        clipped_top: Rect = replace(whole, y=0.0, height=whole.y + whole.height)    # head cut off
        clipped_feet: Rect = replace(whole, height=1.0 - whole.y)                   # feet cut off
        clipped_left: Rect = replace(whole, x=0.0)                                  # walking in
        clipped_right: Rect = replace(whole, x=1.0 - whole.width)                   # walking out
        self.assertTrue(math.isnan(g.estimate_height(clipped_top)))
        self.assertTrue(math.isnan(g.estimate_height(clipped_feet)))
        self.assertTrue(math.isnan(g.estimate_height(clipped_left)))
        self.assertTrue(math.isnan(g.estimate_height(clipped_right)))
        self.assertFalse(height_is_measured(g.estimate_height(clipped_feet)))

    def test_a_box_just_inside_the_edges_still_measures(self) -> None:
        g = self.make_rig()
        tall: Rect = Rect(x=0.5, y=0.01, width=0.05, height=0.98)
        self.assertTrue(height_is_measured(g.estimate_height(tall)))

    def test_two_cameras_at_a_seam_agree_in_metres(self) -> None:
        """The point of measuring in metres. A person in an overlap but off the seam center is at
        genuinely different distances from the two cameras, so their pixel box heights differ —
        which a gate on frame fractions could not tell from two different people — while the
        measured heights agree exactly. The azimuths keep both boxes wholly inside both frames:
        a box touching a frame edge is a clipped sliver, not a measurement (`_CLIP_MARGIN`)."""
        g = self.make_rig()
        for azimuth in (84.0, 86.0, 88.0):
            for radius in (2.25, 3.5):
                with self.subTest(azimuth=azimuth, radius=radius):
                    roi0, d0 = synth_observation(0, azimuth, radius, person_height=1.8)
                    roi1, d1 = synth_observation(1, azimuth, radius, person_height=1.8)
                    self.assertNotAlmostEqual(d0, d1, places=2)          # different distances
                    self.assertAlmostEqual(g.estimate_height(roi0), 1.8, places=6)
                    self.assertAlmostEqual(g.estimate_height(roi1), 1.8, places=6)

    def test_too_close_for_the_frame_has_no_reading_at_a_seam(self) -> None:
        # At R 1.35 the near camera's box crosses the frame bottom — the feet are below what the
        # frame can see, and a real detector would clamp the box there. That is not a measurement
        # (`_CLIP_MARGIN`), so it reads NaN and the seam veto stays out of the link.
        g = self.make_rig()
        for azimuth in (80.0, 75.0, 72.0):
            with self.subTest(azimuth=azimuth):
                roi0, _d0 = synth_observation(0, azimuth, 1.35, person_height=1.8)
                self.assertTrue(math.isnan(g.estimate_height(roi0)))

    def test_the_annotation_carries_it(self) -> None:
        g = self.make_rig()
        roi, _distance = synth_observation(0, 45.0, 2.25, person_height=1.8)
        annotation = g.annotate(roi, 0)
        self.assertAlmostEqual(annotation.height, 1.8, places=6)
        self.assertGreater(annotation.distance, 0.6)


class TestFootOffset(unittest.TestCase):
    """The detector's box bottom sits below the feet by a fixed pad in pixels. `foot_offset`
    subtracts it, in one place (`_foot_px`), shared by the distance and the height."""

    PAD: float = 94.0 / (ROWS - 1)          # a detector's box-bottom pad, as a frame fraction

    def make_rig(self, foot_offset: float = 0.0) -> Rig:
        g = Rig(cam_fov=PARALLAX_FOV, target_fov=TARGET_FOV)
        g.set_camera_radius(CAMERA_RADIUS)
        g.set_camera_height(CAMERA_HEIGHT)
        g.set_zone(ZONE_MIN_RADIUS, ZONE_MAX_RADIUS)
        g.set_window(WINDOW, ROWS)
        g.set_foot_offset(foot_offset)
        return g

    def true_box(self, height_m: float, distance: float) -> Rect:
        """The box a perfect detector would report: bottom exactly on the feet."""
        top: float = head_row(height_m, distance)
        return Rect(x=0.5, y=top, width=0.05, height=feet_row(distance) - top)

    def padded_box(self, height_m: float, distance: float) -> Rect:
        """...and what this detector actually reports: the same box, bottom dragged down."""
        box: Rect = self.true_box(height_m, distance)
        return replace(box, height=box.height + self.PAD)

    def test_zero_offset_is_the_identity(self) -> None:
        # The default must change nothing, which is what lets every other test in this file stand.
        plain = self.make_rig()
        for distance in (1.5, 2.0, 3.0):
            box: Rect = self.true_box(1.8, distance)
            with self.subTest(distance=distance):
                self.assertAlmostEqual(plain.estimate_distance(box), distance, places=6)
                self.assertAlmostEqual(plain.estimate_height(box), 1.8, places=6)

    def test_a_matching_offset_recovers_the_distance_and_the_height(self) -> None:
        # The point of sharing `_foot_px`: one number fixes both readouts at once, at every
        # distance, because it corrects the thing they have in common.
        # From 2.0 m out: nearer in, the padded bottom crosses the frame edge, which reads as
        # clipped (`_CLIP_MARGIN`) — the pad past the edge is extrapolation, not a measurement.
        g = self.make_rig(self.PAD)
        for distance in (2.0, 2.5, 3.0, 3.8):
            with self.subTest(distance=distance):
                box: Rect = self.padded_box(1.8, distance)
                self.assertAlmostEqual(g.estimate_distance(box), distance, places=6)
                self.assertAlmostEqual(g.estimate_height(box), 1.8, places=6)

    def test_the_uncorrected_signature(self) -> None:
        """Pins the signature in TRACKER.md: with the pad present and the offset at 0, both readouts
        are short AND the height *falls* as the person walks away. That drift is the whole
        calibration signal — a proportional error would leave `H` flat but wrong instead."""
        # Distances whose padded boxes stay inside the frame; nearer, the box crosses the bottom
        # edge and reads as clipped rather than as a short measurement.
        g = self.make_rig()
        heights: list[float] = []
        for distance in (2.0, 2.5, 3.8):
            box: Rect = self.padded_box(1.8, distance)
            self.assertLess(g.estimate_distance(box), distance)
            heights.append(g.estimate_height(box))
        self.assertTrue(all(h < 1.8 for h in heights))
        self.assertTrue(all(b < a for a, b in zip(heights, heights[1:])),
                        f'H should fall with distance, got {heights}')

    def test_over_correcting_reads_further_and_then_infinitely_far(self) -> None:
        """An over-corrected foot row walks up toward the horizon, so the reading runs away — the
        failure is loud (a person past the far edge, or `inf`), never a negative distance. It is
        also why `foot_offset` must be tuned by `H` staying flat, not overshot: too much makes the
        far-edge filter reject people who are inside."""
        box: Rect = self.true_box(1.8, 3.0)
        gap: float = feet_row(3.0) - HORIZON_ROW                  # the feet's rows below the horizon
        self.assertGreater(self.make_rig(gap * 0.5).estimate_distance(box), 3.0)
        self.assertEqual(self.make_rig(gap).estimate_distance(box), math.inf)
        self.assertEqual(self.make_rig(gap * 1.5).estimate_distance(box), math.inf)

    def test_the_azimuth_ignores_it_entirely(self) -> None:
        # The bearing no longer rides on any box row, so no value of this setting can move it.
        roi, _d = synth_observation(0, world_azimuth=90.0, radius=2.0)
        angles = [self.make_rig(offset).calc_angle(roi, 0)[1]
                  for offset in (0.0, 0.02, self.PAD, 0.15)]
        self.assertAlmostEqual(max(angles), min(angles), places=12)


class TestZoneDistance(unittest.TestCase):
    """The annotation's `radius` is from the fixture axis, and `zone_distance` that radius within
    the zone: 0 at its near edge, 1 at its far edge. A read-out for the pose's `Distance`."""

    def make_rig(self) -> Rig:
        g = Rig(cam_fov=PARALLAX_FOV, target_fov=TARGET_FOV)
        g.set_camera_radius(CAMERA_RADIUS)
        g.set_camera_height(CAMERA_HEIGHT)
        g.set_zone(ZONE_MIN_RADIUS, ZONE_MAX_RADIUS)
        g.set_window(WINDOW, ROWS)
        return g

    def test_the_radius_is_from_the_fixture_axis_at_any_bearing(self) -> None:
        g = self.make_rig()
        for world_azimuth in (45.0, 70.0, 100.0):                     # on camera 0's axis and off it
            for radius in (1.5, 2.5, 3.5):
                with self.subTest(world_azimuth=world_azimuth, radius=radius):
                    roi, distance = synth_observation(0, world_azimuth, radius)
                    annotation = g.annotate(roi, 0)
                    self.assertAlmostEqual(annotation.distance, distance, places=6)
                    self.assertAlmostEqual(annotation.radius, radius, places=6)

    def test_the_zone_maps_to_zero_and_one(self) -> None:
        g = self.make_rig()
        middle: float = (ZONE_MIN_RADIUS + ZONE_MAX_RADIUS) / 2.0
        for radius, expected in ((ZONE_MIN_RADIUS, 0.0), (middle, 0.5), (ZONE_MAX_RADIUS, 1.0)):
            with self.subTest(radius=radius):
                roi, _d = synth_observation(0, 45.0, radius)
                self.assertAlmostEqual(g.annotate(roi, 0).zone_distance, expected, places=6)

    def test_outside_the_zone_it_is_clamped(self) -> None:
        g = self.make_rig()
        self.assertEqual(g.zone_distance(ZONE_MIN_RADIUS - 0.5), 0.0)
        self.assertEqual(g.zone_distance(ZONE_MAX_RADIUS + 0.5), 1.0)

    def test_without_a_reading_or_a_zone_it_is_nan(self) -> None:
        g = self.make_rig()
        self.assertTrue(math.isnan(g.zone_distance(math.inf)))        # feet at or above the horizon
        g.set_zone(2.0, 2.0)
        self.assertTrue(math.isnan(g.zone_distance(2.0)))             # both edges at one radius

    def test_a_change_of_the_zone_changes_the_reading(self) -> None:
        g = self.make_rig()
        roi, _d = synth_observation(0, 45.0, 2.5)
        g.set_zone(1.5, 3.5)
        self.assertAlmostEqual(g.annotate(roi, 0).zone_distance, 0.5, places=6)
        g.set_zone(2.5, 3.5)
        self.assertAlmostEqual(g.annotate(roi, 0).zone_distance, 0.0, places=6)


class TestReachRadius(unittest.TestCase):
    """How near the fixture a point at a given height is still in frame, along a line.

    The limits here are hand-made (a constant top, a top that falls off axis) so the search is
    tested apart from any real sensor; the published numbers are checked against the real coverage
    in `TestReachReadouts`.
    """

    CAMERA_HEIGHT: float = 0.5
    HANDS: float = 2.2

    def test_on_axis_it_is_the_closed_form(self) -> None:
        # (height - h) / tan(limit) + camera_radius — the doc's own tilt-table arithmetic.
        for camera_radius in (0.0, 0.36):
            for top in (30.0, 45.0, 51.23):
                with self.subTest(camera_radius=camera_radius, top=top):
                    got: float = reach_radius(self.HANDS, 0.0, self.CAMERA_HEIGHT, camera_radius, lambda _b: top)
                    want: float = (self.HANDS - self.CAMERA_HEIGHT) / math.tan(math.radians(top)) + camera_radius
                    self.assertAlmostEqual(got, want, delta=1e-6)

    def test_below_the_lens_it_reads_the_bottom(self) -> None:
        for camera_radius in (0.0, 0.36):
            for bottom in (-15.0, -21.2, -30.0):
                with self.subTest(camera_radius=camera_radius, bottom=bottom):
                    got: float = reach_radius(0.0, 0.0, self.CAMERA_HEIGHT, camera_radius, lambda _b: bottom)
                    want: float = self.CAMERA_HEIGHT / math.tan(math.radians(-bottom)) + camera_radius
                    self.assertAlmostEqual(got, want, delta=1e-6)

    def test_zero_camera_radius_makes_the_seam_the_axis(self) -> None:
        # No parallax: a line 45 deg off the axis is seen at 45 deg, at the same distance.
        axis: float = reach_radius(self.HANDS, 0.0, self.CAMERA_HEIGHT, 0.0, lambda _b: 45.0)
        seam: float = reach_radius(self.HANDS, 45.0, self.CAMERA_HEIGHT, 0.0, lambda _b: 45.0)
        self.assertAlmostEqual(seam, axis, delta=1e-6)

    def test_a_top_that_falls_off_axis_pushes_the_seam_out(self) -> None:
        """The four-leaf pattern: the sensor's top edge is lower toward the frame edge, and with a
        camera radius the seam line is seen even further out than its own bearing — so the seam is worse."""
        def falling(bearing: float) -> float:
            return 51.0 - 0.2 * abs(bearing)
        axis: float = reach_radius(self.HANDS, 0.0, self.CAMERA_HEIGHT, 0.36, falling)
        seam: float = reach_radius(self.HANDS, 45.0, self.CAMERA_HEIGHT, 0.36, falling)
        flat_seam: float = reach_radius(self.HANDS, 45.0, self.CAMERA_HEIGHT, 0.36, lambda _b: 51.0)
        self.assertGreater(seam, axis)
        self.assertGreater(seam, flat_seam)

    def test_the_seam_is_judged_at_the_wider_camera_bearing(self) -> None:
        """A point on the seam line at the found radius is seen by the camera at more than 45 deg,
        and it is that column's limit the answer sits exactly on."""
        def falling(bearing: float) -> float:
            return 51.0 - 0.2 * abs(bearing)
        radius: float = reach_radius(self.HANDS, 45.0, self.CAMERA_HEIGHT, 0.36, falling)
        distance: float = focus_distance(45.0, 0.36, radius)
        seen_at: float = camera_bearing(45.0, 0.36, distance)
        self.assertGreater(seen_at, 45.0)
        angle: float = math.degrees(math.atan((self.HANDS - self.CAMERA_HEIGHT) / distance))
        self.assertAlmostEqual(angle, falling(seen_at), delta=1e-6)

    def test_a_point_never_in_frame_is_unreachable(self) -> None:
        self.assertEqual(reach_radius(self.HANDS, 0.0, self.CAMERA_HEIGHT, 0.36, lambda _b: math.nan),
                         math.inf)
        # A top below eye level: a point above the lens is never inside it.
        self.assertEqual(reach_radius(self.HANDS, 0.0, self.CAMERA_HEIGHT, 0.36, lambda _b: -5.0),
                         math.inf)


class TestReachReadouts(unittest.TestCase):
    """`feet_from` / `hands_from` / `hands_seam`: how near a person can stand and still be
    in frame, published live for the running configuration.

    Checked against a brute-force scan that shares nothing with the implementation but the
    sensor's coverage: the person is placed in plan view and seen from the camera with `atan2`, so a
    mistake in `camera_bearing`, `focus_distance` or the bisection shows up here.
    """

    # A frame TALLER than the sensor's reach: P720 at tilt 15 fills 944 rows on the center column,
    # so on the 960 it delivers (aligned to 16) the sensor ends the picture at the top — and its top
    # edge falls toward the sides. The configuration where the seam reach differs most from the axis.
    SRC = (1280, 720)
    ROWS = 960
    TILT = 15.0
    LENS_FOV = 128.9

    def make_settings(self, resolution: CameraResolution = CameraResolution.P720,
                      lens_center: tuple[float, float] = (0.0, 0.0)) -> PanoramicTrackerSettings:
        settings = PanoramicTrackerSettings(fov=PARALLAX_FOV, resolution=resolution,
                                            tilt=self.TILT, lens_fov=self.LENS_FOV,
                                            lens_center_x=lens_center[0], lens_center_y=lens_center[1])
        settings.rig.camera_radius = CAMERA_RADIUS
        settings.rig.camera_height = CAMERA_HEIGHT
        return settings

    def brute_force(self, height: float, center_bearing: float, camera_radius: float, lens_height: float,
                    edge: int) -> float:
        """The first radius, in 1 mm steps, at which a point on the line is inside the picture."""
        window = frame_window(self.SRC, (self.SRC[0], self.ROWS), self.SRC[0], PARALLAX_FOV,
                              self.TILT, self.LENS_FOV)
        coverage = frame_coverage(self.SRC, (self.SRC[0], self.ROWS), self.SRC[0], PARALLAX_FOV,
                                  self.TILT, lens_fov=self.LENS_FOV)
        dpp: float = PARALLAX_FOV / self.SRC[0]
        center: float = (self.SRC[0] - 1) / 2.0
        phi: float = math.radians(center_bearing)
        for step in range(int(camera_radius * 1000) + 1, 10000):
            radius: float = step / 1000.0
            dx, dy = radius * math.cos(phi) - camera_radius, radius * math.sin(phi)     # camera at (camera_radius, 0)
            distance: float = math.hypot(dx, dy)
            x: float = center + math.degrees(math.atan2(dy, dx)) / dpp
            if distance <= 0.0 or x < -0.5 or x > self.SRC[0] - 0.5:
                continue
            row: int = int(coverage[int(round(min(max(x, 0.0), self.SRC[0] - 1.0))), edge])
            if row < 0:
                continue
            limit: float = window.elevation(row)
            angle: float = math.degrees(math.atan((height - lens_height) / distance))
            if (angle <= limit) if height >= lens_height else (angle >= limit):
                return radius
        return math.inf

    def test_published_reach_matches_a_brute_force_scan(self) -> None:
        settings = self.make_settings()
        PanoramicTracker(settings, max_players=4, num_cams=4, flip_v=[False] * 4)
        r = settings.rig
        self.assertAlmostEqual(r.feet_from,
                               self.brute_force(0.0, 0.0, CAMERA_RADIUS, CAMERA_HEIGHT, 1), delta=0.0015)
        self.assertAlmostEqual(r.hands_from,
                               self.brute_force(HANDS_HEIGHT, 0.0, CAMERA_RADIUS, CAMERA_HEIGHT, 0),
                               delta=0.0015)
        seam: float = max(self.brute_force(HANDS_HEIGHT, side, CAMERA_RADIUS, CAMERA_HEIGHT, 0)
                          for side in (-45.0, 45.0))
        self.assertAlmostEqual(r.hands_seam, seam, delta=0.0015)

    def test_when_the_sensor_ends_the_picture_the_seam_is_worse(self) -> None:
        """A frame taller than the sensor's reach shows the black arch, so raised hands are judged
        against a top that falls toward the seam: here R 1.73 on the axis but beyond R 1.9 on the
        seam. And the lower tilt-for-resolution leaves feet out of frame at R 1.5."""
        settings = self.make_settings(CameraResolution.P720)
        PanoramicTracker(settings, max_players=4, num_cams=4, flip_v=[False] * 4)
        r = settings.rig
        self.assertAlmostEqual(r.feet_from, 1.65, delta=0.01)
        self.assertAlmostEqual(r.hands_from, 1.73, delta=0.01)
        self.assertGreater(r.hands_seam, r.hands_from + 0.2)

    def test_the_camera_radius_and_the_lens_height_update_it_live(self) -> None:
        # Both are live settings and both move the reach; neither needs the coverage redone.
        # A live change is applied on the tracker's own thread; `_apply_settings` stands in for its tick.
        settings = self.make_settings()
        tracker = PanoramicTracker(settings, max_players=4, num_cams=4, flip_v=[False] * 4)
        feet, hands = settings.rig.feet_from, settings.rig.hands_from
        settings.rig.camera_radius = CAMERA_RADIUS + 0.1
        tracker._apply_settings()
        # On the axis the camera radius only shifts the answer outward by itself.
        self.assertAlmostEqual(settings.rig.feet_from, feet + 0.1, delta=1e-6)
        self.assertAlmostEqual(settings.rig.hands_from, hands + 0.1, delta=1e-6)
        settings.rig.camera_height = CAMERA_HEIGHT + 0.2
        tracker._apply_settings()
        self.assertGreater(settings.rig.feet_from, feet + 0.1)      # a higher lens sees feet further out
        self.assertLess(settings.rig.hands_from, hands + 0.1)  # ...and raised hands nearer


class TestInitialRigSync(unittest.TestCase):

    def test_the_published_radius_is_the_rigs_own(self) -> None:
        """No conversion between what the `Rig` derives and what the panorama draws with.

        The settings, the rig, the marks, the shader and a tape on the floor all carry radii
        from the fixture axis, so this is an equality and not an `assertAlmostEqual` with a factor
        in it. That is the whole point of the convention: a halving anywhere in the chain has
        somewhere to show up.
        """
        settings = PanoramicTrackerSettings(fov=PARALLAX_FOV)
        settings.rig.camera_radius = CAMERA_RADIUS
        for zone in ((1.5, 3.5), (1.0, 4.0), (2.0, 2.0)):
            with self.subTest(zone=zone):
                settings.rig.zone_min_radius, settings.rig.zone_max_radius = zone
                tracker = PanoramicTracker(settings, max_players=4, num_cams=4, flip_v=[False] * 4)
                self.assertEqual(settings.rig.parallax_radius, tracker.rig.parallax_radius)
                # ...and it really is the zone's harmonic mean, in the zone's own unit.
                lo, hi = zone
                self.assertAlmostEqual(settings.rig.parallax_radius,
                                       2.0 * lo * hi / (lo + hi), places=9)
                self.assertGreaterEqual(settings.rig.parallax_radius, lo)
                self.assertLessEqual(settings.rig.parallax_radius, hi)

    def test_settings_applied_to_the_rig_at_construction(self) -> None:
        # bind() does not fire with the initial value and settings files load before
        # the tracker exists, so construction must push settings into the rig.
        settings = PanoramicTrackerSettings(fov=PARALLAX_FOV)
        settings.rig.camera_radius = CAMERA_RADIUS
        settings.rig.camera_height = CAMERA_HEIGHT
        tracker = PanoramicTracker(settings, max_players=4, num_cams=4, flip_v=[False] * 4)
        self.assertEqual(tracker.rig.cam_fov, PARALLAX_FOV)
        self.assertEqual(tracker.rig._camera_radius, CAMERA_RADIUS)
        self.assertEqual(tracker.rig._camera_height, CAMERA_HEIGHT)
        # Each camera owns 360/num_cams of the turn, not a hardcoded 90
        self.assertAlmostEqual(tracker.rig.target_fov, 90.0, places=9)
        self.assertAlmostEqual(
            PanoramicTracker(settings, max_players=4, num_cams=3, flip_v=[False] * 3).rig.target_fov,
            120.0, places=9)
        # The row model is derived from the shared camera fields with the warp's own functions —
        # the sensor's full reach at this tilt — and published as the frame's shape and two edge
        # angles, from which the row form is rebuilt exactly.
        rows = delivered_height(False, settings.resolution, PARALLAX_FOV, settings.tilt,
                                settings.lens_fov, (settings.lens_center_x, settings.lens_center_y))
        window = frame_window((1280, 800), (1280, rows), 1280, PARALLAX_FOV, settings.tilt,
                              settings.lens_fov, (settings.lens_center_x, settings.lens_center_y))
        self.assertAlmostEqual(tracker.rig._horizon_px, window.horizon_px, places=9)
        self.assertAlmostEqual(tracker.rig._focal, window.focal, places=9)
        self.assertEqual(tracker.rig._rows, rows)
        self.assertEqual(settings.rig.hfov, PARALLAX_FOV)
        self.assertEqual(settings.rig.tilt, settings.tilt)
        self.assertAlmostEqual(settings.rig.vfov, window.elevation_top - window.elevation_bottom, places=9)
        self.assertAlmostEqual(settings.rig.angle_bottom, window.elevation_bottom, places=9)
        self.assertAlmostEqual(settings.rig.angle_top, window.elevation_top, places=9)
        horizon_row, focal_rows = row_model(settings.rig.angle_bottom, settings.rig.angle_top)
        self.assertAlmostEqual(horizon_row, window.horizon_px / (rows - 1), places=9)
        self.assertAlmostEqual(focal_rows, window.focal / (rows - 1), places=9)


if __name__ == "__main__":
    unittest.main()
