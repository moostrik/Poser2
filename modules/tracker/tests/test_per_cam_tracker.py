"""Tests for the per-camera tracker: adding a player per camera, the add filters, updating,
losing and retiring them, and expiry; with one player and with several. hd_trio decides with this tracker, so these pin
what it decides."""

import inspect
import threading
import time
import unittest
from dataclasses import replace

from modules.camera import CameraTracklet, CameraTracklets, TrackingStatus
from modules.tracker import PerCamTracker, PerCamTrackerSettings, Tracklet, TrackletDict, expired_slots, first_stamps, \
    pick_players, player_gates, player_slots
from modules.utils import Rect


def make_tracklet(cam_id: int, device_id: int, *, center_x: float = 0.5, height: float = 0.7,
                  bottom: float = 0.95, age: int = 10, seconds_ago: float = 0.0,
                  status: TrackingStatus = TrackingStatus.TRACKED) -> Tracklet[None]:
    """A device track as the camera reports it; by default one every add filter accepts."""
    width: float = 0.2
    t: float = time.perf_counter() - seconds_ago
    roi = Rect(x=center_x - width / 2.0, y=bottom - height, width=width, height=height)
    return Tracklet(cam_id=cam_id, status=status, roi=roi,
                    device_id=device_id, device_age=age,
                    timestamp=t, created_at=t, last_active=t)


class PerCamTrackerCase(unittest.TestCase):
    """Drives the tracker synchronously via _add_tracklet/_update_and_notify; the background thread
    is never started. A track enters in its first frame, without a delay."""

    NUM_CAMS: int = 3
    MAX_PLAYERS: int = 1

    def setUp(self) -> None:
        self.settings = PerCamTrackerSettings()
        self.settings.enter.delay = 0.0
        self.tracker = PerCamTracker(self.settings, self.NUM_CAMS, self.MAX_PLAYERS)
        self.emitted: list[TrackletDict[None]] = []
        self.tracker.add_tracklet_callback(self.emitted.append)

    def submit(self, *messages: list[Tracklet[None]], now: float | None = None) -> TrackletDict[None]:
        """One tick: each camera message through the intake, then the expiry and the emission."""
        for message in messages:
            self.tracker._add_tracklet(message)
        self.tracker._update_and_notify(time.perf_counter() if now is None else now)
        return self.emitted[-1]


class TestAdd(PerCamTrackerCase):
    def test_a_player_is_added_on_its_cam_id(self) -> None:
        out = self.submit([make_tracklet(1, 7)])
        self.assertEqual(set(out), {1})
        self.assertEqual(out[1].track_id, 1)
        self.assertEqual(out[1].cam_id, 1)
        self.assertEqual(out[1].device_id, 7)
        self.assertEqual(out[1].status, TrackingStatus.NEW)

    def test_each_camera_holds_its_own_player(self) -> None:
        out = self.submit([make_tracklet(0, 1)], [make_tracklet(2, 1)])
        self.assertEqual(set(out), {0, 2})
        self.assertEqual(out[0].cam_id, 0)
        self.assertEqual(out[2].cam_id, 2)

    def test_the_oldest_candidate_is_added(self) -> None:
        out = self.submit([make_tracklet(0, 1, age=5), make_tracklet(0, 2, age=20), make_tracklet(0, 3, age=9)])
        self.assertEqual(out[0].device_id, 2)

    def test_a_second_track_does_not_replace_the_player(self) -> None:
        self.submit([make_tracklet(0, 1)])
        out = self.submit([make_tracklet(0, 2, age=50)])
        self.assertEqual(out[0].device_id, 1)

    def test_a_message_with_the_player_only_updates(self) -> None:
        self.submit([make_tracklet(0, 1)])
        out = self.submit([make_tracklet(0, 2, age=50), make_tracklet(0, 1, center_x=0.55)])
        self.assertEqual(out[0].device_id, 1)
        self.assertAlmostEqual(out[0].roi.center.x, 0.55)

    def test_a_cam_id_beyond_the_slots_is_not_added(self) -> None:
        out = self.submit([make_tracklet(self.NUM_CAMS, 1)])
        self.assertEqual(out, {})


class TestCallbacks(PerCamTrackerCase):
    def test_a_failing_callback_does_not_stop_the_others(self) -> None:
        def failing(_tracklets: TrackletDict[None]) -> None:
            raise RuntimeError('fails')

        heard: list[TrackletDict[None]] = []
        self.tracker.add_tracklet_callback(failing)
        self.tracker.add_tracklet_callback(heard.append)
        with self.assertLogs('modules.utils.broadcast', level='ERROR'):
            self.submit([make_tracklet(0, 1)])
        self.assertEqual(set(heard[-1]), {0})


class TestLifecycle(unittest.TestCase):
    def test_stop_before_start(self) -> None:
        PerCamTracker(PerCamTrackerSettings(), 1, 1).stop()

    def test_a_camera_message_is_taken_on_the_tracker_s_thread_at_the_bang(self) -> None:
        settings = PerCamTrackerSettings()
        settings.enter.delay = 0.0
        tracker = PerCamTracker(settings, 1, 1)
        heard: list[tuple[set[int], str]] = []
        tracker.add_tracklet_callback(lambda players: heard.append((set(players), threading.current_thread().name)))
        tracker.start()
        try:
            message = CameraTracklets(0, 1.0, [CameraTracklet(0, 7, TrackingStatus.TRACKED, Rect(0.4, 0.2, 0.2, 0.7), 10, 1.0)], straightened=True)
            tracker.submit_cam_tracklets(message)
            tracker.update(1.0)
            self.assertTrue(tracker._stage.settle())
        finally:
            tracker.stop()
        self.assertEqual(heard, [({0}, 'PerCamTracker')])    # converted on the tracker's thread, not the camera's

    def test_stop_ends_the_thread_at_once(self) -> None:
        tracker = PerCamTracker(PerCamTrackerSettings(), 1, 1)
        tracker.start()
        start: float = time.perf_counter()
        tracker.stop()
        self.assertLess(time.perf_counter() - start, 0.05)
        self.assertIsNone(tracker._stage._thread)


class TestEnterDelay(PerCamTrackerCase):
    """A track enters the delay after its first frame, by the messages' stamps."""

    def setUp(self) -> None:
        super().setUp()
        self.settings.enter.delay = 0.06

    def at(self, t: float, *tracklets: Tracklet[None]) -> set[int]:
        """The device ids of the players after a message at `t`."""
        message = [replace(each, timestamp=t, last_active=t) for each in tracklets]
        return {each.device_id for each in self.submit(message, now=t).values()}

    def test_a_track_waits_for_the_delay(self) -> None:
        self.assertEqual(self.at(1.0, make_tracklet(0, 1)), set())
        self.assertEqual(self.at(1.05, make_tracklet(0, 1)), set())
        self.assertEqual(self.at(1.07, make_tracklet(0, 1)), {1})

    def test_the_frames_between_do_not_count(self) -> None:
        self.at(1.0, make_tracklet(0, 1, age=1))
        self.assertEqual(self.at(1.5, make_tracklet(0, 1, age=2)), {1})

    def test_a_lost_moment_does_not_shift_it(self) -> None:
        self.at(1.0, make_tracklet(0, 1))
        self.assertEqual(self.at(1.05, make_tracklet(0, 1, status=TrackingStatus.LOST)), set())
        self.assertEqual(self.at(1.07, make_tracklet(0, 1)), {1})

    def test_a_removed_track_s_next_holder_waits_again(self) -> None:
        self.at(1.0, make_tracklet(0, 1))
        self.at(1.05, make_tracklet(0, 1, status=TrackingStatus.REMOVED))
        self.assertEqual(self.at(1.1, make_tracklet(0, 1)), set())
        self.assertEqual(self.at(1.17, make_tracklet(0, 1)), {1})

    def test_a_track_gone_without_removed_waits_again_under_the_same_id(self) -> None:
        self.at(1.0, make_tracklet(0, 1))
        self.at(1.05, make_tracklet(0, 2, center_x=0.9))
        self.assertEqual(self.at(1.1, make_tracklet(0, 1)), set())
        self.assertEqual(self.at(1.17, make_tracklet(0, 1)), {1})

    def test_a_frame_without_tracks_forgets_them_all(self) -> None:
        self.at(1.0, make_tracklet(0, 1))
        self.tracker._run([CameraTracklets(0, 1.05, [], straightened=True)])
        self.assertEqual(self.at(1.1, make_tracklet(0, 1)), set())
        self.assertEqual(self.at(1.17, make_tracklet(0, 1)), {1})

    def test_each_camera_has_its_own_stamps(self) -> None:
        self.at(1.0, make_tracklet(0, 1))
        self.assertEqual(self.at(1.07, make_tracklet(1, 1)), set())


class TestAddFilters(PerCamTrackerCase):

    def test_a_lost_track_is_not_added(self) -> None:
        self.assertEqual(self.submit([make_tracklet(0, 1, status=TrackingStatus.LOST)]), {})

    def test_a_removed_track_is_not_added(self) -> None:
        self.assertEqual(self.submit([make_tracklet(0, 1, status=TrackingStatus.REMOVED)]), {})

    def test_a_new_track_is_added(self) -> None:
        self.assertEqual(set(self.submit([make_tracklet(0, 1, status=TrackingStatus.NEW)])), {0})

    def test_off_center_is_not_added(self) -> None:
        limit: float = self.settings.enter.center
        self.assertEqual(self.submit([make_tracklet(0, 1, center_x=0.5 + limit + 0.02)]), {})
        self.assertEqual(self.submit([make_tracklet(0, 2, center_x=0.5 - limit - 0.02)]), {})
        self.assertEqual(set(self.submit([make_tracklet(0, 3, center_x=0.5 + limit - 0.02)])), {0})

    def test_too_small_is_not_added(self) -> None:
        limit: float = self.settings.enter.height
        self.assertEqual(self.submit([make_tracklet(0, 1, height=limit - 0.02)]), {})
        self.assertEqual(set(self.submit([make_tracklet(0, 2, height=limit + 0.02)])), {0})

    def test_feet_too_high_is_not_added(self) -> None:
        limit: float = self.settings.enter.bottom
        self.assertEqual(self.submit([make_tracklet(0, 1, bottom=1.0 - limit - 0.02)]), {})
        self.assertEqual(set(self.submit([make_tracklet(0, 2, bottom=1.0 - limit + 0.02)])), {0})

    def test_a_rejected_candidate_leaves_the_next_oldest(self) -> None:
        out = self.submit([make_tracklet(0, 1, age=30, center_x=0.9), make_tracklet(0, 2, age=10)])
        self.assertEqual(out[0].device_id, 2)


class TestUpdate(PerCamTrackerCase):
    def test_an_update_is_tracked_and_keeps_its_creation(self) -> None:
        first = self.submit([make_tracklet(0, 1, seconds_ago=0.5)])[0]
        out = self.submit([make_tracklet(0, 1, center_x=0.6)])[0]
        self.assertEqual(out.status, TrackingStatus.TRACKED)
        self.assertEqual(out.created_at, first.created_at)
        self.assertGreater(out.last_active, first.last_active)
        self.assertAlmostEqual(out.roi.center.x, 0.6)
        self.assertEqual(out.track_id, 0)

    def test_an_update_passes_the_add_filters_it_no_longer_needs(self) -> None:
        # Tracked players are held by the looser stay gates, not the enter ones.
        self.submit([make_tracklet(0, 1)])
        out = self.submit([make_tracklet(0, 1, center_x=0.5 + self.settings.enter.center + 0.05,
                                         height=self.settings.enter.height - 0.1,
                                         bottom=0.5, age=0)])[0]
        self.assertEqual(out.status, TrackingStatus.TRACKED)


class TestLose(PerCamTrackerCase):
    def assert_lost(self, update: Tracklet[None]) -> None:
        first = self.submit([make_tracklet(0, 1)])[0]
        out = self.submit([update])[0]
        self.assertEqual(out.status, TrackingStatus.LOST)
        self.assertEqual(out.roi, first.roi)                    # the last box is kept
        self.assertEqual(out.last_active, first.last_active)    # and its time

    def test_a_lost_track_is_lost(self) -> None:
        self.assert_lost(make_tracklet(0, 1, status=TrackingStatus.LOST, center_x=0.6))

    def test_too_small_is_lost(self) -> None:
        self.assert_lost(make_tracklet(0, 1, height=self.settings.stay.height - 0.02))

    def test_off_center_is_lost(self) -> None:
        self.assert_lost(make_tracklet(0, 1, center_x=0.5 + self.settings.stay.center + 0.02))

    def test_a_lost_player_found_again_is_tracked(self) -> None:
        self.submit([make_tracklet(0, 1)])
        self.submit([make_tracklet(0, 1, status=TrackingStatus.LOST)])
        out = self.submit([make_tracklet(0, 1, center_x=0.55)])[0]
        self.assertEqual(out.status, TrackingStatus.TRACKED)
        self.assertAlmostEqual(out.roi.center.x, 0.55)

    def test_a_lost_player_holds_the_camera(self) -> None:
        self.submit([make_tracklet(0, 1)])
        self.submit([make_tracklet(0, 1, status=TrackingStatus.LOST)])
        out = self.submit([make_tracklet(0, 2, age=50)])
        self.assertEqual(out[0].device_id, 1)


class TestRetire(PerCamTrackerCase):
    def test_a_removed_track_is_emitted_removed_once_then_gone(self) -> None:
        self.submit([make_tracklet(0, 1)])
        out = self.submit([make_tracklet(0, 1, status=TrackingStatus.REMOVED)])
        self.assertEqual(out[0].status, TrackingStatus.REMOVED)
        self.assertEqual(self.submit(), {})

    def test_the_camera_takes_a_new_player_after_removal(self) -> None:
        self.submit([make_tracklet(0, 1)])
        self.submit([make_tracklet(0, 1, status=TrackingStatus.REMOVED)])
        out = self.submit([make_tracklet(0, 2)])
        self.assertEqual(out[0].device_id, 2)
        self.assertEqual(out[0].status, TrackingStatus.NEW)

    def test_a_player_expires_after_the_timeout(self) -> None:
        first = self.submit([make_tracklet(0, 1)])[0]
        timeout: float = self.settings.stay.timeout
        self.assertEqual(self.submit(now=first.last_active + timeout - 0.1)[0].status, TrackingStatus.NEW)
        out = self.submit(now=first.last_active + timeout + 0.1)
        self.assertEqual(out[0].status, TrackingStatus.REMOVED)
        self.assertEqual(self.submit(now=first.last_active + timeout + 0.2), {})

    def test_a_lost_player_expires_from_its_last_detection(self) -> None:
        first = self.submit([make_tracklet(0, 1)])[0]
        timeout: float = self.settings.stay.timeout
        self.submit([make_tracklet(0, 1, status=TrackingStatus.LOST)], now=first.last_active + 0.5)
        out = self.submit(now=first.last_active + timeout + 0.1)
        self.assertEqual(out[0].status, TrackingStatus.REMOVED)

    def test_one_camera_expiring_leaves_the_others(self) -> None:
        old = self.submit([make_tracklet(0, 1, seconds_ago=self.settings.stay.timeout + 1.0)])[0]
        self.assertEqual(old.status, TrackingStatus.REMOVED)     # already past the timeout on its first tick
        out = self.submit([make_tracklet(1, 1)])
        self.assertEqual(set(out), {1})

    def test_a_removed_player_s_id_is_not_its_own_again(self) -> None:
        self.submit([make_tracklet(0, 1)])
        out = self.submit([make_tracklet(0, 1, status=TrackingStatus.REMOVED)], [make_tracklet(0, 1)])  # in one tick
        self.assertEqual(out[0].status, TrackingStatus.REMOVED)


class TestSeveralPlayers(PerCamTrackerCase):
    """Three players a camera, two cameras."""
    NUM_CAMS = 2
    MAX_PLAYERS = 3

    def ids(self, *messages: list[Tracklet[None]]) -> dict[int, int]:
        """Each player's device id by track id, after a tick."""
        return {track_id: t.device_id for track_id, t in self.submit(*messages).items()}

    def test_two_players_take_two_slots_the_oldest_first(self) -> None:
        self.assertEqual(self.ids([make_tracklet(0, 1, age=5), make_tracklet(0, 2, age=20)]), {0: 2, 1: 1})

    def test_three_players_take_three_slots(self) -> None:
        self.assertEqual(self.ids([make_tracklet(0, n, age=20 - n) for n in (1, 2, 3)]), {0: 1, 1: 2, 2: 3})

    def test_a_fourth_person_waits_for_a_free_slot(self) -> None:
        three = [make_tracklet(0, n, age=20 - n) for n in (1, 2, 3)]
        self.ids(three)
        fourth = make_tracklet(0, 4, age=90)
        self.assertEqual(self.ids(three + [fourth]), {0: 1, 1: 2, 2: 3})
        self.ids([three[0], make_tracklet(0, 2, status=TrackingStatus.REMOVED), three[2], fourth])
        self.assertEqual(self.ids([three[0], three[2], fourth]), {0: 1, 1: 4, 2: 3})

    def test_a_tie_goes_to_the_one_nearest_the_center_then_the_lowest_id(self) -> None:
        self.assertEqual(self.ids([make_tracklet(0, 5, center_x=0.4), make_tracklet(0, 9), make_tracklet(0, 3)]),
                         {0: 3, 1: 9, 2: 5})

    def test_the_slots_follow_their_person_when_two_swap_sides(self) -> None:
        self.ids([make_tracklet(0, 1, center_x=0.4, age=20), make_tracklet(0, 2, center_x=0.6)])
        out = self.submit([make_tracklet(0, 2, center_x=0.4), make_tracklet(0, 1, center_x=0.6)])
        self.assertEqual({track_id: t.device_id for track_id, t in out.items()}, {0: 1, 1: 2})
        self.assertAlmostEqual(out[0].roi.center.x, 0.6)

    def test_one_player_lost_leaves_the_others(self) -> None:
        self.ids([make_tracklet(0, 1, age=20), make_tracklet(0, 2)])
        out = self.submit([make_tracklet(0, 1), make_tracklet(0, 2, status=TrackingStatus.LOST)])
        self.assertEqual([out[n].status for n in (0, 1)], [TrackingStatus.TRACKED, TrackingStatus.LOST])

    def test_a_player_in_the_stay_area_only_keeps_its_slot_and_a_newcomer_there_gets_none(self) -> None:
        self.ids([make_tracklet(0, 1)])
        self.assertEqual(self.ids([make_tracklet(0, 1, center_x=0.75), make_tracklet(0, 2, center_x=0.75)]), {0: 1})

    def test_each_camera_has_its_own_slots(self) -> None:
        self.assertEqual(self.ids([make_tracklet(0, 1)], [make_tracklet(1, 1), make_tracklet(1, 2)]), {0: 1, 3: 1, 4: 2})


class TestCameraPicks(PerCamTrackerCase):
    """The camera picks: its tracklets name their slots, and the tracker does not pick."""

    def setUp(self) -> None:
        super().setUp()
        self.tracker = PerCamTracker(self.settings, 1, 2, camera_picks=True)
        self.tracker.add_tracklet_callback(self.emitted.append)

    def statuses(self, *tracklets: Tracklet[None]) -> dict[int, tuple[int, TrackingStatus]]:
        return {track_id: (t.device_id, t.status) for track_id, t in self.submit(list(tracklets)).items()}

    def test_the_slots_are_the_camera_s(self) -> None:
        self.assertEqual(self.statuses(make_tracklet(0, 5), replace(make_tracklet(0, 8, center_x=0.1), track_id=1)),
                         {1: (8, TrackingStatus.NEW)})
        self.assertEqual(self.statuses(replace(make_tracklet(0, 5), track_id=0), replace(make_tracklet(0, 8), track_id=1)),
                         {0: (5, TrackingStatus.NEW), 1: (8, TrackingStatus.TRACKED)})

    def test_a_player_the_camera_did_not_crop_is_lost_and_found_again(self) -> None:
        self.statuses(replace(make_tracklet(0, 5), track_id=0))
        self.assertEqual(self.statuses(make_tracklet(0, 5)), {0: (5, TrackingStatus.LOST)})
        self.assertEqual(self.statuses(replace(make_tracklet(0, 5), track_id=0)), {0: (5, TrackingStatus.TRACKED)})

    def test_a_slot_the_camera_gave_another_ends_its_player_before_it_takes_the_other(self) -> None:
        self.statuses(replace(make_tracklet(0, 5), track_id=0))
        other = replace(make_tracklet(0, 6), track_id=0)
        self.assertEqual(self.statuses(other), {0: (5, TrackingStatus.REMOVED)})
        self.assertEqual(self.statuses(other), {0: (6, TrackingStatus.NEW)})

    def test_a_removed_track_ends_its_player(self) -> None:
        self.statuses(replace(make_tracklet(0, 5), track_id=0))
        removed = make_tracklet(0, 5, status=TrackingStatus.REMOVED)
        self.assertEqual(self.statuses(removed), {0: (5, TrackingStatus.REMOVED)})

    def test_a_player_never_seen_again_expires(self) -> None:
        first = self.submit([replace(make_tracklet(0, 5), track_id=0)])[0]
        out = self.submit(now=first.last_active + self.settings.stay.timeout + 0.1)
        self.assertEqual(out[0].status, TrackingStatus.REMOVED)


class TestPicker(unittest.TestCase):
    """The picker's function is the tracker's own, so here only what the camera's Script relies on."""

    def test_its_source_runs_on_its_own(self) -> None:
        scope: dict = {}
        for function in (player_slots, first_stamps, pick_players, expired_slots):
            exec(inspect.getsource(function), scope)
        slots = scope['player_slots'](1, 2)
        track = (7, 10, True, False, 0.4, 0.25, 0.2, 0.7)
        stamps = scope['first_stamps']({7: 0.5, 9: 0.5}, [track, (9, 0, False, True, 0.0, 0.0, 0.0, 0.0)], 1.0)
        self.assertEqual(stamps, {7: 0.5})      # 9 is removed
        slots, found = scope['pick_players'](slots, [track], stamps, tuple(player_gates(PerCamTrackerSettings())), 1.0)
        self.assertEqual((slots, found), ({2: (7, 1.0), 3: None}, {2: track}))
        self.assertEqual(scope['expired_slots'](slots, 3.5, 2.0), [2])


if __name__ == '__main__':
    unittest.main()
