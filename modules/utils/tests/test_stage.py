"""Stage: a full inbox drops and counts, a dropped item goes to `drop` in its place, one by one or as a batch, a
failing item is dropped too and does not stop the next, and the drops are warned of at most once a second."""

import threading
import unittest

from modules.utils import Stage


class _Gate:
    """A job that holds its first item until opened, so the test can fill the inbox behind it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.opened = threading.Event()
        self.first = True

    def hold(self) -> None:
        if self.first:
            self.first = False
            self.started.set()
            self.opened.wait(2.0)


class StageTest(unittest.TestCase):
    def _run(self, stage: Stage, items: list, gate: _Gate, done: threading.Event) -> None:
        stage.start()
        try:
            stage.submit(items[0])
            self.assertTrue(gate.started.wait(2.0))
            for item in items[1:]:
                stage.submit(item)
            gate.opened.set()
            self.assertTrue(done.wait(2.0))
        finally:
            stage.stop()

    def test_a_full_key_drops_its_oldest_and_counts_it(self) -> None:
        gate, done = _Gate(), threading.Event()
        heard: list[str] = []
        totals: list[int] = []

        def job(item: int) -> None:
            gate.hold()
            heard.append(f'job {item}')
            if item == 3:
                done.set()

        stage: Stage[int] = Stage('test', job=job, drop=lambda item: heard.append(f'dropped {item}'), size=1,
                                  on_dropped=totals.append)
        with self.assertLogs('modules.utils.drop_warning', 'WARNING'):
            self._run(stage, [0, 1, 2, 3], gate, done)
        self.assertEqual(heard, ['job 0', 'dropped 1', 'dropped 2', 'job 3'])
        self.assertEqual((stage.dropped, totals), (2, [1, 2]))

    def test_each_key_has_its_own_room(self) -> None:
        gate, done = _Gate(), threading.Event()
        heard: list[tuple[str, int]] = []

        def job(item: tuple[str, int]) -> None:
            gate.hold()
            heard.append(item)
            if len(heard) == 3:
                done.set()

        stage: Stage[tuple[str, int]] = Stage('test', job=job, key=lambda item: item[0], size=1)
        self._run(stage, [('a', 0), ('a', 1), ('b', 1)], gate, done)
        self.assertEqual((heard, stage.dropped), ([('a', 0), ('a', 1), ('b', 1)], 0))

    def test_a_batch_gets_what_waits_its_dropped_ones_to_drop_first(self) -> None:
        gate, done = _Gate(), threading.Event()
        heard: list[str] = []

        def batch(items: list[int]) -> None:
            gate.hold()
            heard.append(f'batch {items}')
            if 4 in items:
                done.set()

        stage: Stage[int] = Stage('test', batch=batch, drop=lambda item: heard.append(f'dropped {item}'), size=2)
        with self.assertLogs('modules.utils.drop_warning', 'WARNING'):
            self._run(stage, [0, 1, 2, 3, 4], gate, done)
        self.assertEqual(heard, ['batch [0]', 'dropped 1', 'dropped 2', 'batch [3, 4]'])

    def test_an_unbounded_inbox_drops_nothing(self) -> None:
        gate, done = _Gate(), threading.Event()
        heard: list[int] = []

        def job(item: int) -> None:
            gate.hold()
            heard.append(item)
            if item == 9:
                done.set()

        stage: Stage[int] = Stage('test', job=job, size=None)
        self._run(stage, list(range(10)), gate, done)
        self.assertEqual((heard, stage.dropped), (list(range(10)), 0))

    def test_a_failing_item_does_not_stop_the_next(self) -> None:
        done = threading.Event()
        heard: list[int] = []

        def job(item: int) -> None:
            if item == 0:
                raise ValueError("fails")
            heard.append(item)
            done.set()

        stage: Stage[int] = Stage('test', job=job, size=None)
        stage.start()
        try:
            with self.assertLogs('modules.utils.stage', 'ERROR'):
                stage.submit(0)
                stage.submit(1)
                self.assertTrue(done.wait(2.0))
        finally:
            stage.stop()
        self.assertEqual(heard, [1])

    def test_a_job_that_raises_drops_its_item_in_place_and_counts_it(self) -> None:
        gate, done = _Gate(), threading.Event()
        heard: list[str] = []
        totals: list[int] = []

        def job(item: int) -> None:
            gate.hold()
            if item == 1:
                raise ValueError("fails")
            heard.append(f'job {item}')
            if item == 2:
                done.set()

        stage: Stage[int] = Stage('test', job=job, drop=lambda item: heard.append(f'dropped {item}'), size=None,
                                  on_dropped=totals.append)
        with self.assertLogs('modules.utils', 'ERROR'):
            self._run(stage, [0, 1, 2], gate, done)
        self.assertEqual(heard, ['job 0', 'dropped 1', 'job 2'])
        self.assertEqual((stage.dropped, totals), (1, [1]))

    def test_a_batch_that_raises_drops_each_of_its_items_in_place_and_counts_them(self) -> None:
        gate, done = _Gate(), threading.Event()
        heard: list[str] = []
        totals: list[int] = []

        def batch(items: list[int]) -> None:
            gate.hold()
            if 4 in items:
                raise ValueError("fails")
            heard.append(f'batch {items}')

        def drop(item: int) -> None:
            heard.append(f'dropped {item}')
            if item == 4:
                done.set()

        stage: Stage[int] = Stage('test', batch=batch, drop=drop, size=2, on_dropped=totals.append)
        with self.assertLogs('modules.utils', 'ERROR'):
            self._run(stage, [0, 1, 2, 3, 4], gate, done)
        self.assertEqual(heard, ['batch [0]', 'dropped 1', 'dropped 2', 'dropped 3', 'dropped 4'])
        self.assertEqual((stage.dropped, totals), (4, [1, 2, 4]))

    def test_a_drop_that_raises_does_not_stop_the_next(self) -> None:
        done = threading.Event()
        heard: list[int] = []

        def job(item: int) -> None:
            if item == 0:
                raise ValueError("fails")
            heard.append(item)
            done.set()

        def drop(item: int) -> None:
            raise ValueError("fails too")

        stage: Stage[int] = Stage('test', job=job, drop=drop, size=None)
        stage.start()
        try:
            with self.assertLogs('modules.utils.stage', 'ERROR') as logs:
                stage.submit(0)
                stage.submit(1)
                self.assertTrue(done.wait(2.0))
        finally:
            stage.stop()
        self.assertEqual((heard, stage.dropped, len(logs.output)), ([1], 1, 2))

    def test_the_setup_runs_on_the_thread_first_and_the_items_wait_for_it(self) -> None:
        opened, done = threading.Event(), threading.Event()
        heard: list[str] = []

        def setup() -> None:
            opened.wait(2.0)
            heard.append(f'setup on {threading.current_thread().name}')

        def job(item: int) -> None:
            heard.append(f'job {item}')
            done.set()

        stage: Stage[int] = Stage('test', job=job, setup=setup)
        stage.start()
        try:
            stage.submit(0)
            opened.set()
            self.assertTrue(done.wait(2.0))
        finally:
            stage.stop()
        self.assertEqual(heard, ['setup on test', 'job 0'])

    def test_settle_waits_until_every_item_so_far_is_handed_on(self) -> None:
        heard: list[int] = []

        def job(item: int) -> None:
            threading.Event().wait(0.01)
            heard.append(item)

        stage: Stage[int] = Stage('test', job=job, size=None)
        stage.start()
        try:
            for item in range(3):
                stage.submit(item)
            self.assertTrue(stage.settle())
            self.assertEqual(heard, [0, 1, 2])
        finally:
            stage.stop()

    def test_an_item_before_start_is_an_error_and_after_stop_let_go(self) -> None:
        stage: Stage[int] = Stage('test', job=lambda item: None)
        with self.assertRaises(RuntimeError):
            stage.submit(0)
        stage.start()
        stage.stop()
        stage.submit(1)
        self.assertEqual(stage.waiting, 0)


if __name__ == '__main__':
    unittest.main()
