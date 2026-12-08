"""The page in a browser: every widget one row high or a whole number of rows, and a number's digit drag. Starts
`widget_page` on a free port and opens it in Edge through Playwright."""

import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from playwright.sync_api import Browser, Page, sync_playwright

ROW = 40            # px, a control's box, as panel.css has it
GUTTER = 8          # px between two rows
PIXELS = 8          # px of pointer travel per step of the held digit, as drag_number.js has it
START = 30.0        # s the server may take to start
ROOT = Path(__file__).resolve().parents[3]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestPage(unittest.TestCase):
    server: subprocess.Popen
    browser: Browser
    page: Page

    @classmethod
    def setUpClass(cls) -> None:
        port = free_port()
        cls.folder = tempfile.TemporaryDirectory()
        cls.server = subprocess.Popen([sys.executable, "-m", "modules.panel.tests.widget_page", str(port),
                                       str(Path(cls.folder.name) / "state.json")], cwd=ROOT,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            started = time.perf_counter()
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), 0.2).close()
                    break
                except OSError:
                    if time.perf_counter() - started > START or cls.server.poll() is not None:
                        raise RuntimeError("the widget page did not start")
                    time.sleep(0.2)
            cls.playwright = sync_playwright().start()
            cls.browser = cls.playwright.chromium.launch(channel="msedge")
            cls.page = cls.browser.new_page(viewport={"width": 1100, "height": 1600})
            cls.page.goto(f"http://127.0.0.1:{port}/")
            cls.page.wait_for_selector(".poser-field[data-description=timeline]")
        except BaseException:
            cls.tearDownClass()
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        if getattr(cls, "browser", None) is not None:
            cls.browser.close()
        if getattr(cls, "playwright", None) is not None:
            cls.playwright.stop()
        cls.server.terminate()
        cls.server.wait(10)
        cls.folder.cleanup()

    def heights(self) -> dict[str, float]:
        """Each shown field's control by its description, the height of its box."""
        return self.page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('.poser-field:not(.poser-layer-list)')]
            .filter(f => f.offsetParent)
            .map(f => [f.dataset.description, f.firstElementChild.getBoundingClientRect().height]))""")

    def test_every_widget_is_a_row_or_whole_rows_high(self) -> None:
        """A layer list is as high as its rows and is left out."""
        heights = self.heights()
        self.assertGreaterEqual(len(heights), 24)
        for name, height in heights.items():
            with self.subTest(name=name):
                rows = round((height + GUTTER) / (ROW + GUTTER))
                self.assertGreaterEqual(rows, 1)
                self.assertAlmostEqual(height, rows * ROW + (rows - 1) * GUTTER, delta=0.5)

    def test_no_control_covers_its_name(self) -> None:
        self.page.wait_for_selector(".poser-status.poser-light-ok")
        self.page.wait_for_timeout(200)
        overlaps: list[str] = self.page.evaluate("""() => [...document.querySelectorAll('.poser-box-field')]
            .filter(box => box.offsetParent && !box.parentElement.closest('.poser-box-field'))
            .filter(box => {
                const name = box.querySelector(':scope > .q-field__inner .q-field__prepend');
                const native = box.querySelector(':scope > .q-field__inner .q-field__native');
                if (!name || !native) return false;
                const left = Math.min(...[...native.children].filter(c => getComputedStyle(c).position !== 'absolute').map(c => c.getBoundingClientRect().left));
                return left < name.getBoundingClientRect().right - 0.5;
            })
            .map(box => box.closest('[data-description]')?.dataset.description || 'pinned')""")
        self.assertEqual(overlaps, [])

    def drag(self, digit: int, dy: float, field: str = "number", part: int = 0) -> str:
        """Drag the *digit*-th character of *field*'s *part*-th number up by *dy* px; its text after."""
        number = self.page.locator(f".poser-field[data-description={field}] .poser-digits").nth(part)
        box = number.locator(f"[data-index='{digit}']").bounding_box()
        assert box is not None
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x, y - dy, steps=4)
        self.page.mouse.up()
        return number.inner_text()

    def test_a_group_list_has_its_layers_and_a_chip_per_kind_but_no_add_menu(self) -> None:
        group_list = self.page.locator(".poser-field[data-description=group_list]")
        self.assertEqual(group_list.locator(".poser-layer").count(), 2)
        self.assertEqual(group_list.locator(".q-menu, .poser-list-add").count(), 0)
        chips = self.page.locator(".poser-fields:has(.poser-field[data-description=group_list]) .poser-layer-chip")
        self.assertEqual((chips.count(), self.page.locator(".poser-fields:has(.poser-field[data-description=group_list]) "
                                                           ".poser-layer-chip.poser-off").count()), (2, 0))     # none dims

    def test_a_layer_list_ends_under_its_last_layer(self) -> None:
        gap: float = self.page.evaluate("""() => {
            const list = document.querySelector('.poser-field[data-description=group_list] .poser-layer-group');
            const rows = list.querySelectorAll('.poser-layer');
            return list.getBoundingClientRect().bottom - rows[rows.length - 1].getBoundingClientRect().bottom;
        }""")
        self.assertAlmostEqual(gap, 8 + 1, delta=0.5)     # its padding and its edge

    def test_layers_and_chips_are_normal_boxes_8_px_apart(self) -> None:
        boxes: dict[str, list[list[float]]] = self.page.evaluate("""() => Object.fromEntries(
            [['rows', '.poser-field[data-description=group_list] .poser-layer-row'],
             ['chips', '.poser-fields:has(.poser-field[data-description=group_list]) .poser-layer-chip > .poser-layer-row']]
            .map(([name, selector]) => [name, [...document.querySelectorAll(selector)].map(element => {
                const box = element.getBoundingClientRect();
                return [box.left, box.top, box.right, box.bottom];
            })]))""")
        for name, ((left, top, right, bottom), (next_left, next_top, *_)) in (
                (name, found[:2]) for name, found in boxes.items()):
            with self.subTest(name=name):
                self.assertAlmostEqual(bottom - top, ROW, delta=0.5)
                gap = next_top - bottom if name == "rows" else next_left - right
                self.assertAlmostEqual(gap, GUTTER, delta=0.5)

    def test_the_next_list_is_a_list_with_a_drop_row_that_takes_a_chip(self) -> None:
        next_list = self.page.locator(".poser-layer-group--new")
        self.assertEqual(next_list.locator(".poser-group-legend").inner_text().split("\n")[1:2], ["Stack 2"])
        self.assertEqual(next_list.locator(".poser-eye").count(), 1)
        drop = next_list.locator(".poser-layer-rows")
        drop_box = drop.bounding_box()
        assert drop_box is not None
        self.assertAlmostEqual(drop_box["height"], ROW, delta=0.5)
        chip = self.page.locator(".poser-layer-chip").first.bounding_box()
        assert chip is not None
        self.page.mouse.move(chip["x"] + chip["width"] / 2, chip["y"] + chip["height"] / 2)
        self.page.mouse.down()
        self.page.mouse.move(drop_box["x"] + drop_box["width"] / 2, drop_box["y"] + drop_box["height"] / 2, steps=12)
        self.page.mouse.up()
        stack_2 = self.page.locator(".poser-layer-group:has(.poser-group-legend:has-text('Stack 2'))")
        stack_2.locator(".poser-layer").wait_for()
        try:
            self.assertEqual(stack_2.locator(".poser-layer").count(), 1)
            self.assertNotIn("poser-layer-group--new", stack_2.get_attribute("class") or "")
        finally:
            stack_2.locator(".poser-layer .poser-remove").click()
            self.page.locator(".poser-layer-group--new").wait_for()

    def test_a_group_with_presets_has_the_preset_icon_after_its_line_and_its_menu(self) -> None:
        legend = self.page.locator(".poser-group-legend:has(> div:text-is('Stacks'))")
        icon = legend.locator(".poser-preset-icon")
        self.assertEqual(icon.count(), 1)
        edge, icon_box = legend.locator(".poser-group-edge").bounding_box(), icon.bounding_box()
        assert edge is not None and icon_box is not None
        self.assertGreaterEqual(icon_box["x"], edge["x"] + edge["width"] - 0.5)
        icon.click()
        menu = self.page.locator(".poser-file-menu:visible")
        menu.locator(".poser-file-menu-heading").wait_for()
        self.assertEqual(menu.locator(".poser-file-menu-heading").inner_text(), "Presets")
        self.assertEqual([text.split()[-1] for text in menu.locator(".q-item").all_inner_texts()[-2:]],
                         ["Save", "as…"])
        menu.locator(".q-item", has_text="Save as…").click()
        dialog = self.page.locator(".q-dialog")
        dialog.locator("input").fill("calm")
        self.assertEqual(dialog.locator(".q-checkbox").count(), 0)     # a preset has no default
        dialog.locator(".poser-button", has_text="Save").click()
        dialog.wait_for(state="hidden")
        self.assertNotIn("poser-group--folded", legend.locator("xpath=..").get_attribute("class") or "")   # not folded
        icon.click()
        row = menu.locator(".q-item", has_text="calm")
        row.wait_for()
        self.assertNotIn("invisible", row.locator(".poser-file-check").get_attribute("class") or "")
        row.locator(".poser-file-delete").click()
        self.page.locator(".q-dialog .poser-button", has_text="Delete").click()
        self.page.locator(".q-dialog").wait_for(state="hidden")

    def test_a_layer_s_settings_open_under_its_row_and_as_wide(self) -> None:
        row = self.page.locator(".poser-field[data-description=group_list] .poser-layer-row").first
        row.locator("text=tune").click()
        overlay = self.page.locator(".poser-overlay")
        overlay.wait_for(state="visible")
        self.page.wait_for_timeout(300)     # Quasar places it after it shows
        row_box, box = row.bounding_box(), overlay.bounding_box()
        assert row_box is not None and box is not None
        self.assertAlmostEqual(box["width"], row_box["width"], delta=1.0)
        self.assertAlmostEqual(box["x"], row_box["x"], delta=1.0)
        self.assertGreaterEqual(box["y"], row_box["y"] + row_box["height"] - 1.0)
        self.assertEqual(overlay.locator(".poser-overlay-title, :text-is('close'), :text-is('o_restart_alt')").count(), 0)
        row.locator("text=tune").click()        # the icon again closes it
        overlay.wait_for(state="hidden")
        row.locator("text=tune").click()
        overlay.wait_for(state="visible")
        self.page.keyboard.press("Escape")
        overlay.wait_for(state="hidden")

    def test_the_page_leaves_room_for_the_open_log_drawer_only(self) -> None:
        room = "() => parseFloat(getComputedStyle(document.body).paddingBottom) || 0"
        self.assertEqual(self.page.evaluate(room), 0)
        self.page.locator(".test-log-toggle").click()
        drawer = self.page.locator(".log-drawer")
        drawer.wait_for(state="visible")
        self.page.wait_for_timeout(200)
        height = self.page.evaluate("() => document.querySelector('.log-drawer').offsetHeight")
        self.assertGreater(height, 0)
        self.assertAlmostEqual(self.page.evaluate(room), height, delta=1.0)
        self.page.locator(".log-drawer .q-btn:has(i:text-is('terminal'))").first.click()
        drawer.wait_for(state="hidden")
        self.page.wait_for_timeout(200)
        self.assertEqual(self.page.evaluate(room), 0)

    def test_a_digit_drag_steps_its_place_and_clamps(self) -> None:
        # the number is 1.0, 0 to 5: its ones are character 0, its tenths character 2
        self.assertEqual(self.drag(0, 2 * PIXELS + 2), "3.0")
        self.assertEqual(self.drag(2, -3 * PIXELS - 2), "2.7")
        self.assertEqual(self.drag(0, 10 * PIXELS), "5.0")
        self.assertEqual(self.drag(0, -20 * PIXELS), "0.0")

    def test_a_rect_s_numbers_stay_within_the_field_s_min_and_max(self) -> None:
        # the rect is 0, 0, 1, 1 within 0 to 1: its x and its w are its first and third numbers
        self.assertEqual(self.drag(0, -2 * PIXELS - 2, "rect", 0), "0.000")
        self.assertEqual(self.drag(0, 2 * PIXELS + 2, "rect", 2), "1.000")

    def test_a_click_on_a_switch_s_pill_or_name_flips_it_once(self) -> None:
        switch = self.page.locator(".poser-field[data-description=switch]")
        toggle = switch.locator(".q-toggle")
        for part in (".q-toggle__inner", ".q-field__prepend"):
            with self.subTest(part=part):
                before = toggle.get_attribute("aria-checked")
                box = switch.locator(part).bounding_box()
                assert box is not None
                self.page.mouse.click(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                expected = "false" if before == "true" else "true"
                self.page.wait_for_function(
                    "([el, want]) => el.getAttribute('aria-checked') === want", arg=[toggle.element_handle(), expected])
                self.page.wait_for_timeout(300)        # a second flip would come in this time
                self.assertEqual(toggle.get_attribute("aria-checked"), expected)

    def width(self, description: str) -> float:
        """The width of the box of the field with *description*."""
        return self.page.evaluate(f"""() => document.querySelector('.poser-field[data-description={description}]')
            .firstElementChild.getBoundingClientRect().width""")

    def test_widths_hold_while_editing_and_when_a_value_changes(self) -> None:
        for description in ("rect", "number"):
            with self.subTest(description=description):
                before = self.width(description)
                digit = self.page.locator(f".poser-field[data-description={description}] [data-index='0']").first
                digit.click()
                self.page.wait_for_selector(f".poser-field[data-description={description}] .poser-number-editor")
                self.assertEqual(self.width(description), before)
                self.page.keyboard.press("Escape")
                box = digit.bounding_box()
                assert box is not None
                x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                self.page.mouse.move(x, y)
                self.page.mouse.down()
                self.page.mouse.move(x, y - 10 * PIXELS - 2, steps=4)        # a rect's x 0.000 becomes 10.000
                self.page.mouse.up()
                self.page.wait_for_timeout(300)
                self.assertEqual(self.width(description), before)
        self.page.wait_for_selector(".poser-status.poser-light-ok")
        before = self.width("status")
        pill = self.page.locator(".poser-field[data-description=switch] .q-toggle__inner")
        pill.click(force=True)          # through the box's click target laid over it, as a user's click
        self.page.wait_for_selector(".poser-status.poser-light-error")
        self.assertEqual(self.width("status"), before)
        pill.click(force=True)
        self.page.wait_for_selector(".poser-status.poser-light-ok")

    def hover(self, part: str) -> str:
        """The tooltip's text while the pointer is on *part* of the status light."""
        self.page.mouse.move(0, 0)
        self.page.wait_for_selector(".q-tooltip", state="detached")
        self.page.locator(f".poser-field[data-description=status] {part}").hover()
        return self.page.locator(".q-tooltip").inner_text()

    def test_a_light_s_hover_is_its_reason_while_it_has_one(self) -> None:
        self.page.wait_for_selector(".poser-status.poser-light-ok")
        pill = self.page.locator(".poser-field[data-description=switch] .q-toggle__inner")
        pill.click(force=True)
        self.page.wait_for_selector(".poser-field[data-description=status] .poser-light-error")
        try:
            self.assertEqual(self.hover(".poser-lamp"), "switch off")
            self.assertEqual(self.hover(".poser-field-name"), "switch off")
        finally:
            pill.click(force=True)
        self.page.wait_for_selector(".poser-field[data-description=status] .poser-light-ok")
        self.assertEqual(self.hover(".poser-lamp"), "status")


if __name__ == "__main__":
    unittest.main()
