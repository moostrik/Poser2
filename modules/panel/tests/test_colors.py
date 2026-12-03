"""The panel's colors are written in one place, the palette in static/panel.css: no other file of the panel holds a hex
color, a grey or other palette class, or a Quasar color by name; only the brand names (set from the palette) pass."""

import re
import unittest
from pathlib import Path

PANEL = Path(__file__).resolve().parents[1]
PALETTE = PANEL / "static" / "panel.css"
OWN_VALUE = "# a color field's own value"       # the color field shows its own value, not the palette's

HEX = re.compile(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?(?:[0-9a-fA-F]{2})?\b")
NAMES = (r"grey|gray|red|pink|purple|deep-purple|indigo|blue|light-blue|cyan|teal|green|light-green|lime|yellow|amber"
         r"|orange|deep-orange|brown|blue-grey|white|black")
CLASS = re.compile(rf"\b(?:bg|text|border)-(?:{NAMES})(?:-\d+)?\b")
QUASAR_COLOR = re.compile(rf"\bcolor=(?:{NAMES})(?:-\d+)?\b")


def sources() -> list[Path]:
    """The panel's code: its Python and JavaScript, the tests left out."""
    return [path for path in sorted(PANEL.rglob("*")) if path.suffix in (".py", ".js") and "tests" not in path.parts]


class TestColors(unittest.TestCase):

    def test_no_color_outside_the_palette(self) -> None:
        found: list[str] = []
        for path in sources():
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if OWN_VALUE in line:
                    continue
                for pattern in (HEX, CLASS, QUASAR_COLOR):
                    for match in pattern.finditer(line):
                        found.append(f"{path.relative_to(PANEL)}:{number}: {match.group()}")
        self.assertEqual(found, [])

    def test_the_palette_names_its_colors(self) -> None:
        css: str = PALETTE.read_text(encoding="utf-8")
        root: str = css[css.index(":root {"):css.index("}", css.index(":root {"))]
        outside: str = css.replace(root, "")
        self.assertEqual(HEX.findall(outside), [])


if __name__ == "__main__":
    unittest.main()
