"""The address button in the header: the PC's local addresses, the chosen one on top with its QR code, so a phone
opens the panel by its camera."""

from __future__ import annotations

import base64
import ipaddress
import socket

import cv2
from nicegui import ui

from modules.utils import qr_image

from .controls import ICON_BUTTON
from .state import PanelState

QR_PX = 160                 # the QR code's size in the menu
ROUTE_PROBE = "192.0.2.1"   # an outside address (TEST-NET-1) a UDP socket is connected to, which sends nothing


def local_ips() -> list[str]:
    """The machine's private IPv4 addresses, loopback and link-local left out."""
    try:
        _, _, ips = socket.gethostbyname_ex(socket.gethostname())
    except OSError:
        return []
    found: list[str] = []
    for ip in ips:
        address = ipaddress.ip_address(ip)
        if address.is_private and not address.is_loopback and not address.is_link_local:
            found.append(ip)
    return found


def default_ip() -> str | None:
    """The address the machine sends from by default, its default route's; None without one."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect((ROUTE_PROBE, 9))
            return probe.getsockname()[0]
    except OSError:
        return None


def qr_png(text: str) -> str:
    """The QR code of *text* as a PNG data URL."""
    ok, png = cv2.imencode(".png", qr_image(text, QR_PX))
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode() if ok else ""


def address_button(state: PanelState, port: int) -> ui.button:
    """The address button, in the current slot: its menu shows the chosen address's QR code, then lists every local
    address, the chosen one first, checked, as a link, and last localhost's link; a pick on another address makes it
    the chosen one, kept in *state*. The first choice is the default route's address, else the first listed. The addresses are looked up when the menu opens: the lookup can take a
    moment."""
    with ui.button(icon="o_qr_code", color=None).props(ICON_BUTTON).classes("poser-icon-button").tooltip(
            "Panel address") as button:
        menu = ui.menu().props('anchor="bottom middle" self="top middle"')

    def fill() -> None:
        menu.clear()
        ips: list[str] = local_ips()
        default: str | None = default_ip()
        chosen: str | None = state.address(ips, default if default in ips else (ips[0] if ips else None))
        with menu, ui.column().classes("gap-1 p-3 items-center"):
            if chosen is None:
                ui.label("No local network").classes("poser-muted")
                return
            ui.image(qr_png(f"http://{chosen}:{port}")).classes("poser-qr")
        with menu:
            for ip in [chosen, *(ip for ip in ips if ip != chosen)]:
                url = f"http://{ip}:{port}"
                with ui.menu_item(on_click=None if ip == chosen else lambda _, ip=ip: choose(ip),
                                  auto_close=False).props("dense"):
                    with ui.row().classes("items-center no-wrap gap-2"):
                        ui.icon("check").classes("poser-file-check" + ("" if ip == chosen else " invisible"))
                        if ip == chosen:
                            ui.link(url, url, new_tab=True).classes("text-sm")
                        else:
                            ui.label(url).classes("poser-muted text-sm")
            local = f"http://localhost:{port}"
            with ui.menu_item(auto_close=False).props("dense"):
                with ui.row().classes("items-center no-wrap gap-2"):
                    ui.icon("check").classes("poser-file-check invisible")
                    ui.link(local, local, new_tab=True).classes("text-sm")

    def choose(ip: str) -> None:
        state.set_address(ip)
        fill()

    menu.on("before-show", lambda _: fill())
    return button
