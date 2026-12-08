"""The log drawer: the app's log ring buffer as a slide-up drawer at the bottom of the page.

Its styles are in the page's stylesheet (static/panel.css), its scroll and drag helpers in its script."""

from __future__ import annotations

import logging
from typing import Callable

from nicegui import ui

from modules.utils import LogRingBuffer

from .controls import ICON_BUTTON

logger = logging.getLogger(__name__)

LOG_DRAWER_DEFAULT_HEIGHT = '33vh'
LOG_INTERVAL = 0.25     # seconds between the looks for new log lines while the drawer is open

_LOG_LEVEL_COLORS = {
    'DEBUG':    'var(--poser-text-muted)',
    'INFO':     'var(--poser-text)',
    'WARNING':  'var(--poser-attention)',
    'ERROR':    'var(--poser-danger)',
    'CRITICAL': 'var(--poser-danger)',
}

_LOG_LEVEL_BUTTON_COLORS = {      # a level's filter button: a brand color, or none and the muted text
    'DEBUG':    None,
    'INFO':     None,
    'WARNING':  'warning',
    'ERROR':    'negative',
    'CRITICAL': 'negative',
}

_LOG_LEVELS = ['DEBUG', 'INFO', 'WARNING', 'ERROR']
_LOG_SOURCE_ICON = 'code'


def build_log_drawer(buf: LogRingBuffer | None) -> tuple:
    """Build a slide-up log drawer anchored to the bottom of the page, showing *buf*'s new lines every
    `LOG_INTERVAL` while it is open, at most as many as *buf* holds.

    Returns (drawer_element, toggle_function) so the caller can place
    a toggle button in the header.
    """
    state = {
        'cursor': 0,
        'filter_level': logging.INFO,
        'auto_scroll': True,
        'show_time': False,
        'show_source': False,
    }

    drawer = ui.element('div').classes('log-drawer').style(
        f'position: fixed; bottom: 0; left: 0; right: 0; height: {LOG_DRAWER_DEFAULT_HEIGHT};'
        'background: var(--poser-page); border-top: 2px solid var(--poser-separator); z-index: 9999;'
        'display: flex; flex-direction: column;'
    )
    drawer.set_visibility(False)
    toggle_holder: list[Callable[[], None]] = []

    with drawer:
        drag_handle = ui.element('div').classes('log-drag-handle')

        with ui.row().classes('w-full items-center gap-2').style(
            'padding: 4px 12px; background: var(--poser-box); border-bottom: 1px solid var(--poser-separator); flex-shrink: 0;'
        ):
            ui.button(icon='terminal', on_click=lambda: toggle_holder[0]() if toggle_holder else None, color=None).props(
                ICON_BUTTON).classes('poser-icon-button').tooltip('Hide panel')

            time_btn = ui.button(icon='schedule', on_click=lambda: _toggle_time(), color=None).props(
                ICON_BUTTON).tooltip('Show Timestamps').classes('poser-icon-button log-chip-inactive')

            source_btn = ui.button(icon=_LOG_SOURCE_ICON, on_click=lambda: _toggle_source(), color=None).props(
                ICON_BUTTON).classes('poser-icon-button').tooltip('Show Source')

            chips: dict[str, ui.element] = {}
            for level_name in _LOG_LEVELS:
                button_color = _LOG_LEVEL_BUTTON_COLORS[level_name]

                chip = ui.button(level_name, on_click=lambda _, ln=level_name: _set_filter(ln), color=button_color).props(
                    'dense flat size=sm no-caps'
                ).style('font-size: 13px; min-height: 30px; padding: 0 10px;')
                if level_name == 'DEBUG':
                    chip.classes('poser-muted')
                chips[level_name] = chip

            ui.element('div').classes('flex-1')

            ui.button(icon='delete_sweep', on_click=lambda: _clear_log(), color=None).props(
                ICON_BUTTON).classes('poser-icon-button').tooltip('Clear log')

        log_area = ui.element('div').style(
            'flex: 1; overflow-y: auto; padding: 4px 0;'
        )

    def _update_chip_styles():
        for name, chip in chips.items():
            level_val = getattr(logging, name)
            if level_val >= state['filter_level']:
                chip.classes(remove='log-chip-inactive', add='log-chip-active')
            else:
                chip.classes(remove='log-chip-active', add='log-chip-inactive')

    def _show_on(button: ui.button, on: bool) -> None:
        """A toggle button in the accent when on, in the muted text when off."""
        if on:
            button.props('color=primary').classes(remove='poser-muted')
        else:
            button.props(remove='color').classes(add='poser-muted')

    def _update_toggle_styles():
        _show_on(time_btn, state['show_time'])
        if state['show_time']:
            time_btn.classes(remove='log-chip-inactive', add='log-chip-active')
        else:
            time_btn.classes(remove='log-chip-active', add='log-chip-inactive')
        time_btn.update()
        _show_on(source_btn, state['show_source'])
        if state['show_source']:
            source_btn.classes(remove='log-chip-inactive', add='log-chip-active')
        else:
            source_btn.classes(remove='log-chip-active', add='log-chip-inactive')
        source_btn.update()

    _update_chip_styles()
    _update_toggle_styles()

    def _set_filter(level_name: str):
        state['filter_level'] = getattr(logging, level_name)
        _update_chip_styles()
        _full_refresh()

    def _toggle_time():
        state['show_time'] = not state['show_time']
        _update_toggle_styles()
        _full_refresh()

    def _toggle_source():
        state['show_source'] = not state['show_source']
        _update_toggle_styles()
        _full_refresh()

    def _clear_log():
        log_area.clear()
        if buf:
            state['cursor'] = buf.cursor
        state['auto_scroll'] = True

    def _make_line_text(entry) -> tuple[str, str]:
        color = _LOG_LEVEL_COLORS.get(entry.level, 'var(--poser-text-card)')
        time_prefix = f'{entry.timestamp} ' if state['show_time'] else ''
        source_prefix = f'{entry.source}: ' if state['show_source'] else ''
        text = f'{time_prefix}{source_prefix}{entry.message}'
        return text, color

    def _append_entries(entries):
        with log_area:
            for entry in entries:
                if getattr(logging, entry.level) >= state['filter_level']:
                    text, color = _make_line_text(entry)
                    ui.label(text).classes('log-line w-full').style(
                        f'color: {color}; white-space: pre-wrap;'
                    )
        lines = log_area.default_slot.children
        for line in lines[:max(0, len(lines) - buf.maxlen)] if buf else []:
            log_area.remove(line)
        if state['auto_scroll']:
            _scroll_to_bottom()

    def _scroll_to_bottom():
        ui.run_javascript(f'panel.scrollToBottom({log_area.id})')

    def _full_refresh():
        log_area.clear()
        if not buf:
            return
        state['cursor'], all_entries = buf.get_entries_since(0)
        _append_entries(all_entries)
        state['auto_scroll'] = True
        _scroll_to_bottom()

    failed = {'v': False}

    def _poll_log():
        if not buf or not visible['v']:     # an open refreshes the whole drawer
            return
        try:
            new_cursor, entries = buf.get_entries_since(state['cursor'])
            if entries:
                state['cursor'] = new_cursor
                _append_entries(entries)
        except Exception:
            # Logged once, not every tick: the log line itself comes round through the buffer.
            if not failed['v']:
                failed['v'] = True
                logger.exception("Log drawer failed to show new entries")
            return
        failed['v'] = False

    ui.timer(LOG_INTERVAL, _poll_log)   # stopped by NiceGUI when the client is gone

    # The page's script (panel.js) tells the server when the user scrolls away from the bottom,
    # makes the handle drag the drawer's height, and leaves room at the page's foot as high as the drawer is.
    log_area.on('scroll', lambda: ui.run_javascript(f'panel.reportScroll({log_area.id})'))
    ui.on('log_scroll', lambda e: state.update({'auto_scroll': e.args.get('atBottom', True)}))
    ui.run_javascript(f'panel.dragHandle({drag_handle.id}, {drawer.id}); panel.drawerRoom({drawer.id})')

    visible = {'v': False}

    def _toggle():
        visible['v'] = not visible['v']
        drawer.set_visibility(visible['v'])
        if visible['v']:
            _full_refresh()

    toggle_holder.append(_toggle)

    return drawer, _toggle