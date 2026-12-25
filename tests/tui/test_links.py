"""Clicking a link in the TUI opens it: in the browser, or through a host callback."""

from __future__ import annotations

import pytest

pytest.importorskip("textual")

from textual.events import MouseMove
from textual.pilot import Pilot

from grasp_agents.types.content import OutputMessageText
from grasp_agents.types.events import OutputMessageItemEvent
from grasp_agents.types.items import OutputMessageItem
from grasp_agents.ui.app import FoldableStatic, GraspAgentsApp, SelectableStatic

_WEB_LINK = "https://example.com/page"
_APP_LINK = "notes:42"


async def _message(text: str):
    yield OutputMessageItemEvent(
        data=OutputMessageItem(
            content=[OutputMessageText(text=text)], status="completed"
        ),
        source="guide",
    )


class _App(GraspAgentsApp):
    """Records what it is asked to open instead of starting a browser."""

    def __init__(self, text: str, **kwargs) -> None:
        super().__init__(_message(text), **kwargs)
        self.opened: list[str] = []
        self.notices: list[str] = []

    def open_url(self, url: str, *, new_tab: bool = True) -> None:
        del new_tab
        self.opened.append(url)

    def notify(self, message: str, **kwargs) -> None:
        del kwargs
        self.notices.append(message)


async def _find(pilot: Pilot[None], text: str) -> tuple[SelectableStatic, int, int]:
    """The widget that shows ``text``, and where in it the text starts."""
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()
    for widget in pilot.app.query(SelectableStatic):
        for y in range(widget.size.height):
            x = widget.render_line(y).text.find(text)
            if x >= 0:
                return widget, x, y
    raise AssertionError(f"{text!r} is not on screen")


async def _click(pilot: Pilot[None], text: str) -> None:
    widget, x, y = await _find(pilot, text)
    await pilot.click(widget, offset=(x + 1, y))
    await pilot.app.workers.wait_for_complete()
    await pilot.pause()


@pytest.mark.asyncio
async def test_a_click_opens_a_web_link_in_the_browser() -> None:
    app = _App(f"Read [the page]({_WEB_LINK}) first.")
    async with app.run_test() as pilot:
        await _click(pilot, "the page")
        assert app.opened == [_WEB_LINK]

        await _click(pilot, "first")
        assert app.opened == [_WEB_LINK]


@pytest.mark.asyncio
async def test_other_links_are_not_opened_without_a_callback() -> None:
    app = _App(f"See [the note]({_APP_LINK}).")
    async with app.run_test() as pilot:
        await _click(pilot, "the note")
        assert app.opened == []
        assert app.notices == [f"Can't open {_APP_LINK}"]


@pytest.mark.asyncio
async def test_the_callback_gets_every_link() -> None:
    links: list[str] = []

    async def open_link(url: str) -> None:
        links.append(url)

    app = _App(
        f"See [the note]({_APP_LINK}) and [the page]({_WEB_LINK}).",
        on_open_link=open_link,
    )
    async with app.run_test() as pilot:
        await _click(pilot, "the note")
        await _click(pilot, "the page")
        assert links == [_APP_LINK, _WEB_LINK]
        assert app.opened == []


@pytest.mark.asyncio
async def test_a_failing_callback_is_reported() -> None:
    async def open_link(url: str) -> None:
        raise RuntimeError("the note is gone")

    app = _App(f"See [the note]({_APP_LINK}).", on_open_link=open_link)
    async with app.run_test() as pilot:
        await _click(pilot, "the note")
        assert app.notices == [f"Can't open {_APP_LINK}: the note is gone"]


@pytest.mark.asyncio
async def test_selecting_over_a_link_does_not_open_it() -> None:
    app = _App(f"Read [the whole page]({_WEB_LINK}) first.")
    async with app.run_test() as pilot:
        widget, x, y = await _find(pilot, "the whole page")
        await pilot.mouse_down(widget, offset=(x, y))
        await pilot._post_mouse_events([MouseMove], widget, offset=(x + 6, y), button=1)
        await pilot.mouse_up(widget, offset=(x + 6, y))
        await pilot.pause()
        assert app.opened == []


@pytest.mark.asyncio
async def test_a_link_shows_its_address_on_hover() -> None:
    app = _App(f"Read [the page]({_WEB_LINK}) first.")
    async with app.run_test() as pilot:
        widget, x, y = await _find(pilot, "the page")
        await pilot.hover(widget, offset=(x + 1, y))
        assert widget.tooltip == _WEB_LINK

        await pilot.hover(widget, offset=(0, y))
        assert widget.tooltip is None


@pytest.mark.asyncio
async def test_a_link_in_a_folded_result_opens_without_unfolding_it() -> None:
    from rich.text import Text

    app = _App("Done.")
    async with app.run_test() as pilot:
        await app.workers.wait_for_complete()
        pane = app._ga_panes["guide"]
        folded = Text.assemble("short ", ("source", f"link {_WEB_LINK}"))
        await pane.mount(FoldableStatic(folded, Text("the whole result")))

        await _click(pilot, "source")
        assert app.opened == [_WEB_LINK]

        await _click(pilot, "short")
        await _find(pilot, "the whole result")
