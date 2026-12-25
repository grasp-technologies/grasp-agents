"""TeamMessage rendering: how inbound mail becomes a recipient's user turn."""

from __future__ import annotations

from grasp_agents.types.content import InputImage
from grasp_agents.types.message import TeamMessage


def test_peer_mail_is_fenced_with_sender_attribution() -> None:
    peer = TeamMessage.from_text(sender="researcher", to="lead", text="the facts")
    rendered = str(peer.to_chat_inputs()[0])
    assert rendered.startswith("<team_member_message from=researcher>")
    assert rendered.endswith("</team_member_message>")
    assert "the facts" in rendered


def test_reply_to_is_carried_in_the_fence() -> None:
    peer = TeamMessage.from_text(
        sender="writer", to="lead", text="draft", reply_to="m-1"
    )
    assert "<team_member_message from=writer reply_to=m-1>" in str(
        peer.to_chat_inputs()[0]
    )


def test_human_mail_renders_bare() -> None:
    # Human input reads as a plain user turn — no attribution fence.
    human = TeamMessage.from_text(sender="user", to="lead", text="hi team")
    assert human.to_chat_inputs() == ["hi team"]


def test_input_of_several_parts_reaches_every_recipient_whole() -> None:
    image = InputImage.from_url("https://example.com/plot.png")
    human = TeamMessage.from_input(
        sender="user", to=["lead", "writer"], chat_inputs=["what is", image]
    )
    singles = human.split_by_recipient()
    assert [single.recipient for single in singles] == ["lead", "writer"]
    assert [s.to_chat_inputs() for s in singles] == [["what is", image]] * 2


def test_human_mail_keeps_its_parts_in_order() -> None:
    image = InputImage.from_url("https://example.com/plot.png")
    human = TeamMessage.from_input(
        sender="user", to="lead", chat_inputs=["what is", image, "", "about?"]
    )
    assert human.to_chat_inputs() == ["what is", image, "about?"]
