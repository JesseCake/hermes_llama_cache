"""The volatile end of the system prompt moves to its own message; the system message and tools stay
byte-identical across sessions."""

import importlib
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
prefix = importlib.import_module(f"{PLUGIN.name}.prefix")

STABLE = "You are Supernova.\n\nYOU ARE IN VOICE MODE on a smart speaker."
VOLATILE = ("## Skills\nBefore replying, scan the skills below.\n\nActive Hermes profile: voice.\n\n"
            "Conversation started: Sunday, December 13, 2026")


def _request(user="Is Dean home yet?", extra=()):
    return {"messages": [{"role": "system", "content": STABLE + "\n\n" + VOLATILE},
                         {"role": "user", "content": user}, *extra],
            "tools": [{"type": "function", "function": {"name": "web_search"}},
                      {"type": "function", "function": {"name": "end_conversation"}}]}


def test_volatile_tail_becomes_its_own_message():
    out = prefix.stabilize_prefix(_request())["request"]
    msgs = out["messages"]
    assert msgs[0] == {"role": "system", "content": STABLE}
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"] == f"<session_context>\n{VOLATILE}\n</session_context>"
    assert msgs[2] == {"role": "user", "content": "Is Dean home yet?"}  # what was said, untouched


def test_prefix_identical_across_sessions():
    a = prefix.stabilize_prefix(_request("Is Dean home yet?"))["request"]
    b = prefix.stabilize_prefix(_request("When's the next train?"))["request"]
    assert a["messages"][:2] == b["messages"][:2]
    assert a["tools"] == b["tools"]


def test_tools_sorted_by_name():
    out = prefix.stabilize_prefix(_request())["request"]
    assert [t["function"]["name"] for t in out["tools"]] == ["end_conversation", "web_search"]


def test_later_turns_keep_the_block_in_place():
    extra = ({"role": "assistant", "content": "Not yet."}, {"role": "user", "content": "Okay thanks."})
    msgs = prefix.stabilize_prefix(_request(extra=extra))["request"]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "user", "assistant", "user"]
    assert msgs[1]["content"].startswith("<session_context>")
    assert sum(1 for m in msgs if "<session_context>" in str(m["content"])) == 1


def test_nothing_volatile_leaves_messages_alone():
    req = {"messages": [{"role": "system", "content": STABLE}, {"role": "user", "content": "Hi"}]}
    assert prefix.stabilize_prefix(req)["request"]["messages"] == req["messages"]


def test_no_user_message_keeps_the_whole_system_prompt():
    req = {"messages": [{"role": "system", "content": STABLE + "\n\n" + VOLATILE}]}
    assert prefix.stabilize_prefix(req)["request"]["messages"] == req["messages"]


def test_not_a_chat_request():
    assert prefix.stabilize_prefix(None) is None
    assert prefix.stabilize_prefix({"messages": []}) is None
