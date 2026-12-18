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
    context = VOLATILE.replace("\n\nConversation started: Sunday, December 13, 2026", "")
    assert msgs[1]["content"] == f"<session_context>\n{context}\n</session_context>"
    assert msgs[2]["content"] == "<session_date>\nConversation started: Sunday, December 13, 2026\n</session_date>"
    assert msgs[3] == {"role": "user", "content": "Is Dean home yet?"}  # what was said, untouched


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
    assert [m["role"] for m in msgs] == ["system", "user", "user", "user", "assistant", "user"]
    assert msgs[1]["content"].startswith("<session_context>")
    assert msgs[2]["content"].startswith("<session_date>")
    assert sum(1 for m in msgs if "<session_context>" in str(m["content"])) == 1
    assert sum(1 for m in msgs if "<session_date>" in str(m["content"])) == 1


def test_nothing_volatile_leaves_messages_alone():
    req = {"messages": [{"role": "system", "content": STABLE}, {"role": "user", "content": "Hi"}]}
    assert prefix.stabilize_prefix(req)["request"]["messages"] == req["messages"]


def test_no_user_message_keeps_the_whole_system_prompt():
    req = {"messages": [{"role": "system", "content": STABLE + "\n\n" + VOLATILE}]}
    assert prefix.stabilize_prefix(req)["request"]["messages"] == req["messages"]


def test_not_a_chat_request():
    assert prefix.stabilize_prefix(None) is None
    assert prefix.stabilize_prefix({"messages": []}) is None


def test_a_new_day_leaves_the_start_unchanged():
    today = prefix.stabilize_prefix(_request())["request"]["messages"]
    tomorrow_req = _request()
    tomorrow_req["messages"][0]["content"] = tomorrow_req["messages"][0]["content"].replace(
        "Sunday, December 13, 2026", "Monday, December 14, 2026 (AEDT, UTC+11:00)")
    tomorrow = prefix.stabilize_prefix(tomorrow_req)["request"]["messages"]
    assert today[:2] == tomorrow[:2]                      # system prompt and context: the saved start
    assert "Monday, December 14" in tomorrow[2]["content"]


def test_long_session_rebuild_date_moves_too():
    system = STABLE + "\n\nConversation started: Friday, December 11, 2026\nToday's date (as of the last context rebuild): Sunday, December 13, 2026 — trust this.\nModel: qwen"
    out = prefix.stabilize_prefix({"messages": [{"role": "system", "content": system},
                                                 {"role": "user", "content": "hi"}]})["request"]["messages"]
    assert out[1]["content"] == "<session_context>\nModel: qwen\n</session_context>"
    assert "Friday" in out[2]["content"] and "as of the last context rebuild" in out[2]["content"]


def test_drop_date_leaves_the_date_out():
    out = prefix.stabilize_prefix(_request(), drop_date=True)["request"]["messages"]
    assert [m["role"] for m in out] == ["system", "user", "user"]
    assert out[1]["content"].startswith("<session_context>") and "Conversation started" not in out[1]["content"]
    assert out[2]["content"] == "Is Dean home yet?"
