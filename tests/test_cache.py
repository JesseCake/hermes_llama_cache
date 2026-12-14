"""The decision before each request: continue, trust llama-server, load, count or save. A fake server."""

import pytest

from conftest import plugin

cache_mod = plugin("cache")
library = plugin("library")
llama = plugin("llama")
URL = "http://llama:8080/v1"


class FakeServer:
    def __init__(self):
        self.task, self.calls, self.files = 0, [], {}
        self.setup = "model|build|65536|2|none|drafting"

    def identity(self):
        return self.setup

    def slot(self, slot_id):
        return {"id": slot_id, "id_task": self.task, "is_processing": False}

    def restore(self, slot_id, filename):
        self.calls.append("restore")
        return {"n_restored": self.files[filename]}

    def save(self, slot_id, filename):
        self.calls.append("save")
        self.files[filename] = 42
        return {"n_saved": 42, "n_written": 1000}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    c = cache_mod.Cache(library.Library(tmp_path / "index.json"))
    fake = FakeServer()
    monkeypatch.setattr(c, "_server", lambda root: fake)
    monkeypatch.setattr(cache_mod, "render_start", lambda server, start, tools, options: (str(start), 42))
    monkeypatch.setattr(c, "settings", lambda: library.Settings(checkpoint_calls=8))
    return c, fake


def req(*turns, day="Sunday"):
    msgs = [{"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "<session_context>\nskills\n</session_context>"},
            {"role": "user", "content": f"<session_date>\nConversation started: {day}\n</session_date>"}]
    msgs += [{"role": r, "content": t} for r, t in turns]
    return {"messages": msgs, "tools": [{"type": "function", "function": {"name": "x"}}],
            "extra_body": {"id_slot": 1}}


def run(c, fake, request, session, usage=None):
    out = c.prepare(request, base_url=URL, session_id=session, platform="voice")
    fake.task += 1  # the request runs on the slot
    c.after_request(session_id=session, usage=usage)
    return out


def saved(c, fake):
    """A first conversation: the start is new, read with the request, and saved straight after."""
    assert run(c, fake, req(("user", "a")), "s1") == "new"
    assert fake.calls == ["save"]
    fake.calls.clear()


def test_new_start_is_saved_after_its_first_request(setup):
    c, fake = setup
    assert run(c, fake, req(("user", "a")), "s1") == "new"
    assert fake.calls == ["save"]                     # no separate read: the request did that
    fake.task += 1                                    # something else used the slot
    assert run(c, fake, req(("user", "b")), "s2") == "restored"


def test_no_save_if_something_else_ran_before_the_save(setup, monkeypatch):
    c, fake = setup
    c.prepare(req(("user", "a")), base_url=URL, session_id="s1", platform="voice")
    fake.task += 2                                    # ours, then another job, before the hook runs
    real = fake.slot
    monkeypatch.setattr(fake, "slot", lambda i: {**real(i), "n_prompt_tokens": 999})
    c.after_request(session_id="s1", usage={"prompt_tokens": 50})
    assert "save" not in fake.calls


def test_waiting_for_a_second_sighting_is_still_possible(setup, monkeypatch):
    c, fake = setup
    monkeypatch.setattr(c, "settings", lambda: library.Settings(save_after_seen=2))
    assert run(c, fake, req(("user", "a")), "s1") == "seen"
    fake.task += 1                                    # something else used the slot in between
    assert run(c, fake, req(("user", "b")), "s2") == "new"


def test_the_slot_record_survives_a_restart(setup, tmp_path, monkeypatch):
    c, fake = setup
    saved(c, fake)
    fresh = cache_mod.Cache(c.library)                # same library on disk, nothing in memory
    monkeypatch.setattr(fresh, "_server", lambda root: fake)
    monkeypatch.setattr(fresh, "settings", lambda: library.Settings())
    assert fresh.prepare(req(("user", "next")), base_url=URL, session_id="s9", platform="voice") == "resumed"
    assert fake.calls == []


def test_short_conversations_on_their_own_slot_need_no_load(setup):
    c, fake = setup
    saved(c, fake)
    assert run(c, fake, req(("user", "c")), "s3") == "resumed"
    assert run(c, fake, req(("user", "d")), "s4") == "resumed"
    assert fake.calls == []  # nothing read from disk


def test_continuing_a_conversation_does_nothing(setup):
    c, fake = setup
    saved(c, fake)
    run(c, fake, req(("user", "c")), "s3")
    assert run(c, fake, req(("user", "c"), ("assistant", "hey"), ("user", "more")), "s3") == "continue"
    assert fake.calls == []


def test_someone_else_on_the_slot_means_load(setup):
    c, fake = setup
    saved(c, fake)
    fake.task += 1  # another agent or a background job
    assert run(c, fake, req(("user", "c")), "s3") == "restored"
    fake.task += 1  # ...and again, mid-conversation
    assert run(c, fake, req(("user", "c"), ("assistant", "d"), ("user", "e")), "s3") == "restored"


def test_after_enough_calls_the_checkpoint_isnt_trusted(setup):
    c, fake = setup
    saved(c, fake)
    turns = [("user", "q")]
    for i in range(8):
        run(c, fake, req(*turns), "long")
        turns += [("assistant", f"r{i}"), ("user", f"q{i}")]
    assert run(c, fake, req(("user", "new")), "s9") == "restored"
    assert run(c, fake, req(("user", "newer")), "s10") == "resumed"  # the load started the count again


def test_a_new_day_means_load(setup):
    c, fake = setup
    saved(c, fake)
    assert run(c, fake, req(("user", "c"), day="Monday"), "s3") == "restored"


def test_a_wrong_guess_is_noticed_and_corrected(setup):
    c, fake = setup
    saved(c, fake)
    assert run(c, fake, req(("user", "c")), "s3", usage={"cache_read_tokens": 0}) == "resumed"
    assert run(c, fake, req(("user", "d")), "s4") == "restored"


def test_reload_is_skipped_after_a_short_conversation(setup):
    c, fake = setup
    saved(c, fake)
    run(c, fake, req(("user", "c")), "s3")
    assert c._reload(c._last_start["voice"], 0) == "not needed"
    assert fake.calls == []


def test_reload_after_a_long_conversation_then_nothing_to_load(setup):
    c, fake = setup
    saved(c, fake)
    turns = [("user", "q")]
    for i in range(8):
        run(c, fake, req(*turns), "long")
        turns += [("assistant", f"r{i}"), ("user", f"q{i}")]
    assert c._reload(c._last_start["voice"], 0) == "reloaded"
    c.after_request(session_id="long")  # a late hook must not undo the reload
    assert run(c, fake, req(("user", "next")), "s9") == "preloaded"
    assert fake.calls == ["restore"]


def test_reloaded_start_never_mistaken_for_a_changed_one(setup, monkeypatch):
    c, fake = setup
    saved(c, fake)
    fake.task += 1
    c._reload(c._last_start["voice"], 0)
    changed = req(("user", "next"))
    changed["messages"][1]["content"] = "<session_context>\nnew skills\n</session_context>"
    assert run(c, fake, changed, "s3") == "new"


def test_unpinned_requests_are_left_alone(setup):
    c, fake = setup
    r = req(("user", "hi"))
    r["extra_body"] = {}
    assert c.prepare(r, base_url=URL, session_id="x") == ""


def test_a_failed_load_drops_the_snapshot(setup):
    c, fake = setup
    saved(c, fake)
    fake.files = {k: 7 for k in fake.files}  # wrong size on the server
    fake.task += 1
    assert run(c, fake, req(("user", "c")), "s3") == ""
    assert c.library.snapshot()["servers"]["http://llama:8080"]["entries"] == {}


def test_server_without_slot_saving_turns_the_cache_off(setup):
    c, fake = setup
    def refuse(slot_id, filename):
        raise llama.LlamaError("POST /slots: HTTP 501 not supported", 501)
    fake.save = refuse
    run(c, fake, req(("user", "a")), "s1")
    assert c._off
    assert run(c, fake, req(("user", "b")), "s2") == ""


def test_nothing_to_reload_for_an_unknown_platform(setup):
    c, fake = setup
    assert c.reload_last_start("nowhere") is None


def test_start_and_opening_messages():
    msgs = req(("user", "hi"))["messages"]
    assert cache_mod.start_messages(msgs) == msgs[:2]
    assert cache_mod.opening_messages(msgs) == msgs[:3]
    plain = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    assert cache_mod.start_messages(plain) == plain[:1] == cache_mod.opening_messages(plain)


@pytest.mark.parametrize("common, cut", [
    ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n", "<|im_start|>system\nS<|im_end|>\n"),
    ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|><|start_header_id|>user",
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|>"),
    ("plain text with no markers", None),
])
def test_cut_before_header(common, cut):
    assert llama.cut_before_header(common) == cut


def test_every_copy_of_the_plugin_shares_one_cache():
    import importlib.util, sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("copy_two.cache", root / "cache.py",
                                                  submodule_search_locations=None)
    sys.modules.setdefault("copy_two", type(sys)("copy_two")).__path__ = [str(root)]
    for dep in ("prefix", "llama", "library"):
        sys.modules[f"copy_two.{dep}"] = sys.modules[cache_mod.__name__.rsplit(".", 1)[0] + "." + dep]
    two = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(two)
    assert two.CACHE is cache_mod.CACHE


# ── parking a conversation when another agent takes its slot ──────────────────

LONG = {"prompt_tokens": 9000, "output_tokens": 200, "cache_read_tokens": 8000}


def turn(c, fake, platform, session, *turns, usage=None):
    out = c.prepare(req(*turns), base_url=URL, session_id=session, platform=platform)
    fake.task += 1
    c.after_request(session_id=session, usage=usage)
    return out


def test_long_conversation_is_saved_before_another_agent_and_comes_back(setup):
    c, fake = setup
    turn(c, fake, "desktop", "me", ("user", "research this"), usage=LONG)
    fake.calls.clear()
    turn(c, fake, "dean", "dean1", ("user", "hello"))
    assert fake.calls[0] == "save" and "hermes-llama-cache-park-0.bin" in fake.files
    fake.calls.clear()
    out = turn(c, fake, "desktop", "me", ("user", "research this"), ("assistant", "done"), ("user", "more"))
    assert out == "unparked" and fake.calls == ["restore"]
    assert c._parked == []  # used once; dean's conversation was short, so not saved


def test_short_conversation_is_not_saved(setup):
    c, fake = setup
    turn(c, fake, "desktop", "me", ("user", "hi"), usage={"prompt_tokens": 400, "output_tokens": 20})
    fake.calls.clear()
    turn(c, fake, "dean", "dean1", ("user", "hello"))
    assert not any("park" in f for f in fake.files)


def test_same_agent_starting_over_saves_nothing(setup):
    c, fake = setup
    turn(c, fake, "desktop", "me", ("user", "research this"), usage=LONG)
    fake.calls.clear()
    turn(c, fake, "desktop", "me-again", ("user", "new topic"))
    assert not any("park" in f for f in fake.files)


def test_two_long_conversations_take_turns(setup):
    c, fake = setup
    turn(c, fake, "desktop", "me", ("user", "mine"), usage=LONG)
    turn(c, fake, "dean", "dean1", ("user", "his"), usage=LONG)          # mine saved
    fake.calls.clear()
    out = turn(c, fake, "desktop", "me", ("user", "mine"), ("assistant", "a"), ("user", "b"), usage=LONG)
    assert out == "unparked"
    assert fake.calls == ["save", "restore"]                             # his saved, mine back
    assert {p["session"] for p in c._parked} == {"dean1"}
    fake.calls.clear()
    out = turn(c, fake, "dean", "dean1", ("user", "his"), ("assistant", "x"), ("user", "y"))
    assert out == "unparked" and fake.calls == ["save", "restore"]


def test_something_else_on_the_slot_first_means_nothing_to_save(setup):
    c, fake = setup
    turn(c, fake, "desktop", "me", ("user", "mine"), usage=LONG)
    fake.task += 1                                                        # a side job ran
    fake.calls.clear()
    turn(c, fake, "dean", "dean1", ("user", "his"))
    assert not any("park" in f for f in fake.files)


def test_parking_can_be_turned_off(setup, monkeypatch):
    c, fake = setup
    monkeypatch.setattr(c, "settings", lambda: library.Settings(save_after_seen=2, park_files=0))
    turn(c, fake, "desktop", "me", ("user", "mine"), usage=LONG)
    fake.calls.clear()
    turn(c, fake, "dean", "dean1", ("user", "his"))
    assert not any("park" in f for f in fake.files)



def test_a_busy_slot_after_the_first_request_saves_at_the_next_one(setup, monkeypatch):
    c, fake = setup
    real = fake.slot
    busy = {"on": True}
    monkeypatch.setattr(fake, "slot", lambda i: {**real(i), "is_processing": busy["on"]})
    c.prepare(req(("user", "a")), base_url=URL, session_id="s1", platform="voice")  # busy: left alone
    busy["on"] = False
    assert c.prepare(req(("user", "a")), base_url=URL, session_id="s1", platform="voice") == "new"
    fake.task += 1
    busy["on"] = True                                  # the next model call is already running
    c.after_request(session_id="s1", usage={"prompt_tokens": 50})
    assert "save" not in fake.calls
    busy["on"] = False
    out = c.prepare(req(("user", "a"), ("assistant", "tool call"), ("tool", "result")), base_url=URL,
                    session_id="s1", platform="voice")
    assert out == "continue" and fake.calls == ["save"]


def test_a_busy_slot_is_left_alone(setup, monkeypatch):
    c, fake = setup
    real = fake.slot
    monkeypatch.setattr(fake, "slot", lambda i: {**real(i), "is_processing": True})
    assert c.prepare(req(("user", "a")), base_url=URL, session_id="s1", platform="voice") == "busy"
    assert fake.calls == []



def test_a_resumed_start_the_library_lacks_is_saved(setup):
    c, fake = setup
    saved(c, fake)
    c.library.clear()                                  # e.g. its first save was skipped
    assert run(c, fake, req(("user", "c")), "s3") == "resumed"
    assert fake.calls == ["save"]



def test_a_changed_server_setup_clears_everything_saved_under_the_old_one(setup, caplog):
    c, fake = setup
    saved(c, fake)
    fake.task += 1                                     # something else used the slot
    fake.setup = "model|build|98304|2|none|no drafting"  # llama-server restarted with other settings
    with caplog.at_level("WARNING"):
        assert run(c, fake, req(("user", "b")), "s2") == "new"   # no load of an unusable file
    assert fake.calls == ["save"]
    assert "now runs a different setup" in caplog.text
    assert len(c.library.snapshot()["servers"]["http://llama:8080"]["entries"]) == 1


def test_the_same_setup_keeps_what_is_saved(setup):
    c, fake = setup
    saved(c, fake)
    fake.task += 1
    assert run(c, fake, req(("user", "b")), "s2") == "restored"
