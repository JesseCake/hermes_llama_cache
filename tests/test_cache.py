"""The decision before each request: continue, load, count or save. A fake llama-server."""

import pytest

from conftest import plugin

cache_mod = plugin("cache")
library = plugin("library")
llama = plugin("llama")


class FakeServer:
    def __init__(self):
        self.task, self.calls, self.files = 0, [], {}

    def identity(self):
        return "model|build|ctx"

    def slot(self, slot_id):
        return {"id": slot_id, "id_task": self.task, "is_processing": False}

    def restore(self, slot_id, filename):
        self.calls.append(("restore", filename))
        return {"n_restored": self.files[filename]}

    def prefill(self, slot_id, prompt):
        self.calls.append(("prefill", len(prompt)))
        return {}

    def save(self, slot_id, filename):
        self.calls.append(("save", filename))
        self.files[filename] = 42
        return {"n_saved": 42, "n_written": 1000}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    c = cache_mod.Cache(library.Library(tmp_path / "index.json"))
    fake = FakeServer()
    monkeypatch.setattr(c, "_server", lambda root: fake)
    monkeypatch.setattr(cache_mod, "render_start", lambda server, start, tools, options: ("START" + str(len(start)), 42))
    monkeypatch.setattr(c, "settings", lambda: library.Settings(save_after_seen=2))
    return c, fake


def req(*turns, slot=1):
    msgs = [{"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "<session_context>\nDate\n</session_context>"}]
    msgs += [{"role": r, "content": t} for r, t in turns]
    return {"messages": msgs, "tools": [{"type": "function", "function": {"name": "x"}}],
            "extra_body": {"id_slot": slot}}


def run(c, fake, request, session="s1"):
    out = c.prepare(request, base_url="http://llama:8080/v1", session_id=session)
    fake.task += 1  # the request runs on the slot
    c.after_request(session_id=session)
    return out


def test_new_starts_are_counted_then_saved_then_loaded(setup):
    c, fake = setup
    assert run(c, fake, req(("user", "hi"))) == "seen"
    assert run(c, fake, req(("user", "hello again")), "s2") == "saved"
    assert [k for k, _ in fake.calls] == ["prefill", "save"]
    assert run(c, fake, req(("user", "third")), "s3") == "restored"


def test_continuing_a_conversation_does_nothing(setup):
    c, fake = setup
    run(c, fake, req(("user", "hi")))
    assert run(c, fake, req(("user", "hi"), ("assistant", "hey"), ("user", "more"))) == "continue"


def test_someone_else_using_the_slot_means_load_again(setup):
    c, fake = setup
    run(c, fake, req(("user", "a")), "s1")
    run(c, fake, req(("user", "b")), "s2")             # saved
    run(c, fake, req(("user", "c")), "s3")             # loaded, conversation continues from here
    fake.task += 1                                      # a background job used the slot
    assert run(c, fake, req(("user", "c"), ("assistant", "d"), ("user", "e")), "s3") == "restored"


def test_unpinned_requests_are_left_alone(setup):
    c, fake = setup
    r = req(("user", "hi"))
    r["extra_body"] = {}
    assert c.prepare(r, base_url="http://llama:8080/v1", session_id="x") == ""


def test_a_failed_load_drops_the_snapshot(setup):
    c, fake = setup
    run(c, fake, req(("user", "a")), "s1")
    run(c, fake, req(("user", "b")), "s2")
    fake.files = {k: 7 for k in fake.files}             # wrong size on the server
    assert run(c, fake, req(("user", "c")), "s3") == ""
    assert c.library.snapshot()["servers"]["http://llama:8080"]["entries"] == {}


def test_server_without_slot_saving_turns_the_cache_off(setup, monkeypatch):
    c, fake = setup
    def refuse(slot_id, filename):
        raise llama.LlamaError("POST /slots: HTTP 501 not supported", 501)
    fake.save = refuse
    run(c, fake, req(("user", "a")), "s1")
    assert run(c, fake, req(("user", "b")), "s2") == ""
    assert run(c, fake, req(("user", "c")), "s3") == ""   # off now: not even counted
    assert c._off


def test_start_messages():
    msgs = req(("user", "hi"))["messages"]
    assert cache_mod.start_messages(msgs) == msgs[:2]
    assert cache_mod.start_messages([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]) == [{"role": "system", "content": "s"}]


@pytest.mark.parametrize("common, cut", [
    ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\n", "<|im_start|>system\nS<|im_end|>\n"),
    ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|><|start_header_id|>user",
     "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nS<|eot_id|>"),
    ("plain text with no markers", None),
])
def test_cut_before_header(common, cut):
    assert llama.cut_before_header(common) == cut


def test_reload_after_a_conversation_then_the_next_one_needs_nothing(setup):
    c, fake = setup
    r = lambda text: req(("user", text))
    c.prepare(r("a"), base_url="http://llama:8080/v1", session_id="s1", platform="voice"); fake.task += 1
    c.prepare(r("b"), base_url="http://llama:8080/v1", session_id="s2", platform="voice"); fake.task += 1  # saved
    c.after_request(session_id="s2")
    fake.calls.clear()
    assert c._reload(c._last_start["voice"], 0) == "reloaded"
    assert [k for k, _ in fake.calls] == ["restore"]
    c.after_request(session_id="s2")                 # a late hook must not undo the reload
    assert c.prepare(r("next"), base_url="http://llama:8080/v1", session_id="s3", platform="voice") == "preloaded"
    assert [k for k, _ in fake.calls] == ["restore"]  # nothing loaded again


def test_reloaded_slot_used_by_something_else_loads_again(setup):
    c, fake = setup
    r = lambda text: req(("user", text))
    c.prepare(r("a"), base_url="http://llama:8080/v1", session_id="s1", platform="voice"); fake.task += 1
    c.prepare(r("b"), base_url="http://llama:8080/v1", session_id="s2", platform="voice"); fake.task += 1
    c._reload(c._last_start["voice"], 0)
    fake.task += 1                                    # another job ran on the slot
    assert c.prepare(r("next"), base_url="http://llama:8080/v1", session_id="s3", platform="voice") == "restored"


def test_reload_never_mistakes_a_changed_start_for_a_continuation(setup, monkeypatch):
    c, fake = setup
    r = lambda text: req(("user", text))
    c.prepare(r("a"), base_url="http://llama:8080/v1", session_id="s1", platform="voice"); fake.task += 1
    c.prepare(r("b"), base_url="http://llama:8080/v1", session_id="s2", platform="voice"); fake.task += 1
    c._reload(c._last_start["voice"], 0)
    changed = req(("user", "next"))
    changed["messages"][1]["content"] = "<session_context>\nA new day\n</session_context>"
    monkeypatch.setattr(cache_mod, "render_start", lambda server, start, tools, options: ("NEW START", 50))
    assert c.prepare(changed, base_url="http://llama:8080/v1", session_id="s3", platform="voice") == "seen"


def test_nothing_to_reload_for_an_unknown_platform(setup):
    c, fake = setup
    assert c.reload_last_start("nowhere") is None
