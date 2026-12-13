"""Before each request: continue the slot, load the saved start, or save a new one.

Runs as ``llm_request`` middleware for every main-agent request of the profiles it's enabled in,
after the prompt start has been made byte-stable (prefix.py). Only requests pinned to a slot
(``id_slot`` in the provider's ``extra_body``) on a llama-server are touched.

- The request continues the conversation the slot last ran for this agent (same messages, more on
  the end, and nothing else has used the slot since): nothing to do, llama-server resumes itself.
- Otherwise (a new conversation, or another agent or background job used the slot), the request's
  start (system prompt, tools, and the context block prefix.py moved out of it) is fingerprinted.
  If the library has it, its snapshot is loaded into the slot first: the request then processes only
  its conversation, not the whole start again.
- A start the library doesn't have is counted; on its ``save_after_seen``-th sighting it's processed
  alone and saved, then the request continues from it (no extra processing: the start had to be
  processed for this request anyway).

Every failure leaves the request untouched: the cache can only make things faster.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Optional

from .library import Library, Settings
from .llama import LlamaError, Server, render_start, server_root
from .prefix import CONTEXT_OPEN, _profile, stabilize_prefix

logger = logging.getLogger(__name__)

_TEMPLATE_OPTIONS = ("chat_template_kwargs", "reasoning_effort")
_STARTS_KEPT = 32


def _h(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def start_messages(messages: list) -> list:
    """The messages every conversation of this agent starts with: the leading system (or developer)
    messages, and the context block prefix.py moved out of the system prompt."""
    out = []
    for m in messages:
        if not isinstance(m, dict):
            break
        role, content = m.get("role"), m.get("content")
        if role in ("system", "developer"):
            out.append(m)
            continue
        if role == "user" and isinstance(content, str) and content.startswith(CONTEXT_OPEN):
            out.append(m)
        break
    return out


PARK_KEEP_S = 6 * 3600  # a conversation parked longer than this is assumed finished


def opening_messages(messages: list) -> list:
    """Everything before the conversation's first real message: the start plus the date message. Where
    a new conversation parts from the last one, so where llama-server needs a checkpoint to resume."""
    from .prefix import DATE_OPEN
    out = list(start_messages(messages))
    for m in messages[len(out):]:
        if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content") or "").startswith(DATE_OPEN):
            out.append(m)
            continue
        break
    return out


def slot_of(request: dict) -> Optional[int]:
    for src in (request.get("extra_body") or {}, request):
        value = src.get("id_slot") if isinstance(src, dict) else None
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def template_options(request: dict) -> dict:
    out = {}
    for src in (request, request.get("extra_body") or {}):
        for key in _TEMPLATE_OPTIONS:
            if isinstance(src, dict) and key in src:
                out[key] = src[key]
    return out


class Cache:
    def __init__(self, library: Optional[Library] = None):
        self.library = library or Library()
        self._servers: dict[str, Server] = {}
        self._off: dict[str, str] = {}                 # server root -> why the cache is off for it
        self._slots: dict[tuple, dict] = {}            # (root, slot) -> {"sig": [...], "task": id}
        self._pending: dict[str, tuple] = {}           # session id -> (root, slot, sig)
        self._starts: "OrderedDict[str, tuple]" = OrderedDict()  # request start hash -> (key, text, tokens)
        self._locks: dict[tuple, threading.Lock] = {}
        self._guard = threading.Lock()
        self._settings: dict[str, tuple] = {}
        self._last_start: dict[str, tuple] = {}        # platform -> (root, slot, key) of its last start
        self._session_platform: dict[str, str] = {}    # session id -> platform
        self._parked: list[dict] = []                  # conversations saved when another agent took their slot

    # ── hooks ────────────────────────────────────────────────────────────────

    def on_request(self, request: Optional[dict] = None, platform: str = "", base_url: str = "",
                   session_id: str = "", **_: Any) -> Optional[dict]:
        result = stabilize_prefix(request, platform=platform)
        req = result["request"] if result else request
        if isinstance(req, dict):
            try:
                self.prepare(req, base_url=base_url, session_id=session_id, platform=platform)
            except Exception:
                logger.warning("llama-cache: skipped for this request", exc_info=True)
        return result

    def after_request(self, session_id: str = "", usage: Optional[dict] = None, **_: Any) -> None:
        """Note the slot's job number after our request, and check a trusted checkpoint really held."""
        pending = self._pending.pop(session_id or "", None)
        if not pending:
            return
        root, slot = pending["root"], pending["slot"]
        rec = self._slots.get((root, slot))
        if rec is None or rec.get("start") or rec.get("pending") is not pending:
            return  # reloaded or taken over since: that record wins
        try:
            info = self._server(root).slot(slot)
        except LlamaError:
            info = None
        rec["task"] = (info or {}).get("id_task")
        rec.pop("pending", None)
        if usage:
            total = (usage.get("prompt_tokens") or 0) + (usage.get("output_tokens") or 0)
            if total:
                rec["tokens"] = total
        if pending.get("save") and info is not None:
            self._save_after(root, slot, rec, info, usage or {}, *pending["save"])
        self.library.set_slot_record(root, slot, rec)
        cached = (usage or {}).get("cache_read_tokens")
        if pending.get("trusted") and isinstance(cached, int) and cached < 0.9 * pending["start_tokens"]:
            rec["distrust"] = True
            logger.info("llama-cache: llama-server no longer had this start in slot %d (reused %d of %d "
                        "tokens); the next conversation loads it from the library", slot, cached,
                        pending["start_tokens"])

    # ── the decision ─────────────────────────────────────────────────────────

    def prepare(self, request: dict, base_url: str = "", session_id: str = "", platform: str = "") -> str:
        """What was done before *request*: "", "continue", "preloaded", "resumed", "restored", "saved"
        or "seen"."""
        settings = self.settings()
        slot = slot_of(request)
        messages = request.get("messages")
        root = server_root(base_url)
        if not settings.enabled or slot is None or not root or root in self._off or not isinstance(messages, list):
            return ""
        sig = [_h(m) for m in messages]
        with self._lock(root, slot):
            server = self._server(root)
            try:
                info = server.slot(slot)
            except LlamaError as exc:
                return self._turn_off(root, f"no llama-server slots endpoint ({exc})") if exc.status else ""
            if info is None or info.get("is_processing"):
                return ""
            rec = self._slots.get((root, slot))
            if rec is None:
                rec = self.library.slot_record(root, slot)  # after a restart: what was there before
                if rec is not None:
                    self._slots[(root, slot)] = rec
            ours = bool(rec) and rec.get("task") is not None and rec["task"] == info.get("id_task")
            if (ours and not rec.get("start") and rec.get("sig")
                    and sig[:len(rec["sig"])] == rec["sig"]):
                return self._ran(root, slot, session_id, sig, rec["anchor"], rec["calls"], "continue",
                                 keep=rec)
            owner = "/".join(x for x in (_profile(), platform) if x) or "agent"
            parked = self._find_parked(root, slot, session_id, sig)
            if ours and rec.get("owner") and rec["owner"] != owner and not rec.get("start"):
                self._park(server, root, slot, rec, settings, keep=parked)
            if parked:
                done = self._unpark(server, root, slot, parked)
                if done:
                    rec = dict(parked["rec"])
                    return self._ran(root, slot, session_id, sig, rec["anchor"], rec["calls"], done,
                                     keep=rec, owner=owner)
            start = start_messages(messages)
            if not start:
                return ""
            key, text, tokens = self._start(server, start, request)
            anchor = _h(opening_messages(messages))
            if platform:
                self._last_start[platform] = (root, slot, key)
                self._session_platform[session_id or ""] = platform
            if ours and rec.get("start") == key:
                return self._ran(root, slot, session_id, sig, anchor, 0, "preloaded", owner=owner,
                                 start_tokens=tokens, key=key)
            if (ours and not rec.get("start") and not rec.get("distrust") and rec.get("anchor") == anchor
                    and rec["calls"] < settings.checkpoint_calls):
                # Same opening, short conversations since, nothing else on the slot: llama-server's own
                # checkpoint at the end of the opening is still there. No load needed.
                return self._ran(root, slot, session_id, sig, anchor, rec["calls"], "resumed",
                                 trusted=tokens, owner=owner, start_tokens=tokens, key=key)
            entry = self.library.lookup(root, key)
            save = None
            if entry:
                done = self._restore(server, root, slot, key, entry, settings)
            elif not self.library.note_seen(root, key, settings):
                done = "seen"
            else:
                # Not saved yet: llama-server reads it for this request anyway, and checkpoints the
                # message boundaries as it goes. Save the slot straight after.
                done, save = "new", (key, owner)
            # After a load or save the count starts again; otherwise this is the slot's first known use.
            return self._ran(root, slot, session_id, sig, anchor, 0, done or "", owner=owner,
                             start_tokens=tokens, key=key, save=save)

    def _ran(self, root: str, slot: int, session_id: str, sig: list, anchor: str, calls: int, done: str,
             keep: Optional[dict] = None, trusted: int = 0, owner: str = "", start_tokens: int = 0,
             key: str = "", save: Optional[tuple] = None) -> str:
        """Record that our request is about to run on the slot."""
        rec = keep if keep is not None else {}
        rec.update({"sig": sig, "anchor": anchor, "calls": calls + 1, "start": None,
                    "session": session_id or ""})
        if owner:
            rec["owner"] = owner
        if start_tokens:
            rec["start_tokens"] = start_tokens
        if key:
            rec["key"] = key
        if keep is None:
            rec["task"] = None
            rec.pop("tokens", None)
        pending = {"root": root, "slot": slot, "trusted": bool(trusted), "start_tokens": trusted, "save": save}
        rec["pending"] = pending
        self._slots[(root, slot)] = rec
        self._pending[session_id or ""] = pending
        return done

    # ── parking a conversation when another agent takes its slot ─────────────

    def _find_parked(self, root: str, slot: int, session_id: str, sig: list) -> Optional[dict]:
        now = time.time()
        self._parked = [p for p in self._parked if now - p["at"] < PARK_KEEP_S]
        for p in self._parked:
            psig = p["rec"]["sig"]
            if (p["root"] == root and p["slot"] == slot and p["session"] == (session_id or "")
                    and sig[:len(psig)] == psig):
                return p
        return None

    def _park(self, server: Server, root: str, slot: int, rec: dict, settings: Settings,
              keep: Optional[dict] = None) -> None:
        """Another agent is about to use this slot: save the conversation in it first, if it's long
        enough that reading it again would hurt. One of a few reused files; never the one *keep*
        (about to be loaded) is in."""
        said = (rec.get("tokens") or 0) - (rec.get("start_tokens") or 0)
        if settings.park_files <= 0 or said < settings.park_min_tokens:
            return
        names = [f"{self.library.prefix}park-{i}.bin" for i in range(settings.park_files)]
        used = {p["file"]: p for p in self._parked if p["root"] == root}
        free = [n for n in names if n not in used]
        if not free:
            choices = sorted((p for p in used.values() if p is not keep), key=lambda p: p["at"])
            if not choices:
                return
            free = [choices[0]["file"]]
        file = free[0]
        t = time.monotonic()
        try:
            out = server.save(slot, file)
        except LlamaError as exc:
            logger.warning("llama-cache: couldn't save the conversation in slot %d (%s)", slot, exc)
            return
        self._parked = [p for p in self._parked if not (p["root"] == root and p["file"] == file)
                        and p["session"] != rec.get("session")]
        self._parked.append({"root": root, "slot": slot, "file": file, "session": rec.get("session", ""),
                             "rec": {k: v for k, v in rec.items() if k not in ("pending", "task")},
                             "tokens": out.get("n_saved"), "at": time.time()})
        logger.info("llama-cache: another agent needs slot %d; saved %s's conversation (%s tokens) as %s "
                    "in %.2f s", slot, rec.get("owner"), out.get("n_saved"), file, time.monotonic() - t)

    def _unpark(self, server: Server, root: str, slot: int, parked: dict) -> str:
        self._parked.remove(parked)
        t = time.monotonic()
        try:
            out = server.restore(slot, parked["file"])
        except LlamaError as exc:
            logger.warning("llama-cache: couldn't load the saved conversation %s (%s)", parked["file"], exc)
            return ""
        if parked.get("tokens") and out.get("n_restored") != parked["tokens"]:
            return ""
        logger.info("llama-cache: loaded %s's conversation back into slot %d (%s tokens) in %.2f s",
                    parked["rec"].get("owner"), slot, out.get("n_restored"), time.monotonic() - t)
        return "unparked"

    def _restore(self, server: Server, root: str, slot: int, key: str, entry: dict, settings: Settings) -> str:
        t = time.monotonic()
        try:
            out = server.restore(slot, entry["file"])
        except LlamaError as exc:
            logger.warning("llama-cache: couldn't load %s (%s); dropping it from the library", entry["file"], exc)
            self.library.forget(root, key)
            return ""
        if out.get("n_restored") != entry.get("tokens"):
            logger.warning("llama-cache: %s held %s tokens, expected %s; dropping it", entry["file"],
                           out.get("n_restored"), entry.get("tokens"))
            self.library.forget(root, key)
            return ""
        self.library.used(root, key, settings)
        logger.info("llama-cache: loaded the saved start of %s (%d tokens) into slot %d in %.2f s",
                    entry.get("label"), entry["tokens"], slot, time.monotonic() - t)
        return "restored"

    def _save_after(self, root: str, slot: int, rec: dict, info: dict, usage: dict, key: str, label: str) -> None:
        """Save the slot right after the first request with a new start. Skipped if anything else has
        run there since (the slot's last prompt isn't ours) or the start got saved meanwhile."""
        prompt, theirs = usage.get("prompt_tokens"), info.get("n_prompt_tokens")
        # /slots counts a few more prompt tokens than the reply's usage (29 against 26): a different
        # job on the slot shows up as a different size altogether.
        if info.get("is_processing") or (prompt and theirs is not None and abs(theirs - prompt) > 16):
            return
        settings = self.settings()
        with self._lock(root, slot):
            if self.library.lookup(root, key):
                return
            server = self._server(root)
            file, evicts = self.library.choose_file(root, settings)
            t = time.monotonic()
            try:
                if server.slot(slot).get("id_task") != rec.get("task"):
                    return
                out = server.save(slot, file)
            except LlamaError as exc:
                if exc.status:
                    self._turn_off(root, f"llama-server won't save slots ({exc}); start it with "
                                         "--slot-save-path DIR")
                return
            evicted = self.library.lookup(root, evicts) if evicts else None
            self.library.add(root, key, file, tokens=int(out.get("n_saved") or 0),
                             size=int(out.get("n_written") or 0), label=label)
            logger.info("llama-cache: saved the start of %s (with its first exchange, %s tokens, %.0f MB) as %s "
                        "in %.1f s%s", label, out.get("n_saved"), (out.get("n_written") or 0) / 1e6, file,
                        time.monotonic() - t, f", replacing {evicted.get('label')}" if evicted else "")

    # ── reloading after a conversation ───────────────────────────────────────

    def reload_last_start(self, platform: str, delay_s: float = 1.5, wait: bool = False) -> Optional[threading.Thread]:
        """Load the saved start this platform's agent used last back into its slot, in the background.

        Called when a conversation ends (the speakers call it on hang-up). The next conversation then
        continues straight from the slot: no load, nothing reprocessed. Skipped when the slot is busy or
        the start isn't saved; if anything uses the slot before the next conversation, that one simply
        loads the start itself."""
        target = self._last_start.get(platform or "")
        if not target:
            return None
        thread = threading.Thread(target=self._reload, args=(target, delay_s), daemon=True,
                                  name=f"llama-cache-reload-{platform}")
        thread.start()
        if wait:
            thread.join()
        return thread

    def on_session_end(self, session_id: str = "", **_: Any) -> None:
        platform = self._session_platform.pop(session_id or "", "")
        if platform:
            self.reload_last_start(platform)

    def _reload(self, target: tuple, delay_s: float) -> str:
        root, slot, key = target
        if delay_s > 0:
            time.sleep(delay_s)  # let the conversation's last request settle
        if root in self._off:
            return ""
        entry = self.library.lookup(root, key)
        if not entry:
            return ""
        with self._lock(root, slot):
            server = self._server(root)
            try:
                info = server.slot(slot)
                if info is None or info.get("is_processing"):
                    return ""
                rec = self._slots.get((root, slot)) or {}
                if (rec.get("task") is not None and rec["task"] == info.get("id_task") and not rec.get("start")
                        and not rec.get("distrust") and rec.get("calls", 99) < self.settings().checkpoint_calls):
                    logger.debug("llama-cache: no reload needed for slot %d: llama-server's own checkpoint "
                                 "still covers the next conversation", slot)
                    return "not needed"
                t = time.monotonic()
                out = server.restore(slot, entry["file"])
                if out.get("n_restored") != entry.get("tokens"):
                    self.library.forget(root, key)
                    return ""
                info = server.slot(slot)
            except LlamaError as exc:
                logger.warning("llama-cache: couldn't reload %s (%s)", entry["file"], exc)
                return ""
            self._slots[(root, slot)] = {"sig": [], "task": (info or {}).get("id_task"), "start": key,
                                         "anchor": None, "calls": 0, "key": key}
            self.library.set_slot_record(root, slot, self._slots[(root, slot)])
            self.library.used(root, key, self.settings())
            logger.info("llama-cache: reloaded the start of %s (%d tokens) into slot %d in %.2f s, ready "
                        "for the next conversation", entry.get("label"), entry["tokens"], slot,
                        time.monotonic() - t)
            return "reloaded"

    # ── helpers ──────────────────────────────────────────────────────────────

    def _start(self, server: Server, start: list, request: dict) -> tuple[str, str, int]:
        options = template_options(request)
        tools = request.get("tools")
        identity = server.identity()
        src = _h([identity, start, tools, options])
        hit = self._starts.get(src)
        if hit:
            self._starts.move_to_end(src)
            return hit
        text, tokens = render_start(server, start, tools, options)
        hit = (_h([identity, text]), text, tokens)
        self._starts[src] = hit
        while len(self._starts) > _STARTS_KEPT:
            self._starts.popitem(last=False)
        return hit

    def _server(self, root: str) -> Server:
        with self._guard:
            return self._servers.setdefault(root, Server(root))

    def _lock(self, root: str, slot: int) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault((root, slot), threading.Lock())

    def _turn_off(self, root: str, why: str) -> str:
        if root not in self._off:
            logger.warning("llama-cache: off for %s: %s", root, why)
        self._off[root] = why
        return ""

    def settings(self) -> Settings:
        """This profile's ``llama_cache`` settings (re-read at most every 30 s)."""
        home = _profile()
        cached = self._settings.get(home)
        if cached and time.monotonic() - cached[1] < 30:
            return cached[0]
        try:
            from hermes_cli.config import read_raw_config_readonly
            settings = Settings.from_config(read_raw_config_readonly().get("llama_cache"))
        except Exception:
            settings = Settings()
        self._settings[home] = (settings, time.monotonic())
        return settings


def _shared_cache() -> "Cache":
    """One cache for the whole process. Hermes imports a plugin once per profile that enables it
    (``hermes_plugins.llama_cache``, ``hermes_plugins.llama_cache__home_<id>``, ...); every copy uses
    the first one's cache, so all agents share one set of notes and one lock per slot."""
    import sys
    import types

    holder = sys.modules.setdefault(_SHARED, types.ModuleType(_SHARED))
    return holder.__dict__.setdefault("CACHE", Cache())  # setdefault: atomic, the first copy wins


_SHARED = "_hermes_llama_cache_shared"
CACHE = _shared_cache()


def reload_last_start(platform: str) -> bool:
    """For other plugins: when a conversation on *platform* has ended, load its agent's start back
    into the slot, ready for the next one. True if a reload was started."""
    return CACHE.reload_last_start(platform) is not None
