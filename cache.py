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

    def after_request(self, session_id: str = "", **_: Any) -> None:
        """Remember what the slot holds now, so the next request can tell if it continues it."""
        pending = self._pending.pop(session_id or "", None)
        if not pending:
            return
        root, slot, sig = pending
        try:
            info = self._server(root).slot(slot)
        except LlamaError:
            return
        if info is not None and not (self._slots.get((root, slot)) or {}).get("start"):
            self._slots[(root, slot)] = {"sig": sig, "task": info.get("id_task")}

    # ── the decision ─────────────────────────────────────────────────────────

    def prepare(self, request: dict, base_url: str = "", session_id: str = "", platform: str = "") -> str:
        """What was done before *request*: "", "continue", "restored", "saved" or "seen"."""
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
            self._pending[session_id or ""] = (root, slot, sig)
            last = self._slots.get((root, slot))
            if (last and not last.get("start") and last["task"] == info.get("id_task")
                    and sig[:len(last["sig"])] == last["sig"]):
                return "continue"
            start = start_messages(messages)
            if not start:
                return ""
            key, text, tokens = self._start(server, start, request)
            if platform:
                self._last_start[platform] = (root, slot, key)
                self._session_platform[session_id or ""] = platform
            if last and last.get("start") == key and last["task"] == info.get("id_task"):
                self._slots.pop((root, slot), None)
                return "preloaded"
            self._slots.pop((root, slot), None)
            entry = self.library.lookup(root, key)
            label = "/".join(x for x in (_profile(), platform) if x) or "agent"
            if entry:
                return self._restore(server, root, slot, key, entry, settings)
            if not self.library.note_seen(root, key, settings):
                return "seen"
            return self._save(server, root, slot, key, text, tokens, label, settings)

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

    def _save(self, server: Server, root: str, slot: int, key: str, text: str, tokens: int, label: str,
              settings: Settings) -> str:
        file, evicts = self.library.choose_file(root, settings)
        t = time.monotonic()
        try:
            server.prefill(slot, text)
            out = server.save(slot, file)
        except LlamaError as exc:
            if exc.status:
                return self._turn_off(root, f"llama-server won't save slots ({exc}); start it with "
                                            "--slot-save-path DIR")
            return ""
        evicted = self.library.lookup(root, evicts) if evicts else None
        self.library.add(root, key, file, tokens=int(out.get("n_saved") or tokens),
                         size=int(out.get("n_written") or 0), label=label)
        logger.info("llama-cache: saved the start of %s (%d tokens, %.0f MB) as %s in %.1f s%s", label,
                    tokens, (out.get("n_written") or 0) / 1e6, file, time.monotonic() - t,
                    f", replacing {evicted.get('label')}" if evicted else "")
        return "saved"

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
                t = time.monotonic()
                out = server.restore(slot, entry["file"])
                if out.get("n_restored") != entry.get("tokens"):
                    self.library.forget(root, key)
                    return ""
                info = server.slot(slot)
            except LlamaError as exc:
                logger.warning("llama-cache: couldn't reload %s (%s)", entry["file"], exc)
                return ""
            self._slots[(root, slot)] = {"sig": [], "task": (info or {}).get("id_task"), "start": key}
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


CACHE = Cache()


def reload_last_start(platform: str) -> bool:
    """For other plugins: when a conversation on *platform* has ended, load its agent's start back
    into the slot, ready for the next one. True if a reload was started."""
    return CACHE.reload_last_start(platform) is not None
