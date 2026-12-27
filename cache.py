"""Before each request: decide whether the slot is ready, needs loading, or should be saved after.

Runs as ``llm_request`` middleware for every main-agent request of the profiles it's enabled in,
after the prompt start has been made byte-stable (prefix.py). Only requests pinned to a slot
(``id_slot`` in the provider's ``extra_body``) on a llama-server are touched. One ``Cache`` serves the
whole process (every profile's copy of the plugin shares it), so it sees every agent's requests.

For each slot it keeps a record of what it last put there (see ``_ran``): the conversation's message
fingerprints, its start, its agent and session, its length, model calls since the last load, and
llama-server's job number at the time. A moved job number means something else used the slot. The
record is also written to the library's index, so it survives a restart.

The order of checks before a request (``prepare``):

1. ``continue``: the request extends the slot's conversation and nothing else ran there. Nothing to
   do; llama-server carries on from its own cache.
2. ``unparked``: this conversation was saved when another agent took its slot; load it back. Before
   that, the conversation now in the slot is saved too if it's long (``_park``).
3. ``preloaded``: the slot was loaded with this start after the last conversation ended.
4. ``resumed``: same agent, same opening, nothing else on the slot, few calls since a load:
   llama-server still has its checkpoint at the end of the opening. Nothing loaded.
5. ``branched``: the request parts from the conversation in the slot only near its end (Hermes'
   background review, a retried or trimmed turn). llama-server goes back to its nearest checkpoint;
   loading the bare start would throw that conversation away.
6. ``restored``: the library has this start; load it.
7. ``new``: the library doesn't have it. The request reads it anyway, and ``after_request`` saves the
   slot straight after (``_save_after``). (``seen`` instead when ``save_after_seen`` > 1 asks to wait.)

Hermes' side jobs (titles, memory, compression, plugins' own calls) don't come through ``prepare``.
``before_side_job`` hears of each one just before it's sent, and saves the conversation it's about to
overwrite, so that comes back as ``unparked``.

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
PRIME_POLL_S = 5.0     # how often the primer looks at the slots


def _h(value: Any) -> str:
    """A short, stable fingerprint of any JSON-able value (a message, a list of them)."""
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


_DECISIONS = {
    "continue": "continuing the conversation, left to llama-server",
    "unparked": "its saved conversation is back in the slot",
    "preloaded": "the slot was loaded with this start after the last conversation; nothing to load",
    "resumed": "the slot still holds this start; llama-server resumes from its checkpoint, nothing loaded",
    "branched": "parts from the slot's conversation near its end; llama-server goes back to its checkpoint, "
                "nothing loaded",
    "restored": "loaded the saved start",
    "new": "a start the library doesn't have; llama-server reads it now, and it's saved straight after",
    "seen": "a start not saved yet; counted (save_after_seen asks to wait for more sightings)",
    "busy": "the slot is busy with another request; left to llama-server",
    "skipped": "a subagent or cron run (skip_platforms): nothing saved for it",
}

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


def _skipped(owner: str, settings: Settings) -> bool:
    """Whether *owner* (``profile/platform``) runs on a platform in ``skip_platforms``."""
    return owner.rsplit("/", 1)[-1] in settings.skip_platforms


def _shared(a: list, b: list) -> int:
    """How many leading items *a* and *b* have in common."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _intact(rec: Optional[dict], info: Optional[dict]) -> bool:
    """Whether the slot (*info*, from ``/slots``) still holds what *rec* says we left there: no other job
    has run on it, and llama-server hasn't emptied it. With a shared pool (``--kv-unified``) a full pool
    makes it clear idle slots, which leaves the job number as it was but the token count at 0."""
    return (bool(rec) and bool(info) and rec.get("task") is not None and rec["task"] == info.get("id_task")
            and info.get("n_prompt_tokens") != 0)


def slot_of(request: dict) -> Optional[int]:
    """The slot the request is pinned to (``id_slot``, in ``extra_body`` or at the top), or None."""
    for src in (request.get("extra_body") or {}, request):
        value = src.get("id_slot") if isinstance(src, dict) else None
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def template_options(request: dict) -> dict:
    """Request options that change how the chat template renders, so they're part of the start."""
    out = {}
    for src in (request, request.get("extra_body") or {}):
        for key in _TEMPLATE_OPTIONS:
            if isinstance(src, dict) and key in src:
                out[key] = src[key]
    return out


class PoolFull(LlamaError):
    """A load failed because other slots fill the shared pool, not because of the file."""


class Cache:
    """The decisions, and what they're based on. One per process (``CACHE``)."""

    def __init__(self, library: Optional[Library] = None):
        self.library = library or Library()
        self._servers: dict[str, Server] = {}
        self._off: dict[str, str] = {}                 # server root -> why the cache is off for it
        self._slots: dict[tuple, dict] = {}            # (root, slot) -> the slot record (see _ran)
        self._pending: dict[str, dict] = {}            # session id -> its request in flight (see _ran)
        self._starts: "OrderedDict[str, tuple]" = OrderedDict()  # request start hash -> (key, text, tokens)
        self._locks: dict[tuple, threading.Lock] = {}  # (root, slot) -> one decision at a time per slot
        self._guard = threading.Lock()                 # for the two dicts above
        self._settings: dict[str, tuple] = {}          # profile -> (Settings, when read)
        self._last_start: dict[str, tuple] = {}        # platform -> (root, slot, key) of its last start
        self._home: dict[tuple, dict] = {}             # (root, slot) -> its home agent: key, label, idle_s
        self._quiet: dict[tuple, tuple] = {}           # (root, slot) -> (job number, when first seen idle)
        self._primer: Optional[threading.Thread] = None
        self._kept: set = set()                        # platforms that reload their start on hang-up
        self._identity: dict[str, str] = {}             # root -> the server identity last checked
        self._parked: list[dict] = []                  # conversations saved when another agent took their slot

    # ── hooks ────────────────────────────────────────────────────────────────

    def on_request(self, request: Optional[dict] = None, platform: str = "", base_url: str = "",
                   session_id: str = "", **_: Any) -> Optional[dict]:
        """``llm_request`` middleware: make the start byte-stable, then get the slot ready for it.
        Returns prefix.py's rewritten request (or None to leave it as it was)."""
        try:
            drop_date = self.settings().drops_date(platform)
        except Exception:
            drop_date = False
        result = stabilize_prefix(request, platform=platform, drop_date=drop_date)
        req = result["request"] if result else request
        if isinstance(req, dict):
            try:
                self.prepare(req, base_url=base_url, session_id=session_id, platform=platform)
            except Exception:
                logger.warning("llama-cache: skipped for this request", exc_info=True)
        return result

    def after_request(self, session_id: str = "", usage: Optional[dict] = None, **_: Any) -> None:
        """``post_api_request`` hook, after each of our requests: note the slot's job number and the
        conversation's length, save a new start (``_save_after``), write the record to the index, and
        check that a checkpoint we trusted ("resumed") really was there."""
        pending = self._pending.pop(session_id or "", None)
        if not pending:
            return
        root, slot = pending["root"], pending["slot"]
        rec = self._slots.get((root, slot))
        if rec is None or rec.get("start") or rec.get("pending") is not pending:
            if pending.get("save"):
                logger.info("llama-cache: didn't save %s's start: slot %d was taken over before the reply",
                            pending["save"][1], slot)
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
        if pending.get("save"):
            if info is None:
                logger.info("llama-cache: didn't save %s's start: couldn't read slot %d", pending["save"][1], slot)
            else:
                self._save_after(root, slot, rec, info, usage or {}, *pending["save"])
        self.library.set_slot_record(root, slot, rec)
        cached = (usage or {}).get("cache_read_tokens")
        if pending.get("trusted") and isinstance(cached, int) and cached < 0.9 * pending["start_tokens"]:
            rec["distrust"] = True
            logger.info("llama-cache: llama-server no longer had this start in slot %d (reused %d of %d "
                        "tokens); the next conversation loads it from the library", slot, cached,
                        pending["start_tokens"])

    def before_side_job(self, base_url: str = "", request: Optional[dict] = None, aux_task: str = "",
                        **_: Any) -> None:
        """``pre_auxiliary_call`` hook: Hermes is about to send a side job (it waits for this). If the
        job's slot holds a long conversation of ours, save it first; its next request loads it back."""
        try:
            body = (request or {}).get("body")
            slot, root = slot_of(body) if isinstance(body, dict) else None, server_root(base_url)
            if slot is None:                           # a big request reaches hooks cut short
                slot = self._side_job_slot(aux_task)
            settings = self.settings()
            if (not settings.enabled or not settings.save_for_side_jobs or slot is None or not root
                    or root in self._off):
                return
            with self._lock(root, slot):
                rec = self._slots.get((root, slot))
                if not rec or rec.get("start") or rec.get("task") is None or rec.get("pending"):
                    return                             # nothing of ours there, or its request is running
                if _skipped(rec.get("owner") or "", settings):
                    return
                server = self._server(root)
                if not server.loaded():
                    return
                info = server.slot(slot)
                if not _intact(rec, info) or info.get("is_processing"):
                    return
                self._check_identity(server, root)
                if self._slots.get((root, slot)) is rec:
                    self._park(server, root, slot, rec, settings, by=f"side job {aux_task or '?'}")
        except Exception:
            logger.warning("llama-cache: couldn't look after slot for a side job", exc_info=True)

    # ── the decision ─────────────────────────────────────────────────────────

    def prepare(self, request: dict, base_url: str = "", session_id: str = "", platform: str = "") -> str:
        """Get the slot ready for *request* and say what was done: "continue", "unparked", "preloaded",
        "resumed", "restored", "new", "seen", or "" (left alone). See the module docstring for the order.
        Each decision is logged (a continuing conversation only at debug level)."""
        done = self._prepare(request, base_url, session_id, platform)
        slot = slot_of(request)
        owner = "/".join(x for x in (_profile(), platform) if x) or "agent"
        note = _DECISIONS.get(done)
        if note:
            (logger.debug if done == "continue" else logger.info)(
                "llama-cache: slot %s for %s: %s", slot, owner, note)
        return done

    def _prepare(self, request: dict, base_url: str, session_id: str, platform: str) -> str:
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
            if info is None:
                return ""
            if info.get("is_processing"):
                return "busy"
            self._check_identity(server, root)
            rec = self._slots.get((root, slot))
            if rec is None:
                rec = self.library.slot_record(root, slot)  # after a restart: what was there before
                if rec is not None:
                    self._slots[(root, slot)] = rec
            ours = _intact(rec, info)
            if (ours and not rec.get("start") and rec.get("sig")
                    and sig[:len(rec["sig"])] == rec["sig"]):
                if rec.get("save_wanted"):
                    # The save after this conversation's first request didn't get a quiet moment; the
                    # slot holds this conversation and is idle now, so save it before carrying on.
                    self._save_now(server, root, slot, rec, *rec.pop("save_wanted"))
                return self._ran(root, slot, session_id, sig, rec["anchor"], rec["calls"], "continue",
                                 keep=rec)
            owner = "/".join(x for x in (_profile(), platform) if x) or "agent"
            parked = self._find_parked(root, slot, session_id, sig)
            if (ours and rec.get("owner") and rec["owner"] != owner and not rec.get("start")
                    and not _skipped(rec["owner"], settings)):
                self._park(server, root, slot, rec, settings, keep=parked)
            if _skipped(owner, settings):
                # A subagent or cron run: its prompt is a one-off, so nothing is saved for it. It only
                # leaves a record that the slot moved on (the agent it displaced loads back after).
                return self._ran(root, slot, session_id, sig, "", 0, "skipped", owner=owner)
            # How much of the slot's conversation this request repeats (0 if it isn't this agent's).
            shared = (_shared(sig, rec.get("sig") or [])
                      if ours and not rec.get("start") and rec.get("owner") == owner else 0)
            if parked and shared < len(parked["rec"]["sig"]):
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
            if platform and self._last_start.get(platform) != (root, slot, key):
                self._last_start[platform] = (root, slot, key)
                self.library.set_last_start(platform, root, slot, key)
            self._note_home(root, slot, key, owner, settings)
            if ours and rec.get("start") == key:
                return self._ran(root, slot, session_id, sig, anchor, 0, "preloaded", owner=owner,
                                 start_tokens=tokens, key=key)
            if (ours and not rec.get("start") and not rec.get("distrust") and rec.get("anchor") == anchor
                    and rec.get("key") == key and rec["calls"] < settings.checkpoint_calls):
                # Same opening, short conversations since, nothing else on the slot: llama-server's own
                # checkpoint at the end of the opening is still there. No load needed.
                # The library may not have it (its first save was skipped): save after this request.
                save = None if self.library.lookup(root, key) else (key, owner)
                return self._ran(root, slot, session_id, sig, anchor, rec["calls"], "resumed",
                                 trusted=tokens, owner=owner, start_tokens=tokens, key=key, save=save)
            if (shared > len(opening_messages(messages)) and shared * 2 >= len(rec["sig"])
                    and rec.get("key") == key and not rec.get("distrust")):
                return self._ran(root, slot, session_id, sig, anchor, rec["calls"], "branched",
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
        """Record that our request is about to run on the slot, and return *done*.

        The slot record: ``sig`` (fingerprint of each message), ``anchor`` (the opening's), ``key``
        (the start's), ``owner`` (profile/platform), ``session``, ``calls`` since the last load,
        ``start_tokens``, ``tokens`` (the conversation's length, from the reply), ``task`` (llama-
        server's job number after the request, filled in by after_request), and ``start`` (set only
        when the slot was reloaded with a start and nothing has run since). *keep* updates the record
        of the conversation that continues; otherwise a fresh one replaces it."""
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
        """The saved conversation this request continues, if there is one (expired ones are dropped)."""
        now = time.time()
        self._parked = [p for p in self._parked if now - p["at"] < PARK_KEEP_S]
        for p in self._parked:
            psig = p["rec"].get("sig")
            if not psig:
                continue                               # a record from before a restart: nothing to match
            if (p["root"] == root and p["slot"] == slot and p["session"] == (session_id or "")
                    and sig[:len(psig)] == psig):
                return p
        return None

    def _park(self, server: Server, root: str, slot: int, rec: dict, settings: Settings,
              keep: Optional[dict] = None, by: str = "another agent") -> None:
        """Another agent (or a side job, *by*) is about to use this slot: save the conversation in it first, if it's long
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
        logger.info("llama-cache: %s needs slot %d; saved %s's conversation (%s tokens) as %s "
                    "in %.2f s", by, slot, rec.get("owner"), out.get("n_saved"), file, time.monotonic() - t)

    def _unpark(self, server: Server, root: str, slot: int, parked: dict) -> str:
        """Load a saved conversation back into its slot ("unparked"), or "" if that fails. Used once."""
        self._parked.remove(parked)
        t = time.monotonic()
        try:
            out = self._load(server, root, slot, parked["file"])
        except LlamaError as exc:
            logger.warning("llama-cache: couldn't load the saved conversation %s (%s)", parked["file"], exc)
            return ""
        if parked.get("tokens") and out.get("n_restored") != parked["tokens"]:
            return ""
        logger.info("llama-cache: loaded %s's conversation back into slot %d (%s tokens) in %.2f s",
                    parked["rec"].get("owner"), slot, out.get("n_restored"), time.monotonic() - t)
        return "unparked"

    def _load(self, server: Server, root: str, slot: int, file: str) -> dict:
        """``server.restore``, making room first if a shared pool (``--kv-unified``) is full: llama-server
        clears idle slots for a request but not for a load. Idle slots are emptied one at a time until it
        fits: slots no main agent lives in (background jobs) first, then other agents' (their long
        conversation is saved first), a kept agent's never. The caller holds *slot*'s lock."""
        try:
            return server.restore(slot, file)
        except LlamaError as exc:
            if "space" not in str(exc).lower():
                raise
            first = exc
        homes = {s: h for (r, s), h in list(self._home.items()) if r == root}
        others = [s for s in server.slots() if s.get("id") != slot and s.get("n_prompt_tokens")]
        for info in sorted(others, key=lambda s: (s["id"] in homes, s["id"])):
            other = info["id"]
            if (homes.get(other) or {}).get("keep"):
                continue
            lock = self._lock(root, other)
            if not lock.acquire(blocking=False):       # in use this moment; never wait on another slot
                continue
            try:
                now, rec = server.slot(other), self._slots.get((root, other))
                if not now or now.get("is_processing") or (rec or {}).get("pending"):
                    continue
                if _intact(rec, now) and not rec.get("start"):
                    self._park(server, root, other, rec, self.settings(), by=f"slot {slot}'s load")
                server.erase(other)
                logger.info("llama-cache: emptied slot %d (%s tokens) to make room for slot %d", other,
                            now.get("n_prompt_tokens"), slot)
            finally:
                lock.release()
            try:
                return server.restore(slot, file)
            except LlamaError as exc:
                if "space" not in str(exc).lower():
                    raise
        if any(s.get("id") != slot and s.get("n_prompt_tokens") for s in server.slots()):
            raise PoolFull(str(first), first.status)
        raise first                                    # nothing else in the pool: it's the file

    def _restore(self, server: Server, root: str, slot: int, key: str, entry: dict, settings: Settings) -> str:
        """Load a saved start into the slot ("restored"). A file that's missing or the wrong size is
        dropped from the library, and the request reads the start as usual."""
        t = time.monotonic()
        try:
            out = self._load(server, root, slot, entry["file"])
        except PoolFull as exc:
            logger.warning("llama-cache: no room in the shared pool to load %s's start (%s)", entry.get("label"), exc)
            return ""                                  # the file is fine: keep it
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
        # /slots and the reply's usage count the prompt slightly differently (29 against 26 for a short
        # chat, 11,609 against 11,569 for a Hermes request with tools): a different job on the slot
        # shows up as a different size altogether. A wrong guess costs a useless file, never a wrong
        # answer: llama-server only reuses tokens that match the prompt it's given.
        if info.get("is_processing"):
            logger.info("llama-cache: slot %d is busy again; saving %s's start at its next request", slot, label)
            rec["save_wanted"] = (key, label)
            return
        if prompt and theirs is not None and abs(theirs - prompt) > max(64, prompt // 20):
            logger.info("llama-cache: slot %d's last prompt was %s tokens, ours %s; saving %s's start at its "
                        "next request if the slot is still its", slot, theirs, prompt, label)
            rec["save_wanted"] = (key, label)
            return
        with self._lock(root, slot):
            server = self._server(root)
            try:
                now_task = server.slot(slot).get("id_task")
            except LlamaError as exc:
                logger.info("llama-cache: didn't save %s's start: %s", label, exc)
                return
            if now_task != rec.get("task"):
                logger.info("llama-cache: slot %d moved on (job %s, ours %s); saving %s's start at its "
                            "next request if the slot is still its", slot, now_task, rec.get("task"), label)
                rec["save_wanted"] = (key, label)
                return
            self._write_start(server, root, slot, key, label, "with its first exchange")

    def _save_now(self, server: Server, root: str, slot: int, rec: dict, key: str, label: str) -> None:
        """Save the slot, known to hold this conversation (start included), as the start's snapshot.
        Called with the slot's lock held, before the conversation's next request runs."""
        self._write_start(server, root, slot, key, label, "with its conversation so far")

    def _write_start(self, server: Server, root: str, slot: int, key: str, label: str, what: str) -> None:
        """Save the slot as *label*'s start (the caller holds the slot's lock and knows the slot holds
        it). It goes in the agent's own file if it has one (its start changed), else a free one; at the
        safety cap, in the file of the agent unused for longest that isn't marked keep."""
        if self.library.lookup(root, key):
            return
        settings = self.settings()
        file, replaces = self.library.choose_file(root, settings, label)
        if file is None:
            logger.warning("llama-cache: didn't save %s's start: all %d saved starts are marked keep "
                           "(raise max_snapshots)", label, settings.max_snapshots)
            return
        replaced = self.library.lookup(root, replaces) if replaces else None
        t = time.monotonic()
        try:
            out = server.save(slot, file)
        except LlamaError as exc:
            logger.info("llama-cache: didn't save %s's start: %s", label, exc)
            if exc.status:
                self._turn_off(root, f"llama-server won't save slots ({exc}); start it with --slot-save-path DIR")
            return
        self.library.add(root, key, file, tokens=int(out.get("n_saved") or 0),
                         size=int(out.get("n_written") or 0), label=label, keep=self._keeps(label, settings),
                         per_agent=settings.starts_per_agent)
        if replaced is None:
            note = ""
        elif replaced.get("label") == label:
            note = ", replacing its previous start"
        else:
            note = f", replacing {replaced.get('label')} (the safety cap of {settings.max_snapshots} was reached)"
        logger.info("llama-cache: saved the start of %s (%s, %s tokens, %.0f MB) as %s in %.1f s%s", label, what,
                    out.get("n_saved"), (out.get("n_written") or 0) / 1e6, file, time.monotonic() - t, note)

    # ── reloading after a conversation ───────────────────────────────────────

    def reload_last_start(self, platform: str, delay_s: float = 1.5, wait: bool = False,
                          keep: bool = True) -> Optional[threading.Thread]:
        """Load the saved start this platform's agent used last back into its slot, in the background.

        Called when a conversation ends (the speakers call it on hang-up). The next conversation then
        continues straight from the slot: no load, nothing reprocessed. Skipped when the slot is busy or
        the start isn't saved; if anything uses the slot before the next conversation, that one simply
        loads the start itself."""
        target = self._target(platform)
        if not target:
            return None
        if keep:
            # A plugin that asks for its agent's start back after every conversation (a speaker on
            # hang-up) marks an agent worth keeping. Hermes' own session-end report doesn't.
            self._kept.add(platform)
            self.library.set_keep(target[0], target[2])
            home = self._home.get((target[0], target[1]))
            if home and home["key"] == target[2]:
                home["keep"] = True
        thread = threading.Thread(target=self._reload, args=(target, delay_s), daemon=True,
                                  name=f"llama-cache-reload-{platform}")
        thread.start()
        if wait:
            thread.join()
        return thread

    def ensure_start(self, platform: str, wait: bool = False) -> Optional[threading.Thread]:
        """A conversation on *platform* is starting (a call picked up, a speaker woken): make sure its
        agent's start is in the slot before the first request, in the background. Nothing is loaded
        when the slot already holds it; a request that arrives mid-load waits for the load."""
        return self.reload_last_start(platform, delay_s=0, wait=wait)

    def _target(self, platform: str) -> Optional[tuple]:
        """(root, slot, key) of the start *platform*'s agent used last; after a restart, from the index."""
        target = self._last_start.get(platform or "")
        if not target and platform:
            target = self.library.last_start(platform)
            if target:
                self._last_start[platform] = target
        return target

    def _reload(self, target: tuple, delay_s: float) -> str:
        """The background half of reload_last_start: "reloaded", "not needed" (llama-server can
        resume by itself), or "" (busy, not saved, or it failed)."""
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
            if not server.loaded():
                return ""
            try:
                info = server.slot(slot)
                if info is None or info.get("is_processing"):
                    return ""
                rec = self._slots.get((root, slot)) or {}
                if rec.get("start") == key and _intact(rec, info):
                    logger.debug("llama-cache: slot %d already holds the start; nothing to load", slot)
                    return "not needed"
                if (_intact(rec, info) and not rec.get("start")
                        and rec.get("key") == key and not rec.get("distrust")
                        and rec.get("calls", 99) < self.settings().checkpoint_calls):
                    logger.debug("llama-cache: no reload needed for slot %d: llama-server's own checkpoint "
                                 "still covers the next conversation", slot)
                    return "not needed"
            except LlamaError as exc:
                logger.warning("llama-cache: couldn't reload %s (%s)", entry["file"], exc)
                return ""
            return "reloaded" if self._put_start(server, root, slot, key, entry, "ready for the next conversation") else ""

    def _put_start(self, server: Server, root: str, slot: int, key: str, entry: dict, why: str) -> bool:
        """Load a saved start into an idle slot between conversations (the caller holds the slot's
        lock) and record that the slot holds just that start, so the next request finds it
        "preloaded"."""
        t = time.monotonic()
        try:
            out = self._load(server, root, slot, entry["file"])
            if out.get("n_restored") != entry.get("tokens"):
                self.library.forget(root, key)
                return False
            info = server.slot(slot)
        except LlamaError as exc:
            logger.warning("llama-cache: couldn't load %s (%s)", entry["file"], exc)
            return False
        self._slots[(root, slot)] = {"sig": [], "task": (info or {}).get("id_task"), "start": key,
                                     "anchor": None, "calls": 0, "key": key, "owner": entry.get("label")}
        self.library.set_slot_record(root, slot, self._slots[(root, slot)])
        self.library.used(root, key, self.settings())
        logger.info("llama-cache: reloaded the start of %s (%d tokens) into slot %d in %.2f s, %s",
                    entry.get("label"), entry["tokens"], slot, time.monotonic() - t, why)
        return True

    # ── keeping each slot's home agent primed ────────────────────────────────

    def _keeps(self, label: str, settings: Settings) -> bool:
        """Whether *label*'s agent is kept: ``keep`` in its profile, or it reloads its start on hang-up."""
        platform = label.rsplit("/", 1)[-1]
        return settings.keeps(platform) or platform in self._kept

    def _note_home(self, root: str, slot: int, key: str, label: str, settings: Settings) -> None:
        """The slot's home agent is the main agent that used it last (subagents and cron don't count),
        except that a kept agent stays home when one that isn't kept borrows its slot."""
        keep = self._keeps(label, settings)
        old = self._home.get((root, slot))
        if old and old["label"] != label and old["keep"] and not keep:
            return
        self._home[(root, slot)] = {"key": key, "label": label, "idle_s": settings.prime_idle_seconds,
                                    "keep": keep}
        with self._guard:
            if self._primer is None and settings.prime_idle_seconds > 0:
                self._primer = threading.Thread(target=self._prime_loop, daemon=True, name="llama-cache-primer")
                self._primer.start()

    def _prime_loop(self) -> None:
        while True:
            time.sleep(PRIME_POLL_S)
            for root, slot in list(self._home):
                try:
                    self._prime(root, slot)
                except Exception:
                    logger.debug("llama-cache: priming slot %s failed", slot, exc_info=True)

    def _prime(self, root: str, slot: int, now: Optional[float] = None) -> str:
        """Put the slot's home agent's start back once something else (a background task, a subagent,
        another process) has used the slot and it has been quiet for ``prime_idle_seconds``. A slot
        llama-server emptied to make room is left empty until it's needed. Returns
        "primed", or "" when there's nothing to do yet."""
        now = time.monotonic() if now is None else now
        home = self._home.get((root, slot))
        if not home or home["idle_s"] <= 0 or root in self._off:
            return ""
        if any(p["root"] == root and p["slot"] == slot for p in list(self._pending.values())):
            return ""                                  # one of our requests is on its way to the slot
        entry = self.library.lookup(root, home["key"])
        if not entry:
            return ""
        with self._lock(root, slot):
            server = self._server(root)
            if not server.loaded():
                self._quiet.pop((root, slot), None)
                return ""                              # llama-swap runs another model: leave it be
            try:
                info = server.slot(slot)
            except LlamaError:
                return ""
            if not info or info.get("is_processing"):
                self._quiet.pop((root, slot), None)
                return ""
            task = info.get("id_task")
            rec = self._slots.get((root, slot))
            if rec and rec.get("task") == task:
                # Nothing else has run since our last request or load. If the slot is empty all the same,
                # llama-server needed the room: loading it back now would push out whoever got it. The
                # next wake-up (ensure_start) or request sees it's empty and loads it then.
                return ""
            quiet = self._quiet.get((root, slot))
            if not quiet or quiet[0] != task:
                self._quiet[(root, slot)] = (task, now)  # something else ran; wait for it to go quiet
                return ""
            if now - quiet[1] < home["idle_s"]:
                return ""
            self._quiet[(root, slot)] = (task, now)    # if the load fails, wait before the next try
            done = self._put_start(server, root, slot, home["key"], entry,
                                   "its home agent, after something else used the slot")
            if done:
                self._quiet.pop((root, slot), None)
            return "primed" if done else ""

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _side_job_slot(aux_task: str) -> Optional[int]:
        """The slot this profile's config pins *aux_task* to (``auxiliary.TASK.extra_body``), or None."""
        try:
            from hermes_cli.config import read_raw_config_readonly
            task = (read_raw_config_readonly().get("auxiliary") or {}).get(aux_task)
        except Exception:
            return None
        return slot_of(task) if isinstance(task, dict) else None

    def _start(self, server: Server, start: list, request: dict) -> tuple[str, str, int]:
        """``(key, text, tokens)`` for the request's start: rendered by the server's template and
        fingerprinted with the server's identity. Remembered, so it's rendered once per start."""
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

    def _check_identity(self, server: Server, root: str) -> None:
        """If llama-server now runs a different setup (model, build, context, slots, speculative
        decoding), nothing saved under the old one can be loaded: clear it all at once, rather than
        finding out one failed load at a time."""
        try:
            identity = server.identity()
        except LlamaError:
            return
        if self._identity.get(root) == identity:
            return
        self._identity[root] = identity
        if self.library.check_identity(root, identity):
            for key in [k for k in self._slots if k[0] == root]:
                del self._slots[key]
            self._parked = [p for p in self._parked if p["root"] != root]
            logger.warning("llama-cache: llama-server at %s now runs a different setup (%s); the saved starts "
                           "and conversations from before can't be loaded, so they're forgotten and each start "
                           "is read in full once more", root, identity.split("|", 1)[1])

    def _server(self, root: str) -> Server:
        """One client per llama-server."""
        with self._guard:
            return self._servers.setdefault(root, Server(root))

    def _lock(self, root: str, slot: int) -> threading.Lock:
        """The slot's lock: decisions, saves and loads on one slot happen one at a time."""
        with self._guard:
            return self._locks.setdefault((root, slot), threading.Lock())

    def _turn_off(self, root: str, why: str) -> str:
        """Stop using a server that can't do this (no slots endpoint, no --slot-save-path); logged once."""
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


def ensure_start(platform: str) -> bool:
    """For other plugins: a conversation on *platform* is starting (a call answered, a speaker woken).
    Check its agent's start is in the slot, loading it now if not, so it's ready by the first
    request. True if a check was started."""
    return CACHE.ensure_start(platform) is not None
