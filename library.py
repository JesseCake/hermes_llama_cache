"""The library: which prompt starts are saved on which server, how fresh each is, what each slot holds.

Each snapshot is a slot state llama-server saved to a file in its ``--slot-save-path``. The server
can't delete those files, so a fixed set of names is reused (``hermes-llama-cache-0.bin`` up to
``max_snapshots``).

Every agent (``profile/platform``) keeps its own saved start: ``starts_per_agent`` of them, 1 by
default. When an agent's start changes (its tools, skills or system prompt), the new one overwrites
that agent's own file, so agents never compete for files and nothing goes stale. ``max_snapshots`` is
only a safety cap against a flood of one-off agents: if it's ever reached, the agent unused for longest
gives up its file, never one marked ``keep``. Freshness (+1 per load, halving every ``half_life_hours``)
is shown by ``status`` and breaks ties. A new start is saved after its first request by default;
``save_after_seen`` above 1 waits for more sightings first.

The index lives on this machine (one JSON file, locked while it's changed), shared by every profile
and the command line. Per server it holds ``entries`` (saved starts), ``seen`` (sightings of starts
not saved yet) and ``slots`` (the record of what's in each slot; see cache.py ``_ran``).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

FILE_PREFIX = "hermes-llama-cache-"
SEEN_FORGET_S = 7 * 24 * 3600  # a start seen once and not again within a week starts counting afresh


@dataclass
class Settings:
    """A profile's ``llama_cache`` settings; see the README for each."""

    enabled: bool = True
    max_snapshots: int = 16      # a safety cap on saved starts per server; each agent keeps its own
    starts_per_agent: int = 1    # saved starts each agent (profile/platform) keeps; its newest replace its oldest
    keep: Any = False            # True, or a list of platforms: this profile's agents are never evicted by the cap
    skip_platforms: tuple = ("subagent", "cron")  # never saved or parked: their prompts are one-offs
    prime_idle_seconds: float = 20.0  # put a slot's home agent back this long after something else used it (0: off)
    half_life_hours: float = 24.0
    save_after_seen: int = 1   # save a new start the first time it's seen (after that request)
    checkpoint_calls: int = 8   # trust llama-server's own checkpoint for fewer calls than this since a load
    park_min_tokens: int = 3000  # save a conversation before another agent takes its slot, if it's this long
    park_files: int = 2          # reused files for those (0 turns it off)
    save_for_side_jobs: bool = False  # save a long conversation before a side job takes its slot (slow)
    drop_date: Any = False       # True, or a list of platforms: leave Hermes' date line out (they stamp their own)

    @classmethod
    def from_config(cls, cfg: Optional[dict]) -> "Settings":
        """From the ``llama_cache`` section of config.yaml; bad values fall back to the defaults."""
        cfg = cfg if isinstance(cfg, dict) else {}
        s = cls()
        with contextlib.suppress(TypeError, ValueError):
            s.enabled = bool(cfg.get("enabled", s.enabled))
            s.max_snapshots = max(1, int(cfg.get("max_snapshots", s.max_snapshots)))
            s.starts_per_agent = max(1, int(cfg.get("starts_per_agent", s.starts_per_agent)))
            keep = cfg.get("keep", s.keep)
            s.keep = [str(p) for p in keep] if isinstance(keep, (list, tuple)) else bool(keep)
            skip = cfg.get("skip_platforms", s.skip_platforms)
            if isinstance(skip, (list, tuple)):
                s.skip_platforms = tuple(str(p) for p in skip)
            s.prime_idle_seconds = max(0.0, float(cfg.get("prime_idle_seconds", s.prime_idle_seconds)))
            s.half_life_hours = max(0.1, float(cfg.get("half_life_hours", s.half_life_hours)))
            s.save_after_seen = max(1, int(cfg.get("save_after_seen", s.save_after_seen)))
            s.checkpoint_calls = max(0, int(cfg.get("checkpoint_calls", s.checkpoint_calls)))
            s.park_min_tokens = max(0, int(cfg.get("park_min_tokens", s.park_min_tokens)))
            s.park_files = max(0, int(cfg.get("park_files", s.park_files)))
            s.save_for_side_jobs = cfg.get("save_for_side_jobs", s.save_for_side_jobs) is True
            drop = cfg.get("drop_date", s.drop_date)
            s.drop_date = [str(p) for p in drop] if isinstance(drop, (list, tuple)) else bool(drop)
        return s

    def drops_date(self, platform: str) -> bool:
        """Whether this profile's agent on *platform* gets no date message."""
        return platform in self.drop_date if isinstance(self.drop_date, list) else bool(self.drop_date)

    def keeps(self, platform: str) -> bool:
        """Whether this profile's agent on *platform* is protected from the safety cap."""
        return platform in self.keep if isinstance(self.keep, list) else bool(self.keep)


def cache_dir() -> Path:
    """Where the index lives: ``~/.cache/hermes-llama-cache`` (or under ``$XDG_CACHE_HOME``)."""
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "hermes-llama-cache"


def decayed(score: float, at: float, now: float, half_life_h: float) -> float:
    """*score* as of *now*, given it was *score* at time *at* and halves every *half_life_h* hours."""
    return score * 0.5 ** (max(0.0, now - at) / (half_life_h * 3600))


class Library:
    """The index file. Every method takes the lock, so profiles and the command can share it."""

    def __init__(self, path: Optional[Path] = None, prefix: str = FILE_PREFIX):
        self.path = path or cache_dir() / "index.json"
        self.prefix = prefix  # file names on the server; tests use their own

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict]:
        """The index, locked against other processes; written back when the block ends."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                data = json.loads(self.path.read_text()) if self.path.exists() else {}
            except (OSError, ValueError):
                data = {}
            data.setdefault("servers", {})
            yield data
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
            os.replace(tmp, self.path)

    @staticmethod
    def _server(data: dict, root: str) -> dict:
        """One server's part of the index, created on first use."""
        srv = data["servers"].setdefault(root, {})
        srv.setdefault("entries", {})
        srv.setdefault("seen", {})
        return srv

    def check_identity(self, root: str, identity: str) -> bool:
        """Note the server's identity (llama.Server.identity). If it differs from the one recorded, every
        saved start and slot record for the server is from another setup and can't be loaded: forget
        them all and return True. The files stay and are reused."""
        with self._locked() as data:
            srv = self._server(data, root)
            before = srv.get("identity")
            srv["identity"] = identity
            if before is None or before == identity:
                return False
            srv["entries"], srv["seen"], srv["slots"] = {}, {}, {}
            return True

    def lookup(self, root: str, key: str) -> Optional[dict]:
        """The saved start *key* on server *root*: file, tokens, size, label, freshness; or None."""
        with self._locked() as data:
            entry = self._server(data, root)["entries"].get(key)
            return dict(entry) if entry else None

    def note_seen(self, root: str, key: str, settings: Settings, now: Optional[float] = None) -> bool:
        """Count a sighting of a start that isn't saved; True when it has now earned a snapshot."""
        now = time.time() if now is None else now
        with self._locked() as data:
            seen = self._server(data, root)["seen"]
            for k in [k for k, v in seen.items() if now - v.get("last", 0) > SEEN_FORGET_S]:
                del seen[k]
            rec = seen.setdefault(key, {"count": 0})
            rec["count"] += 1
            rec["last"] = now
            return rec["count"] >= settings.save_after_seen

    def choose_file(self, root: str, settings: Settings, label: str = "",
                    now: Optional[float] = None) -> tuple[Optional[str], Optional[str]]:
        """``(file name for *label*'s new snapshot, key it replaces or None)``; ``(None, None)`` when
        the cap is reached and every saved start is marked keep.

        1. The agent already has ``starts_per_agent`` saved: its least recently used one is replaced
           (its start changed: tools, skills, system prompt).
        2. Otherwise a free file name under the cap.
        3. Otherwise the cap is reached: the start unused for longest that isn't marked keep."""
        now = time.time() if now is None else now
        with self._locked() as data:
            entries = self._server(data, root)["entries"]
            own = sorted((k for k, e in entries.items() if label and e.get("label") == label),
                         key=lambda k: entries[k].get("last_used", 0))
            if len(own) >= settings.starts_per_agent:
                return entries[own[0]]["file"], own[0]
            used = {e["file"] for e in entries.values()}
            for i in range(settings.max_snapshots):
                name = f"{self.prefix}{i}.bin"
                if name not in used:
                    return name, None
            others = [k for k, e in entries.items() if not e.get("keep")]
            if not others:
                return None, None
            victim = min(others, key=lambda k: (entries[k].get("last_used", 0),
                                                decayed(entries[k]["score"], entries[k]["scored_at"], now,
                                                        settings.half_life_hours)))
            return entries[victim]["file"], victim

    def slot_record(self, root: str, slot: int) -> Optional[dict]:
        """What the plugin last knew was in *slot*: kept on disk so it survives a restart."""
        with self._locked() as data:
            rec = self._server(data, root).get("slots", {}).get(str(slot))
            return dict(rec) if rec else None

    def last_start(self, platform: str) -> Optional[tuple]:
        """(root, slot, key) of the start *platform*'s agent used last, kept across restarts."""
        with self._locked() as data:
            hit = data.get("last_start", {}).get(platform)
            if not hit:
                return None
            root, slot, key = hit
            return (root, slot, key) if key in self._server(data, root)["entries"] else None

    def set_last_start(self, platform: str, root: str, slot: int, key: str) -> None:
        with self._locked() as data:
            data.setdefault("last_start", {})[platform] = [root, slot, key]

    def set_slot_record(self, root: str, slot: int, rec: Optional[dict]) -> None:
        """Write (or with None, drop) the slot's record; only the fields worth keeping across restarts."""
        keep = ("key", "anchor", "task", "calls", "owner", "session", "tokens", "start_tokens", "start")
        with self._locked() as data:
            slots = self._server(data, root).setdefault("slots", {})
            if rec is None:
                slots.pop(str(slot), None)
            else:
                slots[str(slot)] = {k: rec.get(k) for k in keep if rec.get(k) is not None}

    def add(self, root: str, key: str, file: str, tokens: int, size: int, label: str,
            now: Optional[float] = None, keep: bool = False, per_agent: int = 0) -> None:
        """Record a newly saved start in *file*, replacing whatever that file held before. *keep*
        protects it from the safety cap (its own agent's newer start still replaces it). With
        *per_agent*, the agent's older starts beyond that many are forgotten (their files are free)."""
        now = time.time() if now is None else now
        with self._locked() as data:
            srv = self._server(data, root)
            for k in [k for k, e in srv["entries"].items() if e["file"] == file]:
                del srv["entries"][k]
            srv["entries"][key] = {"file": file, "tokens": tokens, "bytes": size, "label": label,
                                   "score": 1.0, "scored_at": now, "hits": 0, "created": now, "last_used": now,
                                   "keep": bool(keep)}
            if per_agent:
                own = sorted((k for k, e in srv["entries"].items() if e.get("label") == label),
                             key=lambda k: srv["entries"][k].get("last_used", 0), reverse=True)
                for k in own[per_agent:]:
                    del srv["entries"][k]
            srv["seen"].pop(key, None)

    def used(self, root: str, key: str, settings: Settings, now: Optional[float] = None) -> None:
        """A saved start was loaded: its freshness goes up by 1."""
        now = time.time() if now is None else now
        with self._locked() as data:
            e = self._server(data, root)["entries"].get(key)
            if e:
                e["score"] = decayed(e["score"], e["scored_at"], now, settings.half_life_hours) + 1.0
                e["scored_at"] = e["last_used"] = now
                e["hits"] = e.get("hits", 0) + 1

    def set_keep(self, root: str, key: str) -> None:
        """Protect a saved start from the safety cap."""
        with self._locked() as data:
            e = self._server(data, root)["entries"].get(key)
            if e:
                e["keep"] = True

    def forget(self, root: str, key: str) -> None:
        """Drop a saved start (its file was missing or wrong); the file name is free to reuse."""
        with self._locked() as data:
            self._server(data, root)["entries"].pop(key, None)

    def clear(self) -> int:
        """Forget everything; returns how many saved starts there were. Files stay until reused."""
        with self._locked() as data:
            n = sum(len(s.get("entries", {})) for s in data["servers"].values())
            data["servers"] = {}
            return n

    def snapshot(self) -> dict:
        """A copy of the whole index, for the status command."""
        with self._locked() as data:
            return json.loads(json.dumps(data))
