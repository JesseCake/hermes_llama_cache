"""Request middleware: keep the start of every prompt byte-identical across sessions.

Hermes rebuilds the system prompt for every session, and its end changes often: memory and
user-profile notes, the skills index, the profile line, the date. On llama-server with a hybrid or
recurrent model (Qwen 3.5/4 A3B and friends) a slot's cache can only be resumed from a saved state,
so one changed byte in the system prompt means the whole prompt, tools included, is processed again:
tens of thousands of tokens, close to a minute on small hardware.

Here that changing tail moves out of the system message into a context block of its own: a user
message just before the conversation's first one. The system message and tools then stay
byte-identical across sessions, and so does the block until the date or the skills change. Tools are
also sorted by name so their order can't vary. The model sees the same text.

The date line ("Conversation started: ...") is the one part of that tail that changes by itself, at
midnight. It goes into a small message of its own after the context block, outside the start that
llama-cache saves, so a new day costs about 25 tokens instead of the whole start. With ``drop_date``
(for platforms that stamp the date and time on every message themselves) it's left out altogether:
a saved slot holds a date message, so on a later day llama-server can only resume from before it.

The block has to be a message of its own: glued to the front of the first user message, it was
reprocessed with it every session (measured: about 500 tokens, a second before the first word).

Changes to the stable part are logged, so a full reprocess can be traced to its cause.
"""

from __future__ import annotations

import hashlib
import json
import re
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

CONTEXT_OPEN = "<session_context>"
CONTEXT_CLOSE = "</session_context>"

# Paragraph starts of Hermes' volatile prompt tier (agent/system_prompt.py), in tier order.
_SEP = "═" * 46
VOLATILE_MARKERS = (
    "## Skills\n",
    f"{_SEP}\nMEMORY (",
    f"{_SEP}\nUSER PROFILE (",
    "Active Hermes profile:",
    "Conversation started:",
    "Timezone:",
    "# Hermes runtime environment",
)

_last: dict[tuple, str] = {}  # (profile, platform, part) -> hash of the stable part last seen


def split_volatile(system: str) -> tuple[str, str]:
    """``(stable, volatile)``: the volatile tail starts at the first marker that begins a paragraph."""
    cut = -1
    for marker in VOLATILE_MARKERS:
        i = system.find("\n\n" + marker)
        if i >= 0 and (cut < 0 or i < cut):
            cut = i
    if system.startswith(VOLATILE_MARKERS):
        cut = 0
    if cut < 0:
        return system, ""
    return system[:cut].rstrip(), system[cut:].strip()


def _hash(value: Any) -> str:
    """A short fingerprint, for noticing changes in the stable part."""
    raw = value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def _note_changes(system: str, tools: Any, scope: tuple = ()) -> None:
    """Log when an agent's system prompt or tool list differs from its last request's: that's a
    full reread, and the log line says which part caused it."""
    now = {"system prompt": _hash(system), "tool list": _hash(tools)}
    changed = [k for k, v in now.items() if _last.get((*scope, k)) not in (None, v)]
    if changed:
        logger.info("llama-cache: prompt start changed (%s) for %s: llama-server will process it again",
                    " and ".join(changed), "/".join(s for s in scope if s) or "this agent")
    _last.update({(*scope, k): v for k, v in now.items()})


DATE_OPEN = "<session_date>"
DATE_CLOSE = "</session_date>"
# Hermes' date lines (agent/system_prompt.py _timestamp_line): the session's start date, and on
# long-lived sessions the date of the last rebuild. The only part of the tail that changes by itself.
_DATE_LINE = re.compile(r"^(?:Conversation started:|Today's date \(as of)[^\n]*$", re.MULTILINE)


def split_date(volatile: str) -> tuple[str, str]:
    """``(context without the date lines, the date lines)``."""
    dates = "\n".join(m.group(0) for m in _DATE_LINE.finditer(volatile))
    rest = re.sub(r"\n{3,}", "\n\n", _DATE_LINE.sub("", volatile)).strip()
    return rest, dates


def date_message(dates: str) -> dict:
    """The date as its own small message after the saved start, so a new day doesn't change the start."""
    return {"role": "user", "content": f"{DATE_OPEN}\n{dates}\n{DATE_CLOSE}"}


def context_message(context: str) -> dict:
    """The volatile tail as its own message, placed before the conversation's first user message."""
    return {"role": "user", "content": f"{CONTEXT_OPEN}\n{context}\n{CONTEXT_CLOSE}"}


def stabilize_prefix(request: Optional[dict] = None, platform: str = "", drop_date: bool = False,
                     **_: Any) -> Optional[dict]:
    """The request with the system prompt's changing tail moved into a context message (and the date
    into one of its own, or with *drop_date* left out), and the tools sorted. None when the request
    isn't a chat with a system prompt."""
    if not isinstance(request, dict):
        return None
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    first = messages[0]
    if not isinstance(first, dict) or first.get("role") != "system" or not isinstance(first.get("content"), str):
        return None
    new = dict(request)
    tools = request.get("tools")
    if isinstance(tools, list):
        new["tools"] = sorted(tools, key=lambda t: str(((t or {}).get("function") or {}).get("name") or ""))
    stable, volatile = split_volatile(first["content"])
    msgs = list(messages)
    if volatile:
        u = next((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "user"), None)
        if u is not None:
            context, dates = split_date(volatile)
            msgs[0] = {**first, "content": stable}
            if dates and not drop_date:
                msgs.insert(u, date_message(dates))
            if context:
                msgs.insert(u, context_message(context))
            new["messages"] = msgs
        else:
            stable = first["content"]
    _note_changes(stable, new.get("tools"), (_profile(), str(platform or "")))
    return {"request": new, "source": "llama-cache", "reason": "byte-stable prompt prefix"}


def _profile() -> str:
    """The current Hermes profile's name ("default" for ~/.hermes), for labels and settings."""
    try:
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
        return "default" if home.name == ".hermes" else home.name
    except Exception:
        return ""
