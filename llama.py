"""A small llama-server client: the endpoints the cache needs, nothing else."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Optional

# Where a message header starts in a rendered prompt: a special token such as ChatML's <|im_start|>
# or Llama 3's <|start_header_id|>. Cutting just before one keeps the cut's tokens identical to the
# full prompt's (special tokens are split out before anything else is tokenized).
_SPECIAL = re.compile(r"<\|[^<>|\s]{1,40}\|>|<start_of_turn>|<end_of_turn>|\[INST\]|</s>")


class LlamaError(Exception):
    """A failed llama-server call; *status* is the HTTP status, or 0 when the server wasn't reached."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def server_root(base_url: str) -> str:
    """``http://host:8080/v1`` -> ``http://host:8080``."""
    root = (base_url or "").strip().rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


class Server:
    """One llama-server, by its root URL. ``LLAMA_API_KEY`` is sent if set (for ``--api-key``)."""

    def __init__(self, root: str, api_key: str = ""):
        self.root = root
        self.api_key = api_key or os.getenv("LLAMA_API_KEY", "")
        self._props: Optional[dict] = None
        self._props_at = 0.0
        self._drafting = False
        self._drafting_at = -1.0

    def loaded(self) -> bool:
        """Whether the model is loaded. Always True for a plain llama-server. Behind llama-swap
        (``http://host:8080/upstream/MODEL``), any request to the upstream path loads the model,
        swapping out whatever runs instead, so work nobody asked for (priming a slot, reloading after
        a conversation) asks llama-swap's ``/running`` first and leaves a swapped-out model alone."""
        proxy, sep, model = self.root.rpartition("/upstream/")
        if not sep or not model:
            return True
        try:
            running = self._call("GET", "", timeout=3.0, url=proxy + "/running").get("running", [])
        except (LlamaError, AttributeError):
            return False
        return any(r.get("model") == model and r.get("state") == "ready" for r in running)

    def _call(self, method: str, path: str, body: Any = None, timeout: float = 10.0, url: str = "") -> Any:
        """One JSON request; any failure becomes a LlamaError."""
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url or self.root + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            try:
                detail = json.load(exc).get("error", {}).get("message", "")
            except Exception:
                detail = ""
            raise LlamaError(f"{method} {path}: HTTP {exc.code} {detail}".strip(), exc.code) from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise LlamaError(f"{method} {path}: {exc}") from None

    # ── identity ─────────────────────────────────────────────────────────────

    def props(self) -> dict:
        """``/props``: the model, build and settings. Re-read at most once a minute."""
        if self._props is None or time.monotonic() - self._props_at > 60:
            self._props = self._call("GET", "/props")
            self._props_at = time.monotonic()
        return self._props

    def identity(self) -> str:
        """What a saved state depends on: the model file, the server build, the context per slot, the
        number of slots and speculative decoding (an MTP draft context changes what a slot holds).
        A file saved under one identity can't be loaded under another."""
        p = self.props()
        gen = p.get("default_generation_settings") or {}
        if self._drafting_at != self._props_at:          # re-read along with /props, once a minute
            try:
                self._drafting = any(s.get("speculative") for s in self._call("GET", "/slots"))
            except LlamaError:
                self._drafting = False
            self._drafting_at = self._props_at
        spec = (gen.get("params") or {}).get("speculative.types")
        return (f"{p.get('model_path')}|{p.get('build_info')}|{gen.get('n_ctx')}|{p.get('total_slots')}"
                f"|{spec}|{'drafting' if self._drafting else 'no drafting'}")

    # ── slots ────────────────────────────────────────────────────────────────

    def slot(self, slot_id: int) -> Optional[dict]:
        """One slot from ``/slots``: ``id_task`` (its latest job number), ``is_processing``,
        ``n_prompt_tokens``... llama-server doesn't report a slot's text, only these counts."""
        return next((s for s in self.slots() if s.get("id") == slot_id), None)

    def slots(self) -> list:
        """Every slot from ``/slots``."""
        return self._call("GET", "/slots")

    def save(self, slot_id: int, filename: str) -> dict:
        """Write the slot's whole state (KV cache, recurrent state, checkpoints) to *filename* in the
        server's ``--slot-save-path``. Returns ``n_saved`` (tokens) and ``n_written`` (bytes)."""
        return self._call("POST", f"/slots/{slot_id}?action=save", {"filename": filename}, timeout=120)

    def restore(self, slot_id: int, filename: str) -> dict:
        """Load a saved state into the slot, replacing what's there. Returns ``n_restored`` (tokens)."""
        return self._call("POST", f"/slots/{slot_id}?action=restore", {"filename": filename}, timeout=120)

    def erase(self, slot_id: int) -> dict:
        """Empty the slot, giving its room back to a shared pool (``--kv-unified``)."""
        return self._call("POST", f"/slots/{slot_id}?action=erase", {}, timeout=30)

    # ── prompts ──────────────────────────────────────────────────────────────

    def render(self, body: dict) -> str:
        """``/apply-template``: the prompt text the server's chat template makes of *body*."""
        return self._call("POST", "/apply-template", body, timeout=30)["prompt"]

    def tokenize(self, text: str) -> list[int]:
        """``/tokenize`` as the server would for a prompt (special tokens recognised)."""
        return self._call("POST", "/tokenize", {"content": text, "add_special": True,
                                                "parse_special": True}, timeout=60)["tokens"]


def cut_before_header(common: str) -> Optional[str]:
    """*common* (the text two renders share) up to just before its last special token, which is where
    the next message's header starts; None when there's no such token to cut at."""
    last = None
    for m in _SPECIAL.finditer(common):
        last = m
    if last is None or last.start() == 0:
        return None
    return common[:last.start()]


def render_start(server: Server, prefix: list, tools: Optional[list], options: dict) -> tuple[str, int]:
    """The rendered text of *prefix* (the messages every conversation of this agent starts with) and
    its token count, cut where the first message of a conversation would begin.

    Rendered by the server's own template, twice with different stand-in first messages; the text
    both share, cut before the stand-in's header, is the start. Checked by tokenizing: the cut's tokens
    must be the first tokens of the full render, or the start is refused (LlamaError)."""
    def body(text: str) -> dict:
        """A render request: the start, then a stand-in first message."""
        b = {"messages": [*prefix, {"role": "user", "content": text}], **options}
        if tools:
            b["tools"] = tools
        return b

    a = server.render(body("llama-cache probe A"))
    b = server.render(body("llama-cache probe B"))
    start = cut_before_header(os.path.commonprefix([a, b]))
    if not start:
        raise LlamaError("could not find where the conversation starts in the rendered prompt")
    full, cut = server.tokenize(a), server.tokenize(start)
    if full[:len(cut)] != cut:
        raise LlamaError("the start's tokens differ from the full prompt's: not safe to cache")
    return start, len(cut)
