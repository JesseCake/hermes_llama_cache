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
    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


def server_root(base_url: str) -> str:
    """``http://host:8080/v1`` -> ``http://host:8080``."""
    root = (base_url or "").strip().rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


class Server:
    def __init__(self, root: str, api_key: str = ""):
        self.root = root
        self.api_key = api_key or os.getenv("LLAMA_API_KEY", "")
        self._props: Optional[dict] = None
        self._props_at = 0.0

    def _call(self, method: str, path: str, body: Any = None, timeout: float = 10.0) -> Any:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.root + path, data=data, method=method)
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
        if self._props is None or time.monotonic() - self._props_at > 60:
            self._props = self._call("GET", "/props")
            self._props_at = time.monotonic()
        return self._props

    def identity(self) -> str:
        """What a saved state depends on: the model file, the server build and the context size."""
        p = self.props()
        n_ctx = (p.get("default_generation_settings") or {}).get("n_ctx")
        return f"{p.get('model_path')}|{p.get('build_info')}|{n_ctx}"

    # ── slots ────────────────────────────────────────────────────────────────

    def slot(self, slot_id: int) -> Optional[dict]:
        for s in self._call("GET", "/slots"):
            if s.get("id") == slot_id:
                return s
        return None

    def save(self, slot_id: int, filename: str) -> dict:
        return self._call("POST", f"/slots/{slot_id}?action=save", {"filename": filename}, timeout=120)

    def restore(self, slot_id: int, filename: str) -> dict:
        return self._call("POST", f"/slots/{slot_id}?action=restore", {"filename": filename}, timeout=120)

    def prefill(self, slot_id: int, prompt: str) -> dict:
        """Process *prompt* into the slot and generate nothing."""
        return self._call("POST", "/completion", {"prompt": prompt, "n_predict": 0, "id_slot": slot_id,
                                                  "cache_prompt": True}, timeout=900)

    # ── prompts ──────────────────────────────────────────────────────────────

    def render(self, body: dict) -> str:
        return self._call("POST", "/apply-template", body, timeout=30)["prompt"]

    def tokenize(self, text: str) -> list[int]:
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
