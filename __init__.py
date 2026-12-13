"""llama-cache: keep llama-server from reprocessing the same prompt start over and over.

Two parts, both per profile:
- prefix.py makes the start of every prompt (system prompt and tools) byte-identical across sessions;
- cache.py keeps a library of those starts saved on the server and loads the right one back into
  the slot whenever a conversation starts there, instead of processing it again.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register(ctx) -> None:
    from .cache import CACHE

    ctx.register_middleware("llm_request", CACHE.on_request)
    ctx.register_hook("post_api_request", CACHE.after_request)
    ctx.register_hook("on_session_end", CACHE.on_session_end)
    try:
        from . import cli
        ctx.register_cli_command(name="llama-cache", help="Show or clear the saved prompt starts",
                                 setup_fn=cli.register_cli, handler_fn=cli.dispatch)
    except Exception:
        logger.warning("llama-cache: failed to register its command", exc_info=True)
