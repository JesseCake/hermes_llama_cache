"""llama-cache: keep llama-server from reprocessing the same prompt start over and over.

- prefix.py makes the start of every prompt (system prompt, tools, context block) byte-identical
  across sessions;
- cache.py decides before each request whether the slot already holds it, loads it from the library
  if not, saves new starts after their first request, and saves a long conversation before another
  agent or a side job takes its slot;
- library.py is the index of saved starts and slot records; llama.py talks to llama-server;
  cli.py is ``hermes llama-cache status|clear``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register(ctx) -> None:
    """Hermes plugin entry point: the request middleware, two hooks, and the command.

    Not ``on_session_end``: Hermes sends it at the end of every turn, not of a conversation, and
    reloading the start then threw away the conversation in the slot after each reply (a 470 MB
    read, and the next turn re-reading everything said so far). Plugins that know when a
    conversation is over call ``reload_last_start`` themselves."""
    from .cache import CACHE

    ctx.register_middleware("llm_request", CACHE.on_request)
    ctx.register_hook("post_api_request", CACHE.after_request)
    ctx.register_hook("pre_auxiliary_call", CACHE.before_side_job)
    try:
        from . import cli
        ctx.register_cli_command(name="llama-cache", help="Show or clear the saved prompt starts",
                                 setup_fn=cli.register_cli, handler_fn=cli.dispatch)
    except Exception:
        logger.warning("llama-cache: failed to register its command", exc_info=True)
