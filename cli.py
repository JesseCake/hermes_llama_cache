"""``hermes llama-cache status|clear``: what the library holds, and emptying it."""

from __future__ import annotations

import argparse
import time

from .library import Library, Settings, decayed


def register_cli(parser: argparse.ArgumentParser) -> None:
    """Hermes asks for the command's arguments: ``status`` (the default) and ``clear``."""
    subs = parser.add_subparsers(dest="llama_cache_command", required=False)
    subs.add_parser("status", help="List the saved prompt starts, freshest first")
    subs.add_parser("clear", help="Forget every saved start (the server's files are reused later)")
    parser.set_defaults(func=dispatch)


def _settings() -> Settings:
    """The current profile's settings, for the status heading."""
    try:
        from hermes_cli.config import read_raw_config_readonly
        return Settings.from_config(read_raw_config_readonly().get("llama_cache"))
    except Exception:
        return Settings()


def _ago(t: float) -> str:
    """"3m ago", "2h ago"..."""
    s = max(0, int(time.time() - t))
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if s >= n:
            return f"{s // n}{unit} ago"
    return f"{s}s ago"


def status(library: Library, settings: Settings) -> int:
    """Print each server's saved starts, freshest first."""
    data = library.snapshot()
    now = time.time()
    keep = settings.keep if isinstance(settings.keep, list) else ("all" if settings.keep else "none")
    print(f"llama-cache: {settings.starts_per_agent} saved start per agent, a safety cap of "
          f"{settings.max_snapshots} per server; kept in this profile: {', '.join(keep) if isinstance(keep, list) else keep}; "
          f"never saved: {', '.join(settings.skip_platforms) or 'nothing'}; home agents primed after "
          f"{settings.prime_idle_seconds:g} s"
          f"{'' if settings.enabled else '  (off in this profile)'}")
    if not data["servers"]:
        print("Nothing saved yet.")
    for root, srv in data["servers"].items():
        entries = srv.get("entries", {})
        print(f"\n{root}: {len(entries)} saved, {len(srv.get('seen', {}))} seen once")
        rows = sorted(entries.values(), key=lambda e: -decayed(e["score"], e["scored_at"], now,
                                                               settings.half_life_hours))
        for e in rows:
            fresh = decayed(e["score"], e["scored_at"], now, settings.half_life_hours)
            print(f"  {e.get('label', '?'):28s} {e['tokens']:>7,} tokens {e.get('bytes', 0) / 1e6:6.0f} MB  "
                  f"freshness {fresh:5.2f}  {e.get('hits', 0):>4} loads  last {_ago(e['last_used'])}  "
                  f"{e['file']}{'  keep' if e.get('keep') else ''}")
    return 0


def dispatch(args: argparse.Namespace) -> int:
    """Run ``hermes llama-cache <status|clear>``."""
    library = Library()
    cmd = getattr(args, "llama_cache_command", None)
    if cmd == "clear":
        n = library.clear()
        print(f"Forgot {n} saved start(s). Their files on the server are overwritten as new ones are saved.")
        return 0
    return status(library, _settings())
