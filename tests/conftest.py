"""Import the plugin as a package (``hermes_llama_cache``, or whatever the folder is called)."""

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))


def plugin(module: str):
    return importlib.import_module(f"{ROOT.name}.{module}")
