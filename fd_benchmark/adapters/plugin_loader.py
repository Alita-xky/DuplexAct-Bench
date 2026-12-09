"""Load an adapter class named in the config as ``"module.path:ClassName"`` (release addition).

Config shape (see docs/ADD_A_MODEL.md)::

    sample_rate: 16000          # recorder rate; always passed to the adapter
    chunk_ms: 80                # input chunk length; passed unless the model section sets it
    adapter:
      type: "my_team.duplex:MyAdapter"        # or "path/to/my_adapter.py:MyAdapter"
    model:                      # keyword arguments for MyAdapter(...)
      url: ws://127.0.0.1:9000/duplex
      api_key_env: MY_MODEL_API_KEY

The keyword arguments are the ``model:`` section (``adapter.model:`` is accepted as well) with a
``type`` key removed, plus ``sample_rate`` and ``chunk_ms`` from the top level of the config.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Any

OPENAI_REALTIME_COMPAT = "fd_benchmark.adapters.openai_realtime_compat:OpenAIRealtimeCompatAdapter"

REQUIRED_METHODS = ("start_session", "send_input", "drain_output", "end_session")


def load_adapter_class(spec: str) -> type:
    """Import ``module.path:ClassName`` or ``path/to/file.py:ClassName``."""
    module_part, sep, class_name = spec.rpartition(":")
    if not sep or not module_part or not class_name:
        raise ValueError(f"adapter type {spec!r} must look like 'package.module:ClassName'")
    if module_part.endswith(".py") or "/" in module_part:
        path = Path(module_part).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.is_file():
            raise FileNotFoundError(f"adapter file not found: {path}")
        mod_name = f"fd_plugin_{path.stem}"
        loader_spec = importlib.util.spec_from_file_location(mod_name, path)
        if loader_spec is None or loader_spec.loader is None:
            raise ImportError(f"cannot load adapter module from {path}")
        module = importlib.util.module_from_spec(loader_spec)
        sys.modules[mod_name] = module
        loader_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_part)
    try:
        cls = getattr(module, class_name)
    except AttributeError as exc:
        raise ImportError(f"{module_part!r} has no attribute {class_name!r}") from exc
    if not inspect.isclass(cls):
        raise TypeError(f"{spec!r} is not a class")
    return cls


def plugin_kwargs(config: dict) -> dict[str, Any]:
    """Keyword arguments for a plug-in adapter (model section + sample_rate + chunk_ms)."""
    adapter_cfg = config.get("adapter") or {}
    nested = adapter_cfg.get("model")
    top = config.get("model")
    if nested is not None and top is not None:
        raise ValueError("give the adapter parameters either in `model:` or in `adapter.model:`, not both")
    params = dict(nested if nested is not None else (top or {}))
    if not isinstance(params, dict):
        raise TypeError("the `model:` section must be a mapping of keyword arguments")
    params.pop("type", None)
    sample_rate = int(config.get("sample_rate", 16000))
    if "sample_rate" in params and int(params["sample_rate"]) != sample_rate:
        raise ValueError(
            "`model.sample_rate` differs from the top-level sample_rate (the recorder rate, 16 kHz). "
            "Use input_sample_rate / output_sample_rate for the model's own rates."
        )
    params["sample_rate"] = sample_rate
    params.setdefault("chunk_ms", int(config.get("chunk_ms", 80)))
    return params


def build_plugin_adapter(config: dict, spec: str):
    cls = load_adapter_class(spec)
    adapter = cls(**plugin_kwargs(config))
    missing = [m for m in REQUIRED_METHODS if not callable(getattr(adapter, m, None))]
    if missing:
        raise TypeError(f"{spec}: adapter is missing required methods: {', '.join(missing)}")
    not_async = [m for m in REQUIRED_METHODS if not inspect.iscoroutinefunction(getattr(adapter, m))]
    if not_async:
        raise TypeError(f"{spec}: these methods must be `async def`: {', '.join(not_async)}")
    return adapter
