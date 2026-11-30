#!/usr/bin/env python3
import importlib
import sys

required = ["torch", "torch_geometric", "ogb", "transformers", "sklearn", "numpy", "pandas"]
failed = []
for name in required:
    try:
        module = importlib.import_module(name)
        print(f"OK {name:18s} {getattr(module, '__version__', 'unknown')}")
    except Exception as exc:
        failed.append((name, str(exc)))
for name, error in failed:
    print(f"MISSING {name}: {error}", file=sys.stderr)
sys.exit(bool(failed))
