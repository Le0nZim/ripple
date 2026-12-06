#!/usr/bin/env python3
"""Import each named module and print the ones that fail.

Usage: python scripts/lib/check_modules.py numpy scipy cv2 ...
Prints one line "MISSING: <names>" (empty list when all import). Warnings that
packages print while importing go to other lines, so callers read only this one.
"""

import importlib
import sys

missing = []
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception:
        missing.append(name)
print("MISSING: " + " ".join(missing))
