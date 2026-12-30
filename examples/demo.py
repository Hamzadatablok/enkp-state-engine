"""Thin wrapper kept for backward compatibility. Prefer:  enkp-demo"""
import os
import sys

from enkp_state.demo import main

if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raise SystemExit(main(sys.argv[1:] or ["--out", os.path.join(root, "assets", "demo_overview.png")]))
