#!/usr/bin/env python3
"""Render an Eleos session directory (transcript plus artifacts) as self-contained HTML."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eleos.core.session_renderer import render_session_html


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path, help="archived .eleos/sessions/<session-id> directory")
    parser.add_argument("-o", "--output", type=Path, help="output HTML path")
    args = parser.parse_args()
    print(render_session_html(args.session_dir, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
