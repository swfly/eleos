#!/usr/bin/env python3
"""Render an Eleos transcript JSONL file into a readable Markdown conversation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eleos.core.transcript import render_transcript_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path, help="input transcript.jsonl")
    parser.add_argument(
        "-o", "--output", type=Path, help="output Markdown path (default: conversation.md beside input)"
    )
    parser.add_argument(
        "--metadata", type=Path, help="optional JSON object merged into the document context"
    )
    args = parser.parse_args()

    metadata = None
    if args.metadata:
        value = json.loads(args.metadata.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            parser.error("--metadata must contain a JSON object")
        metadata = value

    output = render_transcript_file(args.transcript, args.output, metadata)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
