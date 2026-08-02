"""CLI entry: python score_cli.py path/to/audio.wav -> JSON on stdout."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from accent_model import score_wav_file


def main() -> int:
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: score_cli.py <audio.wav>"}))
        return 2

    path = Path(sys.argv[1])
    if not path.exists():
        print(json.dumps({"error": f"File not found: {path}"}))
        return 1

    try:
        # Only WAV is supported by the core decoder; convert hint for other formats
        if path.suffix.lower() not in {".wav"}:
            print(
                json.dumps(
                    {
                        "error": "Please upload WAV audio. The web recorder sends WAV automatically.",
                    }
                )
            )
            return 1
        result = score_wav_file(path)
        print(json.dumps(result))
        return 0
    except Exception as exc:  # noqa: BLE001 - surface to API
        print(json.dumps({"error": str(exc)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
