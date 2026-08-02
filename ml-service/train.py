"""Train the Britone British-English accent proximity model."""

from __future__ import annotations

import json

from accent_model import train_and_save


def main() -> None:
    meta = train_and_save(samples_per_class=48)
    print("Trained British accent proximity model.")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
