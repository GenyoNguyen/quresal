"""Materialize the official SKP replay inputs from the checked-in manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


def hydrate_instance(instance: dict) -> dict:
    if "weights" in instance and "values" in instance:
        return instance
    if instance["collection"] != "Jooken":
        raise ValueError(f"Missing coefficients for {instance['id']}")

    request = Request(
        instance["source_url"], headers={"User-Agent": "quresal-benchmark"}
    )
    with urlopen(request, timeout=30) as source:
        raw = source.read()
    if hashlib.sha256(raw).hexdigest() != instance["source_sha256"]:
        raise ValueError(f"Original file checksum mismatch for {instance['id']}")

    lines = raw.decode("utf-8").splitlines()
    item_count = int(lines[0])
    items = [tuple(map(int, line.split())) for line in lines[1:-1]]
    if (
        len(items) != item_count
        or int(lines[-1]) != instance["capacity"]
        or any(len(item) != 3 or item[0] != index for index, item in enumerate(items))
    ):
        raise ValueError(f"Unexpected source format for {instance['id']}")

    return {
        **instance,
        "weights": [weight for _, _, weight in items],
        "values": [value for _, value, _ in items],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = json.loads(args.manifest.read_text(encoding="utf-8"))
    instances = [hydrate_instance(record) for record in records]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(instances, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
