"""Recompute the paired 30-match score from the frozen files or a fresh run."""
import argparse
import json
from pathlib import Path

from paired import digest, evaluate, read

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=Path, default=HERE / "v18.json")
    parser.add_argument("--points", type=Path, default=HERE / "points.json")
    args = parser.parse_args()
    points = read(args.points)
    if points["v18_sha256"] != digest(args.boxes):
        raise SystemExit("Point predictions refer to a different detector run")
    registration = read(HERE / "registration.json")
    if points["checkpoint_sha256"] != registration["checkpoint_sha256"]:
        raise SystemExit("Point checkpoint differs from the frozen registration")
    result = evaluate(read(HERE / "annotations.json"), read(args.boxes), points, registration)
    expected = read(HERE / "paired.json")
    print(json.dumps(result["summary"], indent=2))
    if any(value != expected[key] for key, value in result.items()):
        raise SystemExit("Per-match results differ from the published evaluation")


if __name__ == "__main__":
    main()
