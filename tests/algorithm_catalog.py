"""Dependency-free algorithm discovery shared by unittest and GitHub's job matrix."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = tuple(
    sorted(path.stem for path in (ROOT / "pymarlzooplus/config/algs").glob("*.yaml"))
)
# QTRAN is still registered; its legacy settings are supplied by the existing test fixture.
ALGORITHMS += ("qtran",)


if __name__ == "__main__":
    print(json.dumps(ALGORITHMS))
