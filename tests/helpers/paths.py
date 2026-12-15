from pathlib import Path


REPO_ROOT: Path = Path(__file__).resolve().parents[2]
TEST_ROOT: Path = REPO_ROOT / "tests"
FIXTURE_ROOT: Path = TEST_ROOT / "fixtures"
