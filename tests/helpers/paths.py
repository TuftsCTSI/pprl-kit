"""Name the folders that the tests read, and list Python files."""

from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent.parent
SOURCE_ROOT = TEST_DIR.parent

# The folder with the example project.yml and scenarios.
EXAMPLES = SOURCE_ROOT / "examples"
EXAMPLES_DIR = EXAMPLES / "scenarios"
CONFIG_DIR = TEST_DIR / "configs"
EXPECTED_DIR = TEST_DIR / "expected"


def python_files(*folders: str) -> list[Path]:
    """List every Python module under the repository's ``folders``, in order."""
    return sorted(p for folder in folders for p in (SOURCE_ROOT / folder).rglob("*.py"))
