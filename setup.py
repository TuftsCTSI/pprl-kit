"""Build pprl's wheel with the platform tags and data files that pprl names.

Everything else about the build is in pyproject.toml. setuptools tags a
pure Python wheel py3-none-any. Here the wheel names each supported
platform instead, so that it installs only on those (see _platforms). The
wheel's data files are those of _shipped.PACKAGE_DATA, which pprl's code
fingerprint also covers.
"""

import runpy
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel

PACKAGE = Path(__file__).parent / "src" / "pprl_kit"
WHEEL_TAG = runpy.run_path(str(PACKAGE / "_platforms.py"))["WHEEL_TAG"]
PACKAGE_DATA = runpy.run_path(str(PACKAGE / "_shipped.py"))["PACKAGE_DATA"]


class TaggedWheel(bdist_wheel):
    """Build the wheel with WHEEL_TAG, in its file name and its WHEEL file."""

    def get_tag(self) -> tuple[str, str, str]:
        """Return the wheel's Python, ABI and platform tags."""
        python, abi, platforms = WHEEL_TAG.split("-")
        return python, abi, platforms


setup(
    cmdclass={"bdist_wheel": TaggedWheel},
    package_data={"pprl_kit": list(PACKAGE_DATA)},
)
