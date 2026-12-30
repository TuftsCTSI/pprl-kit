"""Name the platforms that pprl installs on, and the tag of its wheel.

pprl is pure Python, but some of its packages are not. Without a wheel for the
computer, such a package is built from source, which fails. So pprl's wheel
names the platforms it supports, and uv and pip refuse it on any other, with a
clear reason.

This module imports nothing, because the build runs it on its own.
"""

# Each platform's tag gives the oldest system that every pinned package has a
# wheel for. For example, manylinux_2_27 is any Linux with glibc 2.27 or later.
PLATFORMS = {
    "Windows on x64": "win_amd64",
    "macOS on Apple silicon": "macosx_11_0_arm64",
    "Linux on x64": "manylinux_2_27_x86_64",
    "Linux on ARM64": "manylinux_2_27_aarch64",
}

# Any Python 3, with no ABI. A wheel's name must give its platforms in order.
WHEEL_TAG = "py3-none-" + ".".join(sorted(PLATFORMS.values()))
