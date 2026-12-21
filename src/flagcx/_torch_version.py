"""Torch compatibility check shared by the wheel build and package import."""

from packaging.version import InvalidVersion, Version


def validate_torch_version(version):
    # Vendor wheels may append a private build identifier after '+'.
    try:
        release = Version(version.partition("+")[0]).release[:2]
    except InvalidVersion as error:
        raise RuntimeError(
            f"Cannot determine PyTorch version from {version!r}. "
            "The FlagCX Torch backend requires PyTorch >= 2.9."
        ) from error
    if release < (2, 9):
        raise RuntimeError(f"The FlagCX Torch backend requires PyTorch >= 2.9, found {version}")
    return release
