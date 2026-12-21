"""Torch compatibility check shared by the wheel build and package import."""

from packaging.version import InvalidVersion, Version


def validate_torch_version(version):
    # Vendor wheels may append a private build identifier after '+'.
    try:
        parsed = Version(version.partition("+")[0])
    except InvalidVersion as error:
        raise RuntimeError(
            f"Cannot determine PyTorch version from {version!r}. "
            "The FlagCX Torch backend requires PyTorch >= 2.9."
        ) from error
    if parsed < Version("2.9"):
        raise RuntimeError(f"The FlagCX Torch backend requires PyTorch >= 2.9, found {version}")
    return parsed.release[:2]
