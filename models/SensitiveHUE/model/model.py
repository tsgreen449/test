"""Re-export of the upstream SensitiveHUE backbone for the import path
that ``MSSAD.py`` uses."""

from SensitiveHUE.sensitive_hue.model import SensitiveHUE  # noqa: F401

__all__ = ["SensitiveHUE"]
