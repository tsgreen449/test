"""Re-export of the upstream AOC backbone for the import path
``models.AOC.network.model`` that ``MSSAD.py`` uses."""

from AOC.network.model import base_Model

__all__ = ['base_Model']
