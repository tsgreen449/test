"""Re-export of the upstream Anomaly Transformer backbone for the import
path that ``MSSAD.py`` uses."""

from Anomaly_Transformer.model.AnomalyTransformer import AnomalyTransformer

__all__ = ['AnomalyTransformer']
