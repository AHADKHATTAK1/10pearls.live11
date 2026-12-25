"""Compact, serializable SARIMAX forecast artifact."""
from __future__ import annotations

from typing import Any

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX


class CompactSARIMAXArtifact:
    """Persist only the observed series and parameters, not filter histories."""

    def __init__(
        self,
        endog: np.ndarray,
        params: np.ndarray,
        order: tuple[int, int, int],
        seasonal_order: tuple[int, int, int, int],
    ) -> None:
        self.endog = np.asarray(endog, dtype=float).reshape(-1)
        self.params = np.asarray(params, dtype=float).reshape(-1)
        self.order = tuple(int(value) for value in order)
        self.seasonal_order = tuple(int(value) for value in seasonal_order)

    @classmethod
    def from_results(cls, results: Any) -> "CompactSARIMAXArtifact":
        model = results.model
        return cls(
            endog=np.asarray(model.endog, dtype=float),
            params=np.asarray(results.params, dtype=float),
            order=model.order,
            seasonal_order=model.seasonal_order,
        )

    def forecast(self, steps: int = 1) -> np.ndarray:
        model = SARIMAX(
            self.endog,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        results = model.filter(self.params)
        return np.asarray(results.forecast(steps=steps), dtype=float)
