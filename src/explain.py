"""Model-agnostic permutation explanations for promoted tabular estimators."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_shap_explanation(model: dict[str, Any] | None, meta: dict[str, Any], features: pd.DataFrame, target_metric: str):
    """Return global permutation impact and local feature ablations.

    The results are explicitly labelled as permutation impact, not SHAP values.
    """
    if not model:
        return None, "No promoted model bundle is available. Run scripts/train.py."
    entry = model.get("models", {}).get(target_metric, {})
    estimator = entry.get("estimator")
    family = entry.get("family", "unknown")
    feature_cols = model.get("feature_cols") or meta.get("feature_cols") or []
    if estimator is None or family not in {"ridge", "random_forest"}:
        return None, f"Feature-level attribution is unavailable for the active {family} model."
    if features.empty or "timestamp" not in features or not feature_cols:
        return None, "No compatible feature rows are available."

    frame = features.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    frame = frame.loc[frame["timestamp"] <= pd.Timestamp.now(tz="UTC").floor("h")]
    if frame.empty:
        return None, "No observed feature rows are available for explanation."
    numeric = frame.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    medians = numeric.median().fillna(0.0)
    numeric = numeric.fillna(medians)
    background = numeric.tail(min(168, len(numeric))).reset_index(drop=True)
    latest = numeric.iloc[[-1]].copy()
    try:
        baseline = np.asarray(estimator.predict(background.to_numpy(dtype=float)), dtype=float).reshape(-1)
        predicted = float(np.asarray(estimator.predict(latest.to_numpy(dtype=float)), dtype=float).reshape(-1)[0])
    except Exception as exc:
        return None, f"Estimator prediction failed: {type(exc).__name__}: {exc}"

    rng = np.random.default_rng(42)
    global_rows: list[dict[str, Any]] = []
    local_rows: list[dict[str, Any]] = []
    for feature in feature_cols:
        permuted = background.copy()
        permuted[feature] = rng.permutation(permuted[feature].to_numpy())
        try:
            shuffled = np.asarray(estimator.predict(permuted.to_numpy(dtype=float)), dtype=float).reshape(-1)
            impact = float(np.mean(np.abs(shuffled - baseline)))
        except Exception:
            impact = 0.0
        global_rows.append({"feature": feature, "mean_abs_shap": impact, "permutation_impact": impact})
        counterfactual = latest.copy()
        counterfactual.loc[:, feature] = medians.get(feature, 0.0)
        try:
            ablated = float(np.asarray(estimator.predict(counterfactual.to_numpy(dtype=float)), dtype=float).reshape(-1)[0])
            contribution = predicted - ablated
        except Exception:
            contribution = 0.0
        local_rows.append({"feature": feature, "shap_value": contribution, "permutation_impact": contribution})

    global_df = pd.DataFrame(global_rows).sort_values("mean_abs_shap", ascending=False).head(15).reset_index(drop=True)
    local_df = pd.DataFrame(local_rows).sort_values("shap_value", key=lambda values: values.abs(), ascending=False).head(15).reset_index(drop=True)
    top_feature = str(global_df.iloc[0]["feature"]) if not global_df.empty else feature_cols[0]
    dependence = pd.DataFrame({
        "feature_value": background[top_feature].to_numpy(dtype=float),
        "shap_value": baseline - float(np.mean(baseline)),
    })
    return {
        "method": "permutation impact (model-agnostic; not SHAP values)",
        "base_value": float(np.mean(baseline)),
        "predicted_value": predicted,
        "top_feature": top_feature,
        "global_importance": global_df,
        "local_explanation": local_df,
        "dependence": dependence,
    }, "ok"
