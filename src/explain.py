"""SHAP explanations for active tabular estimators."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _explanation_inputs(
    model: dict[str, Any] | None,
    meta: dict[str, Any],
    features: pd.DataFrame,
    target_metric: str,
):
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
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed", errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    frame = frame.loc[frame["timestamp"] <= pd.Timestamp.now(tz="UTC").floor("h")]
    if frame.empty:
        return None, "No source-verified historical feature rows are available for explanation."
    numeric = frame.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    medians = numeric.median().fillna(0.0)
    numeric = numeric.fillna(medians)
    return {
        "estimator": estimator,
        "feature_cols": feature_cols,
        "background": numeric.tail(min(168, len(numeric))).reset_index(drop=True),
        "latest": numeric.iloc[[-1]].copy(),
    }, "ok"


def compute_shap_explanation(
    model: dict[str, Any] | None,
    meta: dict[str, Any],
    features: pd.DataFrame,
    target_metric: str,
):
    """Return sampled global and latest-row SHAP values for active tabular estimators."""
    inputs, status = _explanation_inputs(model, meta, features, target_metric)
    if inputs is None:
        return None, status

    estimator = inputs["estimator"]
    feature_cols = inputs["feature_cols"]
    background = inputs["background"]
    latest = inputs["latest"]
    try:
        import shap

        background_values = background.to_numpy(dtype=float)
        explain_values = background.tail(min(24, len(background))).to_numpy(dtype=float)
        explainer = shap.Explainer(
            estimator.predict,
            background_values,
            algorithm="permutation",
        )
        max_evals = max(2 * len(feature_cols) + 1, 1)
        global_shap = explainer(explain_values, max_evals=max_evals)
        local_shap = explainer(latest.to_numpy(dtype=float), max_evals=max_evals)
        global_values = np.asarray(global_shap.values, dtype=float)
        local_values = np.asarray(local_shap.values, dtype=float).reshape(-1)
        baseline_values = np.asarray(global_shap.base_values, dtype=float).reshape(-1)
        predicted = float(np.asarray(estimator.predict(latest.to_numpy(dtype=float)), dtype=float).reshape(-1)[0])
    except ImportError:
        return None, "SHAP is not installed in this environment. Install requirements-pipeline.txt to enable explanations."
    except Exception as exc:
        return None, f"SHAP explanation failed: {type(exc).__name__}: {exc}"

    global_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": np.mean(np.abs(global_values), axis=0),
    }).sort_values("mean_abs_shap", ascending=False).head(15).reset_index(drop=True)
    local_df = pd.DataFrame({
        "feature": feature_cols,
        "shap_value": local_values,
    }).sort_values("shap_value", key=lambda values: values.abs(), ascending=False).head(15).reset_index(drop=True)
    top_feature = str(global_df.iloc[0]["feature"]) if not global_df.empty else feature_cols[0]
    return {
        "method": "SHAP permutation explainer",
        "base_value": float(np.mean(baseline_values)),
        "predicted_value": predicted,
        "top_feature": top_feature,
        "global_importance": global_df,
        "local_explanation": local_df,
    }, "ok"


def compute_lime_explanation(
    model: dict[str, Any] | None,
    meta: dict[str, Any],
    features: pd.DataFrame,
    target_metric: str,
):
    """Return local LIME feature weights for an active tabular estimator."""
    inputs, status = _explanation_inputs(model, meta, features, target_metric)
    if inputs is None:
        return None, status

    estimator = inputs["estimator"]
    feature_cols = inputs["feature_cols"]
    background = inputs["background"]
    latest = inputs["latest"]
    try:
        from lime.lime_tabular import LimeTabularExplainer

        explainer = LimeTabularExplainer(
            training_data=background.to_numpy(dtype=float),
            feature_names=feature_cols,
            mode="regression",
            discretize_continuous=False,
            random_state=42,
        )
        explanation = explainer.explain_instance(
            latest.to_numpy(dtype=float).reshape(-1),
            estimator.predict,
            num_features=min(15, len(feature_cols)),
            num_samples=256,
        )
        weights = explanation.local_exp.get(1) or next(iter(explanation.local_exp.values()), [])
        local_df = pd.DataFrame(
            [
                {"feature": feature_cols[index], "lime_weight": float(weight)}
                for index, weight in weights
                if 0 <= index < len(feature_cols)
            ],
            columns=["feature", "lime_weight"],
        ).sort_values("lime_weight", key=lambda values: values.abs(), ascending=False).reset_index(drop=True)
        predicted = float(np.asarray(estimator.predict(latest.to_numpy(dtype=float)), dtype=float).reshape(-1)[0])
    except ImportError:
        return None, "LIME is not installed in this environment. Install requirements-pipeline.txt to enable explanations."
    except Exception as exc:
        return None, f"LIME explanation failed: {type(exc).__name__}: {exc}"
    return {
        "method": "LIME tabular explainer",
        "predicted_value": predicted,
        "local_explanation": local_df,
    }, "ok"
