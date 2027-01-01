"""Time-ordered 24-hour model selection and artifact promotion."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MODELS_DIR
from src.data_pipeline import METRIC_COLUMNS, TRAINING_SOURCES_BY_METRIC, source_verified_history
from src.hopsworks_store import is_configured, last_error as hopsworks_last_error, register_model
from src.sarimax_artifact import CompactSARIMAXArtifact
from src.store import LocalStore

HORIZON = 24
ARTIFACT_PATH = MODELS_DIR / "best_model.joblib"


def _sequence_batch(matrix: np.ndarray, targets: np.ndarray, origins: np.ndarray) -> np.ndarray:
    return np.stack([matrix[index - HORIZON + 1 : index + 1] for index in origins])


def _targets_at_horizon(
    timestamps: pd.Series,
    values: pd.Series,
    horizon: int = HORIZON,
) -> np.ndarray:
    """Align each target to the observation exactly horizon hours later."""
    times = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True, format="mixed", errors="coerce"))
    indexed_values = pd.Series(
        pd.to_numeric(values, errors="coerce").to_numpy(dtype=float),
        index=times,
    )
    return indexed_values.reindex(times + pd.Timedelta(hours=horizon)).to_numpy(dtype=float)


def _circular_errors(metric: str, truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    difference = np.asarray(prediction, dtype=float) - np.asarray(truth, dtype=float)
    if metric == "wind_direction":
        difference = (difference + 180.0) % 360.0 - 180.0
    return difference


def _scores(metric: str, truth: np.ndarray, prediction: np.ndarray, train_truth: np.ndarray) -> dict[str, float | None]:
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if metric in {"aqi", "rain_probability", "humidity", "uv_index"}:
        upper = 500.0 if metric == "aqi" else (12.0 if metric == "uv_index" else 100.0)
        prediction = np.clip(prediction, 0.0, upper)
    if metric in {"precipitation_mm", "wind_speed"}:
        prediction = np.maximum(prediction, 0.0)
    if metric == "wind_direction":
        prediction %= 360.0
    errors = _circular_errors(metric, truth, prediction)
    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    # Keep normalized error interpretable for near-constant bounded metrics
    # such as overnight UV or precipitation probability.
    scale = max(float(np.nanstd(train_truth)), float(np.nanpercentile(train_truth, 95) - np.nanpercentile(train_truth, 5)), 1.0)
    if len(truth) <= 1:
        r2 = None
    elif metric == "wind_direction":
        radians = np.deg2rad(truth)
        center = float(np.rad2deg(np.arctan2(np.mean(np.sin(radians)), np.mean(np.cos(radians)))) % 360.0)
        centered = _circular_errors(metric, truth, np.full_like(truth, center))
        total = float(np.sum(centered**2))
        r2 = 1.0 - float(np.sum(errors**2)) / total if total > 1e-12 else None
    else:
        try:
            r2 = float(r2_score(truth, prediction))
        except ValueError:
            r2 = None
    return {"rmse": rmse, "mae": mae, "r2": r2, "nrmse": rmse / scale}


def _fit_family(family: str, matrix: np.ndarray, series: np.ndarray, targets: np.ndarray, origins: np.ndarray, train_end: int) -> Any:
    if family == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=4.0))
        model.fit(matrix[origins], targets[origins])
        return model
    if family == "random_forest":
        model = RandomForestRegressor(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(matrix[origins], targets[origins])
        return model
    if family == "sarimax":
        observed = series[:train_end]
        if len(observed) < 48:
            raise ValueError("SARIMAX requires at least 48 training observations.")
        return SARIMAX(
            observed,
            order=(1, 0, 0),
            seasonal_order=(1, 0, 0, 24),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False, maxiter=40)
    if family == "lstm":
        from src.lstm_model import fit_lstm

        sequences = _sequence_batch(matrix, targets, origins)
        return fit_lstm(sequences, targets[origins], epochs=10)
    if family == "attention":
        from src.attention_model import fit_attention

        sequences = _sequence_batch(matrix, targets, origins)
        return fit_attention(sequences, targets[origins])
    raise ValueError(f"Unknown model family: {family}")


def _predict(family: str, model: Any, matrix: np.ndarray, targets: np.ndarray, origins: np.ndarray) -> np.ndarray:
    if family in {"ridge", "random_forest"}:
        return np.asarray(model.predict(matrix[origins]), dtype=float).reshape(-1)
    if family == "sarimax":
        steps = 24 + len(origins)
        return np.asarray(model.forecast(steps=steps), dtype=float)[24 : 24 + len(origins)]
    if family == "lstm":
        return np.asarray(model.predict_sequences(_sequence_batch(matrix, targets, origins)), dtype=float).reshape(-1)
    if family == "attention":
        return np.asarray(model.predict_sequences(_sequence_batch(matrix, targets, origins)), dtype=float).reshape(-1)
    if family == "naive_baseline":
        return np.asarray(targets[origins], dtype=float)
    raise ValueError(f"Unknown model family: {family}")


def _load_previous(feature_columns: list[str] | None = None) -> dict[str, Any]:
    if not ARTIFACT_PATH.exists():
        return {}
    try:
        metadata_path = MODELS_DIR / "model_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not metadata.get("training_sources"):
            return {}
        value = joblib.load(ARTIFACT_PATH)
        if not isinstance(value, dict):
            return {}
        if feature_columns is not None and value.get("feature_cols") != feature_columns:
            return {}
        return value
    except Exception:
        return {}


def train() -> dict[str, Any]:
    store = LocalStore()
    frame = source_verified_history(store.read("weather_features"))
    if frame.empty:
        raise SystemExit("No features found. Run scripts/backfill.py first.")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed", errors="coerce")
    if len(frame) < 24 * 3:
        raise SystemExit("At least 72 observed hourly rows are needed for 24-hour training.")

    feature_columns = sorted(
        column for column in frame.select_dtypes(include=[np.number]).columns
        if column not in {"timestamp"}
    )
    matrix_frame = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    matrix_frame = matrix_frame.fillna(matrix_frame.median()).fillna(0.0)
    matrix = matrix_frame.to_numpy(dtype=float)
    previous_bundle = _load_previous(feature_columns)
    previous_models = previous_bundle.get("models", {})
    candidates = ("ridge", "random_forest", "sarimax", "lstm", "attention")
    family_results: dict[str, dict[str, Any]] = {name: {"per_metric": {}, "status": "available"} for name in candidates}
    selected_models: dict[str, dict[str, Any]] = {}
    per_metric: dict[str, dict[str, Any]] = {}
    baseline_scores: dict[str, dict[str, float | None]] = {}
    prediction_intervals: dict[str, dict[str, Any]] = {}
    training_sources: dict[str, list[str]] = {}

    for metric in METRIC_COLUMNS:
        source_column = f"{metric}_source"
        if metric not in frame or source_column not in frame:
            continue
        metric_sources = frame[source_column].fillna("").astype(str)
        allowed_sources = TRAINING_SOURCES_BY_METRIC.get(metric, set())
        source_mask = metric_sources.isin(allowed_sources)
        training_sources[metric] = sorted(metric_sources.loc[source_mask].unique().tolist())
        series = (
            pd.to_numeric(frame[metric], errors="coerce").where(source_mask)
            .to_numpy(dtype=float)
        )
        target_series = _targets_at_horizon(frame["timestamp"], pd.Series(series, index=frame.index))
        valid_origins = np.flatnonzero(np.isfinite(series) & np.isfinite(target_series))
        valid_origins = valid_origins[valid_origins >= HORIZON - 1]
        if len(valid_origins) < 48:
            continue
        split = max(24, int(len(valid_origins) * 0.8))
        split = min(split, len(valid_origins) - 1)
        train_origins, validation_origins = valid_origins[:split], valid_origins[split:]
        if len(validation_origins):
            train_origins = train_origins[train_origins + HORIZON <= validation_origins[0]]
        if not len(train_origins):
            continue
        train_truth = target_series[train_origins]
        truth = target_series[validation_origins]
        baseline = series[validation_origins]
        baseline_scores[metric] = _scores(metric, truth, baseline, train_truth)
        scored: list[tuple[str, Any, dict[str, float | None]]] = []

        for family in candidates:
            try:
                if family == "lstm":
                    import torch  # noqa: F401
                model = _fit_family(family, matrix, series, target_series, train_origins, int(validation_origins[0]))
                prediction = _predict(family, model, matrix, target_series, validation_origins)
                scores = _scores(metric, truth, prediction, train_truth)
                scored.append((family, model, scores))
                family_results[family]["per_metric"][metric] = scores
            except ImportError as exc:
                family_results[family]["status"] = "skipped: PyTorch is not installed"
                family_results[family]["reason"] = str(exc)
            except Exception as exc:
                family_results[family]["per_metric"][metric] = {"status": "failed", "reason": str(exc)}

        old_entry = previous_models.get(metric, {})
        old_family = old_entry.get("family")
        old_scores = None
        if old_family == "naive_baseline":
            old_scores = baseline_scores[metric]
        elif old_family:
            old_candidate = next((item for item in scored if item[0] == old_family), None)
            if old_candidate:
                old_scores = old_candidate[2]

        scored.sort(key=lambda item: float(item[2]["nrmse"] or float("inf")))
        winner = scored[0] if scored else None
        best_baseline = float(baseline_scores[metric]["nrmse"] or float("inf"))
        if winner and float(winner[2]["nrmse"] or float("inf")) < best_baseline:
            family, estimator, winner_scores = winner
            if old_scores and float(old_scores["nrmse"] or float("inf")) <= float(winner_scores["nrmse"] or float("inf")):
                selected_models[metric] = old_entry
                per_metric[metric] = {**old_scores, "family": old_family, "promoted": False, "reason": "Existing model retained; candidate did not improve validation nRMSE."}
            else:
                final_origins = valid_origins
                final_estimator = _fit_family(family, matrix, series, target_series, final_origins, len(series))
                selected_models[metric] = {"family": family, "estimator": final_estimator}
                per_metric[metric] = {**winner_scores, "family": family, "promoted": True, "reason": "Candidate beat the 24-hour naive baseline and current model."}
        elif old_scores and old_family != "naive_baseline":
            selected_models[metric] = old_entry
            per_metric[metric] = {**old_scores, "family": old_family, "promoted": False, "reason": "Existing model retained; candidate did not beat its validation score."}
        elif winner:
            family, _, winner_scores = winner
            final_estimator = _fit_family(family, matrix, series, target_series, valid_origins, len(series))
            selected_models[metric] = {"family": family, "estimator": final_estimator}
            per_metric[metric] = {
                **winner_scores,
                "family": family,
                "promoted": False,
                "reason": "Best trained candidate selected; it did not beat the 24-hour naive baseline.",
            }
        else:
            selected_models[metric] = {"family": "naive_baseline", "estimator": None}
            per_metric[metric] = {**baseline_scores[metric], "family": "naive_baseline", "promoted": False, "reason": "No trained candidate was available; using the 24-hour naive baseline."}

        selected_family = selected_models[metric].get("family", "naive_baseline")
        if selected_family == "naive_baseline":
            interval_prediction = baseline
        else:
            selected_candidate = next((item for item in scored if item[0] == selected_family), None)
            if selected_candidate is None:
                interval_prediction = baseline
                selected_family = "naive_baseline"
            else:
                interval_prediction = _predict(
                    selected_family, selected_candidate[1], matrix, target_series, validation_origins
                )
        residuals = -_circular_errors(
            metric, truth, np.asarray(interval_prediction, dtype=float)
        )
        finite_residuals = residuals[np.isfinite(residuals)]
        if len(finite_residuals):
            prediction_intervals[metric] = {
                "lower_error": float(np.quantile(finite_residuals, 0.05)),
                "upper_error": float(np.quantile(finite_residuals, 0.95)),
                "coverage": 0.90,
                "validation_rows": int(len(finite_residuals)),
                "family": selected_family,
            }

    if not selected_models:
        raise SystemExit("No metric had enough source-verified historical rows to train. Run scripts/backfill.py first.")
    overall = {
        "rmse": float(np.mean([value["rmse"] for value in per_metric.values()])),
        "mae": float(np.mean([value["mae"] for value in per_metric.values()])),
        "r2": float(np.nanmean([value["r2"] for value in per_metric.values() if value["r2"] is not None])) if any(value["r2"] is not None for value in per_metric.values()) else None,
        "nrmse": float(np.mean([value["nrmse"] for value in per_metric.values()])),
        "per_metric": per_metric,
        "prediction_intervals": prediction_intervals,
        "training_sources": training_sources,
        "naive_baseline": baseline_scores,
    }
    family_summary: dict[str, Any] = {}
    for family, details in family_results.items():
        values = [score for score in details["per_metric"].values() if "rmse" in score]
        family_summary[family] = {
            "status": details["status"],
            "rmse": float(np.mean([v["rmse"] for v in values])) if values else None,
            "mae": float(np.mean([v["mae"] for v in values])) if values else None,
            "r2": float(np.nanmean([v["r2"] for v in values if v["r2"] is not None])) if any(v["r2"] is not None for v in values) else None,
            "nrmse": float(np.mean([v["nrmse"] for v in values])) if values else None,
            "per_metric": details["per_metric"],
        }

    for metric, entry in list(selected_models.items()):
        if (
            entry.get("family") == "sarimax"
            and entry.get("estimator") is not None
            and not isinstance(entry["estimator"], CompactSARIMAXArtifact)
        ):
            selected_models[metric] = {
                **entry,
                "estimator": CompactSARIMAXArtifact.from_results(entry["estimator"]),
            }

    trained_at = pd.Timestamp.now(tz="UTC").isoformat()
    bundle = {"trained_at": trained_at, "horizon_hours": HORIZON, "feature_cols": feature_columns, "models": selected_models}
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, ARTIFACT_PATH, compress=3)
    metadata = {
        "best_model": "per_metric_champion",
        "artifact_path": ARTIFACT_PATH.name,
        "trained_at": trained_at,
        "feature_cols": feature_columns,
        "rows": len(frame),
        "horizon_hours": HORIZON,
        "validation_summary": overall,
        "metrics": family_summary,
        "per_metric": per_metric,
        "prediction_intervals": prediction_intervals,
        "training_sources": training_sources,
        "data_baseline": {
            metric: {
                "mean": float(pd.to_numeric(frame[metric], errors="coerce").mean()),
                "std": max(float(pd.to_numeric(frame[metric], errors="coerce").std()), 1e-6),
                "sample": pd.to_numeric(frame[metric], errors="coerce").dropna().tail(720).round(4).tolist(),
            }
            for metric in METRIC_COLUMNS if metric in frame and pd.to_numeric(frame[metric], errors="coerce").notna().any()
        },
    }
    metadata["hopsworks_registered"] = False
    if is_configured():
        with TemporaryDirectory(prefix="agentweather-registry-") as temporary_dir:
            registry_dir = Path(temporary_dir)
            joblib.dump(bundle, registry_dir / "model.joblib", compress=3)
            (registry_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2, default=str), encoding="utf-8"
            )
            metadata["hopsworks_registered"] = register_model(
                str(registry_dir),
                {"rmse": overall["rmse"], "mae": overall["mae"], "r2": overall["r2"], "nrmse": overall["nrmse"]},
            )
        metadata["hopsworks_error"] = hopsworks_last_error() or None
    else:
        metadata["hopsworks_error"] = "HOPSWORKS_API_KEY and HOPSWORKS_PROJECT are not configured."
    (MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    store.append_jsonl("training_runs", {
        "trained_at": trained_at,
        "candidate_best": "per_metric_champion",
        "best_model": "per_metric_champion",
        "candidate_nrmse": overall["nrmse"],
        "promoted": any(value["promoted"] for value in per_metric.values()),
        "rows": len(frame),
        "per_metric": per_metric,
        "family_scores": {key: value["nrmse"] for key, value in family_summary.items()},
    })
    concise = {
        "trained_at": trained_at,
        "rows": len(frame),
        "artifact_path": str(ARTIFACT_PATH),
        "artifact_size_mb": round(ARTIFACT_PATH.stat().st_size / (1024 * 1024), 2),
        "hopsworks_registered": metadata["hopsworks_registered"],
        "per_metric": {
            metric: {
                key: value.get(key)
                for key in ("family", "rmse", "mae", "r2", "nrmse", "promoted")
            }
            for metric, value in per_metric.items()
        },
    }
    print(json.dumps(concise, indent=2, default=str))
    return metadata


if __name__ == "__main__":
    train()
