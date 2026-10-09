"""SHAP explanation for the feature-based (Random Forest) branch.

SHAP values are computed on the *exact* model bundle and preprocessing used by
``PhishingPredictor`` (same feature order, same optional scaler). The method is
``shap.KernelExplainer`` with the training-set medians as the single baseline
row, so values read as "how far this feature moved the phishing probability
from a typical URL", in probability points. KernelExplainer is model-agnostic
(it also works through probability calibration) and **approximate**: it samples
feature coalitions (``nsamples``), so values can vary slightly between calls.

This explains the feature branch only. It does not explain the LSTM.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from src.features.url_features import extract_features, features_to_vector
from src.ml.predictor import describe_feature

__all__ = ["ExplanationUnavailableError", "rf_shap"]


class ExplanationUnavailableError(RuntimeError):
    """The optional ``shap`` package is not installed."""


def rf_shap(predictor, url: str, limit: int = 8, nsamples: int = 300) -> Dict[str, Any]:
    try:
        import shap
    except ImportError as error:
        raise ExplanationUnavailableError(
            "SHAP is not installed. Run `pip install shap` to enable it."
        ) from error

    bundle = predictor.load()
    names = list(bundle["feature_names"])
    features = extract_features(url)
    x = np.asarray([features_to_vector(features, names)], dtype=float)
    medians = bundle.get("feature_medians", {})
    baseline = np.asarray([[float(medians.get(n, 0.0)) for n in names]], dtype=float)
    model, scaler = bundle["model"], bundle.get("scaler")
    scaled = bool(bundle.get("requires_scaling")) and scaler is not None

    def predict_fn(matrix):
        matrix = np.asarray(matrix, dtype=float)
        if scaled:
            matrix = scaler.transform(matrix)
        return model.predict_proba(matrix)[:, 1]

    explainer = shap.KernelExplainer(predict_fn, baseline)
    values = np.asarray(explainer.shap_values(x, nsamples=nsamples, silent=True)).reshape(-1)[: len(names)]

    ranked = sorted(range(len(names)), key=lambda i: -abs(values[i]))[:limit]
    return {
        "method": "SHAP (KernelExplainer, baseline = training medians, approximate)",
        "base_probability": float(predict_fn(baseline)[0]),
        "output_probability": float(predict_fn(x)[0]),
        "contributions": [
            {"feature": names[i], "label": describe_feature(names[i]),
             "value": features.get(names[i], 0.0), "shap": round(float(values[i]) * 100, 3)}
            for i in ranked
        ],
    }
