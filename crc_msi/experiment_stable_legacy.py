from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import experiment_calibration_legacy as _core


_last_fit_metadata: dict | None = None
_original_run_one_model = _core._run_one_model
_original_write_markdown_report = _core.write_markdown_report


def _stable_platt_fit(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    l2_strength: float = 1e-4,
    max_iterations: int = 200,
    tolerance: float = 1e-8,
) -> dict:
    """Fit finite Platt parameters with prespecified smoothing and L2.

    Targets follow Platt's class-count smoothing:
    positive=(N+ + 1)/(N+ + 2), negative=1/(N- + 2).
    Only the slope is L2 penalized; the intercept remains prevalence-aware.
    """
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    base = {
        "method": "platt_class_count_target_smoothing_with_l2",
        "l2_strength": float(l2_strength),
        "max_iterations": int(max_iterations),
        "tolerance": float(tolerance),
        "n": int(len(y)),
        "positives": positives,
        "negatives": negatives,
    }

    def fallback(reason: str, iterations: int = 0) -> dict:
        return {
            **base,
            "status": "fallback_identity",
            "converged": False,
            "iterations": int(iterations),
            "reason": reason,
            "slope": 1.0,
            "intercept": 0.0,
            "positive_target": None,
            "negative_target": None,
        }

    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) == 0:
        return fallback("invalid calibration arrays")
    if positives == 0 or negatives == 0:
        return fallback("both calibration outcome classes are required")
    if not np.all(np.isfinite(x)):
        return fallback("calibration logits contain non-finite values")

    positive_target = (positives + 1.0) / (positives + 2.0)
    negative_target = 1.0 / (negatives + 2.0)
    targets = np.where(y == 1, positive_target, negative_target)
    target_mean = float(targets.mean())
    beta = np.asarray(
        [0.0, math.log(target_mean / (1.0 - target_mean))],
        dtype=np.float64,
    )

    def objective(parameters: np.ndarray) -> float:
        z = parameters[0] * x + parameters[1]
        return float(
            np.sum(np.logaddexp(0.0, z) - targets * z)
            + 0.5 * l2_strength * parameters[0] ** 2
        )

    previous = objective(beta)
    for iteration in range(1, max_iterations + 1):
        z = np.clip(beta[0] * x + beta[1], -40.0, 40.0)
        probabilities = 1.0 / (1.0 + np.exp(-z))
        residual = probabilities - targets
        weights = np.maximum(probabilities * (1.0 - probabilities), 1e-12)
        gradient = np.asarray(
            [
                float(np.dot(residual, x) + l2_strength * beta[0]),
                float(residual.sum()),
            ]
        )
        hessian = np.asarray(
            [
                [
                    float(np.dot(weights, x * x) + l2_strength),
                    float(np.dot(weights, x)),
                ],
                [float(np.dot(weights, x)), float(weights.sum())],
            ]
        )
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            return fallback("singular optimization Hessian", iteration)
        if not np.all(np.isfinite(step)):
            return fallback("non-finite optimization step", iteration)

        scale = 1.0
        accepted = False
        candidate = beta
        candidate_objective = previous
        while scale >= 2.0 ** -20:
            proposal = beta - scale * step
            proposal_objective = objective(proposal)
            if (
                math.isfinite(proposal_objective)
                and proposal_objective <= previous + 1e-12
            ):
                candidate = proposal
                candidate_objective = proposal_objective
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            return fallback("line search failed", iteration)
        beta = candidate
        improvement = previous - candidate_objective
        previous = candidate_objective
        if (
            np.max(np.abs(scale * step)) < tolerance
            or improvement < tolerance * (1.0 + abs(previous))
        ):
            if not np.all(np.isfinite(beta)) or np.max(np.abs(beta)) > 100:
                return fallback("unstable fitted coefficients", iteration)
            return {
                **base,
                "status": "ok",
                "converged": True,
                "iterations": int(iteration),
                "reason": None,
                "slope": float(beta[0]),
                "intercept": float(beta[1]),
                "positive_target": float(positive_target),
                "negative_target": float(negative_target),
                "objective": float(previous),
            }
    return fallback("maximum iterations reached", max_iterations)


def calibrate_final_logits(
    calibration_logits: np.ndarray,
    calibration_labels: np.ndarray,
    test_logits: np.ndarray,
    *,
    target_sensitivity: float,
) -> dict:
    global _last_fit_metadata
    fitted = _stable_platt_fit(calibration_logits, calibration_labels)
    slope = float(fitted["slope"])
    intercept = float(fitted["intercept"])
    calibration_probabilities = _core.apply_platt(
        calibration_logits, slope, intercept
    )
    test_probabilities = _core.apply_platt(test_logits, slope, intercept)
    if not (
        np.all(np.isfinite(calibration_probabilities))
        and np.all(np.isfinite(test_probabilities))
    ):
        fitted = {
            **fitted,
            "status": "fallback_identity",
            "converged": False,
            "reason": "non-finite calibrated probabilities",
            "slope": 1.0,
            "intercept": 0.0,
        }
        slope = 1.0
        intercept = 0.0
        calibration_probabilities = _core.apply_platt(
            calibration_logits, slope, intercept
        )
        test_probabilities = _core.apply_platt(
            test_logits, slope, intercept
        )
    threshold = _core.threshold_at_sensitivity(
        calibration_labels,
        calibration_probabilities,
        target_sensitivity=target_sensitivity,
    )
    _last_fit_metadata = dict(fitted)
    return {
        "slope": slope,
        "intercept": intercept,
        "threshold": float(threshold),
        "calibration_probabilities": calibration_probabilities,
        "test_probabilities": test_probabilities,
        "fit": dict(fitted),
    }


def _run_one_model(**kwargs):
    result, probabilities = _original_run_one_model(**kwargs)
    fit = dict(_last_fit_metadata or {})
    result["platt_calibration_fit"] = fit
    result_path = (
        Path(kwargs["output_dir"]) / kwargs["model_name"] / "results.json"
    )
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return result, probabilities


def write_markdown_report(path, *, metadata, results, comparison):
    _original_write_markdown_report(
        path, metadata=metadata, results=results, comparison=comparison
    )
    fits = [result.get("platt_calibration_fit", {}) for result in results]
    statuses = "、".join(
        f"{_core.MODEL_LABELS[result['model']]}={fit.get('status', 'unknown')}"
        for result, fit in zip(results, fits)
    )
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(
            "\n\n## Platt 校准拟合\n\n"
            "校准器采用预先固定的 Platt 类别计数目标平滑，并对斜率施加 "
            "`L2=1e-4` 正则；使用阻尼 Newton 法和回溯线搜索。该做法在校准集"
            "完全分离时仍产生有限系数。若优化或输入检查失败，程序明确记录 "
            "`fallback_identity`，并保守使用未经再校准的 sigmoid 概率，绝不"
            "静默接受发散参数。\n\n"
            f"- 本次拟合状态：{statuses}。\n"
        )


def run_experiment(**kwargs):
    result = _core.run_experiment(**kwargs)
    fit_metadata = {
        item["model"]: item.get("platt_calibration_fit")
        for item in result["results"]
    }
    result["calibration_fitting"] = {
        "prespecified_method": (
            "Platt class-count target smoothing + slope L2 regularization"
        ),
        "l2_strength": 1e-4,
        "failure_policy": "explicit identity-sigmoid fallback",
        "models": fit_metadata,
    }
    output_dir = Path(kwargs["output_dir"])
    (output_dir / "experiment_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    run_metadata_path = output_dir / "run_metadata.json"
    if run_metadata_path.exists():
        run_metadata = json.loads(
            run_metadata_path.read_text(encoding="utf-8")
        )
        run_metadata["calibration_fitting"] = {
            "prespecified_method": (
                "Platt class-count target smoothing + slope L2 regularization"
            ),
            "l2_strength": 1e-4,
            "failure_policy": "explicit identity-sigmoid fallback",
        }
        run_metadata_path.write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return result


_core.calibrate_final_logits = calibrate_final_logits
_core._run_one_model = _run_one_model
_core.write_markdown_report = write_markdown_report

MODEL_LABELS = _core.MODEL_LABELS
stratified_calibration_split = _core.stratified_calibration_split
