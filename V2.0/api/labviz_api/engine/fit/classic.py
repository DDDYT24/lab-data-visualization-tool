"""Classic curve fitting and analysis disclosures."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Literal

from labviz_api.render_contract import GEOMETRY
from labviz_api.scientific_imports import scientific_module

from .errors import ProcessingError
from .numeric import _numeric

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from labviz_api.models import ChartSpec
else:
    np = scientific_module("numpy")

MAX_ANALYSIS_POINTS = GEOMETRY["decimation"]["maxPoints"]
BOOTSTRAP_RESAMPLES = 400


def _fit_equation(model: str, coefficients: np.ndarray[Any, Any]) -> str:
    if model == "exponential":
        return f"y = {math.exp(float(coefficients[1])):.5g}·e^({coefficients[0]:.5g}x)"
    if model == "logarithmic":
        return f"y = {coefficients[0]:.5g}·ln(x) + {coefficients[1]:.5g}"
    if model == "power":
        return f"y = {math.exp(float(coefficients[1])):.5g}·x^{coefficients[0]:.5g}"
    degree = len(coefficients) - 1
    terms = []
    for index, coefficient in enumerate(coefficients):
        power = degree - index
        if power == 0:
            terms.append(f"{coefficient:.5g}")
        elif power == 1:
            terms.append(f"{coefficient:.5g}x")
        else:
            terms.append(f"{coefficient:.5g}x^{power}")
    return "y = " + " + ".join(terms).replace("+ -", "− ")


def _advanced_analysis_disclosures(
    *,
    sample_size: int,
    excluded_count: int,
    fit_method: str | None = None,
    interval_kind: str = "none",
) -> list[dict[str, Any]]:
    prediction_selected = interval_kind == "prediction"
    simultaneous_selected = interval_kind == "simultaneous"
    robust_selected = fit_method == "robust-huber"
    return [
        {
            "method": "prediction-band",
            "status": "supported" if prediction_selected else "not-requested",
            "sampleSize": sample_size,
            "excludedCount": excluded_count,
            "assumptions": (
                [
                    "The interval includes residual variation for one future response under "
                    "the selected linear or polynomial model."
                ]
                if prediction_selected
                else []
            ),
            "limitations": (
                []
                if prediction_selected
                else [
                    "A prediction interval was not requested for this result; a pointwise mean "
                    "interval is a different estimand."
                ]
            ),
        },
        {
            "method": "simultaneous-band",
            "status": "supported" if simultaneous_selected else "not-requested",
            "sampleSize": sample_size,
            "excludedCount": excluded_count,
            "assumptions": (
                [
                    "The Working-Hotelling band covers the family of fitted mean values "
                    "represented by the displayed linear or polynomial curve."
                ]
                if simultaneous_selected
                else []
            ),
            "limitations": (
                []
                if simultaneous_selected
                else [
                    "A simultaneous confidence band was not requested; it is not "
                    "interchangeable with a pointwise or prediction interval."
                ]
            ),
        },
        {
            "method": "robust-fitting",
            "status": "supported" if robust_selected else "not-requested",
            "sampleSize": sample_size,
            "excludedCount": excluded_count,
            "assumptions": (
                [
                    "Huber IRLS downweights large standardized residuals with a fixed tuning "
                    "constant of 1.345."
                ]
                if robust_selected
                else []
            ),
            "limitations": (
                []
                if robust_selected
                else [
                    "Huber robust fitting was not requested for this result; it does not make "
                    "biased or poorly designed data valid."
                ]
            ),
        },
        {
            "method": "multiple-comparison",
            "status": "deferred",
            "sampleSize": sample_size,
            "excludedCount": excluded_count,
            "limitations": ["No multiplicity correction is applied across series or groups."],
        },
    ]


def _fit_analysis(
    frame: pd.DataFrame,
    x_field: str,
    y_field: str,
    chart: ChartSpec,
) -> tuple[dict[str, Any] | None, list[str], dict[str, Any] | None, list[dict[str, Any]]]:
    fitting = chart.fitting
    if fitting.model == "none":
        return None, [], None, []
    fields = [x_field, y_field]
    if fitting.fit_method == "weighted-least-squares":
        if chart.uncertainty.mode != "column" or not chart.uncertainty.error_field:
            raise ProcessingError(
                "Weighted fitting requires an existing error column.",
                "invalid-fit-method",
            )
        fields.append(chart.uncertainty.error_field)
    _numeric(frame, fields)
    complete = frame[fields].dropna()
    available_count = len(frame)
    x = complete[x_field].to_numpy(dtype=float)
    y = complete[y_field].to_numpy(dtype=float)
    error_values: np.ndarray[Any, Any] | None = None
    if fitting.fit_method == "weighted-least-squares":
        assert chart.uncertainty.error_field is not None
        error_values = complete[chart.uncertainty.error_field].to_numpy(dtype=float)
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(error_values) & (error_values > 0)
    else:
        finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if error_values is not None:
        error_values = error_values[finite]
    excluded_count = max(available_count - len(x), 0)
    warnings: list[str] = []

    if fitting.model in {"exponential", "power"}:
        positive_y = y > 0
        if not positive_y.all():
            warnings.append("Non-positive Y values were excluded from this fit.")
            excluded_count += int((~positive_y).sum())
        x, y = x[positive_y], y[positive_y]
        if error_values is not None:
            error_values = error_values[positive_y]
    if fitting.model in {"logarithmic", "power"}:
        positive_x = x > 0
        if not positive_x.all():
            warnings.append("Non-positive X values were excluded from this fit.")
            excluded_count += int((~positive_x).sum())
        x, y = x[positive_x], y[positive_x]
        if error_values is not None:
            error_values = error_values[positive_x]

    degree = fitting.polynomial_order if fitting.model == "polynomial" else 1
    parameter_count = degree + 1
    if len(x) <= parameter_count or len(np.unique(x)) <= degree:
        raise ProcessingError(
            f"{fitting.model.title()} fitting needs more distinct complete points.",
            "fit-not-suitable",
            reason="points",
        )

    transformed_x = np.log(x) if fitting.model in {"logarithmic", "power"} else x
    transformed_y = np.log(y) if fitting.model in {"exponential", "power"} else y
    design = np.vander(transformed_x, N=parameter_count, increasing=False)

    weight_scale: np.ndarray[Any, Any] | None = None
    if error_values is not None:
        weight_scale = 1 / np.maximum(np.abs(error_values), 1e-12)

    robust_iterations: int | None = None
    robust_converged: bool | None = None
    robust_design: np.ndarray[Any, Any] | None = None
    robust_x_center: float | None = None
    robust_x_scale: float | None = None
    if fitting.fit_method == "robust-huber":
        robust_x_center = float(np.mean(transformed_x))
        robust_x_scale = float(np.std(transformed_x))
        if not math.isfinite(robust_x_scale) or robust_x_scale <= 1e-12:
            robust_x_scale = 1.0
        standardized_x = (transformed_x - robust_x_center) / robust_x_scale
        robust_design = np.column_stack((standardized_x, np.ones(len(standardized_x))))

    def solve(response: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], int]:
        solve_design = design
        solve_response = response
        if weight_scale is not None:
            solve_design = design * weight_scale[:, None]
            solve_response = response * weight_scale
        coefficients, _residuals, rank, _singular = np.linalg.lstsq(
            solve_design, solve_response, rcond=None
        )
        return coefficients, int(rank)

    def solve_huber(response: np.ndarray[Any, Any]) -> tuple[np.ndarray[Any, Any], int, int]:
        assert robust_design is not None
        assert robust_x_center is not None
        assert robust_x_scale is not None
        try:
            standardized_coefficients, _residuals, rank, _singular = np.linalg.lstsq(
                robust_design, response, rcond=None
            )
        except np.linalg.LinAlgError as exc:
            raise ProcessingError(
                "Huber robust fitting could not solve the selected points.",
                "robust-not-converged",
            ) from exc
        if int(rank) < parameter_count:
            raise ProcessingError(
                "The selected points cannot support a stable robust fitted curve.",
                "fit-not-suitable",
                reason="other",
            )

        for iteration in range(1, 51):
            residuals = response - robust_design @ standardized_coefficients
            center = float(np.median(residuals))
            mad = float(np.median(np.abs(residuals - center)))
            mad_scale = 1.4826 * mad
            scale = mad_scale if mad_scale > 1e-12 else max(float(np.std(residuals)), 1e-12)
            standardized_residuals = np.abs(residuals - center) / (1.345 * scale)
            weights = np.where(standardized_residuals <= 1, 1.0, 1.0 / standardized_residuals)
            sqrt_weights = np.sqrt(np.maximum(weights, 1e-12))
            try:
                next_coefficients, _residuals, next_rank, _singular = np.linalg.lstsq(
                    robust_design * sqrt_weights[:, None],
                    response * sqrt_weights,
                    rcond=None,
                )
            except np.linalg.LinAlgError as exc:
                raise ProcessingError(
                    "Huber robust fitting could not solve the selected points.",
                    "robust-not-converged",
                ) from exc
            if int(next_rank) < parameter_count:
                raise ProcessingError(
                    "The selected points cannot support a stable robust fitted curve.",
                    "fit-not-suitable",
                    reason="other",
                )
            if np.linalg.norm(next_coefficients - standardized_coefficients) <= 1e-10 * (
                1 + np.linalg.norm(standardized_coefficients)
            ):
                standardized_coefficients = next_coefficients
                coefficients = np.array(
                    [
                        standardized_coefficients[0] / robust_x_scale,
                        standardized_coefficients[1]
                        - standardized_coefficients[0] * robust_x_center / robust_x_scale,
                    ]
                )
                return coefficients, int(next_rank), iteration
            standardized_coefficients = next_coefficients
        raise ProcessingError(
            "Huber robust fitting did not converge within 50 iterations.",
            "robust-not-converged",
        )

    if fitting.fit_method == "robust-huber":
        coefficients, rank, robust_iterations = solve_huber(transformed_y)
        robust_converged = True
    else:
        coefficients, rank = solve(transformed_y)
    if rank < parameter_count:
        raise ProcessingError(
            "The selected points cannot support a stable fitted curve.",
            "fit-not-suitable",
            reason="other",
        )

    x_grid = np.linspace(float(x.min()), float(x.max()), num=MAX_ANALYSIS_POINTS)
    transformed_grid = np.log(x_grid) if fitting.model in {"logarithmic", "power"} else x_grid
    grid_design = np.vander(transformed_grid, N=parameter_count, increasing=False)
    fitted_transformed = design @ coefficients
    grid_transformed = grid_design @ coefficients
    fitted_y = (
        np.exp(fitted_transformed)
        if fitting.model in {"exponential", "power"}
        else fitted_transformed
    )
    grid_y = (
        np.exp(grid_transformed) if fitting.model in {"exponential", "power"} else grid_transformed
    )
    total_variation = float(np.sum((y - y.mean()) ** 2))
    if total_variation <= 0:
        raise ProcessingError(
            "A fitted curve is not meaningful when all Y values are identical.",
            "fit-not-suitable",
            reason="constant",
        )
    r_squared = 1 - float(np.sum((y - fitted_y) ** 2)) / total_variation

    lower: np.ndarray[Any, Any] | None = None
    upper: np.ndarray[Any, Any] | None = None
    degrees_of_freedom = len(x) - parameter_count
    confidence_method: Literal["none", "student-t", "bootstrap", "working-hotelling"] = "none"
    interval_kind = "none"
    if fitting.confidence_band:
        interval_kind = fitting.interval_kind
        confidence_method = (
            "working-hotelling" if interval_kind == "simultaneous" else fitting.confidence_method
        )
        residuals = transformed_y - fitted_transformed
        if fitting.confidence_method == "bootstrap":
            rng = np.random.default_rng(1729)
            bootstrap_predictions: list[np.ndarray[Any, Any]] = []
            for _ in range(BOOTSTRAP_RESAMPLES):
                sampled = rng.choice(residuals, size=len(residuals), replace=True)
                try:
                    bootstrap_coefficients, bootstrap_rank = solve(fitted_transformed + sampled)
                except np.linalg.LinAlgError:
                    continue
                if bootstrap_rank < parameter_count:
                    continue
                bootstrap_grid = grid_design @ bootstrap_coefficients
                bootstrap_predictions.append(
                    np.exp(bootstrap_grid)
                    if fitting.model in {"exponential", "power"}
                    else bootstrap_grid
                )
            if len(bootstrap_predictions) < 100:
                raise ProcessingError(
                    "The bootstrap confidence band could not be estimated reliably.",
                    "bootstrap-not-suitable",
                )
            bootstrap_array = np.asarray(bootstrap_predictions)
            tail = (100 - fitting.confidence_level) / 2
            lower, upper = np.percentile(
                bootstrap_array,
                [tail, 100 - tail],
                axis=0,
            )
        else:
            if degrees_of_freedom <= 0:
                raise ProcessingError(
                    "A confidence band needs residual degrees of freedom.",
                    "fit-not-suitable",
                    reason="points",
                )
            if weight_scale is None:
                residual_variance = float(residuals @ residuals) / degrees_of_freedom
                covariance = residual_variance * np.linalg.pinv(design.T @ design)
            else:
                weighted_residuals = residuals * weight_scale
                residual_variance = (
                    float(weighted_residuals @ weighted_residuals) / degrees_of_freedom
                )
                weighted_design = design * weight_scale[:, None]
                covariance = residual_variance * np.linalg.pinv(weighted_design.T @ weighted_design)
            variance = np.einsum("ij,jk,ik->i", grid_design, covariance, grid_design)
            if interval_kind == "simultaneous":
                from scipy.stats import f as fisher_f

                fisher_quantile = float(
                    fisher_f.ppf(
                        fitting.confidence_level / 100,
                        parameter_count,
                        degrees_of_freedom,
                    )
                )
                critical = math.sqrt(parameter_count * fisher_quantile)
            else:
                from scipy.stats import t as student_t

                critical = float(
                    student_t.ppf((1 + fitting.confidence_level / 100) / 2, degrees_of_freedom)
                )
            interval_variance = variance
            if interval_kind == "prediction":
                interval_variance = variance + residual_variance
            delta = critical * np.sqrt(np.maximum(interval_variance, 0))
            if fitting.model in {"exponential", "power"}:
                lower, upper = np.exp(grid_transformed - delta), np.exp(grid_transformed + delta)
            else:
                lower, upper = grid_y - delta, grid_y + delta

    points = []
    for index, (x_value, y_value) in enumerate(zip(x_grid, grid_y, strict=True)):
        points.append(
            {
                "x": float(x_value),
                "y": float(y_value),
                "lower": float(lower[index]) if lower is not None else None,
                "upper": float(upper[index]) if upper is not None else None,
            }
        )
    raw_residuals = y - fitted_y
    residual_trend = "none"
    if len(raw_residuals) >= 5 and float(np.std(raw_residuals)) > 0:
        centered_x = x - float(np.mean(x))
        residual_correlations = [
            float(np.corrcoef(x, raw_residuals)[0, 1]),
            float(np.corrcoef(centered_x**2, raw_residuals)[0, 1]),
        ]
        if any(math.isfinite(value) and abs(value) >= 0.35 for value in residual_correlations):
            residual_trend = "possible-trend"
    residual_diagnostic = {
        "status": "supported" if len(raw_residuals) >= 3 else "insufficient-data",
        "sampleSize": int(len(raw_residuals)),
        "meanResidual": float(np.mean(raw_residuals)) if len(raw_residuals) else None,
        "rmse": float(np.sqrt(np.mean(raw_residuals**2))) if len(raw_residuals) else None,
        "mae": float(np.mean(np.abs(raw_residuals))) if len(raw_residuals) else None,
        "maxAbsResidual": float(np.max(np.abs(raw_residuals))) if len(raw_residuals) else None,
        "residualTrend": residual_trend,
        "assumptions": [
            "Residual summaries are descriptive checks on the response scale.",
            "They do not establish independence, normality, or causality.",
        ],
        "limitations": (
            ["A possible residual trend suggests the selected model may miss structure."]
            if residual_trend == "possible-trend"
            else []
        ),
    }
    fit_limitations = [
        "R² describes in-sample association and does not establish causality.",
    ]
    if fitting.confidence_band and interval_kind == "pointwise-mean":
        fit_limitations.append(
            "The interval is pointwise for the fitted mean and is not a prediction interval "
            "or a simultaneous confidence band."
        )
    elif fitting.confidence_band and interval_kind == "prediction":
        fit_limitations.append(
            "The prediction interval includes estimated residual variation for one future "
            "response and is not a simultaneous band."
        )
    elif fitting.confidence_band and interval_kind == "simultaneous":
        fit_limitations.append(
            "The Working-Hotelling band covers the displayed family of fitted mean values "
            "and is not a prediction interval."
        )
    fit_assumptions = [
        "The selected model form is appropriate for the scientific question.",
        "Complete finite observations are representative of the intended analysis set.",
    ]
    if fitting.fit_method == "robust-huber":
        fit_assumptions.append(
            "Huber IRLS uses a fixed tuning constant of 1.345 and the standardized X scale "
            "for a linear design."
        )
        fit_limitations.append(
            "Huber downweights large residuals but does not make biased, confounded, or poorly "
            "designed data valid."
        )
    elif fitting.fit_method == "weighted-least-squares":
        fit_assumptions.append(
            "The supplied error column is proportional to measurement standard deviation."
        )
        fit_limitations.append(
            "Weighted fitting uses the supplied error column; it is not a robust estimator."
        )
    else:
        fit_limitations.append(
            "Ordinary least squares gives every included observation equal weight."
        )
    if fitting.confidence_method == "bootstrap":
        fit_assumptions.append(
            "Bootstrap residual resampling is reasonable for the included observations."
        )
    disclosures: list[dict[str, Any]] = [
        {
            "method": "fit",
            "status": "supported",
            "sampleSize": int(len(x)),
            "excludedCount": int(excluded_count),
            "assumptions": fit_assumptions,
            "limitations": fit_limitations,
        },
        {
            "method": "confidence-band",
            "status": "supported" if fitting.confidence_band else "not-requested",
            "sampleSize": int(len(x)),
            "excludedCount": int(excluded_count),
            "assumptions": (
                [
                    (
                        "The selected confidence level is interpreted as a pointwise mean interval."
                        if interval_kind == "pointwise-mean"
                        else "The selected confidence level is interpreted for one future response."
                        if interval_kind == "prediction"
                        else "The selected confidence level is interpreted as a "
                        "Working-Hotelling simultaneous mean band."
                    )
                ]
                if fitting.confidence_band
                else []
            ),
            "limitations": (
                [
                    (
                        "This pointwise mean interval is not a prediction interval or a "
                        "simultaneous confidence band."
                        if interval_kind == "pointwise-mean"
                        else "This prediction interval is not a simultaneous confidence band."
                        if interval_kind == "prediction"
                        else "This simultaneous mean band is not a prediction interval."
                    )
                ]
                if fitting.confidence_band
                else []
            ),
        },
        {
            "method": "residual-diagnostic",
            "status": residual_diagnostic["status"],
            "sampleSize": int(len(x)),
            "excludedCount": int(excluded_count),
            "assumptions": residual_diagnostic["assumptions"],
            "limitations": residual_diagnostic["limitations"],
        },
        {
            "method": "weighted-fitting",
            "status": "supported"
            if fitting.fit_method == "weighted-least-squares"
            else "not-requested",
            "sampleSize": int(len(x)),
            "excludedCount": int(excluded_count),
            "assumptions": (
                ["The supplied error column is proportional to measurement standard deviation."]
                if fitting.fit_method == "weighted-least-squares"
                else []
            ),
            "limitations": (
                [
                    "Select weighted least squares only when an error column is "
                    "scientifically justified."
                ]
                if fitting.fit_method != "weighted-least-squares"
                else []
            ),
        },
        *_advanced_analysis_disclosures(
            sample_size=int(len(x)),
            excluded_count=int(excluded_count),
            fit_method=fitting.fit_method,
            interval_kind=interval_kind,
        ),
    ]
    return (
        {
            "model": fitting.model,
            "equation": _fit_equation(fitting.model, coefficients),
            "coefficients": [float(value) for value in coefficients],
            "rSquared": r_squared,
            "sampleSize": int(len(x)),
            "excludedCount": int(excluded_count),
            "fitMethod": fitting.fit_method,
            "confidenceMethod": confidence_method,
            "intervalKind": interval_kind,
            "robustIterations": robust_iterations,
            "robustConverged": robust_converged,
            "points": points,
        },
        warnings,
        residual_diagnostic,
        disclosures,
    )
