"""Endpoints of an ordinary least-squares line across the fitted observations."""

from statistics import linear_regression


def regression_line(x: list[float], y: list[float]) -> tuple[list[float], list[float]]:
    slope, intercept = linear_regression(x, y)
    bounds = [min(x), max(x)]
    return bounds, [slope * value + intercept for value in bounds]
