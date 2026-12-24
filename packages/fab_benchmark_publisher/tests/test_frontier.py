"""Tests for the vendored frontier maths, used by the LK paper figures."""

import pandas as pd
from fab_benchmark_publisher.frontier import compute_frontier


def frame(rows: list[tuple], columns: tuple[str, ...] = ("model", "cost", "accuracy")):
    return pd.DataFrame(rows, columns=list(columns))


# --------------------------------------------------------------------------- #
# compute_frontier
# --------------------------------------------------------------------------- #
def test_compute_frontier_keeps_only_improving_models() -> None:
    """Pareto: sorted by cost, a model is on the frontier only if it beats every
    cheaper one."""
    df = frame([("a", 1.0, 50.0), ("b", 2.0, 40.0), ("c", 3.0, 60.0)])

    assert list(compute_frontier(df, sorting_col="cost")["model"]) == ["a", "c"]


def test_compute_frontier_empty_input_returns_empty_frame_with_columns() -> None:
    result = compute_frontier(frame([]), sorting_col="cost")

    assert result.empty
    assert list(result.columns) == ["model", "cost", "accuracy"]


def test_compute_frontier_ties_on_cost_keep_the_more_accurate_model() -> None:
    df = frame([("cheap-bad", 1.0, 50.0), ("cheap-good", 1.0, 70.0)])

    assert list(compute_frontier(df, sorting_col="cost")["model"]) == ["cheap-good"]


def test_compute_frontier_smooth_drops_a_convex_bump() -> None:
    """The middle point sits below the line joining its neighbours, so enforcing a
    decreasing slope removes it -- that is the whole point of smooth=True."""
    df = frame([("a", 1.0, 10.0), ("b", 10.0, 20.0), ("c", 100.0, 90.0)])

    assert list(compute_frontier(df, sorting_col="cost", smooth=False)["model"]) == [
        "a",
        "b",
        "c",
    ]
    assert list(compute_frontier(df, sorting_col="cost", smooth=True)["model"]) == [
        "a",
        "c",
    ]


def test_compute_frontier_smooth_keeps_an_already_concave_curve() -> None:
    df = frame([("a", 1.0, 10.0), ("b", 10.0, 80.0), ("c", 100.0, 90.0)])

    assert list(compute_frontier(df, sorting_col="cost", smooth=True)["model"]) == [
        "a",
        "b",
        "c",
    ]


def test_compute_frontier_smooth_is_skipped_below_three_points() -> None:
    """Concavity is undefined for two points, so smooth=True must not drop either."""
    df = frame([("a", 1.0, 10.0), ("b", 10.0, 20.0)])

    assert list(compute_frontier(df, sorting_col="cost", smooth=True)["model"]) == [
        "a",
        "b",
    ]


def test_compute_frontier_sorts_by_the_requested_column() -> None:
    df = frame(
        [("big", 70.0, 90.0), ("small", 7.0, 60.0)],
        columns=("model", "size", "accuracy"),
    )

    assert list(compute_frontier(df, sorting_col="size")["model"]) == ["small", "big"]


# --------------------------------------------------------------------------- #
# compute_layers
# --------------------------------------------------------------------------- #
