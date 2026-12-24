"""
The Pareto (and optionally concave) frontier of a set of models, as the leaderboard
website draws it.

Vendored from the CDPK benchmark-website pipeline
(``benchmark_website_datasets.frontier_analysis``), keeping only
``compute_frontier``. Used by the LK paper figures
(benchmarks/linguistic_knowledge_benchmark/scripts/paper_visualizations.py), so
their frontier line matches the website's.
"""

import numpy as np
import pandas as pd


def compute_frontier(data, sorting_col, acc_col="accuracy", smooth=None):
    """
    Computes the value frontier from a set of models.

    1. Sorts models by sorting_col.
    2. Finds the Pareto frontier (models where accuracy is the highest seen so far).
    3. If smooth=True, filters this frontier to find the concave hull, ensuring
       the slope (Accuracy vs. log(sorting_col)) is always decreasing.

    Args:
        data: DataFrame containing model data
        acc_col: Column name for accuracy metric (default: 'accuracy')
        sorting_col: Column name for the independent variable
        smooth: If True, enforces concavity (decreasing slope) (default: None)

    Returns:
        DataFrame containing frontier models
    """
    data = data.sort_values(sorting_col, ascending=True)
    frontier, best = [], -1e9

    for _, row in data.iterrows():
        if row[acc_col] > best:
            frontier.append(row)
            best = row[acc_col]

    if not frontier:
        return pd.DataFrame(columns=data.columns)

    df_return = pd.DataFrame(frontier)

    # if rows have the same sorting_col value, keep the one with highest accuracy
    df_return = df_return.sort_values(sorting_col).drop_duplicates(
        sorting_col, keep="last"
    )

    # If not smoothing or < 3 points, return the simple Pareto frontier
    # (Concavity can't be computed with 2 or fewer points)
    if not smooth or len(df_return) < 3:
        return df_return.reset_index(drop=True)

    # 3. Enforce Concavity
    # We use the log of the variable, matching the plot's x-axis
    # Add a tiny epsilon to cost to avoid log(0) if it exists
    df_return["log_var"] = np.log(df_return[sorting_col].astype(float) + 1e-9)

    # Convert to a list of tuples (index, log_var, accuracy)
    # We store the *original index* to filter the DataFrame later
    points = list(zip(df_return.index, df_return["log_var"], df_return[acc_col]))

    # This list will hold the *indices* of the points on the concave hull
    concave_indices = []

    # Add the first two points to start
    concave_indices.append(points[0][0])  # index of first point
    concave_indices.append(points[1][0])  # index of second point

    for i in range(2, len(points)):
        # Get the new point to consider
        p_new_idx, x_new, y_new = points[i]

        # Keep checking the last segment on the hull
        while len(concave_indices) >= 2:
            # Get the last two points *from the hull we are building*
            p_mid_idx = concave_indices[-1]
            p_prev_idx = concave_indices[-2]

            # Get their coordinates from the DataFrame
            x_mid, y_mid = df_return.loc[p_mid_idx][["log_var", acc_col]]
            x_prev, y_prev = df_return.loc[p_prev_idx][["log_var", acc_col]]

            # Calculate the slopes of the two segments
            # Handle potential vertical lines (though drop_duplicates should
            # prevent this)
            slope1 = (
                (y_mid - y_prev) / (x_mid - x_prev) if (x_mid - x_prev) != 0 else np.inf
            )
            slope2 = (
                (y_new - y_mid) / (x_new - x_mid) if (x_new - x_mid) != 0 else np.inf
            )

            # --- Concavity Check ---
            # If the new slope (slope2) is *greater* than the previous slope (slope1),
            # it means the middle point (p_mid) creates a "convex" bump.
            # We must remove it and check the point before it.
            if slope2 > slope1:
                concave_indices.pop()  # Remove the middle point
            else:
                # The slope is decreasing (or flat), which is concave.
                # Stop checking and keep the middle point.
                break

        # Add the new point to the hull
        concave_indices.append(p_new_idx)

    # Filter the original dataframe to keep only the points in our concave hull
    df_return = df_return.loc[concave_indices]

    # Clean up the helper column
    df_return = df_return.drop(columns=["log_var"])

    return df_return.reset_index(drop=True)
