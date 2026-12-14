"""
ORBIS — Environmental performance metrics.

Translate physical simulation results into scalar
outcomes for exploratory modelling and policy assessment.

All population and collision quantities represent
expected values from the aggregate physical model.
"""

import numpy as np

from scipy.integrate import trapezoid


METRIC_NAMES = [

    "Final_Debris",
    "Peak_Debris",
    "Cumulative_Collisions",
    "Cumulative_Catastrophic_Collisions",
    "Debris_Object_Years",
    "Final_Active",
    "ADR_Removals",
    "Disposal_Removals"

]


def calculate_environmental_metrics(result):

    """
    Calculate environmental performance indicators
    from a complete ORBIS simulation result.
    """

    summary = result["Summary"]

    times = np.asarray(
        result["Time"],
        dtype=float
    )

    required_columns = [

        "Debris",
        "Active payload",
        "Cumulative_Collision_Events",
        "Cumulative_Catastrophic_Collisions",
        "Cumulative_ADR_Removals",
        "Cumulative_Disposal_Removals"

    ]

    missing = [

        name
        for name in required_columns
        if name not in summary.columns

    ]

    if missing:

        raise KeyError(
            f"Missing required outcomes: {missing}"
        )

    if len(summary) != len(times):

        raise ValueError(
            "Time and summary dimensions differ."
        )

    if not np.all(np.diff(times) > 0):

        raise ValueError(
            "Simulation time must be strictly increasing."
        )

    initial = summary.iloc[0]

    final = summary.iloc[-1]

    debris = summary["Debris"].to_numpy(
        dtype=float
    )

    metrics = {

        "Final_Debris":

            float(final["Debris"]),

        "Peak_Debris":

            float(debris.max()),

        "Cumulative_Collisions":

            float(
                final["Cumulative_Collision_Events"]
                - initial["Cumulative_Collision_Events"]
            ),

        "Cumulative_Catastrophic_Collisions":

            float(
                final["Cumulative_Catastrophic_Collisions"]
                - initial["Cumulative_Catastrophic_Collisions"]
            ),

        "Debris_Object_Years":

            float(
                trapezoid(debris, x=times)
            ),

        "Final_Active":

            float(final["Active payload"]),

        "ADR_Removals":

            float(
                final["Cumulative_ADR_Removals"]
                - initial["Cumulative_ADR_Removals"]
            ),

        "Disposal_Removals":

            float(
                final["Cumulative_Disposal_Removals"]
                - initial["Cumulative_Disposal_Removals"]
            )

    }

    values = np.asarray(
        list(metrics.values()),
        dtype=float
    )

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite environmental metrics."
        )

    if np.any(values < -1e-6):

        raise ValueError(
            "Negative environmental metrics."
        )

    return metrics
