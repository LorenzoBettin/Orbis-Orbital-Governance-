
# ORBIS - Operator economic decision rules

import numpy as np

from .economic_policy import evaluate_policy_economics


def select_operator_configuration(
    spacecraft,
    configurations,
    policy,
    baseline_hazard,
    mission_budget=None,
    upfront_budget=None,
    minimum_commercial_npv=0.0
):

    if not configurations:
        raise ValueError("No configurations supplied.")

    for budget in [mission_budget, upfront_budget]:

        if budget is not None:

            if not np.isfinite(budget) or budget < 0:
                raise ValueError("Invalid budget.")

    if (
        not np.isfinite(minimum_commercial_npv)
        or minimum_commercial_npv < 0
    ):
        raise ValueError("Invalid commercial NPV threshold.")

    commercial = spacecraft.annual_revenue is not None

    if not commercial and mission_budget is None:

        raise ValueError(
            "Institutional operators require a mission budget."
        )

    evaluations = []

    for configuration_id, configuration in configurations.items():

        metrics = evaluate_policy_economics(
            spacecraft,
            configuration,
            policy,
            baseline_hazard
        )

        affordable_upfront = (
            upfront_budget is None
            or metrics["Upfront_Private_Cost"] <= upfront_budget
        )

        within_mission_budget = (
            mission_budget is None
            or metrics["Private_Lifecycle_Cost"] <= mission_budget
        )

        if commercial:

            acceptable_value = (
                np.isfinite(metrics["Policy_Adjusted_NPV"])
                and metrics["Policy_Adjusted_NPV"]
                > minimum_commercial_npv
            )

        else:

            acceptable_value = np.isfinite(
                metrics["Private_Cost_Per_Discounted_Service_Year"]
            )

        feasible = bool(
            metrics["Eligible"]
            and affordable_upfront
            and within_mission_budget
            and acceptable_value
        )

        evaluations.append({
            "Configuration_ID": configuration_id,
            **metrics,
            "Affordable_Upfront": bool(affordable_upfront),
            "Within_Mission_Budget": bool(within_mission_budget),
            "Acceptable_Economic_Value": bool(acceptable_value),
            "Decision_Feasible": feasible
        })

    feasible_alternatives = [
        row for row in evaluations
        if row["Decision_Feasible"]
    ]

    if not feasible_alternatives:

        return {
            "Launch_Decision": False,
            "Selected_Configuration": None,
            "Decision_Reason": "No economically feasible configuration",
            "Selected_Metrics": None,
            "Alternative_Evaluations": evaluations
        }

    if commercial:

        best = min(
            feasible_alternatives,
            key=lambda row: (
                -row["Policy_Adjusted_NPV"],
                row["Upfront_Private_Cost"],
                row["Configuration_ID"]
            )
        )

        reason = "Maximum feasible expected NPV"

    else:

        best = min(
            feasible_alternatives,
            key=lambda row: (
                row["Private_Cost_Per_Discounted_Service_Year"],
                row["Upfront_Private_Cost"],
                row["Configuration_ID"]
            )
        )

        reason = "Minimum feasible discounted service cost"

    return {
        "Launch_Decision": True,
        "Selected_Configuration": best["Configuration_ID"],
        "Decision_Reason": reason,
        "Selected_Metrics": best,
        "Alternative_Evaluations": evaluations
    }
