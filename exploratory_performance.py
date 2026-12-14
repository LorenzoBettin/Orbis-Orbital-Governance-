"""
ORBIS — Relative performance, numerical validity,
satisficing and objective-specific regret.
"""

import numpy as np
import pandas as pd


DEFAULT_THRESHOLDS = {

    "Debris_Reduction_Pct": 5.0,

    "Mission_Hazard_Reduction_Pct": 0.0,

    "Service_Retention_Pct": 95.0,

    "EU_Deployment_Retention_Pct": 90.0,

    "Final_Unencumbered_Cash": 0.0

}


def safe_percentage_ratio(value, reference):

    value = float(value)
    reference = float(reference)

    if (
        not np.isfinite(value)
        or not np.isfinite(reference)
        or reference <= 0
    ):
        return np.nan

    return 100.0 * value / reference


def percentage_reduction(value, reference):

    ratio = safe_percentage_ratio(
        value, reference
    )

    return (
        100.0 - ratio
        if np.isfinite(ratio)
        else np.nan
    )


def validate_simulation_outcomes(
    outcomes,
    objective_names,
    numerical_tolerances
):

    for name in objective_names:

        if name not in outcomes:
            raise KeyError(name)

        if not np.isfinite(float(outcomes[name])):
            return False

    for name, tolerance in numerical_tolerances.items():

        if name not in outcomes:
            raise KeyError(name)

        value = float(outcomes[name])

        if (
            not np.isfinite(value)
            or abs(value) >= tolerance
        ):
            return False

    return True


def calculate_relative_performance(
    policy_outcomes,
    reference_outcomes
):

    """
    Caller must supply a reference evaluated with
    matching uncertainties, seeds, population and horizon.
    """

    policy = policy_outcomes
    reference = reference_outcomes

    return {

        "Debris_Reduction_Pct":

            percentage_reduction(
                policy["Final_Debris"],
                reference["Final_Debris"]
            ),

        "Collision_Reduction_Pct":

            percentage_reduction(
                policy["Cumulative_Collisions"],
                reference["Cumulative_Collisions"]
            ),

        "Mission_Hazard_Reduction_Pct":

            percentage_reduction(
                policy["Final_Mission_Hazard_per_Million"],
                reference["Final_Mission_Hazard_per_Million"]
            ),

        "Service_Retention_Pct":

            safe_percentage_ratio(
                policy["Cumulative_Service_Units"],
                reference["Cumulative_Service_Units"]
            ),

        "Deployment_Retention_Pct":

            safe_percentage_ratio(
                policy["Cumulative_Launches"],
                reference["Cumulative_Launches"]
            ),

        "EU_Deployment_Retention_Pct":

            safe_percentage_ratio(
                policy["EU_Launches"],
                reference["EU_Launches"]
            ),

        "EU_Service_Retention_Pct":

            safe_percentage_ratio(
                policy["EU_Service_Units"],
                reference["EU_Service_Units"]
            ),

        "Final_Unencumbered_Cash":

            float(policy["Final_Unencumbered_Cash"])

    }


def assess_satisficing(
    performance,
    thresholds=None,
    financial_tolerance=1e-2
):

    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    if not thresholds:
        raise ValueError("No performance requirements.")

    if (
        not np.isfinite(financial_tolerance)
        or financial_tolerance < 0
    ):
        raise ValueError("Invalid financial tolerance.")

    results = {}

    for name, threshold in thresholds.items():

        if name not in performance:
            raise KeyError(name)

        value = float(performance[name])
        threshold = float(threshold)

        if not np.isfinite(threshold):
            raise ValueError("Invalid threshold.")

        if not np.isfinite(value):

            # Undefined is distinct from failure.
            results[name] = None

            continue

        tolerance = (
            financial_tolerance
            if name == "Final_Unencumbered_Cash"
            else 1e-10
        )

        results[name] = bool(
            value >= threshold - tolerance
        )

    satisfied = sum(
        value is True
        for value in results.values()
    )

    evaluated = sum(
        value is not None
        for value in results.values()
    )

    if any(value is False for value in results.values()):

        joint_status = False

    elif evaluated < len(results):

        joint_status = None

    else:

        joint_status = True

    return {

        **{
            f"Satisfies_{name}": value
            for name, value in results.items()
        },

        "Requirements_Satisfied": satisfied,

        "Requirements_Evaluated": evaluated,

        "Requirements_Total": len(results),

        "Jointly_Satisfactory": joint_status

    }


def attach_matching_references(
    experiments,
    objective_names,
    numerical_tolerances,
    scenario_column="Scenario_ID",
    policy_column="Policy_ID",
    reference_policy_id="Reference"
):

    """
    Calculate policy-relative outcomes within each
    explicitly identified uncertain future.

    Scenario identifiers must represent the complete
    uncertainty vector and experimental configuration.
    """

    keys = [scenario_column, policy_column]

    if experiments[keys].isna().any().any():
        raise ValueError("Missing experiment identifiers.")

    if experiments.duplicated(keys).any():
        raise ValueError("Duplicate scenario-policy pairs.")

    references = experiments.loc[

        experiments[policy_column].eq(reference_policy_id)

    ]

    if references[scenario_column].duplicated().any():

        raise ValueError(
            "Multiple references for one uncertain future."
        )

    reference_lookup = references.set_index(
        scenario_column
    )

    records = []

    for row in experiments.to_dict("records"):

        scenario_id = row[scenario_column]

        if scenario_id not in reference_lookup.index:

            raise ValueError(
                f"Missing matching reference: {scenario_id}"
            )

        reference = reference_lookup.loc[
            scenario_id
        ].to_dict()

        for outcome_set in [row, reference]:

            if not validate_simulation_outcomes(

                outcome_set,
                objective_names,
                numerical_tolerances

            ):

                raise ValueError(
                    f"Invalid simulation in scenario {scenario_id}"
                )

        relative = calculate_relative_performance(
            row, reference
        )

        records.append({
            **row,
            **relative
        })

    return pd.DataFrame(records)


def calculate_objective_regret(
    experiments,
    directions,
    scenario_column="Scenario_ID",
    policy_column="Policy_ID",
    require_complete_design=True
):

    """
    Calculate regret relative to the best evaluated
    policy within each uncertain future.

    Supply only numerically valid simulations.
    """

    results = experiments.copy()

    if results.empty:
        raise ValueError("No experiments supplied.")

    keys = [scenario_column, policy_column]

    if results[keys].isna().any().any():
        raise ValueError("Missing experiment identifiers.")

    if results.duplicated(keys).any():
        raise ValueError("Duplicate scenario-policy pairs.")

    if require_complete_design:

        all_policies = set(results[policy_column])

        for _, group in results.groupby(scenario_column):

            if set(group[policy_column]) != all_policies:

                raise ValueError(
                    "Incomplete common-policy experimental design."
                )

    for name, direction in directions.items():

        if name not in results:
            raise KeyError(name)

        if not np.isfinite(results[name]).all():
            raise ValueError(f"Non-finite objective: {name}")

        grouped = results.groupby(scenario_column)[name]

        if direction == "Minimise":

            best = grouped.transform("min")

            regret = results[name] - best

        elif direction == "Maximise":

            best = grouped.transform("max")

            regret = best - results[name]

        else:

            raise ValueError(
                f"Unknown objective direction: {direction}"
            )

        results[f"Best_{name}"] = best

        results[f"Regret_{name}"] = np.maximum(
            regret, 0.0
        )

    return results


def summarise_satisficing(
    experiments,
    policy_column="Policy_ID"
):

    """
    Summarise joint satisficing without silently
    classifying undefined assessments as successes.
    """

    records = []

    for policy_id, group in experiments.groupby(
        policy_column
    ):

        status = group["Jointly_Satisfactory"]

        successes = int(status.eq(True).sum())

        failures = int(status.eq(False).sum())

        undefined = int(status.isna().sum())

        evaluated = successes + failures

        total = len(group)

        records.append({

            policy_column: policy_id,

            "Sampled_Futures": total,

            "Evaluated_Futures": evaluated,

            "Satisfactory_Futures": successes,

            "Unsatisfactory_Futures": failures,

            "Undefined_Futures": undefined,

            "Satisficing_Pct_Evaluated":

                safe_percentage_ratio(
                    successes, evaluated
                ),

            "Satisficing_Lower_Bound_Pct":

                safe_percentage_ratio(
                    successes, total
                ),

            "Satisficing_Upper_Bound_Pct":

                safe_percentage_ratio(
                    successes + undefined, total
                )

        })

    return pd.DataFrame(records)
