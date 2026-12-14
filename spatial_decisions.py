"""
ORBIS — Spatially differentiated economic decisions.

Evaluates expected spacecraft investment outcomes
across individual operator orbital preferences.
"""

from dataclasses import replace

import numpy as np

from .economic_policy import (
    evaluate_policy_economics
)

from .orbital_allocation import (
    validate_orbital_weights,
    validate_shell_hazards
)


def evaluate_spatial_configuration(

    spacecraft,

    configuration,

    policy,

    weights,

    shell_hazards

):

    weights = validate_orbital_weights(
        weights
    )

    shell_hazards = validate_shell_hazards(
        shell_hazards
    )

    # Maintain consistency with the current homogeneous
    # physical mission-loss representation.

    physical_configuration = replace(

        configuration,

        hazard_multiplier=1.0

    )

    eligible_shells = np.flatnonzero(
        weights > 0
    )

    results = []

    for shell in eligible_shells:

        metrics = evaluate_policy_economics(

            spacecraft,

            physical_configuration,

            policy,

            float(shell_hazards[shell])

        )

        results.append(
            (float(weights[shell]), metrics)
        )

    commercial = (
        spacecraft.annual_revenue is not None
    )

    def weighted_metric(name):

        return float(sum(

            weight * metrics[name]

            for weight, metrics in results

        ))

    upfront_cost = weighted_metric(
        "Upfront_Private_Cost"
    )

    private_cost = weighted_metric(
        "Private_Lifecycle_Cost"
    )

    service_years = weighted_metric(
        "Discounted_Service_Years"
    )

    expected_npv = (

        weighted_metric("Policy_Adjusted_NPV")

        if commercial

        else np.nan

    )

    cost_effectiveness = (

        private_cost / service_years

        if service_years > 0

        else np.inf

    )

    return {

        "Eligible": all(

            metrics["Eligible"]

            for _, metrics in results

        ),

        "Upfront_Private_Cost": upfront_cost,

        "Expected_NPV": expected_npv,

        "Expected_Private_Lifecycle_Cost": (
            private_cost
        ),

        "Expected_Discounted_Service_Years": (
            service_years
        ),

        "Expected_Lifetime_Survival": (
            weighted_metric("Lifetime_Survival")
        ),

        "Cost_Effectiveness": (
            cost_effectiveness
        )

    }


def select_spatial_investment(

    specification,

    configurations,

    policy,

    weights,

    shell_hazards,

    available_cash,

    annual_demand

):

    if not np.isfinite(available_cash):

        raise ValueError(
            "Invalid available cash."
        )

    if (
        annual_demand < 0
        or int(annual_demand) != annual_demand
    ):

        raise ValueError(
            "Annual demand must be a non-negative integer."
        )

    commercial = (

        specification.economics.annual_revenue

        is not None

    )

    alternatives = []

    for configuration_id, configuration in (

        configurations.items()

    ):

        metrics = evaluate_spatial_configuration(

            specification.economics,

            configuration,

            policy,

            weights,

            shell_hazards

        )

        upfront = metrics[
            "Upfront_Private_Cost"
        ]

        if not np.isfinite(upfront) or upfront <= 0:

            raise ValueError(
                "Invalid spacecraft upfront investment cost."
            )

        affordable = (

            upfront <= max(0.0, available_cash)

        )

        if commercial:

            viable = (

                np.isfinite(metrics["Expected_NPV"])

                and metrics["Expected_NPV"]

                > specification.minimum_npv

            )

        else:

            budget = specification.mission_budget

            viable = (

                budget is not None

                and np.isfinite(
                    metrics["Cost_Effectiveness"]
                )

                and metrics[
                    "Expected_Private_Lifecycle_Cost"
                ] <= budget

            )

        metrics.update({

            "Configuration_ID": configuration_id,

            "Affordable": affordable,

            "Economically_Viable": viable,

            "Feasible": (

                metrics["Eligible"]

                and affordable

                and viable

            )

        })

        alternatives.append(metrics)

    feasible = [

        item

        for item in alternatives

        if item["Feasible"]

    ]

    if not feasible or annual_demand == 0:

        return {

            "Launches": 0,

            "Configuration_ID": None,

            "Selected_Metrics": None,

            "Alternatives": alternatives

        }

    if commercial:

        selected = min(

            feasible,

            key=lambda item: (

                -item["Expected_NPV"],

                item["Upfront_Private_Cost"],

                item["Configuration_ID"]

            )

        )

    else:

        selected = min(

            feasible,

            key=lambda item: (

                item["Cost_Effectiveness"],

                item["Upfront_Private_Cost"],

                item["Configuration_ID"]

            )

        )

    quantity = min(

        int(annual_demand),

        int(np.floor(

            max(0.0, available_cash)

            / selected["Upfront_Private_Cost"]

        ))

    )

    return {

        "Launches": quantity,

        "Configuration_ID": (
            selected["Configuration_ID"]
        ),

        "Selected_Metrics": selected,

        "Alternatives": alternatives

    }
