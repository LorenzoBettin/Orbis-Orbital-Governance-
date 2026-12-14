"""
ORBIS — Integrated simulation evaluation interface.

Provides scalar environmental, economic, strategic
and regulatory performance indicators.
"""

from time import perf_counter

import numpy as np

from .regulated_integrated_model import (
    RegulatedIntegratedOrbisModel
)


def safe_ratio(numerator, denominator):

    return (
        float(numerator / denominator)
        if denominator > 0 else np.nan
    )


def extract_integrated_outcomes(result):

    model = result["Model"].sort_values("Year")
    agents = result["Agents"]

    final = model.iloc[-1]

    launches = agents["Launches"].sum()
    demand = agents["Demand"].sum()

    eu = agents.loc[
        agents["Jurisdiction"].eq("EU")
    ]

    non_eu = agents.loc[
        agents["Jurisdiction"].eq("Non-EU")
    ]

    eu_fulfilment = safe_ratio(
        eu["Launches"].sum(),
        eu["Demand"].sum()
    )

    non_eu_fulfilment = safe_ratio(
        non_eu["Launches"].sum(),
        non_eu["Demand"].sum()
    )

    transfers = (
        agents["Deposit_Paid"]
        + agents["Orbital_Fee"]
        + agents["ADR_Levy"]
        - agents["Deposit_Refund"]
        - agents["Mitigation_Subsidy"]
    )

    outcomes = {

        # Environmental outcomes

        "Final_Orbital_Objects":
            final["Total_Objects"],

        "Final_Debris":
            final["Debris"],

        "Final_Active":
            final["Active payload"],

        "Cumulative_Collisions":
            final["Cumulative_Collision_Events"],

        "Final_Mission_Hazard_per_Million":
            final["Mean_Mission_Hazard"] * 1e6,

        "Maximum_Final_Shell_Hazard_per_Million":
            final["Maximum_Shell_Hazard"] * 1e6,

        "Managed_Mission_Losses":
            final["Cumulative_Managed_Mission_Losses"],

        "Completed_Disposals":
            final["Cumulative_Disposal_Removals"],

        # Economic outcomes

        "Cumulative_Launches":
            launches,

        "Cumulative_Demand":
            demand,

        "Demand_Fulfilment_Pct":
            100 * safe_ratio(launches, demand),

        "Cumulative_Service_Units":
            agents["Service_Units"].sum(),

        "Sustainable_Adoption_Pct":
            100 * safe_ratio(
                agents["Sustainable_Launches"].sum(),
                launches
            ),

        "Final_Distressed_Operators":
            final["Distressed_Operators"],

        "Final_Operator_Cash":
            final["Total_Cash"],

        "Resource_Investment":
            agents["Resource_Investment_Expenditure"].sum(),

        # European strategic outcomes

        "EU_Launches":
            eu["Launches"].sum(),

        "Non_EU_Launches":
            non_eu["Launches"].sum(),

        "EU_Launch_Share_Pct":
            100 * safe_ratio(
                eu["Launches"].sum(),
                launches
            ),

        "EU_Demand_Fulfilment_Pct":
            100 * eu_fulfilment,

        "Non_EU_Demand_Fulfilment_Pct":
            100 * non_eu_fulfilment,

        "Jurisdiction_Fulfilment_Gap_pp":
            100 * (eu_fulfilment - non_eu_fulfilment),

        "EU_Service_Units":
            eu["Service_Units"].sum(),

        "EU_Net_Regulatory_Cash_Transfers":
            transfers.loc[eu.index].sum(),

        "Non_EU_Net_Regulatory_Cash_Transfers":
            transfers.loc[non_eu.index].sum(),

        # Regulatory outcomes

        "Final_Regulatory_Cash":
            final["Regulatory_Cash"],

        "Final_Deposit_Liability":
            final["Deposit_Liability"],

        "Final_Unencumbered_Cash":
            final["Unencumbered_Public_Cash"],

        "Final_ADR_Funds":
            final["ADR_Funds"],

        "Cumulative_Deposits":
            final["Cumulative_Deposits"],

        "Cumulative_Refunds":
            final["Cumulative_Refunds"],

        "Cumulative_Forfeitures":
            final["Cumulative_Forfeitures"],

        "Cumulative_Subsidies":
            final["Cumulative_Subsidies"],

        "Cumulative_ADR_Levies":
            final["Cumulative_ADR_Levies"],

        "Cumulative_ADR_Expenditure":
            final["Cumulative_ADR_Expenditure"],

        "Cumulative_ADR_Removed":
            final["Cumulative_ADR_Removals"],

        "ADR_Fund_Utilisation_Pct":
            100 * safe_ratio(
                final["Cumulative_ADR_Expenditure"],
                final["Cumulative_ADR_Levies"]
            ),

        # Numerical verification indicators

        "Max_Physical_Error":
            model["Accounting_Error"].abs().max(),

        "Max_Ownership_Error":
            model["Ownership_Error"].abs().max(),

        "Max_Private_Cash_Error":
            model["Max_Agent_Cash_Error"].abs().max(),

        "Max_Public_Cash_Error":
            model["Regulatory_Cash_Error"].abs().max(),

        "Max_Deposit_Ownership_Error":
            model["Deposit_Ownership_Error"].abs().max(),

        "Solver_Evaluations":
            model["Solver_Evaluations"].sum()

    }

    return {
        name: float(value)
        for name, value in outcomes.items()
    }


def evaluate_integrated_model(

    reference_stepper,

    economic_inputs,

    specifications,

    orbital_preferences,

    policy_by_jurisdiction,

    governance_id="Experiment",

    horizon=25,

    market_scale=1.0,

    initial_capital_multiplier=1.0,

    initial_public_funding=0.0,

    adr_removal_cost=10_000_000,

    adr_technological_capacity=50,

    seed=1001,

    allocation_seed=2027,

    return_trajectories=False

):

    start = perf_counter()

    model = RegulatedIntegratedOrbisModel(

        reference_stepper=reference_stepper,

        economic_inputs=economic_inputs,

        specifications=specifications,

        orbital_preferences=orbital_preferences,

        policy_by_jurisdiction=policy_by_jurisdiction,

        governance_id=governance_id,

        horizon=horizon,

        market_scale=market_scale,

        initial_capital_multiplier=initial_capital_multiplier,

        initial_public_funding=initial_public_funding,

        adr_removal_cost=adr_removal_cost,

        adr_technological_capacity=adr_technological_capacity,

        seed=seed,

        allocation_seed=allocation_seed

    )

    result = model.run()

    outcomes = extract_integrated_outcomes(result)

    outcomes["Runtime_seconds"] = (
        perf_counter() - start
    )

    if return_trajectories:

        return {
            "Outcomes": outcomes,
            "Trajectories": result
        }

    return outcomes
