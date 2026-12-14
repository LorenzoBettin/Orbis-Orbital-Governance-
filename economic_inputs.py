"""
ORBIS — Standalone economic input interface.

Load persisted operator, configuration and policy
libraries independently of research notebooks.

Apply exploratory economic parameter multipliers.
"""

from pathlib import Path
from dataclasses import replace

import numpy as np
import pandas as pd

from .economics import (
    SpacecraftEconomics,
    validate_economics
)

from .economic_policy import (
    SustainabilityConfiguration,
    RegulatoryPolicy,
    validate_policy_configuration
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


DEFAULT_DATA_DIR = (

    PROJECT_ROOT
    / "data"
    / "processed"
    / "economics"

)


def load_economic_inputs(data_dir=None):

    data_dir = (

        DEFAULT_DATA_DIR

        if data_dir is None

        else Path(data_dir)

    )


    archetype_table = pd.read_csv(

        data_dir / "operator_archetypes.csv"

    )

    configuration_table = pd.read_csv(

        data_dir / "sustainability_configurations.csv"

    )

    policy_table = pd.read_csv(

        data_dir / "regulatory_portfolios.csv"

    )

    budget_table = pd.read_csv(

        data_dir / "operator_budget_registry.csv"

    )

    uncertainty_table = pd.read_csv(

        data_dir / "economic_uncertainty_registry.csv"

    )


    unique_tables = [

        (archetype_table, "Archetype_ID"),

        (configuration_table, "Configuration_ID"),

        (policy_table, "Policy_ID"),

        (budget_table, "Archetype_ID"),

        (uncertainty_table, "Parameter")

    ]

    for table, key in unique_tables:

        if not table[key].is_unique:

            raise ValueError(
                f"Duplicate economic identifiers: {key}"
            )


    archetypes = {}


    for _, row in archetype_table.iterrows():

        revenue = row["Annual_Revenue_USD"]

        raw_lifetime = float(row["Lifetime_Years"])

        if (
            not np.isfinite(raw_lifetime)
            or not raw_lifetime.is_integer()
        ):
            raise ValueError("Invalid spacecraft lifetime.")


        spacecraft = SpacecraftEconomics(

            mass_kg=float(row["Mass_kg"]),

            manufacturing_cost=float(
                row["Manufacturing_Cost_USD"]
            ),

            launch_price_per_kg=float(
                row["Launch_Price_USD_kg"]
            ),

            integration_cost=float(
                row["Integration_Cost_USD"]
            ),

            annual_operating_cost=float(
                row["Annual_Operating_Cost_USD"]
            ),

            annual_revenue=(

                None if pd.isna(revenue)
                else float(revenue)

            ),

            lifetime_years=int(raw_lifetime),

            discount_rate=float(
                row["Discount_Rate"]
            ),

            eol_cost=float(
                row["EOL_Cost_USD"]
            )

        )

        validate_economics(spacecraft)

        archetypes[row["Archetype_ID"]] = spacecraft


    configurations = {}


    for _, row in configuration_table.iterrows():

        configuration = SustainabilityConfiguration(

            capex_premium=float(
                row["CAPEX_Premium"]
            ),

            opex_premium=float(
                row["OPEX_Premium"]
            ),

            eol_cost_multiplier=float(
                row["EOL_Cost_Multiplier"]
            ),

            disposal_probability=float(
                row["Disposal_Probability"]
            ),

            disposal_duration_years=float(
                row["Disposal_Duration_Years"]
            ),

            passivation_effectiveness=float(
                row["Passivation_Effectiveness"]
            ),

            hazard_multiplier=float(
                row["Hazard_Multiplier"]
            )

        )

        validate_policy_configuration(

            configuration,

            RegulatoryPolicy()

        )

        configurations[
            row["Configuration_ID"]
        ] = configuration


    policies = {}


    for _, row in policy_table.iterrows():

        policy = RegulatoryPolicy(

            annual_orbital_fee=float(
                row["Annual_Orbital_Fee"]
            ),

            disposal_deposit=float(
                row["Disposal_Deposit"]
            ),

            mitigation_subsidy_fraction=float(
                row["Mitigation_Subsidy_Fraction"]
            ),

            minimum_disposal_probability=float(
                row["Minimum_Disposal_Probability"]
            ),

            minimum_passivation=float(
                row["Minimum_Passivation"]
            ),

            annual_adr_levy=float(
                row["Annual_ADR_Levy"]
            )

        )

        validate_policy_configuration(

            SustainabilityConfiguration(),

            policy

        )

        policies[row["Policy_ID"]] = policy


    budgets = {}


    for _, row in budget_table.iterrows():

        budgets[row["Archetype_ID"]] = {

            "mission_budget": (

                None

                if pd.isna(row["Mission_Budget_USD"])

                else float(row["Mission_Budget_USD"])

            ),

            "upfront_budget": (

                None

                if pd.isna(row["Upfront_Budget_USD"])

                else float(row["Upfront_Budget_USD"])

            )

        }


    if set(archetypes) != set(budgets):

        raise ValueError(
            "Archetype and budget libraries differ."
        )


    return {

        "archetypes": archetypes,

        "configurations": configurations,

        "policies": policies,

        "budgets": budgets,

        "uncertainties": uncertainty_table

    }


def apply_economic_uncertainties(

    spacecraft,

    manufacturing_cost_multiplier=1.0,

    launch_price_multiplier=1.0,

    operating_cost_multiplier=1.0,

    revenue_multiplier=1.0,

    eol_cost_multiplier=1.0,

    discount_rate_multiplier=1.0

):

    multipliers = np.asarray([

        manufacturing_cost_multiplier,

        launch_price_multiplier,

        operating_cost_multiplier,

        revenue_multiplier,

        eol_cost_multiplier,

        discount_rate_multiplier

    ], dtype=float)


    if not np.isfinite(multipliers).all():

        raise ValueError(
            "Non-finite economic multiplier."
        )

    if np.any(multipliers < 0):

        raise ValueError(
            "Negative economic multiplier."
        )


    annual_revenue = (

        None

        if spacecraft.annual_revenue is None

        else spacecraft.annual_revenue
        * revenue_multiplier

    )


    updated = replace(

        spacecraft,

        manufacturing_cost=(
            spacecraft.manufacturing_cost
            * manufacturing_cost_multiplier
        ),

        launch_price_per_kg=(
            spacecraft.launch_price_per_kg
            * launch_price_multiplier
        ),

        annual_operating_cost=(
            spacecraft.annual_operating_cost
            * operating_cost_multiplier
        ),

        annual_revenue=annual_revenue,

        eol_cost=(
            spacecraft.eol_cost
            * eol_cost_multiplier
        ),

        discount_rate=(
            spacecraft.discount_rate
            * discount_rate_multiplier
        )

    )


    validate_economics(updated)

    return updated
