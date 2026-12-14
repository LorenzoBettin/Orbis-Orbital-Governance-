from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .economics import SpacecraftEconomics, calculate_capex
from .economic_inputs import (
    load_economic_inputs,
    apply_economic_uncertainties
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_AGENT_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "agents"
)

ECONOMIC_MULTIPLIERS = (
    "manufacturing_cost_multiplier",
    "launch_price_multiplier",
    "operating_cost_multiplier",
    "revenue_multiplier",
    "eol_cost_multiplier",
    "discount_rate_multiplier"
)


@dataclass(frozen=True)
class OperatorSpecification:

    operator_id: str
    archetype_id: str
    jurisdiction: str

    economics: SpacecraftEconomics

    annual_demand: int
    initial_capital: float

    vulnerability: float
    minimum_npv: float

    mission_budget: float | None

    annual_external_funding: float


def load_operator_population(
    data_dir=None,
    economic_inputs=None
):

    data_dir = (
        DEFAULT_AGENT_DATA_DIR
        if data_dir is None
        else Path(data_dir)
    )

    inputs = (
        load_economic_inputs()
        if economic_inputs is None
        else economic_inputs
    )

    table = pd.read_csv(
        data_dir / "synthetic_operator_population.csv"
    )

    if not table["Operator_ID"].is_unique:
        raise ValueError("Duplicate operator identifiers.")

    specifications = []

    for _, row in table.iterrows():

        archetype_id = row["Archetype_ID"]

        spacecraft = apply_economic_uncertainties(
            inputs["archetypes"][archetype_id],
            **{
                name: float(row[name])
                for name in ECONOMIC_MULTIPLIERS
            }
        )

        jurisdiction = row["Jurisdiction"]

        if jurisdiction not in {"EU", "Non-EU"}:
            raise ValueError("Unknown jurisdiction.")

        raw_demand = float(row["Annual_Deployment_Demand"])

        if (
            not np.isfinite(raw_demand)
            or not raw_demand.is_integer()
            or raw_demand < 0
        ):
            raise ValueError("Invalid deployment demand.")

        demand = int(raw_demand)

        capital = float(row["Initial_Investment_Capital"])

        vulnerability = float(row["vulnerability_multiplier"])

        minimum_npv = float(row["Minimum_Commercial_NPV"])

        mission_budget = (
            None
            if pd.isna(row["Mission_Budget"])
            else float(row["Mission_Budget"])
        )

        values = np.asarray([
            capital,
            vulnerability,
            minimum_npv
        ])

        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Invalid operator specification.")

        if mission_budget is not None:

            if (
                not np.isfinite(mission_budget)
                or mission_budget < 0
            ):
                raise ValueError("Invalid mission budget.")

        # Provisional public procurement allocation.
        # Commercial operators receive no automatic
        # external capital injection.

        annual_external_funding = (
            demand * calculate_capex(spacecraft)
            if spacecraft.annual_revenue is None
            else 0.0
        )

        specifications.append(
            OperatorSpecification(
                operator_id=str(row["Operator_ID"]),
                archetype_id=archetype_id,
                jurisdiction=jurisdiction,
                economics=spacecraft,
                annual_demand=demand,
                initial_capital=capital,
                vulnerability=vulnerability,
                minimum_npv=minimum_npv,
                mission_budget=mission_budget,
                annual_external_funding=annual_external_funding
            )
        )

    return specifications
