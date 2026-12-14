"""
ORBIS — EMA Workbench model construction.

Constructs uncertainty, policy and outcome objects
from the exploratory registries.
"""

from pathlib import Path
import json

import pandas as pd

from ema_workbench import (
    Model,
    RealParameter,
    IntegerParameter,
    CategoricalParameter,
    ScalarOutcome
)


PHYSICAL_SPATIAL_UNCERTAINTIES = {

    "collision_multiplier",

    "drag_multiplier",

    "orbital_concentration"

}


def build_parameter(row, categories):

    parameter_type = row["Parameter_Type"]

    name = row["Parameter"]

    if parameter_type == "Real":

        return RealParameter(

            name,

            float(row["Lower"]),

            float(row["Upper"])

        )

    if parameter_type == "Integer":

        return IntegerParameter(

            name,

            int(row["Lower"]),

            int(row["Upper"])

        )

    if parameter_type == "Categorical":

        return CategoricalParameter(

            name,

            categories[name]

        )

    raise ValueError(
        f"Unsupported parameter type: {parameter_type}"
    )


def build_ema_model(

    project_root,

    evaluator,

    mode="Core",

    verified_uncertainties=None

):

    if mode not in {"Core", "Full"}:

        raise ValueError("Invalid exploratory mode.")

    root = Path(project_root)

    data_dir = (
        root / "data" / "processed" / "exploratory"
    )

    config_dir = root / "config"

    results_dir = root / "results" / "exploratory"

    uncertainties = pd.read_csv(
        data_dir / "initial_uncertainty_design.csv"
    )

    levers = pd.read_csv(
        data_dir / "exploratory_policy_lever_registry.csv"
    )

    outcomes = pd.read_csv(
        results_dir / "ema_outcome_candidates.csv"
    )

    uncertainty_metadata = json.loads(

        (
            config_dir / "exploratory_uncertainties.json"
        ).read_text(encoding="utf-8")

    )

    policy_metadata = json.loads(

        (
            config_dir / "exploratory_policy_levers.json"
        ).read_text(encoding="utf-8")

    )

    if mode == "Core":

        uncertainties = uncertainties.loc[

            ~uncertainties["Parameter"].isin(
                PHYSICAL_SPATIAL_UNCERTAINTIES
            )

        ]

    candidate_names = set(
        uncertainties["Parameter"]
    )

    verified = set(verified_uncertainties or [])

    missing_verification = candidate_names - verified

    if missing_verification:

        raise RuntimeError(

            "Unverified uncertainty activation: "

            f"{sorted(missing_verification)}"

        )

    model = Model(

        "ORBIS",

        function=evaluator

    )

    model.uncertainties = [

        build_parameter(

            row,

            uncertainty_metadata["Categorical_Levels"]

        )

        for row in uncertainties.to_dict("records")

    ]

    model.levers = [

        build_parameter(

            row,

            policy_metadata["Categorical_Levels"]

        )

        for row in levers.to_dict("records")

    ]

    direction_mapping = {

        "Minimise": ScalarOutcome.MINIMIZE,

        "Maximise": ScalarOutcome.MAXIMIZE

    }

    model.outcomes = [

        ScalarOutcome(

            row["Outcome"],

            kind=direction_mapping.get(

                row["Direction"],

                ScalarOutcome.INFO

            )

        )

        for row in outcomes.to_dict("records")

    ]

    return model
