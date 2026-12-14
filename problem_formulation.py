"""
ORBIS — Preliminary physical EMA Workbench formulation.

Provides an experiment interface to the standalone
physical simulation engine.

The formulation is intended for interface testing
and preliminary exploratory modelling.

Economic and behavioural mechanisms are excluded.
"""

from pathlib import Path
from copy import deepcopy

import json

from ema_workbench import (
    Model,
    RealParameter,
    ScalarOutcome
)

from .model_core import run_orbis

from .metrics import (
    calculate_environmental_metrics
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REFERENCE_PATH = (
    PROJECT_ROOT
    / "config"
    / "physical_ema_reference.json"
)


def load_ema_reference():

    with REFERENCE_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def evaluate_physical_model(

    launch_multiplier=1.0,
    collision_multiplier=1.0,
    inactive_breakup_hazard=0.001,
    rocket_breakup_hazard=0.002,
    disposal_probability=0.90,
    disposal_duration_years=5.0,
    passivation_effectiveness=0.0,
    adr_capacity=0.0

):

    """
    Execute one deterministic ORBIS physical experiment.

    Inputs represent uncertainties and physical
    intervention parameters supplied by EMA Workbench.

    Returns scalar environmental performance indicators.
    """

    reference = load_ema_reference()

    config = deepcopy(reference["configuration"])

    options = deepcopy(reference["options"])


    # External physical uncertainties.

    config["launch_multiplier"] = launch_multiplier

    config["collision_multiplier"] = collision_multiplier

    options["inactive_breakup_hazard"] = (
        inactive_breakup_hazard
    )

    options["rocket_breakup_hazard"] = (
        rocket_breakup_hazard
    )


    # Physical intervention parameters.

    config["disposal_probability"] = (
        disposal_probability
    )

    config["disposal_duration_years"] = (
        disposal_duration_years
    )

    options["passivation_effectiveness"] = (
        passivation_effectiveness
    )

    options["adr_capacity"] = adr_capacity


    result = run_orbis(
        config,
        **options
    )

    return calculate_environmental_metrics(result)


def get_physical_model():

    """
    Construct the preliminary physical EMA model.
    """

    model = Model(
        "ORBISV1",
        function=evaluate_physical_model
    )


    model.uncertainties = [

        RealParameter(
            "launch_multiplier",
            0.5,
            2.0
        ),

        RealParameter(
            "collision_multiplier",
            0.5,
            2.0
        ),

        RealParameter(
            "inactive_breakup_hazard",
            0.0001,
            0.002
        ),

        RealParameter(
            "rocket_breakup_hazard",
            0.0002,
            0.004
        )

    ]


    model.levers = [

        RealParameter(
            "disposal_probability",
            0.70,
            0.99
        ),

        RealParameter(
            "disposal_duration_years",
            1.0,
            5.0
        ),

        RealParameter(
            "passivation_effectiveness",
            0.0,
            0.95
        ),

        RealParameter(
            "adr_capacity",
            0.0,
            20.0
        )

    ]


    model.outcomes = [

        ScalarOutcome(
            "Final_Debris",
            kind=ScalarOutcome.MINIMIZE
        ),

        ScalarOutcome(
            "Peak_Debris"
        ),

        ScalarOutcome(
            "Cumulative_Collisions",
            kind=ScalarOutcome.MINIMIZE
        ),

        ScalarOutcome(
            "Cumulative_Catastrophic_Collisions"
        ),

        ScalarOutcome(
            "Debris_Object_Years",
            kind=ScalarOutcome.MINIMIZE
        ),

        ScalarOutcome(
            "Final_Active"
        ),

        ScalarOutcome(
            "ADR_Removals"
        ),

        ScalarOutcome(
            "Disposal_Removals"
        )

    ]

    return model
