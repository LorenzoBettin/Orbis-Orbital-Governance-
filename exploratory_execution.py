"""
ORBIS — Standalone exploratory simulation execution.
"""

from copy import deepcopy
from functools import partial

import numpy as np

from .exploratory_factory import prepare_experiment_inputs

from .exploratory_inputs import load_released_inputs

from .integrated_evaluation import evaluate_integrated_model

from .exploratory_performance import validate_simulation_outcomes


def reconstruct_orbital_preferences(
    prepared,
    allocation_builder=None
):

    concentration = prepared["Uncertainties"][
        "orbital_concentration"
    ]

    nominal_concentration = prepared[
        "Nominal_Configuration"
    ]["Orbital_Concentration"]

    nominal_seed = prepared[
        "Nominal_Configuration"
    ]["Orbital_Allocation_Seed"]

    if (
        concentration == nominal_concentration
        and prepared["Allocation_Seed"] == nominal_seed
    ):

        return deepcopy(
            prepared["Nominal_Orbital_Preferences"]
        )

    if allocation_builder is None:

        raise NotImplementedError(
            "Alternative orbital preferences require "
            "the verified spatial reconstruction adapter."
        )

    preferences = allocation_builder(prepared)

    expected_ids = {
        item.operator_id
        for item in prepared["Specifications"]
    }

    if set(preferences) != expected_ids:

        raise ValueError(
            "Reconstructed orbital preferences "
            "do not cover the complete operator population."
        )

    from .orbital_allocation import validate_orbital_weights

    return {
        operator_id: validate_orbital_weights(weights)
        for operator_id, weights in preferences.items()
    }


def evaluate_orbis(

    project_root,

    physical_builder,

    allocation_builder=None,

    horizon=None,

    decision_seed=None,

    allocation_seed=None,

    **parameters

):

    baseline = load_released_inputs(project_root)

    uncertainty_names = set(
        baseline["Uncertainty_Metadata"]["Nominal_Values"]
    )

    policy_names = set(
        baseline["Policy_Metadata"]["Reference_No_Intervention"]
    )

    unexpected = (
        set(parameters)
        - uncertainty_names
        - policy_names
    )

    if unexpected:

        raise ValueError(
            f"Unexpected experimental parameters: {unexpected}"
        )

    uncertainties = {
        name: value
        for name, value in parameters.items()
        if name in uncertainty_names
    }

    levers = {
        name: value
        for name, value in parameters.items()
        if name in policy_names
    }

    prepared = prepare_experiment_inputs(

        project_root,

        uncertainties=uncertainties,

        levers=levers,

        horizon=horizon,

        decision_seed=decision_seed,

        allocation_seed=allocation_seed

    )

    # Reconstruct a fresh physical environment.

    reference_stepper = physical_builder(prepared)

    # Reconstruct experiment-specific spatial preferences.

    preferences = reconstruct_orbital_preferences(

        prepared,

        allocation_builder=allocation_builder

    )

    outcomes = evaluate_integrated_model(

        reference_stepper=reference_stepper,

        economic_inputs=prepared["Economic_Inputs"],

        specifications=prepared["Specifications"],

        orbital_preferences=preferences,

        policy_by_jurisdiction=prepared["Policy_Mapping"],

        governance_id=prepared["Policy_ID"][:12],

        horizon=prepared["Horizon"],

        initial_public_funding=float(
            prepared["Nominal_Configuration"][
                "Initial_Public_Funding"
            ]
        ),

        seed=prepared["Decision_Seed"],

        allocation_seed=prepared["Allocation_Seed"],

        **prepared["Direct_Parameters"]

    )

    performance = prepared["Performance_Metadata"]

    if not validate_simulation_outcomes(

        outcomes,

        performance["Primary_Objectives"],

        performance["Numerical_Tolerances"]

    ):

        raise RuntimeError(
            "Integrated simulation failed numerical validation."
        )

    return outcomes


def make_orbis_evaluator(

    project_root,

    physical_builder,

    allocation_builder=None,

    horizon=None

):

    return partial(

        evaluate_orbis,

        project_root=str(project_root),

        physical_builder=physical_builder,

        allocation_builder=allocation_builder,

        horizon=horizon

    )
