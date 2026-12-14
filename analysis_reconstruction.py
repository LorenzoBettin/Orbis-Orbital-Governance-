"""ORBIS — Physical and spatial uncertainty reconstruction."""

from copy import deepcopy
from functools import partial

import numpy as np

from .configuration import prepare_orbis_config
from .exploratory_inputs import load_released_inputs
from .exploratory_nominal_physics import build_nominal_physical_stepper
from .orbital_allocation import (
    load_orbital_allocation_registry,
    sample_operator_orbital_weights,
    validate_orbital_weights
)


def build_analysis_physical_stepper(prepared, project_root):

    nominal = load_released_inputs(project_root)[
        "Uncertainty_Metadata"
    ]["Nominal_Values"]

    # Recover the exact released physical object.
    fixture_inputs = dict(prepared)
    fixture_inputs["Uncertainties"] = {
        **prepared["Uncertainties"],
        "collision_multiplier": nominal["collision_multiplier"],
        "drag_multiplier": nominal["drag_multiplier"]
    }

    stepper = build_nominal_physical_stepper(
        fixture_inputs,
        project_root=project_root
    )

    config = deepcopy(stepper.config)

    # Scale the existing nominal configuration.
    # Preserve collision_scale and the drag-rate array.
    for name in ["collision_multiplier", "drag_multiplier"]:

        value = float(prepared["Uncertainties"][name])

        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid physical multiplier: {name}")

        config[name] *= value / float(nominal[name])

    stepper.config = config
    stepper.prepared = prepare_orbis_config(config)

    return stepper


def build_analysis_orbital_preferences(prepared):

    concentration = float(
        prepared["Uncertainties"]["orbital_concentration"]
    )

    if not np.isfinite(concentration) or concentration <= 0:
        raise ValueError("Invalid orbital concentration.")

    allocation_library = load_orbital_allocation_registry()

    preferences = {}

    for operator in prepared["Specifications"]:

        weights = sample_operator_orbital_weights(
            reference_weights=allocation_library[
                operator.archetype_id
            ],
            concentration=concentration,
            operator_id=operator.operator_id,
            seed=prepared["Allocation_Seed"]
        )

        preferences[operator.operator_id] = (
            validate_orbital_weights(weights)
        )

    return preferences


def make_analysis_builders(project_root):

    return (
        partial(
            build_analysis_physical_stepper,
            project_root=str(project_root)
        ),
        build_analysis_orbital_preferences
    )
