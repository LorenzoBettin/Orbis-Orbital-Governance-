"""
ORBIS — Experiment-specific exploratory input construction.
"""

import hashlib
import json

import numpy as np

from .exploratory_inputs import load_released_inputs

from .exploratory_economic_inputs import (
    transform_operator_economics
)

from .exploratory_uncertainties import (
    extract_direct_uncertainties,
    validate_orbital_concentration,
    validate_initial_disposal_uncertainty
)

from .exploratory_policy import (
    build_exploratory_policy_mapping
)


def configuration_identity(payload):

    canonical = json.dumps(

        payload,

        sort_keys=True,

        separators=(",", ":"),

        allow_nan=False

    )

    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()


def prepare_experiment_inputs(

    project_root,

    uncertainties=None,

    levers=None,

    horizon=None,

    decision_seed=None,

    allocation_seed=None

):

    baseline = load_released_inputs(project_root)

    config = baseline["Nominal_Configuration"]

    nominal_uncertainties = baseline[
        "Uncertainty_Metadata"
    ]["Nominal_Values"]

    reference_levers = baseline[
        "Policy_Metadata"
    ]["Reference_No_Intervention"]

    uncertainties = dict(uncertainties or {})
    levers = dict(levers or {})

    unexpected_uncertainties = (
        set(uncertainties) - set(nominal_uncertainties)
    )

    unexpected_levers = (
        set(levers) - set(reference_levers)
    )

    if unexpected_uncertainties:

        raise ValueError(
            f"Unknown uncertainties: {unexpected_uncertainties}"
        )

    if unexpected_levers:

        raise ValueError(
            f"Unknown policy levers: {unexpected_levers}"
        )

    x = {
        **nominal_uncertainties,
        **uncertainties
    }

    l = {
        **reference_levers,
        **levers
    }

    # Canonicalise numerical values for consistent hashing.

    for name in x:

        if name == "international_participation":

            x[name] = str(x[name])

        elif name == "adr_technological_capacity":

            value = float(x[name])

            if not np.isfinite(value) or int(value) != value:

                raise ValueError("Invalid ADR capacity.")

            x[name] = int(value)

        else:

            x[name] = float(x[name])

            if not np.isfinite(x[name]):

                raise ValueError(
                    f"Non-finite uncertainty: {name}"
                )

    for name in l:

        if name == "technology_standard":

            l[name] = str(l[name])

        else:

            l[name] = float(l[name])

    validate_initial_disposal_uncertainty(

        x["disposal_effectiveness_multiplier"]

    )

    validate_orbital_concentration(

        x["orbital_concentration"]

    )

    direct_parameters = extract_direct_uncertainties(x)

    resolved_horizon = (

        config["Simulation_Horizon"]

        if horizon is None else horizon

    )

    if (

        not np.isfinite(resolved_horizon)

        or resolved_horizon <= 0

        or int(resolved_horizon) != resolved_horizon

    ):

        raise ValueError("Invalid simulation horizon.")

    for name in ["collision_multiplier", "drag_multiplier"]:

        if x[name] <= 0:

            raise ValueError(f"Invalid physical multiplier: {name}")

    horizon = int(resolved_horizon)

    decision_seed = int(

        config["Decision_Seed"]

        if decision_seed is None else decision_seed

    )

    allocation_seed = int(

        config["Orbital_Allocation_Seed"]

        if allocation_seed is None else allocation_seed

    )

    specifications = transform_operator_economics(

        baseline["Operator_Specifications"],

        x

    )

    economic_inputs = baseline["Economic_Inputs"]

    policy_mapping = build_exploratory_policy_mapping(

        l,

        economic_inputs["configurations"],

        economic_inputs["policies"]["P0"],

        x["international_participation"]

    )

    scenario_payload = {

        "Release_SHA256": baseline["Release_SHA256"],

        "Uncertainties": x,

        "Horizon": horizon,

        "Operator_Count": len(specifications),

        "Decision_Seed": decision_seed,

        "Allocation_Seed": allocation_seed,

        "Initial_Public_Funding": float(
            config["Initial_Public_Funding"]
        )

    }

    scenario_id = configuration_identity(
        scenario_payload
    )

    policy_id = configuration_identity(l)

    return {

        "Scenario_ID": scenario_id,

        "Policy_ID": policy_id,

        "Scenario_Metadata": scenario_payload,

        "Uncertainties": x,

        "Policy_Levers": l,

        "Economic_Inputs": economic_inputs,

        "Specifications": specifications,

        "Nominal_Orbital_Preferences":
            baseline["Orbital_Preferences"],

        "Policy_Mapping": policy_mapping,

        "Direct_Parameters": direct_parameters,

        "Horizon": horizon,

        "Decision_Seed": decision_seed,

        "Allocation_Seed": allocation_seed,

        "Nominal_Configuration": config,

        "Performance_Metadata":
            baseline["Performance_Metadata"]

    }
