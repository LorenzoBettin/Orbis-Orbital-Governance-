"""
ORBIS V1 — Orbital physical relationships.

Physical mechanisms recovered from the verified
ORBIS V0.3 research implementation.
"""

import numpy as np
import pandas as pd

from .configuration import *

def build_disposal_compartments(
    architecture,
    mean_duration,
    stages_per_shell=1
):

    if (
        not np.isfinite(mean_duration)
        or mean_duration <= 0
        or not isinstance(stages_per_shell, int)
        or stages_per_shell < 1
    ):
        raise ValueError("Invalid disposal parameters.")

    matrix = residence_matrices[architecture]

    records = []

    for origin in range(N_SHELLS):

        # Visit occupied shells from highest to lowest

        occupied = np.where(
            matrix[origin] > 1e-12
        )[0][::-1]

        for destination in occupied:

            residence = (
                matrix[origin, destination]
                * mean_duration
            )

            for stage in range(stages_per_shell):

                stage_duration = (
                    residence / stages_per_shell
                )

                records.append({
                    "Origin_Index": origin,

                    "Destination_Index": destination,

                    "Origin_Shell":
                        transport_shells[origin],

                    "Occupied_Shell":
                        transport_shells[destination],

                    "Stage": stage + 1,

                    "Mean_Residence_years":
                        stage_duration,

                    "Transition_Rate":
                        1 / stage_duration
                })

    compartments = pd.DataFrame(records)

    compartments["Compartment_ID"] = np.arange(
        len(compartments)
    )

    expected_duration = (
        compartments
        .groupby("Origin_Index")
        ["Mean_Residence_years"]
        .sum()
        .reindex(range(N_SHELLS))
    )

    np.testing.assert_allclose(
        expected_duration,
        mean_duration,
        atol=1e-10
    )

    return compartments


def build_disposal_operator(
    architecture,
    mean_duration,
    stages_per_shell=1
):

    compartments = build_disposal_compartments(
        architecture,
        mean_duration,
        stages_per_shell
    )

    n = len(compartments)

    transport = np.zeros((n, n))

    injection = np.zeros((n, N_SHELLS))

    projection = np.zeros((N_SHELLS, n))

    removal = np.zeros(n)

    for row in compartments.itertuples():

        projection[
            row.Destination_Index,
            row.Compartment_ID
        ] = 1

    for origin in range(N_SHELLS):

        group = compartments.loc[
            compartments["Origin_Index"].eq(origin)
        ]

        indices = group[
            "Compartment_ID"
        ].to_numpy()

        rates = group[
            "Transition_Rate"
        ].to_numpy()

        injection[indices[0], origin] = 1

        for position, index in enumerate(indices):

            rate = rates[position]

            transport[index, index] -= rate

            if position < len(indices) - 1:

                next_index = indices[position + 1]

                transport[next_index, index] += rate

            else:

                removal[index] = rate

    # All internal transfers conserve objects.
    # Only final compartment exits remove objects.

    np.testing.assert_allclose(
        transport.sum(axis=0) + removal,
        0,
        atol=1e-10
    )

    np.testing.assert_allclose(
        injection.sum(axis=0),
        1
    )

    np.testing.assert_allclose(
        projection.sum(axis=0),
        1
    )

    return {
        "Compartments": compartments,

        "Transport": transport,

        "Injection": injection,

        "Projection": projection,

        "Removal": removal
    }


def fragmentation_outcome(
    mass_1_kg,
    mass_2_kg,
    velocity_m_s=10000.0,
    minimum_length_m=0.10,
    threshold_j_kg=40000.0
):

    parameters = np.asarray([
        mass_1_kg,
        mass_2_kg,
        velocity_m_s,
        minimum_length_m,
        threshold_j_kg
    ], dtype=float)

    if (
        not np.isfinite(parameters).all()
        or np.any(parameters <= 0)
    ):
        raise ValueError(
            "Invalid fragmentation parameters."
        )

    target_mass = max(mass_1_kg, mass_2_kg)
    projectile_mass = min(mass_1_kg, mass_2_kg)

    kinetic_energy = (
        0.5
        * projectile_mass
        * velocity_m_s**2
    )

    specific_energy = (
        kinetic_energy / target_mass
    )

    catastrophic = (
        specific_energy >= threshold_j_kg
    )

    if catastrophic:

        effective_mass = (
            target_mass + projectile_mass
        )

        destroyed_parents = 2

    else:

        velocity_km_s = velocity_m_s / 1000

        effective_mass = (
            projectile_mass
            * velocity_km_s**2
        )

        destroyed_parents = 1

    fragment_yield = (
        SBM_COEFFICIENT
        * effective_mass**SBM_MASS_EXPONENT
        * minimum_length_m**SBM_LENGTH_EXPONENT
    )

    return {
        "Target_Mass_kg": target_mass,

        "Projectile_Mass_kg": projectile_mass,

        "Kinetic_Energy_J": kinetic_energy,

        "Specific_Energy_J_kg": specific_energy,

        "Specific_Energy_J_g":
            specific_energy / 1000,

        "Catastrophic": catastrophic,

        "Effective_Breakup_Mass": effective_mass,

        "Destroyed_Parents": destroyed_parents,

        "Fragment_Yield": fragment_yield
    }


def build_fragmentation_parameters(
    masses,
    velocity_m_s=10000,
    minimum_length_m=0.10,
    operational_failure_probability=0.50,
    debris_yield_multiplier=1.0
):

    masses = np.asarray(masses, dtype=float)

    if (
        masses.shape != (N_SPECIES,)
        or not np.isfinite(masses).all()
        or np.any(masses <= 0)
        or not 0 <= operational_failure_probability <= 1
        or not np.isfinite(debris_yield_multiplier)
        or debris_yield_multiplier < 0
    ):

        raise ValueError(
            "Invalid population fragmentation parameters."
        )

    pairs = MODEL_PAIRS

    n_pairs = len(pairs)

    yields = np.zeros(n_pairs)

    destruction = np.zeros(
        (n_pairs, N_SPECIES)
    )

    operational_failure = np.zeros(n_pairs)

    records = []

    for pair_index, (i, j) in enumerate(pairs):

        outcome = fragmentation_outcome(
            masses[i],
            masses[j],
            velocity_m_s=velocity_m_s,
            minimum_length_m=minimum_length_m
        )

        fragment_yield = outcome["Fragment_Yield"]

        if i == F and j == F:

            fragment_yield *= debris_yield_multiplier

        yields[pair_index] = fragment_yield

        if outcome["Catastrophic"]:

            destruction[pair_index, i] += 1
            destruction[pair_index, j] += 1

        else:

            if masses[i] < masses[j]:

                projectile, target = i, j

                destruction[
                    pair_index, projectile
                ] += 1

                if target == A:

                    operational_failure[pair_index] = (
                        operational_failure_probability
                    )

            elif masses[j] < masses[i]:

                projectile, target = j, i

                destruction[
                    pair_index, projectile
                ] += 1

                if target == A:

                    operational_failure[pair_index] = (
                        operational_failure_probability
                    )

            else:

                # Symmetric expected accounting
                # when representative masses are equal.

                destruction[pair_index, i] += 0.5
                destruction[pair_index, j] += 0.5

                operational_failure[pair_index] = (
                    0.5
                    * operational_failure_probability
                    * (int(i == A) + int(j == A))
                )

        records.append({
            "Pair_Index": pair_index,

            "Species_1": MODEL_SPECIES[i],

            "Species_2": MODEL_SPECIES[j],

            "Mass_1_kg": masses[i],

            "Mass_2_kg": masses[j],

            "Specific_Energy_J_g":
                outcome["Specific_Energy_J_g"],

            "Catastrophic":
                outcome["Catastrophic"],

            "Fragment_Yield":
                fragment_yield,

            "Destroyed_Parents":
                destruction[pair_index].sum(),

            "Operational_Failures":
                operational_failure[pair_index]
        })

    return {
        "Pairs": pairs,

        "Yield": yields,

        "Destruction": destruction,

        "Operational_Failure":
            operational_failure,

        "Summary": pd.DataFrame(records)
    }


def build_shell_fragmentation(
    velocity_profile,
    masses=None,
    operational_failure_probability=0.5,
    debris_yield_multiplier=1.0
):

    if masses is None:

        masses = population_masses.copy()

    velocity_profile = np.asarray(
        velocity_profile,
        dtype=float
    )

    if (
        velocity_profile.shape != (N_SHELLS,)
        or not np.isfinite(velocity_profile).all()
        or np.any(velocity_profile <= 0)
    ):

        raise ValueError(
            "Invalid fragmentation velocity profile."
        )

    yields = np.zeros(
        (N_SHELLS, N_PAIRS)
    )

    destruction = np.zeros(
        (N_SHELLS, N_PAIRS, N_SPECIES)
    )

    operational_failure = np.zeros(
        (N_SHELLS, N_PAIRS)
    )

    catastrophic = np.zeros(
        (N_SHELLS, N_PAIRS),
        dtype=bool
    )

    for s, velocity in enumerate(velocity_profile):

        parameters = build_fragmentation_parameters(
            masses,
            velocity_m_s=velocity,
            operational_failure_probability=(
                operational_failure_probability
            ),
            debris_yield_multiplier=(
                debris_yield_multiplier
            )
        )

        assert list(parameters["Pairs"]) == collision_pairs

        yields[s] = parameters["Yield"]

        destruction[s] = parameters["Destruction"]

        operational_failure[s] = (
            parameters["Operational_Failure"]
        )

        catastrophic[s] = (
            parameters["Summary"]["Catastrophic"]
            .to_numpy(dtype=bool)
        )

    return {
        "Yield": yields,

        "Destruction": destruction,

        "Operational_Failure": operational_failure,

        "Catastrophic": catastrophic
    }


def calculate_continuous_collisions(
    population,
    avoidance_factors
):

    return (
        collision_coefficients
        * population[:, pair_i]
        * population[:, pair_j]
        * same_species_factor[None, :]
        * avoidance_factors[None, :]
    )

v0_collision_function = calculate_continuous_collisions

def calculate_revised_collisions(
    population,
    prepared,
    velocity_profile=None,
    active_mixing_factor=1.0,
    residual_active_factor=1.0,
    residual_disposal_factor=1.0,
    collision_scale=1.0
):

    population = np.asarray(
        population,
        dtype=float
    )

    if velocity_profile is None:

        velocity_profile = np.full(
            N_SHELLS,
            REFERENCE_COLLISION_VELOCITY
        )

    velocity_profile = np.asarray(
        velocity_profile,
        dtype=float
    )

    factors = np.array([
        active_mixing_factor,
        residual_active_factor,
        residual_disposal_factor,
        collision_scale
    ])

    if (
        population.shape != (N_SHELLS, N_SPECIES)
        or not np.isfinite(population).all()
        or np.any(population < 0)
        or velocity_profile.shape != (N_SHELLS,)
        or not np.isfinite(velocity_profile).all()
        or np.any(velocity_profile < 0)
        or not np.isfinite(factors).all()
        or np.any(factors < 0)
        or active_mixing_factor > 1
    ):

        raise ValueError("Invalid collision inputs.")

    # Preserve the original residual collision engine.

    events = v0_collision_function(
        population,
        prepared["avoidance_factors"]
    )

    events = (
        events
        * prepared["collision_multiplier"]
    )

    # Correct for representative encounter velocity.

    events *= (
        velocity_profile[:, None]
        / REFERENCE_COLLISION_VELOCITY
    )

    # Population-pair corrections.

    for k, (i, j) in enumerate(collision_pairs):

        if i == A and j == A:

            events[:, k] *= active_mixing_factor

        if A in (i, j):

            events[:, k] *= residual_active_factor

        if P in (i, j):

            events[:, k] *= residual_disposal_factor

    events *= collision_scale

    assert np.isfinite(events).all()

    assert np.all(events >= 0)

    return events


def calculate_collision_consequences(
    events,
    prepared,
    fragmentation=None
):

    events = np.asarray(events, dtype=float)

    if (
        events.shape != (N_SHELLS, N_PAIRS)
        or not np.isfinite(events).all()
        or np.any(events < 0)
    ):
        raise ValueError("Invalid collision event rates.")

    # Legacy V0 formulation

    if fragmentation is None:

        destruction = np.zeros(
            (N_SHELLS, N_SPECIES)
        )

        for k, (i, j) in enumerate(collision_pairs):

            destruction[:, i] += events[:, k]
            destruction[:, j] += events[:, k]

        gross_fragments = (
            events.sum(axis=1)
            * prepared["fragment_yield"]
        )

        operational_failures = np.zeros(N_SHELLS)

        catastrophic_events = np.zeros(N_SHELLS)

    # Revised physical formulation

    else:

        destruction = np.einsum(
            "sp,spk->sk",
            events,
            fragmentation["Destruction"]
        )

        gross_fragments = (
            events * fragmentation["Yield"]
        ).sum(axis=1)

        operational_failures = (
            events
            * fragmentation["Operational_Failure"]
        ).sum(axis=1)

        catastrophic_events = (
            events
            * fragmentation["Catastrophic"]
        ).sum(axis=1)

    return {

        "Destruction": destruction,

        "Gross_Fragments": gross_fragments,

        "Operational_Failures":
            operational_failures,

        "Catastrophic_Events":
            catastrophic_events

    }


def calculate_damage_induced_disposal_failure(
    events,
    fragmentation,
    failure_probability=0.0
):

    events = np.asarray(events, dtype=float)

    if (
        events.shape != (N_SHELLS, N_PAIRS)
        or not np.isfinite(events).all()
        or np.any(events < 0)
        or not np.isfinite(failure_probability)
        or not 0 <= failure_probability <= 1
    ):
        raise ValueError(
            "Invalid disposal failure inputs."
        )

    if fragmentation is None:

        return np.zeros(N_SHELLS)

    surviving_disposal = np.zeros_like(events)

    for k, (i, j) in enumerate(collision_pairs):

        participating = (
            int(i == P) + int(j == P)
        )

        surviving_disposal[:, k] = (

            participating

            - fragmentation["Destruction"][:, k, P]

        )

    assert np.all(
        surviving_disposal >= -1e-10
    )

    failure_rates = (

        events

        * np.maximum(surviving_disposal, 0)

        * failure_probability

    ).sum(axis=1)

    return failure_rates


def calculate_noncollision_breakups(
    population,
    inactive_hazard=0.0,
    rocket_hazard=0.0,
    inactive_yield=100.0,
    rocket_yield=200.0,
    passivation_effectiveness=0.0
):

    population = np.asarray(
        population, dtype=float
    )

    parameters = np.asarray([
        inactive_hazard,
        rocket_hazard,
        inactive_yield,
        rocket_yield,
        passivation_effectiveness
    ])

    if (
        population.shape != (N_SHELLS, N_SPECIES)
        or not np.isfinite(population).all()
        or np.any(population < 0)
        or not np.isfinite(parameters).all()
        or np.any(parameters < 0)
        or passivation_effectiveness > 1
    ):
        raise ValueError(
            "Invalid non-collision breakup inputs."
        )

    hazards = np.zeros(N_SPECIES)

    hazards[D] = inactive_hazard
    hazards[R] = rocket_hazard

    hazards *= (
        1 - passivation_effectiveness
    )

    yields = np.zeros(N_SPECIES)

    yields[D] = inactive_yield
    yields[R] = rocket_yield

    parent_losses = (
        population * hazards[None, :]
    )

    fragment_generation = (
        parent_losses @ yields
    )

    return {

        "Parent_Losses": parent_losses,

        "Events": parent_losses.sum(axis=1),

        "Gross_Fragments": fragment_generation

    }


def calculate_adr_removals(
    population,
    annual_capacity=0.0,
    strategy="Risk-weighted",
    depletion_timescale=1.0
):

    population = np.asarray(
        population, dtype=float
    )

    if (
        population.shape != (N_SHELLS, N_SPECIES)
        or not np.isfinite(population).all()
        or np.any(population < 0)
        or not np.isfinite(annual_capacity)
        or annual_capacity < 0
        or not np.isfinite(depletion_timescale)
        or depletion_timescale <= 0
        or strategy not in [
            "Population-proportional",
            "Risk-weighted"
        ]
    ):
        raise ValueError("Invalid ADR inputs.")

    removals = np.zeros_like(population)

    eligible = np.zeros_like(population)

    eligible[:, D] = population[:, D]
    eligible[:, R] = population[:, R]

    if annual_capacity == 0 or eligible.sum() == 0:

        return removals

    if strategy == "Population-proportional":

        weights = eligible.copy()

    else:

        # Per-object geometric collision exposure.

        geometric_events = v0_collision_function(
            population,
            np.ones_like(reference_avoidance)
        )

        participation = np.zeros_like(population)

        for k, (i, j) in enumerate(collision_pairs):

            participation[:, i] += geometric_events[:, k]
            participation[:, j] += geometric_events[:, k]

        per_object_exposure = np.divide(

            participation,

            population,

            out=np.zeros_like(population),

            where=population > 0

        )

        # Bounded local residence-time proxy.

        residence = np.divide(

            1.0,

            reference_drag_rates,

            out=np.full_like(
                reference_drag_rates, 25.0
            ),

            where=reference_drag_rates > 0

        )

        persistence_factor = (
            np.clip(residence, 0, 25) / 25
        )

        weights = (

            eligible

            * population_masses[None, :]

            * per_object_exposure

            * persistence_factor

        )

        if weights.sum() <= 0:

            weights = eligible.copy()

    proposed_removals = (

        annual_capacity

        * weights

        / weights.sum()

    )

    # Prevent excessive removal from depleted populations.

    removals = np.minimum(

        proposed_removals,

        eligible / depletion_timescale

    )

    return removals

