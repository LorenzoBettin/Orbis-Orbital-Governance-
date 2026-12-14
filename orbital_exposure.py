"""
ORBIS — Shell-specific active spacecraft exposure.

Derives collision participation, structural destruction,
operational failure and prospective mission-loss hazards
from the verified physical collision engine.
"""

import numpy as np
import pandas as pd

from .configuration import (
    N_SHELLS,
    N_SPECIES,
    N_PAIRS,
    transport_shells,
    collision_pairs,
    A
)

from .physics import (
    calculate_revised_collisions,
    calculate_collision_consequences
)

from .physical_state import (
    reconstruct_physical_population
)


ACTIVE_PARTICIPATION = np.array([

    int(i == A) + int(j == A)

    for i, j in collision_pairs

], dtype=float)


ACTIVE_ACTIVE_INDEX = collision_pairs.index(
    (A, A)
)


def validate_population(population):

    population = np.asarray(
        population,
        dtype=float
    )

    if (
        population.shape != (N_SHELLS, N_SPECIES)
        or not np.isfinite(population).all()
        or np.any(population < -1e-5)
    ):

        raise ValueError(
            "Invalid orbital population."
        )

    # Remove negligible numerical negatives.
    return np.maximum(population, 0)


def collision_events_for_population(
    population,
    stepper
):

    population = validate_population(
        population
    )

    return calculate_revised_collisions(

        population,

        stepper.prepared,

        velocity_profile=stepper.velocity_profile,

        active_mixing_factor=(
            stepper.active_mixing_factor
        ),

        residual_active_factor=(
            stepper.residual_active_factor
        ),

        residual_disposal_factor=(
            stepper.residual_disposal_factor
        ),

        collision_scale=stepper.collision_scale

    )


def mission_loss_probability(
    hazard,
    duration=1.0
):

    hazard = np.asarray(
        hazard,
        dtype=float
    )

    if (
        not np.isfinite(hazard).all()
        or np.any(hazard < 0)
        or not np.isfinite(duration)
        or duration < 0
    ):

        raise ValueError(
            "Invalid mission hazard or duration."
        )

    return -np.expm1(
        -hazard * duration
    )


def prospective_active_event_rates(
    population,
    stepper
):

    """
    Return active-involving event rates per active
    spacecraft, including the zero-population limit.

    The physical collision kernel is bilinear in
    the populations of interacting object classes.

    Setting the active population to one therefore
    allows active-other interaction coefficients
    to be recovered directly.

    Active-active interactions are subsequently
    rescaled to the actual active population.
    """

    population = validate_population(
        population
    )

    actual_active = population[:, A].copy()

    probe_population = population.copy()

    probe_population[:, A] = 1.0

    unit_events = collision_events_for_population(

        probe_population,

        stepper

    )

    active_pair_mask = (
        ACTIVE_PARTICIPATION > 0
    )

    # Non-active interactions do not contribute
    # to the mission hazard of an active spacecraft.

    unit_events[:, ~active_pair_mask] = 0.0

    # Active-active collisions scale quadratically
    # with active population.
    #
    # Dividing by active population produces
    # a linear dependence on its actual value.

    unit_events[:, ACTIVE_ACTIVE_INDEX] *= (
        actual_active
    )

    return unit_events


def calculate_shell_exposure(
    population,
    stepper
):

    population = validate_population(
        population
    )

    active_population = population[:, A]

    # --------------------------------------------------------
    # 1. Actual physical event rates
    # --------------------------------------------------------

    events = collision_events_for_population(

        population,

        stepper

    )

    consequences = calculate_collision_consequences(

        events,

        stepper.prepared,

        stepper.fragmentation

    )

    participation = (
        events @ ACTIVE_PARTICIPATION
    )

    active_destruction = consequences[
        "Destruction"
    ][:, A]

    operational_failures = consequences[
        "Operational_Failures"
    ]

    mission_losses = (

        active_destruction

        + operational_failures

    )

    # --------------------------------------------------------
    # 2. Per-spacecraft prospective exposure
    # --------------------------------------------------------

    unit_events = prospective_active_event_rates(

        population,

        stepper

    )

    unit_consequences = (
        calculate_collision_consequences(

            unit_events,

            stepper.prepared,

            stepper.fragmentation

        )
    )

    participation_hazard = (

        unit_events

        @ ACTIVE_PARTICIPATION

    )

    destruction_hazard = unit_consequences[
        "Destruction"
    ][:, A]

    operational_failure_hazard = (
        unit_consequences[
            "Operational_Failures"
        ]
    )

    mission_hazard = (

        destruction_hazard

        + operational_failure_hazard

    )

    annual_loss_probability = (
        mission_loss_probability(
            mission_hazard
        )
    )

    # --------------------------------------------------------
    # 3. Population-level consistency
    # --------------------------------------------------------

    np.testing.assert_allclose(

        participation_hazard * active_population,

        participation,

        rtol=1e-9,

        atol=1e-10

    )

    np.testing.assert_allclose(

        destruction_hazard * active_population,

        active_destruction,

        rtol=1e-9,

        atol=1e-10

    )

    np.testing.assert_allclose(

        operational_failure_hazard * active_population,

        operational_failures,

        rtol=1e-9,

        atol=1e-10

    )

    np.testing.assert_allclose(

        mission_hazard * active_population,

        mission_losses,

        rtol=1e-9,

        atol=1e-10

    )

    if np.any(

        mission_hazard

        > participation_hazard + 1e-10

    ):

        raise RuntimeError(

            "Mission-loss hazard exceeds active "

            "collision participation hazard."

        )

    # --------------------------------------------------------
    # 4. Exposure registry
    # --------------------------------------------------------

    return pd.DataFrame({

        "Shell_Index": np.arange(
            N_SHELLS
        ),

        "Orbital_Shell_km": transport_shells,

        "Active_Payloads": active_population,

        "Total_Objects": population.sum(axis=1),

        "Collision_Events_per_Year": (
            events.sum(axis=1)
        ),

        "Active_Collision_Participations": (
            participation
        ),

        "Active_Destruction_per_Year": (
            active_destruction
        ),

        "Operational_Failures_per_Year": (
            operational_failures
        ),

        "Mission_Losses_per_Year": (
            mission_losses
        ),

        "Participation_Hazard": (
            participation_hazard
        ),

        "Destruction_Hazard": (
            destruction_hazard
        ),

        "Operational_Failure_Hazard": (
            operational_failure_hazard
        ),

        "Mission_Loss_Hazard": (
            mission_hazard
        ),

        "Annual_Mission_Loss_Probability": (
            annual_loss_probability
        ),

        "Annual_Survival_Probability": (
            np.exp(-mission_hazard)
        ),

        "Mission_Loss_Rate_per_Million": (
            mission_hazard * 1e6
        ),

        "Loss_Probability_per_Million": (
            annual_loss_probability * 1e6
        )

    })


def calculate_state_exposure(
    state,
    stepper
):

    population = reconstruct_physical_population(

        state,

        stepper.layout

    )

    exposure = calculate_shell_exposure(

        population,

        stepper

    )

    exposure.insert(

        0,

        "Year",

        float(state.time)

    )

    return exposure
