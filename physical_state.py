"""
ORBIS — Stateful representation of the physical environment.

Preserves background populations, spatial disposal
compartments, cumulative accounting and simulation time.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .configuration import (
    N_SHELLS,
    N_SPECIES,
    MODEL_SPECIES,
    ACCOUNTING_NAMES,
    initial_population,
    P
)

from .physics import build_disposal_operator


PHYSICAL_ACCOUNTING_NAMES = tuple(ACCOUNTING_NAMES) + (

    "Cumulative_Catastrophic_Collisions",
    "Cumulative_Operational_Failures",
    "Cumulative_Noncollision_Breakups",
    "Cumulative_Noncollision_Fragments",
    "Cumulative_ADR_Removals",
    "Cumulative_Damage_Disposal_Failures"

)


BACKGROUND_INDICES = tuple(

    index

    for index in range(N_SPECIES)

    if index != P

)

N_BACKGROUND = N_SHELLS * len(BACKGROUND_INDICES)

N_COUNTERS = len(PHYSICAL_ACCOUNTING_NAMES)


@dataclass(frozen=True)
class PhysicalLayout:

    architecture: str

    mean_duration: float

    stages_per_shell: int

    transport: np.ndarray

    injection: np.ndarray

    projection: np.ndarray

    removal: np.ndarray

    @property
    def n_compartments(self):

        return self.transport.shape[0]

    @property
    def state_size(self):

        return (
            N_BACKGROUND
            + self.n_compartments
            + N_COUNTERS
        )

    @property
    def signature(self):

        return (
            self.architecture,
            self.mean_duration,
            self.stages_per_shell
        )


@dataclass(frozen=True)
class PhysicalState:

    time: float

    vector: np.ndarray

    layout_signature: tuple

    def __post_init__(self):

        vector = np.array(
            self.vector,
            dtype=float,
            copy=True
        )

        if vector.ndim != 1:

            raise ValueError(
                "Physical state must be one-dimensional."
            )

        if not np.isfinite(vector).all():

            raise ValueError(
                "Non-finite physical state."
            )

        if not np.isfinite(self.time) or self.time < 0:

            raise ValueError(
                "Invalid physical state time."
            )

        vector.setflags(write=False)

        object.__setattr__(
            self,
            "vector",
            vector
        )


def build_physical_layout(
    architecture="Linear descent",
    mean_duration=5.0,
    stages_per_shell=1
):

    operator = build_disposal_operator(
        architecture,
        mean_duration,
        stages_per_shell
    )

    arrays = {}

    for name in [
        "Transport",
        "Injection",
        "Projection",
        "Removal"
    ]:

        array = np.array(
            operator[name],
            dtype=float,
            copy=True
        )

        array.setflags(write=False)

        arrays[name] = array

    return PhysicalLayout(

        architecture=architecture,

        mean_duration=float(mean_duration),

        stages_per_shell=stages_per_shell,

        transport=arrays["Transport"],

        injection=arrays["Injection"],

        projection=arrays["Projection"],

        removal=arrays["Removal"]

    )


def validate_physical_state(
    state,
    layout,
    tolerance=1e-5
):

    if state.layout_signature != layout.signature:

        raise ValueError(
            "State and disposal layout are incompatible."
        )

    if state.vector.shape != (layout.state_size,):

        raise ValueError(
            "Incorrect physical state dimension."
        )

    if not np.isfinite(state.vector).all():

        raise ValueError(
            "Non-finite physical state."
        )

    if np.min(state.vector) < -tolerance:

        raise ValueError(
            "Negative physical state detected."
        )

    return True


def initialise_physical_state(
    layout,
    population=None
):

    if population is None:

        population = initial_population.copy()

    population = np.asarray(
        population,
        dtype=float
    )

    if (
        population.shape != (N_SHELLS, N_SPECIES)
        or not np.isfinite(population).all()
        or np.any(population < 0)
    ):

        raise ValueError(
            "Invalid initial orbital population."
        )

    if not np.allclose(
        population[:, P],
        0,
        rtol=0,
        atol=1e-12
    ):

        raise ValueError(
            "Non-zero initial disposal populations require "
            "an explicit compartment-level state."
        )

    vector = np.concatenate([

        population[
            :, BACKGROUND_INDICES
        ].ravel(),

        np.zeros(layout.n_compartments),

        np.zeros(N_COUNTERS)

    ])

    state = PhysicalState(

        time=0.0,

        vector=vector,

        layout_signature=layout.signature

    )

    validate_physical_state(
        state,
        layout
    )

    return state


def unpack_physical_state(
    state,
    layout
):

    validate_physical_state(
        state,
        layout
    )

    background = (

        state.vector[:N_BACKGROUND]

        .reshape(
            N_SHELLS,
            len(BACKGROUND_INDICES)
        )

        .copy()

    )

    compartments = state.vector[

        N_BACKGROUND:
        N_BACKGROUND + layout.n_compartments

    ].copy()

    counters = state.vector[-N_COUNTERS:].copy()

    return background, compartments, counters


def reconstruct_physical_population(
    state,
    layout
):

    background, compartments, _ = (
        unpack_physical_state(
            state,
            layout
        )
    )

    population = np.zeros(
        (N_SHELLS, N_SPECIES),
        dtype=float
    )

    population[:, BACKGROUND_INDICES] = background

    population[:, P] = (
        layout.projection @ compartments
    )

    return population


def physical_state_summary(
    state,
    layout
):

    population = reconstruct_physical_population(
        state,
        layout
    )

    _, _, counters = unpack_physical_state(
        state,
        layout
    )

    record = {

        "Year": state.time,

        **dict(
            zip(
                PHYSICAL_ACCOUNTING_NAMES,
                counters
            )
        )

    }

    for index, species in enumerate(MODEL_SPECIES):

        record[species] = float(
            population[:, index].sum()
        )

    record["Total_Objects"] = float(
        population.sum()
    )

    return record


def population_accounting_error(
    state,
    layout,
    initial_total
):

    summary = physical_state_summary(
        state,
        layout
    )

    expected_total = (

        initial_total

        + summary["Cumulative_Launches"]

        - summary["Cumulative_Collision_Losses"]

        + summary["Cumulative_Fragments"]

        - summary["Cumulative_Noncollision_Breakups"]

        + summary["Cumulative_Noncollision_Fragments"]

        - summary["Cumulative_Drag_Removals"]

        - summary["Cumulative_Disposal_Removals"]

        - summary["Cumulative_Fragment_Boundary_Exits"]

        - summary["Cumulative_ADR_Removals"]

    )

    return float(

        summary["Total_Objects"]

        - expected_total

    )
