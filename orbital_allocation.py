"""
ORBIS — Heterogeneous operator orbital allocation.

Provides reproducible orbital preference sampling,
integer spacecraft allocation and shell-specific
environmental exposure aggregation.
"""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from .configuration import N_SHELLS


def validate_orbital_weights(weights):

    weights = np.asarray(
        weights,
        dtype=float
    )

    if weights.shape != (N_SHELLS,):

        raise ValueError(
            "Incorrect orbital allocation dimension."
        )

    if (
        not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):

        raise ValueError(
            "Invalid orbital allocation probabilities."
        )

    if not np.isclose(
        weights.sum(),
        1.0,
        rtol=0,
        atol=1e-10
    ):

        raise ValueError(
            "Orbital allocation probabilities must sum to one."
        )

    return weights / weights.sum()


def validate_shell_hazards(hazards):

    hazards = np.asarray(
        hazards,
        dtype=float
    )

    if (
        hazards.shape != (N_SHELLS,)
        or not np.isfinite(hazards).all()
        or np.any(hazards < 0)
    ):

        raise ValueError(
            "Invalid orbital shell hazards."
        )

    return hazards


def stable_seed(base_seed, *identifiers):

    """
    Stable seed independent of Python's randomised hash().
    """

    seed_string = repr(
        (int(base_seed), *identifiers)
    )

    digest = hashlib.sha256(
        seed_string.encode("utf-8")
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="little"
    )


def load_orbital_allocation_registry(data_dir=None):

    if data_dir is None:

        data_dir = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "processed"
            / "integrated"
        )

    registry = pd.read_csv(

        Path(data_dir)
        / "orbital_allocation_registry.csv"

    )

    allocation_library = {}

    for archetype_id, group in registry.groupby(
        "Archetype_ID"
    ):

        group = group.sort_values("Shell_Index")

        if not np.array_equal(
            group["Shell_Index"].to_numpy(),
            np.arange(N_SHELLS)
        ):

            raise ValueError(
                f"Invalid shell registry for {archetype_id}."
            )

        allocation_library[archetype_id] = (
            validate_orbital_weights(
                group["Allocation_Probability"].to_numpy()
            )
        )

    return allocation_library


def sample_operator_orbital_weights(

    reference_weights,

    concentration,

    operator_id,

    seed=2027

):

    reference_weights = validate_orbital_weights(
        reference_weights
    )

    if (
        not np.isfinite(concentration)
        or concentration <= 0
    ):

        raise ValueError(
            "Concentration must be positive."
        )

    eligible = reference_weights > 0

    result = np.zeros(
        N_SHELLS,
        dtype=float
    )

    # Sample only eligible orbital shells.
    # Dirichlet parameters must be strictly positive.

    if eligible.sum() == 1:

        result[eligible] = 1.0

    else:

        rng = np.random.default_rng(

            stable_seed(

                seed,

                "preferences",

                str(operator_id)

            )

        )

        alpha = (
            concentration
            * reference_weights[eligible]
        )

        result[eligible] = rng.dirichlet(alpha)

    return validate_orbital_weights(result)


def allocate_integer_launches(

    number_of_launches,

    weights,

    operator_id,

    year,

    seed=2027

):

    """
    Allocate integer spacecraft using categorical sampling.

    Common random numbers are retained across governance
    experiments by excluding governance identity from
    the random seed.
    """

    if (
        not np.isfinite(number_of_launches)
        or number_of_launches < 0
        or int(number_of_launches) != number_of_launches
    ):

        raise ValueError(
            "Launch quantity must be a non-negative integer."
        )

    number_of_launches = int(number_of_launches)

    weights = validate_orbital_weights(weights)

    if number_of_launches == 0:

        return np.zeros(
            N_SHELLS,
            dtype=np.int64
        )

    rng = np.random.default_rng(

        stable_seed(

            seed,

            "launches",

            str(operator_id),

            int(year)

        )

    )

    # Sampling uniforms explicitly ensures that the first
    # n allocations are retained when launch quantity
    # increases under otherwise identical conditions.

    uniforms = rng.random(number_of_launches)

    cumulative_weights = np.cumsum(weights)

    cumulative_weights[-1] = 1.0

    selected_shells = np.searchsorted(

        cumulative_weights,

        uniforms,

        side="right"

    )

    allocation = np.bincount(

        selected_shells,

        minlength=N_SHELLS

    ).astype(np.int64)

    if allocation.sum() != number_of_launches:

        raise RuntimeError(
            "Spacecraft deployment conservation failed."
        )

    if np.any(
        allocation[weights == 0] > 0
    ):

        raise RuntimeError(
            "Deployment assigned to an ineligible shell."
        )

    return allocation


def weighted_operator_hazard(weights, shell_hazards):

    weights = validate_orbital_weights(weights)

    shell_hazards = validate_shell_hazards(
        shell_hazards
    )

    return float(

        np.dot(
            weights,
            shell_hazards
        )

    )


def mixture_survival(
    weights,
    shell_hazards,
    duration
):

    weights = validate_orbital_weights(weights)

    shell_hazards = validate_shell_hazards(
        shell_hazards
    )

    if (
        not np.isfinite(duration)
        or duration < 0
    ):

        raise ValueError(
            "Mission duration must be non-negative."
        )

    return float(

        np.dot(

            weights,

            np.exp(
                -shell_hazards * duration
            )

        )

    )


def equivalent_survival_hazard(

    weights,

    shell_hazards,

    duration

):

    if (
        not np.isfinite(duration)
        or duration <= 0
    ):

        raise ValueError(
            "Mission duration must be positive."
        )

    weights = validate_orbital_weights(weights)

    shell_hazards = validate_shell_hazards(
        shell_hazards
    )

    eligible = weights > 0

    # Numerically stable log-sum-exp formulation.

    log_terms = (

        np.log(weights[eligible])

        - shell_hazards[eligible] * duration

    )

    maximum = np.max(log_terms)

    log_survival = (

        maximum

        + np.log(

            np.exp(
                log_terms - maximum
            ).sum()

        )

    )

    return float(

        max(0.0, -log_survival / duration)

    )


def aggregate_operator_deployments(allocations):

    allocations = np.asarray(
        allocations,
        dtype=float
    )

    if (
        allocations.ndim != 2
        or allocations.shape[1] != N_SHELLS
        or not np.isfinite(allocations).all()
        or np.any(allocations < 0)
        or np.any(allocations != np.floor(allocations))
    ):

        raise ValueError(
            "Invalid operator deployment matrix."
        )

    return allocations.astype(
        np.int64
    ).sum(axis=0)
