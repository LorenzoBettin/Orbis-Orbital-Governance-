"""
ORBIS — Continuous active-spacecraft ownership transport.

Integrates a common transition matrix for managed fleets
under homogeneous within-shell physical exposure.
"""

import numpy as np

from .configuration import N_SHELLS


def active_transition_matrix(
    destruction_hazard,
    operational_hazard,
    drag_rates
):

    destruction = np.asarray(
        destruction_hazard, dtype=float
    )

    operational = np.asarray(
        operational_hazard, dtype=float
    )

    drag = np.asarray(
        drag_rates, dtype=float
    )

    for values in [destruction, operational, drag]:

        if (
            values.shape != (N_SHELLS,)
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):

            raise ValueError(
                "Invalid active-spacecraft transition rates."
            )

    matrix = -np.diag(
        destruction + operational + drag
    )

    # Atmospheric descent transfers spacecraft
    # to the next lower altitude shell.

    for shell in range(1, N_SHELLS):

        matrix[shell - 1, shell] += drag[shell]

    boundary = np.zeros(N_SHELLS)

    boundary[0] = drag[0]

    return matrix, boundary


def initialise_ownership_mapping():

    transition = np.eye(N_SHELLS)

    loss_mapping = np.zeros(
        (3, N_SHELLS)
    )

    return transition, loss_mapping


def ownership_mapping_dynamics(
    transition,
    matrix,
    destruction_hazard,
    operational_hazard,
    boundary_hazard
):

    transition_derivative = matrix @ transition

    # Each row represents cumulative loss probability
    # conditional on the spacecraft's opening shell.

    loss_derivative = np.vstack([

        destruction_hazard @ transition,

        operational_hazard @ transition,

        boundary_hazard @ transition

    ])

    return (
        transition_derivative,
        loss_derivative
    )


def validate_ownership_mapping(
    transition,
    loss_mapping,
    tolerance=1e-6
):

    if transition.shape != (
        N_SHELLS, N_SHELLS
    ):

        raise ValueError(
            "Invalid transition matrix dimension."
        )

    if loss_mapping.shape != (
        3, N_SHELLS
    ):

        raise ValueError(
            "Invalid loss mapping dimension."
        )

    if not (
        np.isfinite(transition).all()
        and np.isfinite(loss_mapping).all()
    ):

        raise ValueError(
            "Non-finite ownership mapping."
        )

    if (
        transition.min() < -tolerance
        or loss_mapping.min() < -tolerance
    ):

        raise ValueError(
            "Negative ownership transition probability."
        )

    conservation = (
        transition.sum(axis=0)
        + loss_mapping.sum(axis=0)
    )

    np.testing.assert_allclose(
        conservation,
        1.0,
        rtol=0,
        atol=tolerance
    )

    return True


def apply_ownership_mapping(
    opening_population,
    transition,
    loss_mapping
):

    validate_ownership_mapping(
        transition,
        loss_mapping
    )

    opening = np.asarray(
        opening_population,
        dtype=float
    )

    if (
        opening.shape != (N_SHELLS,)
        or not np.isfinite(opening).all()
        or np.any(opening < 0)
    ):

        raise ValueError(
            "Invalid opening cohort population."
        )

    surviving = np.maximum(
        transition @ opening,
        0
    )

    losses = np.maximum(
        loss_mapping @ opening,
        0
    )

    residual = float(

        opening.sum()

        - surviving.sum()

        - losses.sum()

    )

    if abs(residual) > (
        1e-7 + 1e-6 * opening.sum()
    ):

        raise RuntimeError(
            "Cohort ownership conservation failed."
        )

    return {

        "Survivors_By_Shell": surviving,

        "Structural_Destruction": float(losses[0]),

        "Operational_Failures": float(losses[1]),

        "Atmospheric_Removals": float(losses[2]),

        "Total_Mission_Losses": float(losses.sum()),

        "Accounting_Error": residual

    }
