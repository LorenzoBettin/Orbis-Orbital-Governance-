"""
ORBIS — Physical and ownership-based fleet reconciliation.

Allocates authoritative physical spacecraft transitions
between legacy spacecraft and managed cohorts.

The current implementation assumes homogeneous exposure
within each orbital shell.
"""

from dataclasses import dataclass

import numpy as np

from .configuration import N_SHELLS

from .spatial_cohorts import (
    validate_shell_population,
    aggregate_spatial_cohorts
)


@dataclass
class FleetReconciliation:

    legacy_active: np.ndarray

    cohorts: list

    def __post_init__(self):

        self.legacy_active = validate_shell_population(
            self.legacy_active
        )

        self.cohorts = list(self.cohorts)

    @property
    def managed_active(self):

        return aggregate_spatial_cohorts(
            self.cohorts
        )

    @property
    def total_active(self):

        return (
            self.legacy_active
            + self.managed_active
        )

    def add_cohort(self, cohort):

        self.cohorts.append(cohort)

    def ownership_matrix(self):

        """
        Row zero represents the legacy fleet.

        Remaining rows correspond to managed cohorts.
        Columns represent physical orbital shells.
        """

        return np.vstack([

            self.legacy_active,

            *[
                cohort.active_by_shell
                for cohort in self.cohorts
            ]

        ])

    def update_ownership_matrix(self, matrix):

        matrix = np.asarray(
            matrix,
            dtype=float
        )

        if (
            matrix.shape != (
                len(self.cohorts) + 1,
                N_SHELLS
            )
            or not np.isfinite(matrix).all()
            or np.any(matrix < 0)
        ):

            raise ValueError(
                "Invalid fleet ownership matrix."
            )

        self.legacy_active = matrix[0].copy()

        for cohort, row in zip(
            self.cohorts,
            matrix[1:]
        ):

            cohort.active_by_shell = row.copy()


def verify_fleet_reconciliation(

    fleet,

    physical_active,

    tolerance=1e-6

):

    physical_active = validate_shell_population(
        physical_active
    )

    residual = (
        fleet.total_active - physical_active
    )

    if np.max(np.abs(residual)) > tolerance:

        raise RuntimeError(
            "Physical and ownership fleets do not reconcile."
        )

    return residual


def allocate_physical_removals(

    opening_matrix,

    shell_removals

):

    """
    Allocate a physical removal quantity proportionally
    across the exposed fleet components.
    """

    opening_matrix = np.asarray(
        opening_matrix,
        dtype=float
    )

    shell_removals = validate_shell_population(
        shell_removals
    )

    if (
        opening_matrix.ndim != 2
        or opening_matrix.shape[1] != N_SHELLS
        or not np.isfinite(opening_matrix).all()
        or np.any(opening_matrix < 0)
    ):

        raise ValueError(
            "Invalid opening ownership matrix."
        )

    shell_totals = opening_matrix.sum(axis=0)

    if np.any(
        shell_removals > shell_totals + 1e-9
    ):

        raise ValueError(
            "Physical removals exceed available spacecraft."
        )

    shell_removals = np.minimum(
        shell_removals,
        shell_totals
    )

    shares = np.divide(

        opening_matrix,

        shell_totals,

        out=np.zeros_like(opening_matrix),

        where=shell_totals > 0

    )

    allocated = shares * shell_removals

    np.testing.assert_allclose(

        allocated.sum(axis=0),

        shell_removals,

        rtol=0,

        atol=1e-8

    )

    return allocated


def reconcile_collision_losses(

    fleet,

    structural_destruction,

    operational_failures

):

    """
    Reconcile two mutually exclusive physical
    mission-loss categories.
    """

    destruction = validate_shell_population(
        structural_destruction
    )

    failures = validate_shell_population(
        operational_failures
    )

    opening = fleet.ownership_matrix()

    combined = destruction + failures

    available = opening.sum(axis=0)

    if np.any(
        combined > available
    ):

        raise ValueError(
            "Combined collision losses exceed the active fleet."
        )

    allocated_destruction = (
        allocate_physical_removals(
            opening,
            destruction
        )
    )

    allocated_failures = (
        allocate_physical_removals(
            opening,
            failures
        )
    )

    closing = (

        opening

        - allocated_destruction

        - allocated_failures

    )

    if np.min(closing) < -1e-8:

        raise RuntimeError(
            "Negative surviving spacecraft population."
        )

    closing = np.maximum(
        closing,
        0
    )

    fleet.update_ownership_matrix(
        closing
    )

    residual = (

        opening

        - closing

        - allocated_destruction

        - allocated_failures

    )

    return {

        "Opening": opening,

        "Closing": closing,

        "Structural_Destruction": (
            allocated_destruction
        ),

        "Operational_Failures": (
            allocated_failures
        ),

        "Mission_Losses": (

            allocated_destruction

            + allocated_failures

        ),

        "Maximum_Residual": float(
            np.abs(residual).max()
        )

    }


def reconcile_atmospheric_transport(

    fleet,

    transfer_matrix,

    boundary_removals

):

    """
    Apply prescribed physical transfers simultaneously.

    transfer_matrix[source, destination] contains
    spacecraft transferred between altitude shells.

    boundary_removals contains active spacecraft
    physically removed from the modelled environment.

    These are gross event quantities, not net changes
    in the shell populations.
    """

    transfer_matrix = np.asarray(
        transfer_matrix,
        dtype=float
    )

    boundary_removals = validate_shell_population(
        boundary_removals
    )

    if (
        transfer_matrix.shape != (
            N_SHELLS,
            N_SHELLS
        )
        or not np.isfinite(transfer_matrix).all()
        or np.any(transfer_matrix < 0)
        or np.any(np.diag(transfer_matrix) != 0)
    ):

        raise ValueError(
            "Invalid atmospheric transfer matrix."
        )

    opening = fleet.ownership_matrix()

    total_outflow = (

        transfer_matrix.sum(axis=1)

        + boundary_removals

    )

    available = opening.sum(axis=0)

    if np.any(
        total_outflow > available
    ):

        raise ValueError(
            "Atmospheric outflow exceeds available fleet."
        )

    shares = np.divide(

        opening,

        available,

        out=np.zeros_like(opening),

        where=available > 0

    )

    allocated_boundary_removals = (

        shares * boundary_removals

    )

    closing = (

        opening

        - shares * total_outflow

        + shares @ transfer_matrix

    )

    if np.min(closing) < -1e-8:

        raise RuntimeError(
            "Negative population after atmospheric transport."
        )

    fleet.update_ownership_matrix(
        np.maximum(closing, 0)
    )

    np.testing.assert_allclose(

        fleet.total_active,

        available

        - total_outflow

        + transfer_matrix.sum(axis=0),

        rtol=0,

        atol=1e-8

    )

    return {

        "Opening": opening,

        "Closing": fleet.ownership_matrix(),

        "Atmospheric_Removals": (
            allocated_boundary_removals
        )

    }


def reconcile_legacy_retirement(

    fleet,

    retired_by_shell,

    disposal_probability

):

    retired = validate_shell_population(
        retired_by_shell
    )

    if (
        not np.isfinite(disposal_probability)
        or not 0 <= disposal_probability <= 1
    ):

        raise ValueError(
            "Invalid legacy disposal probability."
        )

    if np.any(
        retired > fleet.legacy_active
    ):

        raise ValueError(
            "Legacy retirement exceeds legacy population."
        )

    fleet.legacy_active -= retired

    successful = retired * disposal_probability

    failed = retired - successful

    return {

        "Retired_By_Shell": retired,

        "Successful_Disposal_By_Shell": successful,

        "Failed_Disposal_By_Shell": failed

    }
