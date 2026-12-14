"""
ORBIS — Spatial representation of managed spacecraft cohorts.

Maintains spacecraft ownership, orbital location,
technology configuration and lifecycle information.
"""

from dataclasses import dataclass

import numpy as np

from .configuration import N_SHELLS

from .economics import SpacecraftEconomics

from .economic_policy import SustainabilityConfiguration


def validate_shell_population(values):

    values = np.asarray(values, dtype=float)

    if (
        values.shape != (N_SHELLS,)
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):

        raise ValueError(
            "Invalid shell population."
        )

    return values.copy()


@dataclass
class SpatialFleetCohort:

    operator_id: str

    launch_year: int

    configuration_id: str

    spacecraft: SpacecraftEconomics

    configuration: SustainabilityConfiguration

    active_by_shell: np.ndarray

    deposit_per_spacecraft: float = 0.0

    age: int = 0

    def __post_init__(self):

        self.active_by_shell = (
            validate_shell_population(
                self.active_by_shell
            )
        )

        if self.age < 0:

            raise ValueError(
                "Negative spacecraft age."
            )

        if self.launch_year < 0:

            raise ValueError(
                "Negative deployment year."
            )

        if (
            not np.isfinite(self.deposit_per_spacecraft)
            or self.deposit_per_spacecraft < 0
        ):

            raise ValueError(
                "Invalid spacecraft disposal deposit."
            )

    @property
    def active_count(self):

        return float(
            self.active_by_shell.sum()
        )

    @property
    def lifetime_years(self):

        return self.spacecraft.lifetime_years

    @property
    def retirement_due(self):

        return self.age >= self.lifetime_years

    @property
    def commercial(self):

        return (
            self.spacecraft.annual_revenue
            is not None
        )

    @property
    def outstanding_deposit(self):

        return (
            self.active_count
            * self.deposit_per_spacecraft
        )


def create_spatial_cohort(

    operator_id,

    launch_year,

    configuration_id,

    spacecraft,

    configuration,

    allocations,

    deposit_per_spacecraft=0.0

):

    allocations = validate_shell_population(
        allocations
    )

    if np.any(
        allocations != np.floor(allocations)
    ):

        raise ValueError(
            "Initial deployments must be integer-valued."
        )

    return SpatialFleetCohort(

        operator_id=str(operator_id),

        launch_year=int(launch_year),

        configuration_id=configuration_id,

        spacecraft=spacecraft,

        configuration=configuration,

        active_by_shell=allocations,

        deposit_per_spacecraft=(
            deposit_per_spacecraft
        )

    )


def aggregate_spatial_cohorts(cohorts):

    aggregate = np.zeros(
        N_SHELLS,
        dtype=float
    )

    for cohort in cohorts:

        aggregate += validate_shell_population(
            cohort.active_by_shell
        )

    return aggregate


def calculate_operating_cashflows(cohort):

    """
    Calculate annual operating cash flows from the
    surviving population.

    Call after physical loss reconciliation and before
    end-of-year retirement.
    """

    survivors = cohort.active_count

    revenue_per_spacecraft = (

        cohort.spacecraft.annual_revenue

        if cohort.commercial

        else 0.0

    )

    operating_cost_per_spacecraft = (

        cohort.spacecraft.annual_operating_cost

        * (
            1 + cohort.configuration.opex_premium
        )

    )

    return {

        "Survivors": survivors,

        "Revenue": (
            survivors * revenue_per_spacecraft
        ),

        "Operating_Cost": (
            survivors * operating_cost_per_spacecraft
        ),

        "Expected_Service_Units": survivors

    }


def advance_cohort_age(cohort):

    cohort.age += 1

    return cohort.age


def retire_spatial_cohort(cohort):

    """
    Retire the surviving fleet at the scheduled lifetime.

    No independent collision losses are calculated.
    Disposal refunds are recorded as provisional
    entitlements, not executed cash payments.
    """

    retired = np.zeros(
        N_SHELLS,
        dtype=float
    )

    if cohort.retirement_due:

        retired = cohort.active_by_shell.copy()

        cohort.active_by_shell[:] = 0.0

    probability = (
        cohort.configuration.disposal_probability
    )

    if not 0 <= probability <= 1:

        raise ValueError(
            "Invalid disposal probability."
        )

    successful = retired * probability

    failed = retired - successful

    disposal_cost = (

        retired.sum()

        * cohort.spacecraft.eol_cost

        * cohort.configuration.eol_cost_multiplier

    )

    provisional_refund = (

        successful.sum()

        * cohort.deposit_per_spacecraft

    )

    return {

        "Operator_ID": cohort.operator_id,

        "Configuration_ID": (
            cohort.configuration_id
        ),

        "Retired_By_Shell": retired,

        "Successful_Disposal_By_Shell": (
            successful
        ),

        "Failed_Disposal_By_Shell": failed,

        "Disposal_Cost": float(disposal_cost),

        "Provisional_Refund_Entitlement": (
            float(provisional_refund)
        )

    }
