from dataclasses import dataclass

import numpy as np

from .economics import SpacecraftEconomics
from .economic_policy import SustainabilityConfiguration


@dataclass
class FleetCohort:

    launch_year: int
    configuration_id: str

    spacecraft: SpacecraftEconomics
    configuration: SustainabilityConfiguration

    active_count: float

    deposit_per_spacecraft: float = 0.0

    age: int = 0


def advance_cohort(cohort, annual_hazard):

    if (
        not np.isfinite(annual_hazard)
        or annual_hazard < 0
    ):
        raise ValueError("Invalid cohort hazard.")

    if cohort.active_count < 0:
        raise ValueError("Negative cohort population.")

    if cohort.age >= cohort.spacecraft.lifetime_years:
        raise ValueError("Cohort already retired.")

    starting_count = float(cohort.active_count)

    effective_hazard = (
        annual_hazard
        * cohort.configuration.hazard_multiplier
    )

    mission_losses = (
        starting_count
        * -np.expm1(-effective_hazard)
    )

    survivors = starting_count - mission_losses

    # Annual operating cash flows conditional on
    # year-end mission survival, as in Phase 1.

    revenue = (
        survivors * cohort.spacecraft.annual_revenue
        if cohort.spacecraft.annual_revenue is not None
        else 0.0
    )

    operating_cost = (
        survivors
        * cohort.spacecraft.annual_operating_cost
        * (1.0 + cohort.configuration.opex_premium)
    )

    cohort.age += 1

    retired = 0.0
    successful_disposal = 0.0
    failed_disposal = 0.0

    disposal_cost = 0.0
    deposit_refund = 0.0

    if cohort.age >= cohort.spacecraft.lifetime_years:

        retired = survivors

        successful_disposal = (
            retired
            * cohort.configuration.disposal_probability
        )

        failed_disposal = retired - successful_disposal

        disposal_cost = (
            retired
            * cohort.spacecraft.eol_cost
            * cohort.configuration.eol_cost_multiplier
        )

        # Simplified Phase 1 refund timing:
        # expected refund at scheduled retirement.

        deposit_refund = (
            successful_disposal
            * cohort.deposit_per_spacecraft
        )

        cohort.active_count = 0.0

    else:

        cohort.active_count = survivors

    balance_error = (
        starting_count
        - mission_losses
        - retired
        - cohort.active_count
    )

    return {
        "Starting_Count": starting_count,
        "Mission_Losses": mission_losses,
        "Survivors_Before_Retirement": survivors,
        "Retired": retired,
        "Successful_Disposal": successful_disposal,
        "Failed_Disposal": failed_disposal,
        "Revenue": revenue,
        "Operating_Cost": operating_cost,
        "Disposal_Cost": disposal_cost,
        "Deposit_Refund": deposit_refund,
        "Final_Active_Count": cohort.active_count,
        "Fleet_Balance_Error": balance_error
    }
