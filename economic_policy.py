"""
ORBIS — Economic policy instruments.

Evaluate lifecycle economics under stylised
regulatory instruments and sustainability choices.

All monetary values are expressed in constant USD.

Regulatory transfers are accounted for separately
from direct spacecraft resource expenditure.
"""

from dataclasses import dataclass, replace

import numpy as np

from .economics import (
    validate_economics,
    calculate_capex
)

from .economic_risk import (
    annual_hazard_array,
    calculate_survival_probability,
    calculate_risk_adjusted_economics
)


@dataclass(frozen=True)
class SustainabilityConfiguration:

    capex_premium: float = 0.0

    opex_premium: float = 0.0

    eol_cost_multiplier: float = 1.0

    disposal_probability: float = 0.80

    disposal_duration_years: float = 5.0

    passivation_effectiveness: float = 0.20

    hazard_multiplier: float = 1.0


@dataclass(frozen=True)
class RegulatoryPolicy:

    annual_orbital_fee: float = 0.0

    disposal_deposit: float = 0.0

    mitigation_subsidy_fraction: float = 0.0

    minimum_disposal_probability: float = 0.0

    minimum_passivation: float = 0.0

    annual_adr_levy: float = 0.0


def validate_policy_configuration(configuration, policy):

    nonnegative = [

        configuration.capex_premium,
        configuration.opex_premium,
        configuration.eol_cost_multiplier,
        configuration.disposal_duration_years,
        configuration.hazard_multiplier,
        policy.annual_orbital_fee,
        policy.disposal_deposit,
        policy.annual_adr_levy

    ]

    values = np.asarray(nonnegative, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite policy parameters.")

    if np.any(values < 0):
        raise ValueError("Negative policy parameter.")

    if configuration.disposal_duration_years <= 0:
        raise ValueError("Disposal duration must be positive.")


    probabilities = [

        configuration.disposal_probability,
        configuration.passivation_effectiveness,
        policy.mitigation_subsidy_fraction,
        policy.minimum_disposal_probability,
        policy.minimum_passivation

    ]

    probabilities = np.asarray(
        probabilities, dtype=float
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probability.")

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):
        raise ValueError("Probability outside [0, 1].")


def is_configuration_eligible(configuration, policy):

    validate_policy_configuration(
        configuration, policy
    )

    return bool(

        configuration.disposal_probability
        >= policy.minimum_disposal_probability

        and

        configuration.passivation_effectiveness
        >= policy.minimum_passivation

    )


def evaluate_policy_economics(
    spacecraft,
    configuration,
    policy,
    baseline_hazard
):

    validate_economics(spacecraft)

    validate_policy_configuration(
        configuration,
        policy
    )

    lifetime = spacecraft.lifetime_years

    baseline_hazard = annual_hazard_array(
        baseline_hazard,
        lifetime
    )

    adjusted_hazard = (
        baseline_hazard
        * configuration.hazard_multiplier
    )

    survival = calculate_survival_probability(
        adjusted_hazard,
        lifetime
    )

    years = np.arange(
        1,
        lifetime + 1,
        dtype=float
    )

    discount = (
        1.0 + spacecraft.discount_rate
    ) ** (-years)

    discounted_service_years = float(

        (
            survival[1:]
            * discount
        ).sum()

    )

    baseline_capex = calculate_capex(
        spacecraft
    )

    additional_investment = (

        baseline_capex
        * configuration.capex_premium

    )

    configured_spacecraft = replace(

        spacecraft,

        manufacturing_cost=(
            spacecraft.manufacturing_cost
            + additional_investment
        ),

        annual_operating_cost=(
            spacecraft.annual_operating_cost
            * (1.0 + configuration.opex_premium)
        ),

        eol_cost=(
            spacecraft.eol_cost
            * configuration.eol_cost_multiplier
        )

    )


    # Private spacecraft economics excluding transfers.

    resource_metrics = (
        calculate_risk_adjusted_economics(
            configured_spacecraft,
            adjusted_hazard
        )
    )

    resource_lcc = resource_metrics[
        "Risk_Adjusted_Lifecycle_Cost"
    ]


    # Regulatory cash flows.

    subsidy = (

        additional_investment
        * policy.mitigation_subsidy_fraction

    )

    orbital_fee_pv = (

        policy.annual_orbital_fee
        * discounted_service_years

    )

    adr_levy_pv = (

        policy.annual_adr_levy
        * discounted_service_years

    )

    expected_refund = (

        policy.disposal_deposit
        * survival[-1]
        * configuration.disposal_probability

    )

    refund_pv = (
        expected_refund * discount[-1]
    )

    net_deposit_cost = (

        policy.disposal_deposit
        - refund_pv

    )


    # Positive net transfers indicate payments
    # from the operator to the regulator.

    net_regulatory_transfer = (

        orbital_fee_pv
        + adr_levy_pv
        + net_deposit_cost
        - subsidy

    )

    private_lcc = (

        resource_lcc
        + net_regulatory_transfer

    )

    upfront_private_cost = (

        baseline_capex
        + additional_investment
        + policy.disposal_deposit
        - subsidy

    )


    if spacecraft.annual_revenue is None:

        policy_npv = np.nan

    else:

        policy_npv = (

            spacecraft.annual_revenue
            * discounted_service_years
            - private_lcc

        )


    return {

        "Eligible": is_configuration_eligible(
            configuration,
            policy
        ),

        "Baseline_CAPEX": baseline_capex,

        "Additional_Investment":
            additional_investment,

        "Upfront_Private_Cost":
            upfront_private_cost,

        "Resource_Lifecycle_Cost":
            resource_lcc,

        "Private_Lifecycle_Cost":
            private_lcc,

        "Policy_Adjusted_NPV":
            float(policy_npv),

        "Lifetime_Survival":
            float(survival[-1]),

        "Expected_Service_Years":
            float(survival[1:].sum()),

        "Discounted_Service_Years":
            discounted_service_years,

        "Private_Cost_Per_Discounted_Service_Year":

            (
                private_lcc / discounted_service_years
                if discounted_service_years > 0
                else np.inf
            ),

        "Policy_Break_Even_Revenue":

            (
                private_lcc / discounted_service_years
                if discounted_service_years > 0
                else np.inf
            ),

        "Orbital_Fee_PV":
            float(orbital_fee_pv),

        "ADR_Levy_PV":
            float(adr_levy_pv),

        "Deposit_Paid":
            float(policy.disposal_deposit),

        "Deposit_Refund_PV":
            float(refund_pv),

        "Mitigation_Subsidy":
            float(subsidy),

        "Net_Deposit_Cost":
            float(net_deposit_cost),

        "Net_Regulatory_Transfer_PV":
            float(net_regulatory_transfer),

        "Expected_Successful_Disposal":

            float(
                survival[-1]
                * configuration.disposal_probability
            ),

        "Disposal_Probability":
            configuration.disposal_probability,

        "Disposal_Duration_Years":
            configuration.disposal_duration_years,

        "Passivation_Effectiveness":
            configuration.passivation_effectiveness,

        "Mean_Adjusted_Hazard":
            float(adjusted_hazard.mean())

    }
