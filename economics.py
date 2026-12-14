"""
ORBIS — Spacecraft lifecycle economics.

Reduced-order deterministic economic representation.

All monetary values are expressed in constant USD.

Collision risk, regulatory costs and stochastic
operator behaviour are introduced in later sections.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpacecraftEconomics:

    mass_kg: float

    manufacturing_cost: float

    launch_price_per_kg: float

    integration_cost: float

    annual_operating_cost: float

    annual_revenue: float | None

    lifetime_years: int

    discount_rate: float

    eol_cost: float


def validate_economics(economics):

    nonnegative_values = [

        economics.mass_kg,

        economics.manufacturing_cost,

        economics.launch_price_per_kg,

        economics.integration_cost,

        economics.annual_operating_cost,

        economics.discount_rate,

        economics.eol_cost

    ]

    values = np.asarray(
        nonnegative_values,
        dtype=float
    )

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite economic parameter."
        )

    if np.any(values < 0):

        raise ValueError(
            "Negative economic parameter."
        )

    if economics.mass_kg <= 0:

        raise ValueError(
            "Spacecraft mass must be positive."
        )

    lifetime = economics.lifetime_years

    if (
        not isinstance(lifetime, (int, np.integer))
        or lifetime <= 0
    ):

        raise ValueError(
            "Lifetime must be a positive integer."
        )

    if economics.annual_revenue is not None:

        if (
            not np.isfinite(economics.annual_revenue)
            or economics.annual_revenue < 0
        ):

            raise ValueError(
                "Invalid annual revenue."
            )


def calculate_capex(economics):

    validate_economics(economics)

    launch_cost = (

        economics.mass_kg

        * economics.launch_price_per_kg

    )

    return float(

        economics.manufacturing_cost

        + launch_cost

        + economics.integration_cost

    )


def discount_factors(lifetime_years, discount_rate):

    years = np.arange(
        1,
        lifetime_years + 1,
        dtype=float
    )

    return (

        1.0 + discount_rate

    ) ** (-years)


def calculate_lifecycle_cashflows(economics):

    validate_economics(economics)

    lifetime = economics.lifetime_years

    capex = calculate_capex(economics)

    years = np.arange(lifetime + 1)

    cost = np.zeros(lifetime + 1)

    cost[0] = capex

    cost[1:] = economics.annual_operating_cost

    cost[-1] += economics.eol_cost

    discount = (

        1.0 + economics.discount_rate

    ) ** (-years.astype(float))

    discounted_cost = cost * discount

    if economics.annual_revenue is None:

        revenue = None

        net_cashflow = None

        discounted_net_cashflow = None

    else:

        revenue = np.zeros(lifetime + 1)

        revenue[1:] = economics.annual_revenue

        net_cashflow = revenue - cost

        discounted_net_cashflow = (

            net_cashflow * discount

        )

    return {

        "Year": years,

        "Cost": cost,

        "Revenue": revenue,

        "Discount_Factor": discount,

        "Discounted_Cost": discounted_cost,

        "Net_Cashflow": net_cashflow,

        "Discounted_Net_Cashflow":
            discounted_net_cashflow

    }


def calculate_lifecycle_economics(economics):

    cashflows = calculate_lifecycle_cashflows(
        economics
    )

    capex = calculate_capex(economics)

    factors = discount_factors(

        economics.lifetime_years,

        economics.discount_rate

    )

    annuity_factor = factors.sum()

    discounted_lcc = float(

        cashflows["Discounted_Cost"].sum()

    )

    total_cost = float(

        cashflows["Cost"].sum()

    )

    break_even_revenue = (

        discounted_lcc / annuity_factor

    )

    if economics.annual_revenue is None:

        npv = np.nan

        discounted_revenue = np.nan

        profitability_index = np.nan

        payback_year = np.nan

    else:

        discounted_revenue = float(

            economics.annual_revenue

            * annuity_factor

        )

        npv = float(

            cashflows["Discounted_Net_Cashflow"].sum()

        )

        profitability_index = (

            discounted_revenue / discounted_lcc

            if discounted_lcc > 0

            else np.nan

        )

        cumulative_cashflow = np.cumsum(

            cashflows["Discounted_Net_Cashflow"]

        )

        # Identify the first year from which the
        # cumulative cash flow remains nonnegative.

        suffix_minimum = np.minimum.accumulate(

            cumulative_cashflow[::-1]

        )[::-1]

        recovered = np.flatnonzero(

            suffix_minimum >= -1e-8

        )

        payback_year = (

            float(recovered[0])

            if len(recovered) > 0

            else np.nan

        )

    return {

        "CAPEX": capex,

        "Launch_Cost": float(

            economics.mass_kg

            * economics.launch_price_per_kg

        ),

        "Undiscounted_Lifecycle_Cost": total_cost,

        "Discounted_Lifecycle_Cost": discounted_lcc,

        "Discounted_Revenue": discounted_revenue,

        "NPV": npv,

        "Break_Even_Annual_Revenue": float(
            break_even_revenue
        ),

        "Equivalent_Annual_Cost": float(
            break_even_revenue
        ),

        "Profitability_Index": profitability_index,

        "Discounted_Payback_Year": payback_year

    }
