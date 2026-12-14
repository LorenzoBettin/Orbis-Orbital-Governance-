"""
ORBIS — Physical-economic risk coupling.

Derive an aggregate collision exposure proxy from
physical trajectories and calculate survival-adjusted
spacecraft lifecycle economics.

Aggregate collision exposure is not a calibrated
individual spacecraft mission-loss probability.
"""

import numpy as np
import pandas as pd

from scipy.integrate import trapezoid

from .economics import (
    validate_economics,
    calculate_capex,
    calculate_lifecycle_economics
)


def calculate_annual_collision_exposure(summary):

    """
    Calculate annual aggregate collision involvement
    rates per modelled orbital object-year.
    """

    required = [
        "Year",
        "Total_Objects",
        "Cumulative_Collision_Events"
    ]

    missing = [
        name for name in required
        if name not in summary.columns
    ]

    if missing:
        raise KeyError(missing)


    time = summary["Year"].to_numpy(dtype=float)

    time = time - time[0]

    population = summary[
        "Total_Objects"
    ].to_numpy(dtype=float)

    collisions = summary[
        "Cumulative_Collision_Events"
    ].to_numpy(dtype=float)


    if len(time) < 2:
        raise ValueError("Insufficient time points.")

    if not np.isfinite(
        np.column_stack([
            time,
            population,
            collisions
        ])
    ).all():
        raise ValueError("Non-finite physical inputs.")

    if np.any(np.diff(time) <= 0):
        raise ValueError("Invalid simulation time.")

    if np.any(population < 0):
        raise ValueError("Negative population.")

    if np.any(np.diff(collisions) < -1e-8):
        raise ValueError("Decreasing cumulative collisions.")


    complete_years = int(
        np.floor(time[-1] + 1e-9)
    )

    records = []


    for year in range(1, complete_years + 1):

        start = float(year - 1)

        end = float(year)

        internal = time[
            (time > start) & (time < end)
        ]

        interval_times = np.concatenate([
            [start],
            internal,
            [end]
        ])

        interval_population = np.interp(
            interval_times,
            time,
            population
        )

        object_years = trapezoid(
            interval_population,
            x=interval_times
        )

        start_collisions = np.interp(
            start,
            time,
            collisions
        )

        end_collisions = np.interp(
            end,
            time,
            collisions
        )

        collision_events = max(
            0.0,
            end_collisions - start_collisions
        )

        if object_years <= 0:

            if collision_events > 1e-8:
                raise ValueError(
                    "Collisions without object exposure."
                )

            exposure_rate = 0.0

        else:

            exposure_rate = (
                2.0 * collision_events
                / object_years
            )

        records.append({

            "Year": year,

            "Collision_Events": collision_events,

            "Object_Years": float(object_years),

            "Collision_Exposure_Rate":
                float(exposure_rate)

        })


    return pd.DataFrame(
        records,
        columns=[
            "Year",
            "Collision_Events",
            "Object_Years",
            "Collision_Exposure_Rate"
        ]
    )


def annual_hazard_array(hazard, lifetime_years):

    """
    Convert a scalar or annual hazard profile into
    a validated array of annual hazard values.
    """

    values = np.asarray(hazard, dtype=float)

    if values.ndim == 0:

        values = np.full(
            lifetime_years,
            float(values)
        )

    if values.shape != (lifetime_years,):

        raise ValueError(
            "Hazard profile must match spacecraft lifetime."
        )

    if not np.isfinite(values).all():

        raise ValueError("Non-finite hazard.")

    if np.any(values < 0):

        raise ValueError("Negative hazard.")

    return values


def calculate_survival_probability(
    hazard,
    lifetime_years
):

    annual_hazard = annual_hazard_array(
        hazard,
        lifetime_years
    )

    cumulative_hazard = np.concatenate([

        [0.0],

        np.cumsum(annual_hazard)

    ])

    return np.exp(-cumulative_hazard)


def calculate_risk_adjusted_cashflows(
    spacecraft,
    hazard
):

    validate_economics(spacecraft)

    lifetime = spacecraft.lifetime_years

    years = np.arange(lifetime + 1)

    annual_hazard = annual_hazard_array(
        hazard,
        lifetime
    )

    survival = calculate_survival_probability(
        annual_hazard,
        lifetime
    )

    discount = (
        1.0 + spacecraft.discount_rate
    ) ** (-years.astype(float))


    expected_cost = np.zeros(lifetime + 1)

    expected_cost[0] = calculate_capex(
        spacecraft
    )

    # Simplifying assumption:
    # avoidable operating costs are incurred at
    # year-end, conditional on mission survival.

    expected_cost[1:] = (
        spacecraft.annual_operating_cost
        * survival[1:]
    )

    expected_cost[-1] += (
        spacecraft.eol_cost
        * survival[-1]
    )


    if spacecraft.annual_revenue is None:

        expected_revenue = None

        discounted_net_cashflow = None

    else:

        expected_revenue = np.zeros(
            lifetime + 1
        )

        expected_revenue[1:] = (
            spacecraft.annual_revenue
            * survival[1:]
        )

        discounted_net_cashflow = (

            expected_revenue - expected_cost

        ) * discount


    return {

        "Year": years,

        "Annual_Hazard": annual_hazard,

        "Survival": survival,

        "Expected_Cost": expected_cost,

        "Expected_Revenue": expected_revenue,

        "Discount_Factor": discount,

        "Discounted_Expected_Cost":
            expected_cost * discount,

        "Discounted_Net_Cashflow":
            discounted_net_cashflow

    }


def calculate_risk_adjusted_economics(
    spacecraft,
    hazard
):

    cashflows = calculate_risk_adjusted_cashflows(
        spacecraft,
        hazard
    )

    baseline = calculate_lifecycle_economics(
        spacecraft
    )

    survival = cashflows["Survival"]

    discount = cashflows["Discount_Factor"]

    expected_lcc = float(

        cashflows[
            "Discounted_Expected_Cost"
        ].sum()

    )

    expected_service_years = float(

        survival[1:].sum()

    )

    discounted_service_years = float(

        (
            survival[1:]
            * discount[1:]
        ).sum()

    )

    break_even_revenue = (

        expected_lcc / discounted_service_years

        if discounted_service_years > 0

        else np.inf

    )


    if spacecraft.annual_revenue is None:

        expected_npv = np.nan

        npv_change = np.nan

        expected_discounted_revenue = np.nan

    else:

        expected_npv = float(

            cashflows[
                "Discounted_Net_Cashflow"
            ].sum()

        )

        expected_discounted_revenue = float(

            (
                cashflows["Expected_Revenue"]
                * discount
            ).sum()

        )

        npv_change = float(

            baseline["NPV"] - expected_npv

        )


    return {

        "Mean_Annual_Hazard":

            float(
                cashflows["Annual_Hazard"].mean()
            ),

        "Lifetime_Survival":

            float(survival[-1]),

        "Lifetime_Failure_Probability":

            float(1.0 - survival[-1]),

        "Expected_Service_Years":

            expected_service_years,

        "Risk_Adjusted_Lifecycle_Cost":

            expected_lcc,

        "Risk_Adjusted_Discounted_Revenue":

            expected_discounted_revenue,

        "Risk_Adjusted_NPV":

            expected_npv,

        "NPV_Loss_From_Risk":

            npv_change,

        "Risk_Adjusted_Break_Even_Revenue":

            float(break_even_revenue),

        "Cost_Per_Expected_Service_Year":

            (
                expected_lcc
                / discounted_service_years
                if discounted_service_years > 0
                else np.inf
            )

    }
