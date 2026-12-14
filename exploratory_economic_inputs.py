"""
ORBIS — Experiment-specific economic uncertainty adapter.

Applies industry-wide economic multipliers while
preserving individual operator heterogeneity.

Nominal financial thresholds, mission budgets and
institutional funding remain unchanged.
"""

from dataclasses import replace

import numpy as np

from .economic_inputs import (
    apply_economic_uncertainties
)


ECONOMIC_UNCERTAINTY_NAMES = (

    "manufacturing_cost_multiplier",

    "launch_price_multiplier",

    "operating_cost_multiplier",

    "revenue_multiplier",

    "discount_rate_multiplier"

)


def transform_operator_economics(
    specifications,
    uncertainties
):

    multipliers = {

        name: float(
            uncertainties.get(name, 1.0)
        )

        for name in ECONOMIC_UNCERTAINTY_NAMES

    }

    if any(

        not np.isfinite(value) or value <= 0

        for value in multipliers.values()

    ):

        raise ValueError(
            "Economic uncertainty multipliers "
            "must be finite and positive."
        )

    transformed = []

    for specification in specifications:

        updated_economics = (
            apply_economic_uncertainties(

                specification.economics,

                **multipliers

            )
        )

        updated_specification = replace(

            specification,

            economics=updated_economics

        )

        transformed.append(
            updated_specification
        )

    return transformed
