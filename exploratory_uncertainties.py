"""
ORBIS — Physical and institutional uncertainty adapters.

Provides validated experiment-specific physical inputs
and jurisdiction-specific regulatory mappings.

Physical stepper reconstruction and orbital preference
generation are handled by the standalone model factory.
"""

from copy import deepcopy
from dataclasses import replace

import numpy as np


PARTICIPATION_LEVELS = (

    "None",

    "Partial",

    "Full"

)


DIRECT_UNCERTAINTY_NAMES = (

    "market_scale",

    "initial_capital_multiplier",

    "adr_removal_cost",

    "adr_technological_capacity"

)


def transform_physical_configuration(
    nominal_configuration,
    uncertainties
):

    """
    Return a new physical configuration.

    Multipliers are relative to the nominal physical
    settings rather than replacements for those settings.

    The caller must reconstruct the physical stepper
    and its derived matrices from this configuration.
    """

    configuration = deepcopy(
        nominal_configuration
    )

    for name in (

        "collision_multiplier",

        "drag_multiplier"

    ):

        multiplier = float(
            uncertainties.get(name, 1.0)
        )

        if (

            not np.isfinite(multiplier)

            or multiplier <= 0

        ):

            raise ValueError(

                f"Invalid physical uncertainty: {name}"

            )

        nominal_value = float(
            configuration.get(name, 1.0)
        )

        configuration[name] = (
            nominal_value * multiplier
        )

    return configuration


def build_international_policy_mapping(

    european_policy,

    reference_policy,

    international_participation

):

    """
    None:
        Non-European operators remain unregulated.

    Partial:
        Non-European operators adopt the European
        mandatory technology standards only.

    Full:
        Non-European operators adopt the complete
        European regulatory portfolio.
    """

    if international_participation not in (
        PARTICIPATION_LEVELS
    ):

        raise ValueError(
            "Invalid international participation scenario."
        )

    if international_participation == "None":

        external_policy = replace(

            reference_policy

        )

    elif international_participation == "Partial":

        external_policy = replace(

            reference_policy,

            minimum_disposal_probability=(

                european_policy
                .minimum_disposal_probability

            ),

            minimum_passivation=(

                european_policy
                .minimum_passivation

            )

        )

    else:

        external_policy = replace(

            european_policy

        )

    return {

        "EU": replace(european_policy),

        "Non-EU": external_policy

    }


def extract_direct_uncertainties(uncertainties):

    """
    Extract uncertainty values supported directly
    by the regulated integrated model constructor.
    """

    values = {

        name: float(uncertainties[name])

        for name in DIRECT_UNCERTAINTY_NAMES

    }

    if not np.isfinite(
        list(values.values())
    ).all():

        raise ValueError(
            "Non-finite direct uncertainty."
        )

    if values["market_scale"] < 0:

        raise ValueError(
            "Market scale cannot be negative."
        )

    if values["initial_capital_multiplier"] <= 0:

        raise ValueError(
            "Initial capital multiplier must be positive."
        )

    if values["adr_removal_cost"] <= 0:

        raise ValueError(
            "ADR removal cost must be positive."
        )

    capacity = values[
        "adr_technological_capacity"
    ]

    if capacity < 0 or int(capacity) != capacity:

        raise ValueError(
            "ADR capacity must be a non-negative integer."
        )

    values["adr_technological_capacity"] = int(
        capacity
    )

    return values


def validate_orbital_concentration(value):

    value = float(value)

    if not np.isfinite(value) or value <= 0:

        raise ValueError(

            "Orbital concentration must be finite "
            "and positive."

        )

    return value


def validate_initial_disposal_uncertainty(value):

    """
    Disposal performance uncertainty is deferred
    until certified capability and realised performance
    are represented separately.
    """

    value = float(value)

    if not np.isclose(
        value, 1.0, rtol=0, atol=1e-12
    ):

        raise NotImplementedError(

            "Realised disposal effectiveness uncertainty "
            "requires a separate physical performance "
            "mechanism."

        )

    return 1.0
