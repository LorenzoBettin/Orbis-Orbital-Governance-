"""
ORBIS — Exploratory regulatory portfolio construction.

Translates independent policy levers into the
RegulatoryPolicy objects used by the integrated model.
"""

from dataclasses import replace

import numpy as np

from .economic_policy import RegulatoryPolicy

from .exploratory_uncertainties import (
    build_international_policy_mapping
)


POLICY_LEVER_NAMES = (

    "annual_orbital_fee",

    "disposal_deposit",

    "mitigation_subsidy_fraction",

    "technology_standard",

    "annual_adr_levy"

)


TECHNOLOGY_LEVELS = (

    "Basic",

    "Enhanced",

    "Advanced"

)


def derive_technology_standards(configurations):

    required = ("C0", "C1", "C2")

    if not all(
        key in configurations for key in required
    ):

        raise ValueError(
            "Incomplete sustainability technology library."
        )

    if set(configurations) != set(required):

        raise ValueError(
            "The technology-standard adapter must be "
            "reviewed for the expanded technology library."
        )

    probabilities = np.array([

        configurations[key].disposal_probability

        for key in required

    ], dtype=float)

    passivation = np.array([

        configurations[key].passivation_effectiveness

        for key in required

    ], dtype=float)

    for values in [probabilities, passivation]:

        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
            or np.any(values > 1)
            or np.any(np.diff(values) <= 0)
        ):

            raise ValueError(
                "Technology levels must remain strictly "
                "ordered and within probability bounds."
            )

    return {

        "Basic": {

            "minimum_disposal_probability": 0.0,

            "minimum_passivation": 0.0

        },

        "Enhanced": {

            "minimum_disposal_probability":
                float(probabilities[1]),

            "minimum_passivation":
                float(passivation[1])

        },

        "Advanced": {

            "minimum_disposal_probability":
                float(probabilities[2]),

            "minimum_passivation":
                float(passivation[2])

        }

    }


def validate_policy_levers(levers, bounds=None):

    supplied_names = set(levers)

    expected_names = set(POLICY_LEVER_NAMES)

    if supplied_names != expected_names:

        missing = expected_names - supplied_names

        unexpected = supplied_names - expected_names

        raise ValueError(

            f"Missing levers: {missing}; "
            f"unexpected levers: {unexpected}"

        )

    validated = {}

    for name in POLICY_LEVER_NAMES:

        value = levers[name]

        if name == "technology_standard":

            if value not in TECHNOLOGY_LEVELS:

                raise ValueError(
                    "Unknown technology standard."
                )

            validated[name] = value

            continue

        value = float(value)

        if not np.isfinite(value) or value < 0:

            raise ValueError(
                f"Invalid financial policy lever: {name}"
            )

        if name == "mitigation_subsidy_fraction":

            if value > 1:

                raise ValueError(
                    "Subsidy fraction cannot exceed one."
                )

        if bounds is not None:

            lower, upper = bounds[name]

            if not lower <= value <= upper:

                raise ValueError(
                    f"Policy lever outside bounds: {name}"
                )

        validated[name] = value

    return validated


def build_european_policy(
    levers,
    configurations,
    bounds=None
):

    validated = validate_policy_levers(

        levers,

        bounds=bounds

    )

    standards = derive_technology_standards(
        configurations
    )

    thresholds = standards[
        validated["technology_standard"]
    ]

    return RegulatoryPolicy(

        annual_orbital_fee=(
            validated["annual_orbital_fee"]
        ),

        disposal_deposit=(
            validated["disposal_deposit"]
        ),

        mitigation_subsidy_fraction=(
            validated["mitigation_subsidy_fraction"]
        ),

        minimum_disposal_probability=(
            thresholds["minimum_disposal_probability"]
        ),

        minimum_passivation=(
            thresholds["minimum_passivation"]
        ),

        annual_adr_levy=(
            validated["annual_adr_levy"]
        )

    )


def build_exploratory_policy_mapping(
    levers,
    configurations,
    reference_policy,
    international_participation,
    bounds=None
):

    european_policy = build_european_policy(

        levers,

        configurations,

        bounds=bounds

    )

    return build_international_policy_mapping(

        european_policy,

        reference_policy,

        international_participation

    )


def encode_reference_policy(
    policy,
    configurations
):

    """
    Convert an existing RegulatoryPolicy into an
    equivalent exploratory decision vector.

    Exact threshold equivalence is required.

    Policies with thresholds outside the categorical
    representation must not be silently approximated.
    """

    standards = derive_technology_standards(
        configurations
    )

    matching_levels = [

        level

        for level, thresholds in standards.items()

        if (

            np.isclose(

                policy.minimum_disposal_probability,

                thresholds["minimum_disposal_probability"],

                rtol=0,

                atol=1e-12

            )

            and np.isclose(

                policy.minimum_passivation,

                thresholds["minimum_passivation"],

                rtol=0,

                atol=1e-12

            )

        )

    ]

    if len(matching_levels) != 1:

        raise ValueError(

            "Existing policy cannot be encoded exactly "
            "using the categorical technology standards."

        )

    return {

        "annual_orbital_fee":
            float(policy.annual_orbital_fee),

        "disposal_deposit":
            float(policy.disposal_deposit),

        "mitigation_subsidy_fraction":
            float(policy.mitigation_subsidy_fraction),

        "technology_standard":
            matching_levels[0],

        "annual_adr_levy":
            float(policy.annual_adr_levy)

    }
