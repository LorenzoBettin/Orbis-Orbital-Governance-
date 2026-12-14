"""
ORBIS — Nominal physical reconstruction fixture.

Supports exploratory verification with fixed physical
uncertainty settings.
"""

from pathlib import Path
import pickle
import json
import hashlib

import numpy as np


def file_digest(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def build_nominal_physical_stepper(
    prepared,
    project_root
):

    root = Path(project_root)

    uncertainties = prepared["Uncertainties"]

    # Unsupported physical uncertainty settings
    # must never be silently ignored.

    for name in [
        "collision_multiplier",
        "drag_multiplier"
    ]:

        if not np.isclose(
            uncertainties[name],
            1.0,
            rtol=0,
            atol=1e-12
        ):

            raise NotImplementedError(
                f"Physical reconstruction for {name} "
                "has not yet been implemented."
            )

    fixture_directory = (
        root
        / "data"
        / "processed"
        / "exploratory"
    )

    fixture_path = (
        fixture_directory
        / "nominal_physical_stepper.pkl"
    )

    metadata_path = (
        fixture_directory
        / "nominal_physical_stepper_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if file_digest(fixture_path) != metadata["Fixture_SHA256"]:

        raise RuntimeError(
            "Physical reconstruction fixture integrity failure."
        )

    if (
        prepared["Scenario_Metadata"]["Release_SHA256"]
        != metadata["Source_Release_SHA256"]
    ):

        raise RuntimeError(
            "Physical fixture belongs to a different release."
        )

    # Load a new independent physical stepper.
    # Only use the trusted locally generated fixture.

    with fixture_path.open("rb") as handle:

        stepper = pickle.load(handle)

    return stepper
