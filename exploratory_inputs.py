"""
ORBIS — Standalone exploratory input reconstruction.

Loads the frozen economic population, orbital preferences
and exploratory configuration without notebook dependencies.
"""

from pathlib import Path
from copy import deepcopy
from functools import lru_cache

import hashlib
import json

import numpy as np
import pandas as pd

from .configuration import N_SHELLS

from .economic_inputs import load_economic_inputs

from .agent_inputs import load_operator_population

from .orbital_allocation import validate_orbital_weights


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:

        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


@lru_cache(maxsize=4)
def _load_released_inputs(project_root):

    root = Path(project_root).resolve()

    config_dir = root / "config"

    economic_dir = (
        root / "data" / "processed" / "economics"
    )

    agent_dir = (
        root / "data" / "processed" / "agents"
    )

    integrated_dir = (
        root / "data" / "processed" / "integrated"
    )

    manifest_path = (
        root / "results" / "integrated"
        / "phase2_integrated_release_manifest.json"
    )

    manifest = read_json(manifest_path)

    configuration = manifest["configuration"]

    economic_inputs = load_economic_inputs(
        economic_dir
    )

    specifications = list(
        load_operator_population(
            data_dir=agent_dir,
            economic_inputs=economic_inputs
        )
    )

    if len(specifications) != configuration["Operator_Count"]:

        raise ValueError(
            "Operator population differs from released model."
        )

    operator_ids = [
        item.operator_id for item in specifications
    ]

    if len(set(operator_ids)) != len(operator_ids):

        raise ValueError("Duplicate operator identifiers.")

    preferences_path = (
        integrated_dir / "operator_orbital_preferences.csv"
    )

    preference_df = pd.read_csv(preferences_path)

    if preference_df.duplicated([
        "Operator_ID", "Shell_Index"
    ]).any():

        raise ValueError("Duplicate orbital preference records.")

    if set(preference_df["Operator_ID"]) != set(operator_ids):

        raise ValueError(
            "Orbital preferences do not match the operator population."
        )

    preferences = {}

    for operator_id, group in preference_df.groupby("Operator_ID"):

        group = group.sort_values("Shell_Index")

        np.testing.assert_array_equal(
            group["Shell_Index"].to_numpy(),
            np.arange(N_SHELLS)
        )

        preferences[operator_id] = validate_orbital_weights(
            group["Allocation_Probability"].to_numpy(dtype=float)
        )

    uncertainty_metadata = read_json(
        config_dir / "exploratory_uncertainties.json"
    )

    policy_metadata = read_json(
        config_dir / "exploratory_policy_levers.json"
    )

    performance_metadata = read_json(
        config_dir / "exploratory_performance.json"
    )

    return {

        "Project_Root": root,

        "Release_Manifest": manifest,

        "Release_SHA256": sha256_file(manifest_path),

        "Nominal_Configuration": configuration,

        "Economic_Inputs": economic_inputs,

        "Operator_Specifications": specifications,

        "Orbital_Preferences": preferences,

        "Uncertainty_Metadata": uncertainty_metadata,

        "Policy_Metadata": policy_metadata,

        "Performance_Metadata": performance_metadata

    }


def load_released_inputs(project_root):

    # Cache disk reads within each process, but return
    # independent copies to individual experiments.

    root = str(Path(project_root).resolve())

    return deepcopy(
        _load_released_inputs(root)
    )


def clear_input_cache():

    _load_released_inputs.cache_clear()
