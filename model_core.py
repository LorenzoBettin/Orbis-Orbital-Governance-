"""
ORBIS V1 — Integrated physical simulation engine.

Continuous population dynamics, spatial disposal,
atmospheric transport, collision feedback,
fragmentation and active debris removal.
"""

import numpy as np
import pandas as pd

from scipy.integrate import solve_ivp

from .configuration import *
from .physics import *

def run_orbis_v03(
    config,
    architecture="Linear descent",
    stages_per_shell=1,
    fragmentation_model="Revised",
    velocity_profile=None,
    active_mixing_factor=1.0,
    residual_active_factor=1.0,
    residual_disposal_factor=1.0,
    operational_failure_probability=0.5,
    debris_yield_multiplier=1.0,
    collision_scale=1.0,
    masses=None,
    horizon=25,
    evaluation_points=101,
    rtol=1e-8,
    atol=1e-8,
    drag_rate_override=None,
    inactive_breakup_hazard=0.0,
    rocket_breakup_hazard=0.0,
    inactive_breakup_yield=100.0,
    rocket_breakup_yield=200.0,
    passivation_effectiveness=0.0,
    adr_capacity=0.0,
    adr_strategy="Risk-weighted",
    disposal_damage_probability=0.0
):

    # --------------------------------------------------------
    # 1. Configuration
    # --------------------------------------------------------

    prepared = prepare_orbis_config(config)

    if velocity_profile is None:

        velocity_profile = np.full(
            N_SHELLS, 10000.0
        )

    velocity_profile = np.asarray(
        velocity_profile,
        dtype=float
    )

    if masses is None:

        masses = population_masses.copy()

    if fragmentation_model not in [
        "Legacy", "Revised"
    ]:

        raise ValueError(
            "Unknown fragmentation formulation."
        )

    if fragmentation_model == "Revised":

        fragmentation = build_shell_fragmentation(
            velocity_profile,
            masses=masses,
            operational_failure_probability=(
                operational_failure_probability
            ),
            debris_yield_multiplier=(
                debris_yield_multiplier
            )
        )

    else:

        fragmentation = None

    # --------------------------------------------------------
    # 2. Spatial disposal operator
    # --------------------------------------------------------

    operator = build_disposal_operator(
        architecture,
        config["disposal_duration_years"],
        stages_per_shell
    )

    M = operator["Transport"]
    B = operator["Injection"]
    H = operator["Projection"]

    removal = operator["Removal"]

    n_compartments = M.shape[0]

    physical_indices = [
        i for i in range(N_SPECIES)
        if i != P
    ]

    n_background = (
        N_SHELLS * len(physical_indices)
    )

    # --------------------------------------------------------
    # 2.1 Cumulative accounting variables
    # --------------------------------------------------------

    accounting_names = list(
        ACCOUNTING_NAMES
    ) + [

        "Cumulative_Catastrophic_Collisions",

        "Cumulative_Operational_Failures",

        "Cumulative_Noncollision_Breakups",

        "Cumulative_Noncollision_Fragments",

        "Cumulative_ADR_Removals",

        "Cumulative_Damage_Disposal_Failures"

    ]

    n_counters = len(accounting_names)

    assert n_counters == 13, (
        f"Expected 13 accounting variables, "
        f"but found {n_counters}."
    )

    assert len(set(accounting_names)) == n_counters, (
        "Duplicate accounting variable names detected."
    )

    # --------------------------------------------------------
    # 2.2 Atmospheric transport parameters
    # --------------------------------------------------------

    if drag_rate_override is None:

        drag_rates = np.asarray(
            model_drag_rates,
            dtype=float
        ).copy()

    else:

        drag_rates = np.asarray(
            drag_rate_override,
            dtype=float
        ).copy()

    if (
        drag_rates.shape != (N_SHELLS, N_SPECIES)
        or not np.isfinite(drag_rates).all()
        or np.any(drag_rates < 0)
    ):

        raise ValueError(
            "Invalid atmospheric drag rates."
        )

    # Prescribed disposal transport already determines
    # residence duration. Avoid double-counting drag.

    drag_rates[:, P] = 0

    assert np.allclose(
        initial_population[:, P], 0
    )

    # --------------------------------------------------------
    # 3. Physical population dynamics
    # --------------------------------------------------------

    def dynamics(time, state):

        raw_background = (
            state[:n_background]
            .reshape(
                N_SHELLS,
                len(physical_indices)
            )
        )

        compartments = np.maximum(
            state[
                n_background:
                n_background + n_compartments
            ],
            0
        )

        population = np.zeros(
            (N_SHELLS, N_SPECIES)
        )

        population[:, physical_indices] = (
            np.maximum(raw_background, 0)
        )

        population[:, P] = H @ compartments

        derivative = np.zeros_like(population)

        # ----------------------------------------------------
        # 3.1 Launches
        # ----------------------------------------------------

        launches = prepared["launch_rates"]

        derivative[:, A] += launches

        # ----------------------------------------------------
        # 3.2 Retirement
        # ----------------------------------------------------

        retirement = (
            population[:, A]
            / prepared["lifetime_years"]
        )

        successful = (
            retirement
            * prepared["disposal_probability"]
        )

        failed = retirement - successful

        derivative[:, A] -= retirement
        derivative[:, D] += failed

        # ----------------------------------------------------
        # 3.3 Spatial disposal transport
        # ----------------------------------------------------

        compartment_derivative = (
            M @ compartments
            + B @ successful
        )

        disposal_removals = (
            removal @ compartments
        )

        # ----------------------------------------------------
        # 3.4 Collision events
        # ----------------------------------------------------

        events = calculate_revised_collisions(
            population,
            prepared,
            velocity_profile=velocity_profile,
            active_mixing_factor=(
                active_mixing_factor
            ),
            residual_active_factor=(
                residual_active_factor
            ),
            residual_disposal_factor=(
                residual_disposal_factor
            ),
            collision_scale=collision_scale
        )

        # ----------------------------------------------------
        # 3.5 Physical collision consequences
        # ----------------------------------------------------

        consequences = (
            calculate_collision_consequences(
                events,
                prepared,
                fragmentation
            )
        )

        destruction = consequences[
            "Destruction"
        ]

        gross_fragments = consequences[
            "Gross_Fragments"
        ]

        operational_failures = consequences[
            "Operational_Failures"
        ]

        catastrophic_events = consequences[
            "Catastrophic_Events"
        ]

        # Structural parent destruction.

        derivative -= destruction

        # Allocate disposal destruction to compartments.

        disposal_loss_hazard = np.divide(
            destruction[:, P],
            population[:, P],
            out=np.zeros(N_SHELLS),
            where=population[:, P] > 0
        )

        compartment_derivative -= (
            compartments
            * (H.T @ disposal_loss_hazard)
        )

        # ----------------------------------------------------
        # 3.6 Surviving active spacecraft becoming inactive
        # ----------------------------------------------------

        derivative[:, A] -= operational_failures

        derivative[:, D] += operational_failures

        # ----------------------------------------------------
        # 3.7 Damage-induced disposal failure
        # ----------------------------------------------------

        disposal_damage = (
            calculate_damage_induced_disposal_failure(
                events,
                fragmentation,
                failure_probability=(
                    disposal_damage_probability
                )
            )
        )

        damage_hazard = np.divide(
            disposal_damage,
            population[:, P],
            out=np.zeros(N_SHELLS),
            where=population[:, P] > 0
        )

        compartment_derivative -= (
            compartments
            * (H.T @ damage_hazard)
        )

        # Transfer structurally surviving spacecraft
        # from disposal to the inactive population.

        derivative[:, D] += disposal_damage

        # ----------------------------------------------------
        # 3.8 Non-collision fragmentation
        # ----------------------------------------------------

        noncollision = calculate_noncollision_breakups(
            population,
            inactive_hazard=inactive_breakup_hazard,
            rocket_hazard=rocket_breakup_hazard,
            inactive_yield=inactive_breakup_yield,
            rocket_yield=rocket_breakup_yield,
            passivation_effectiveness=(
                passivation_effectiveness
            )
        )

        # Each non-collision breakup destroys one parent.

        derivative -= noncollision[
            "Parent_Losses"
        ]

        # Combine collision and non-collision fragments
        # before spatial redistribution.

        combined_gross_fragments = (
            gross_fragments
            + noncollision["Gross_Fragments"]
        )

        # ----------------------------------------------------
        # 3.9 Fragment redistribution
        # ----------------------------------------------------

        distributed_fragments = (
            prepared["fragment_matrix"]
            @ combined_gross_fragments
        )

        derivative[:, F] += (
            distributed_fragments[:N_SHELLS]
        )

        fragment_boundary_exits = (
            distributed_fragments[N_SHELLS:].sum()
        )

        # ----------------------------------------------------
        # 3.10 Atmospheric transport
        # ----------------------------------------------------

        drag_outflow = (
            population
            * drag_rates
            * prepared["drag_multiplier"]
        )

        derivative -= drag_outflow

        derivative[:-1, :] += (
            drag_outflow[1:, :]
        )

        drag_removals = (
            drag_outflow[0].sum()
        )

        # ----------------------------------------------------
        # 3.11 Active debris removal
        # ----------------------------------------------------

        adr_removals = calculate_adr_removals(
            population,
            annual_capacity=adr_capacity,
            strategy=adr_strategy
        )

        derivative -= adr_removals

        # ----------------------------------------------------
        # 3.12 Cumulative accounting
        # ----------------------------------------------------

        counters = np.array([

            # Original V0 accounting variables

            launches.sum(),

            events.sum(),

            destruction.sum(),

            gross_fragments.sum(),

            drag_removals,

            disposal_removals,

            fragment_boundary_exits,

            # V0.2 accounting variables

            catastrophic_events.sum(),

            operational_failures.sum(),

            # V0.3 accounting variables

            noncollision["Events"].sum(),

            noncollision["Gross_Fragments"].sum(),

            adr_removals.sum(),

            disposal_damage.sum()

        ], dtype=float)

        assert counters.size == n_counters

        return np.concatenate([

            derivative[
                :, physical_indices
            ].ravel(),

            compartment_derivative,

            counters

        ])

    # --------------------------------------------------------
    # 4. Numerical integration
    # --------------------------------------------------------

    initial_state = np.concatenate([

        initial_population[
            :, physical_indices
        ].ravel(),

        np.zeros(n_compartments),

        np.zeros(n_counters)

    ])

    times = np.linspace(
        0, horizon, evaluation_points
    )

    solution = solve_ivp(
        dynamics,
        (0, horizon),
        initial_state,
        t_eval=times,
        method="LSODA",
        rtol=rtol,
        atol=atol
    )

    if not solution.success:

        raise RuntimeError(solution.message)

    assert solution.t.size == times.size

    assert np.isfinite(solution.y).all()

    # --------------------------------------------------------
    # 5. Reconstruct physical populations
    # --------------------------------------------------------

    background = (
        solution.y[:n_background].T
        .reshape(
            -1,
            N_SHELLS,
            len(physical_indices)
        )
    )

    compartments = solution.y[
        n_background:
        n_background + n_compartments
    ].T

    assert background.min() >= -1e-5, (
        "Negative background populations detected."
    )

    assert compartments.min() >= -1e-5, (
        "Negative disposal compartments detected."
    )

    populations = np.zeros((
        len(times),
        N_SHELLS,
        N_SPECIES
    ))

    populations[:, :, physical_indices] = (
        background
    )

    populations[:, :, P] = (
        compartments @ H.T
    )

    counters = solution.y[-n_counters:].T

    assert np.all(
        np.diff(counters, axis=0) >= -1e-5
    ), "Non-monotonic cumulative accounting detected."

    # --------------------------------------------------------
    # 6. Research summary
    # --------------------------------------------------------

    summary = pd.DataFrame(
        counters,
        columns=accounting_names
    )

    summary["Year"] = times

    for index, species in enumerate(MODEL_SPECIES):

        summary[species] = (
            populations[:, :, index].sum(axis=1)
        )

    summary["Total_Objects"] = (
        populations.sum(axis=(1, 2))
    )

    # --------------------------------------------------------
    # 6.1 Extended population conservation
    # --------------------------------------------------------

    expected_total = (

        initial_population.sum()

        + summary["Cumulative_Launches"]

        - summary["Cumulative_Collision_Losses"]

        + summary["Cumulative_Fragments"]

        - summary["Cumulative_Noncollision_Breakups"]

        + summary["Cumulative_Noncollision_Fragments"]

        - summary["Cumulative_Drag_Removals"]

        - summary["Cumulative_Disposal_Removals"]

        - summary["Cumulative_Fragment_Boundary_Exits"]

        - summary["Cumulative_ADR_Removals"]

    )

    summary["Accounting_Error"] = (
        summary["Total_Objects"]
        - expected_total
    )

    np.testing.assert_allclose(
        summary["Total_Objects"],
        expected_total,
        rtol=1e-7,
        atol=1e-5,
        err_msg="V0.3 population conservation failed."
    )

    # --------------------------------------------------------
    # 6.2 Additional physical consistency checks
    # --------------------------------------------------------

    assert np.all(
        summary["Cumulative_Catastrophic_Collisions"]
        <= summary["Cumulative_Collision_Events"] + 1e-5
    ), "Catastrophic collision accounting failed."

    assert np.all(
        summary["Cumulative_ADR_Removals"]
        <= adr_capacity * times + 1e-5
    ), "ADR capacity constraint exceeded."

    # --------------------------------------------------------
    # 7. Return simulation outputs
    # --------------------------------------------------------

    return {

        "Time": times,

        "Populations": populations,

        "Summary": summary,

        "Compartments": compartments,

        "Operator": operator,

        "Solver_Evaluations": solution.nfev,

        "Fragmentation_Model": fragmentation_model

    }


# Public simulation interface
run_orbis = run_orbis_v03
