"""
ORBIS — Stateful continuous physical advancement.

Reproduces the frozen Phase 0 physical relationships
while allowing numerical integration to resume from
an existing physical state.
"""

from copy import deepcopy

import numpy as np

from scipy.integrate import solve_ivp

from .configuration import (
    N_SHELLS,
    N_SPECIES,
    A, D, F, P,
    population_masses,
    model_drag_rates,
    REFERENCE_COLLISION_VELOCITY,
    prepare_orbis_config
)

from .physics import (
    build_shell_fragmentation,
    calculate_revised_collisions,
    calculate_collision_consequences,
    calculate_damage_induced_disposal_failure,
    calculate_noncollision_breakups,
    calculate_adr_removals
)

from .physical_state import (
    PhysicalState,
    BACKGROUND_INDICES,
    N_BACKGROUND,
    N_COUNTERS,
    validate_physical_state,
    reconstruct_physical_population
)


class PhysicalStepper:

    def __init__(
        self,
        config,
        layout,
        fragmentation_model="Revised",
        velocity_profile=None,
        active_mixing_factor=1.0,
        residual_active_factor=1.0,
        residual_disposal_factor=1.0,
        operational_failure_probability=0.5,
        debris_yield_multiplier=1.0,
        collision_scale=1.0,
        masses=None,
        drag_rate_override=None,
        inactive_breakup_hazard=0.0,
        rocket_breakup_hazard=0.0,
        inactive_breakup_yield=100.0,
        rocket_breakup_yield=200.0,
        passivation_effectiveness=0.0,
        adr_capacity=0.0,
        adr_strategy="Risk-weighted",
        disposal_damage_probability=0.0,
        rtol=1e-8,
        atol=1e-8
    ):

        self.config = deepcopy(config)

        self.prepared = prepare_orbis_config(
            self.config
        )

        self.layout = layout

        if not np.isclose(
            layout.mean_duration,
            config["disposal_duration_years"],
            rtol=0,
            atol=1e-12
        ):

            raise ValueError(
                "Disposal layout and configuration "
                "duration do not match."
            )

        self.rtol = float(rtol)
        self.atol = float(atol)

        if velocity_profile is None:

            velocity_profile = np.full(
                N_SHELLS,
                REFERENCE_COLLISION_VELOCITY
            )

        self.velocity_profile = np.array(
            velocity_profile,
            dtype=float,
            copy=True
        )

        if masses is None:

            masses = population_masses.copy()

        if fragmentation_model == "Revised":

            self.fragmentation = build_shell_fragmentation(

                self.velocity_profile,

                masses=masses,

                operational_failure_probability=(
                    operational_failure_probability
                ),

                debris_yield_multiplier=(
                    debris_yield_multiplier
                )

            )

        elif fragmentation_model == "Legacy":

            self.fragmentation = None

        else:

            raise ValueError(
                "Unknown fragmentation formulation."
            )

        self.active_mixing_factor = active_mixing_factor

        self.residual_active_factor = residual_active_factor

        self.residual_disposal_factor = residual_disposal_factor

        self.collision_scale = collision_scale

        self.inactive_breakup_hazard = inactive_breakup_hazard

        self.rocket_breakup_hazard = rocket_breakup_hazard

        self.inactive_breakup_yield = inactive_breakup_yield

        self.rocket_breakup_yield = rocket_breakup_yield

        self.passivation_effectiveness = passivation_effectiveness

        self.adr_capacity = adr_capacity

        self.adr_strategy = adr_strategy

        self.disposal_damage_probability = disposal_damage_probability

        if drag_rate_override is None:

            drag_rate_override = model_drag_rates

        self.drag_rates = np.array(
            drag_rate_override,
            dtype=float,
            copy=True
        )

        if (
            self.drag_rates.shape != (N_SHELLS, N_SPECIES)
            or not np.isfinite(self.drag_rates).all()
            or np.any(self.drag_rates < 0)
        ):

            raise ValueError(
                "Invalid atmospheric drag rates."
            )

        # Disposal transport is modelled separately.
        self.drag_rates[:, P] = 0


    def dynamics(self, time, vector):

        prepared = self.prepared

        layout = self.layout

        # ----------------------------------------------------
        # 1. Reconstruct physical populations
        # ----------------------------------------------------

        background = vector[:N_BACKGROUND].reshape(

            N_SHELLS,

            len(BACKGROUND_INDICES)

        )

        compartments = np.maximum(

            vector[
                N_BACKGROUND:
                N_BACKGROUND + layout.n_compartments
            ],

            0

        )

        population = np.zeros(
            (N_SHELLS, N_SPECIES)
        )

        population[:, BACKGROUND_INDICES] = (
            np.maximum(background, 0)
        )

        population[:, P] = (
            layout.projection @ compartments
        )

        derivative = np.zeros_like(population)


        # ----------------------------------------------------
        # 2. Reference launch source
        # ----------------------------------------------------

        launches = prepared["launch_rates"]

        derivative[:, A] += launches


        # ----------------------------------------------------
        # 3. Continuous spacecraft retirement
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
        # 4. Spatial disposal transport
        # ----------------------------------------------------

        compartment_derivative = (

            layout.transport @ compartments

            + layout.injection @ successful

        )

        disposal_removals = (

            layout.removal @ compartments

        )


        # ----------------------------------------------------
        # 5. Collision events
        # ----------------------------------------------------

        events = calculate_revised_collisions(

            population,

            prepared,

            velocity_profile=self.velocity_profile,

            active_mixing_factor=(
                self.active_mixing_factor
            ),

            residual_active_factor=(
                self.residual_active_factor
            ),

            residual_disposal_factor=(
                self.residual_disposal_factor
            ),

            collision_scale=self.collision_scale

        )


        # ----------------------------------------------------
        # 6. Collision consequences
        # ----------------------------------------------------

        consequences = calculate_collision_consequences(

            events,

            prepared,

            self.fragmentation

        )

        destruction = consequences["Destruction"]

        gross_fragments = consequences["Gross_Fragments"]

        operational_failures = consequences[
            "Operational_Failures"
        ]

        catastrophic_events = consequences[
            "Catastrophic_Events"
        ]

        derivative -= destruction

        disposal_loss_hazard = np.divide(

            destruction[:, P],

            population[:, P],

            out=np.zeros(N_SHELLS),

            where=population[:, P] > 0

        )

        compartment_derivative -= (

            compartments

            * (
                layout.projection.T
                @ disposal_loss_hazard
            )

        )


        # ----------------------------------------------------
        # 7. Operational failure
        # ----------------------------------------------------

        derivative[:, A] -= operational_failures

        derivative[:, D] += operational_failures


        # ----------------------------------------------------
        # 8. Damage-induced disposal failure
        # ----------------------------------------------------

        disposal_damage = (

            calculate_damage_induced_disposal_failure(

                events,

                self.fragmentation,

                failure_probability=(
                    self.disposal_damage_probability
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

            * (
                layout.projection.T
                @ damage_hazard
            )

        )

        derivative[:, D] += disposal_damage


        # ----------------------------------------------------
        # 9. Non-collision fragmentation
        # ----------------------------------------------------

        noncollision = calculate_noncollision_breakups(

            population,

            inactive_hazard=(
                self.inactive_breakup_hazard
            ),

            rocket_hazard=(
                self.rocket_breakup_hazard
            ),

            inactive_yield=(
                self.inactive_breakup_yield
            ),

            rocket_yield=(
                self.rocket_breakup_yield
            ),

            passivation_effectiveness=(
                self.passivation_effectiveness
            )

        )

        derivative -= noncollision["Parent_Losses"]

        combined_gross_fragments = (

            gross_fragments

            + noncollision["Gross_Fragments"]

        )


        # ----------------------------------------------------
        # 10. Fragment redistribution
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
        # 11. Atmospheric transport
        # ----------------------------------------------------

        drag_outflow = (

            population

            * self.drag_rates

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
        # 12. Active debris removal
        # ----------------------------------------------------

        adr_removals = calculate_adr_removals(

            population,

            annual_capacity=self.adr_capacity,

            strategy=self.adr_strategy

        )

        derivative -= adr_removals


        # ----------------------------------------------------
        # 13. Cumulative accounting derivatives
        # ----------------------------------------------------

        counters = np.array([

            launches.sum(),

            events.sum(),

            destruction.sum(),

            gross_fragments.sum(),

            drag_removals,

            disposal_removals,

            fragment_boundary_exits,

            catastrophic_events.sum(),

            operational_failures.sum(),

            noncollision["Events"].sum(),

            noncollision["Gross_Fragments"].sum(),

            adr_removals.sum(),

            disposal_damage.sum()

        ], dtype=float)

        if counters.size != N_COUNTERS:

            raise RuntimeError(
                "Incorrect cumulative accounting dimension."
            )

        return np.concatenate([

            derivative[:, BACKGROUND_INDICES].ravel(),

            compartment_derivative,

            counters

        ])


    def advance(
        self,
        state,
        duration=1.0,
        evaluation_points=2
    ):

        validate_physical_state(
            state,
            self.layout
        )

        if (
            not np.isfinite(duration)
            or duration <= 0
        ):

            raise ValueError(
                "Integration duration must be positive."
            )

        if (
            not isinstance(
                evaluation_points,
                (int, np.integer)
            )
            or evaluation_points < 2
        ):

            raise ValueError(
                "At least two evaluation points required."
            )

        start_time = float(state.time)

        end_time = start_time + duration

        times = np.linspace(

            start_time,

            end_time,

            evaluation_points

        )

        solution = solve_ivp(

            self.dynamics,

            (start_time, end_time),

            state.vector.copy(),

            t_eval=times,

            method="LSODA",

            rtol=self.rtol,

            atol=self.atol

        )

        if not solution.success:

            raise RuntimeError(
                solution.message
            )

        if solution.t.size != times.size:

            raise RuntimeError(
                "Incomplete physical integration."
            )

        if not np.isfinite(solution.y).all():

            raise RuntimeError(
                "Non-finite numerical solution."
            )

        if solution.y.min() < -1e-5:

            raise RuntimeError(
                "Negative physical state detected."
            )

        counter_differences = np.diff(

            solution.y[-N_COUNTERS:, :],

            axis=1

        )

        if np.any(
            counter_differences < -1e-5
        ):

            raise RuntimeError(
                "Non-monotonic cumulative accounting."
            )

        # ADR capacity applies to the current interval.
        adr_index = N_COUNTERS - 2

        adr_increment = (

            solution.y[-N_COUNTERS + adr_index, -1]

            - state.vector[-N_COUNTERS + adr_index]

        )

        if adr_increment > (
            self.adr_capacity * duration + 1e-5
        ):

            raise RuntimeError(
                "ADR capacity constraint exceeded."
            )

        final_state = PhysicalState(

            time=end_time,

            vector=solution.y[:, -1],

            layout_signature=self.layout.signature

        )

        validate_physical_state(
            final_state,
            self.layout
        )

        return {

            "State": final_state,

            "Time": solution.t.copy(),

            "State_Trajectory": solution.y.T.copy(),

            "Solver_Evaluations": solution.nfev

        }
