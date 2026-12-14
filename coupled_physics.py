"""
ORBIS — Coupled physical environment.

Reuses the reference physical stepper while introducing
endogenous deployment, separate legacy retirement,
technology-specific disposal and ownership transport.
"""

import numpy as np

from scipy.integrate import solve_ivp

from .configuration import (
    N_SHELLS,
    N_SPECIES,
    initial_population,
    A, D, P
)

from .physics import (
    calculate_collision_consequences
)

from .physical_state import (
    PhysicalState,
    BACKGROUND_INDICES,
    PHYSICAL_ACCOUNTING_NAMES,
    N_BACKGROUND,
    N_COUNTERS,
    physical_state_summary,
    population_accounting_error
)

from .orbital_exposure import (
    prospective_active_event_rates,
    calculate_shell_exposure
)

from .technology_disposal import (
    TechnologyDisposalSystem
)

from .spatial_cohorts import (
    validate_shell_population
)

from .ownership_transport import (
    active_transition_matrix,
    initialise_ownership_mapping,
    ownership_mapping_dynamics,
    validate_ownership_mapping,
    apply_ownership_mapping
)


class CoupledPhysicalEngine:

    def __init__(
        self,
        reference_stepper,
        configurations,
        population=None
    ):

        self.base = reference_stepper

        self.layout = reference_stepper.layout

        if population is None:

            population = initial_population.copy()

        population = np.asarray(
            population, dtype=float
        )

        if (
            population.shape != (N_SHELLS, N_SPECIES)
            or not np.isfinite(population).all()
            or np.any(population < 0)
            or np.any(population[:, P] != 0)
        ):

            raise ValueError(
                "Invalid integrated initial population."
            )

        self.background = population[
            :, BACKGROUND_INDICES
        ].copy()

        self.active_column = (
            BACKGROUND_INDICES.index(A)
        )

        self.inactive_column = (
            BACKGROUND_INDICES.index(D)
        )

        self.legacy = population[:, A].copy()

        self.counters = np.zeros(N_COUNTERS)

        self.time = 0.0

        self.initial_total = float(
            population.sum()
        )

        self.disposal = TechnologyDisposalSystem(

            configurations=configurations,

            legacy_duration=self.layout.mean_duration,

            architecture=self.layout.architecture,

            stages_per_shell=(
                self.layout.stages_per_shell
            )

        )

        self.keys = tuple(
            self.disposal.layouts
        )

        self.n_compartments = (
            self.layout.n_compartments
        )

        self.n_disposal = (
            len(self.keys) * self.n_compartments
        )

        # Separate transport durations must retain
        # identical compartment topology and indexing.

        for layout in self.disposal.layouts.values():

            if layout.n_compartments != (
                self.n_compartments
            ):

                raise ValueError(
                    "Incompatible disposal dimensions."
                )

            np.testing.assert_allclose(
                layout.projection,
                self.layout.projection
            )

            np.testing.assert_allclose(
                layout.injection,
                self.layout.injection
            )

        np.testing.assert_allclose(

            self.disposal.layouts["Legacy"].transport,

            self.layout.transport

        )

        self.counter_index = {

            name: index

            for index, name in enumerate(
                PHYSICAL_ACCOUNTING_NAMES
            )

        }


    @property
    def active_population(self):

        return self.background[
            :, self.active_column
        ].copy()


    @property
    def managed_population(self):

        return np.maximum(

            self.active_population - self.legacy,

            0

        )


    def population(self):

        population = np.zeros(
            (N_SHELLS, N_SPECIES)
        )

        population[:, BACKGROUND_INDICES] = (
            self.background
        )

        population[:, P] = (
            self.disposal.total_population_by_shell()
        )

        return population


    def snapshot(self):

        # All disposal layouts share identical
        # projection matrices, allowing reconstruction
        # of an aggregate reference-compatible state.

        combined_compartments = sum(

            self.disposal.compartments.values(),

            np.zeros(self.n_compartments)

        )

        vector = np.concatenate([

            self.background.ravel(),

            combined_compartments,

            self.counters

        ])

        return PhysicalState(

            time=self.time,

            vector=vector,

            layout_signature=self.layout.signature

        )


    def summary(self):

        state = self.snapshot()

        record = physical_state_summary(
            state,
            self.layout
        )

        record.update({

            "Legacy_Active": float(
                self.legacy.sum()
            ),

            "Managed_Active": float(
                self.managed_population.sum()
            ),

            "Accounting_Error": (
                population_accounting_error(
                    state,
                    self.layout,
                    self.initial_total
                )
            )

        })

        for key in self.keys:

            record[f"Disposal_{key}"] = float(

                self.disposal.compartments[key].sum()

            )

        return record


    def exposure(self):

        return calculate_shell_exposure(

            self.population(),

            self.base

        )


    def add_launches(self, allocations):

        allocations = validate_shell_population(
            allocations
        )

        if np.any(
            allocations != np.floor(allocations)
        ):

            raise ValueError(
                "New launches must be integer-valued."
            )

        self.background[:, self.active_column] += (
            allocations
        )

        self.counters[
            self.counter_index["Cumulative_Launches"]
        ] += allocations.sum()


    def apply_managed_retirement(
        self,
        configuration_id,
        successful,
        failed
    ):

        successful = validate_shell_population(
            successful
        )

        failed = validate_shell_population(
            failed
        )

        retired = successful + failed

        if configuration_id not in (
            self.disposal.layouts
        ) or configuration_id == "Legacy":

            raise ValueError(
                "Invalid managed disposal configuration."
            )

        if np.any(
            retired > self.managed_population + 1e-6
        ):

            raise ValueError(
                "Retirement exceeds managed population."
            )

        self.disposal.inject(
            configuration_id,
            successful
        )

        self.background[:, self.active_column] -= (
            retired
        )

        self.background[:, self.inactive_column] += (
            failed
        )

        if np.min(
            self.active_population - self.legacy
        ) < -1e-6:

            raise RuntimeError(
                "Managed retirement removed legacy spacecraft."
            )


    def _pack(self):

        transition, losses = (
            initialise_ownership_mapping()
        )

        return np.concatenate([

            self.background.ravel(),

            *[
                self.disposal.compartments[key]
                for key in self.keys
            ],

            self.counters,

            self.legacy,

            transition.ravel(),

            losses.ravel(),

            # Aggregate active destruction, operational
            # failure, atmospheric removal and legacy
            # retirement during the current interval.
            np.zeros(4)

        ])


    def _unpack(self, vector):

        position = 0

        background = vector[
            position:position + N_BACKGROUND
        ].reshape(
            N_SHELLS, len(BACKGROUND_INDICES)
        )

        position += N_BACKGROUND

        disposal = {}

        for key in self.keys:

            disposal[key] = vector[
                position:
                position + self.n_compartments
            ]

            position += self.n_compartments

        counters = vector[
            position:position + N_COUNTERS
        ]

        position += N_COUNTERS

        legacy = vector[
            position:position + N_SHELLS
        ]

        position += N_SHELLS

        transition = vector[
            position:
            position + N_SHELLS ** 2
        ].reshape(
            N_SHELLS, N_SHELLS
        )

        position += N_SHELLS ** 2

        losses = vector[
            position:
            position + 3 * N_SHELLS
        ].reshape(
            3, N_SHELLS
        )

        position += 3 * N_SHELLS

        active_flows = vector[
            position:position + 4
        ]

        return (
            background,
            disposal,
            counters,
            legacy,
            transition,
            losses,
            active_flows
        )


    def dynamics(self, time, vector):

        (
            background,
            disposal,
            counters,
            legacy,
            transition,
            losses,
            active_flows
        ) = self._unpack(vector)

        physical_background = np.maximum(
            background, 0
        )

        physical_legacy = np.maximum(
            legacy, 0
        )

        disposal = {

            key: np.maximum(values, 0)

            for key, values in disposal.items()

        }

        combined = sum(

            disposal.values(),

            np.zeros(self.n_compartments)

        )

        population = np.zeros(
            (N_SHELLS, N_SPECIES)
        )

        population[:, BACKGROUND_INDICES] = (
            physical_background
        )

        population[:, P] = (
            self.layout.projection @ combined
        )

        # ----------------------------------------------------
        # 1. Recover the reference physical derivatives
        # ----------------------------------------------------

        reference_vector = np.concatenate([

            physical_background.ravel(),

            combined,

            counters

        ])

        reference_rhs = self.base.dynamics(

            time,

            reference_vector

        )

        background_rhs = reference_rhs[
            :N_BACKGROUND
        ].reshape(
            N_SHELLS, len(BACKGROUND_INDICES)
        ).copy()

        reference_disposal_rhs = reference_rhs[

            N_BACKGROUND:

            N_BACKGROUND + self.n_compartments

        ]

        counter_rhs = reference_rhs[
            -N_COUNTERS:
        ].copy()

        # ----------------------------------------------------
        # 2. Remove original prescribed launches
        # ----------------------------------------------------

        reference_launches = (
            self.base.prepared["launch_rates"]
        )

        background_rhs[:, self.active_column] -= (
            reference_launches
        )

        counter_rhs[
            self.counter_index["Cumulative_Launches"]
        ] = 0.0

        # ----------------------------------------------------
        # 3. Replace aggregate retirement with legacy retirement
        # ----------------------------------------------------

        active = population[:, A]

        lifetime = (
            self.base.prepared["lifetime_years"]
        )

        probability = (
            self.base.prepared["disposal_probability"]
        )

        reference_retirement = active / lifetime

        legacy_retirement = (
            physical_legacy / lifetime
        )

        reference_success = (
            reference_retirement * probability
        )

        legacy_success = (
            legacy_retirement * probability
        )

        reference_failure = (
            reference_retirement - reference_success
        )

        legacy_failure = (
            legacy_retirement - legacy_success
        )

        background_rhs[:, self.active_column] += (

            reference_retirement

            - legacy_retirement

        )

        background_rhs[:, self.inactive_column] += (

            legacy_failure

            - reference_failure

        )

        # ----------------------------------------------------
        # 4. Separate technology-specific disposal dynamics
        # ----------------------------------------------------

        # Recover common collision and disposal-damage
        # losses from the reference compartment derivative.
        #
        # The reference derivative contains:
        # transport + retirement injection - physical losses.

        disposal_sink_rhs = (

            reference_disposal_rhs

            - self.layout.transport @ combined

            - self.layout.injection @ reference_success

        )

        # Guard against an incompatible reference implementation.

        if np.max(disposal_sink_rhs) > 1e-7:

            raise RuntimeError(
                "Unexpected positive disposal sink. "
                "Inspect the reference stepper implementation."
            )

        disposal_rhs = {}

        total_disposal_removal = 0.0

        for key in self.keys:

            layout = self.disposal.layouts[key]

            values = disposal[key]

            shares = np.divide(

                values,

                combined,

                out=np.zeros_like(values),

                where=combined > 0

            )

            derivative = (

                layout.transport @ values

                + shares * disposal_sink_rhs

            )

            if key == "Legacy":

                derivative += (

                    layout.injection @ legacy_success

                )

            disposal_rhs[key] = derivative

            total_disposal_removal += float(

                layout.removal @ values

            )

        counter_rhs[

            self.counter_index[
                "Cumulative_Disposal_Removals"
            ]

        ] = total_disposal_removal

        # ----------------------------------------------------
        # 5. Derive common active-spacecraft physical hazards
        # ----------------------------------------------------

        unit_events = prospective_active_event_rates(

            population,

            self.base

        )

        consequences = calculate_collision_consequences(

            unit_events,

            self.base.prepared,

            self.base.fragmentation

        )

        destruction_hazard = consequences[
            "Destruction"
        ][:, A]

        operational_hazard = consequences[
            "Operational_Failures"
        ]

        drag_matrix = (

            self.base.drag_rates

            * self.base.prepared["drag_multiplier"]

        )

        active_drag = drag_matrix[:, A]

        matrix, boundary_hazard = (
            active_transition_matrix(

                destruction_hazard,

                operational_hazard,

                active_drag

            )
        )

        # ----------------------------------------------------
        # 6. Continuous legacy and managed ownership dynamics
        # ----------------------------------------------------

        legacy_rhs = (

            matrix @ physical_legacy

            - legacy_retirement

        )

        expected_active_rhs = (

            matrix @ active

            - legacy_retirement

        )

        # Independent derivative-level compatibility guard.
        # Do not silently force agreement if the reference
        # physical engine contains a different active process.

        np.testing.assert_allclose(

            background_rhs[:, self.active_column],

            expected_active_rhs,

            rtol=1e-7,

            atol=1e-7,

            err_msg=(
                "Active physical derivative does not match "
                "the ownership transition mechanism."
            )

        )

        transition_rhs, loss_rhs = (
            ownership_mapping_dynamics(

                transition,

                matrix,

                destruction_hazard,

                operational_hazard,

                boundary_hazard

            )
        )

        active_flow_rhs = np.array([

            destruction_hazard @ active,

            operational_hazard @ active,

            boundary_hazard @ active,

            legacy_retirement.sum()

        ])

        return np.concatenate([

            background_rhs.ravel(),

            *[
                disposal_rhs[key]
                for key in self.keys
            ],

            counter_rhs,

            legacy_rhs,

            transition_rhs.ravel(),

            loss_rhs.ravel(),

            active_flow_rhs

        ])


    def advance(self, duration=1.0):

        if not np.isfinite(duration) or duration <= 0:

            raise ValueError(
                "Invalid physical advancement duration."
            )

        opening_managed = (
            self.active_population - self.legacy
        )

        if opening_managed.min() < -1e-6:

            raise RuntimeError(
                "Invalid opening managed population."
            )

        opening_managed = np.maximum(
            opening_managed, 0
        )

        opening_legacy = self.legacy.copy()

        opening_vector = self._pack()

        solution = solve_ivp(

            self.dynamics,

            (self.time, self.time + duration),

            opening_vector,

            method="LSODA",

            t_eval=[self.time + duration],

            rtol=self.base.rtol,

            atol=self.base.atol

        )

        if not solution.success:

            raise RuntimeError(
                solution.message
            )

        if not np.isfinite(solution.y).all():

            raise RuntimeError(
                "Non-finite coupled physical solution."
            )

        (
            background,
            disposal,
            counters,
            legacy,
            transition,
            losses,
            active_flows
        ) = self._unpack(
            solution.y[:, -1]
        )

        for values in [

            background,

            legacy,

            counters,

            *disposal.values()

        ]:

            if np.min(values) < -1e-5:

                raise RuntimeError(
                    "Negative integrated physical state."
                )

        validate_ownership_mapping(
            transition,
            losses
        )

        aggregate_managed = apply_ownership_mapping(

            opening_managed,

            transition,

            losses

        )

        closing_managed = (
            background[:, self.active_column]
            - legacy
        )

        np.testing.assert_allclose(

            closing_managed,

            aggregate_managed[
                "Survivors_By_Shell"
            ],

            rtol=1e-6,

            atol=1e-5

        )

        # Reconcile the complete active population
        # independently of the object accounting identity.

        active_residual = (

            opening_legacy.sum()

            + opening_managed.sum()

            - background[:, self.active_column].sum()

            - active_flows.sum()

        )

        if abs(active_residual) > 1e-4:

            raise RuntimeError(
                "Continuous active population conservation failed."
            )

        # Preserve state only after numerical checks.

        self.background = np.maximum(
            background, 0
        )

        self.legacy = np.maximum(
            legacy, 0
        )

        self.counters = counters.copy()

        self.disposal.compartments = {

            key: np.maximum(values, 0).copy()

            for key, values in disposal.items()

        }

        self.time += duration

        summary = self.summary()

        if abs(summary["Accounting_Error"]) > 1e-4:

            raise RuntimeError(
                "Integrated orbital object accounting failed."
            )

        return {

            "Transition": transition.copy(),

            "Loss_Mapping": losses.copy(),

            "Active_Flows": active_flows.copy(),

            "Managed_Losses": aggregate_managed,

            "Active_Accounting_Error": float(
                active_residual
            ),

            "Solver_Evaluations": solution.nfev,

            "Summary": summary

        }
