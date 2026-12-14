"""
ORBIS — Physical integration with financed ADR
and ownership-specific disposal refund accounting.
"""

from copy import deepcopy

import numpy as np

from scipy.integrate import solve_ivp

from .configuration import (
    N_SHELLS, N_SPECIES, P
)

from .physical_state import (
    BACKGROUND_INDICES
)

from .orbital_exposure import (
    collision_events_for_population
)

from .physics import (
    calculate_collision_consequences,
    calculate_damage_induced_disposal_failure
)

from .ownership_transport import (
    validate_ownership_mapping,
    apply_ownership_mapping
)

from .coupled_physics import (
    CoupledPhysicalEngine
)


def funded_adr_capacity(
    available_funds,
    removal_cost,
    technological_capacity
):

    values = [
        available_funds,
        removal_cost,
        technological_capacity
    ]

    if not np.isfinite(values).all():
        raise ValueError("Invalid ADR parameters.")

    if (
        available_funds < 0
        or removal_cost <= 0
        or technological_capacity < 0
        or int(technological_capacity)
        != technological_capacity
    ):

        raise ValueError("Invalid ADR constraints.")

    return int(min(

        technological_capacity,

        np.floor(
            available_funds / removal_cost
        )

    ))


class RegulatedPhysicalEngine(CoupledPhysicalEngine):

    def __init__(
        self,
        reference_stepper,
        configurations,
        population=None
    ):

        # Each experiment receives its own physical
        # stepper, preventing cross-scenario ADR effects.

        super().__init__(

            deepcopy(reference_stepper),

            configurations,

            population=population

        )

        self.last_solution = None

    def advance(self, duration=1.0):

        """
        Advance the coupled physical state and retain
        the dense numerical trajectory for claims.
        """

        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Invalid interval duration.")

        opening_managed = self.managed_population.copy()

        opening_legacy = self.legacy.copy()

        opening_adr = self.counters[
            self.counter_index["Cumulative_ADR_Removals"]
        ]

        opening_vector = self._pack()

        start_time = self.time

        solution = solve_ivp(

            self.dynamics,

            (start_time, start_time + duration),

            opening_vector,

            method="LSODA",

            dense_output=True,

            t_eval=[start_time + duration],

            rtol=self.base.rtol,

            atol=self.base.atol

        )

        if not solution.success:
            raise RuntimeError(solution.message)

        if not np.isfinite(solution.y).all():
            raise RuntimeError(
                "Non-finite regulated physical solution."
            )

        (

            background,
            disposal,
            counters,
            legacy,
            transition,
            losses,
            active_flows

        ) = self._unpack(solution.y[:, -1])

        for values in [

            background,
            counters,
            legacy,
            *disposal.values()

        ]:

            if np.min(values) < -1e-5:
                raise RuntimeError(
                    "Negative regulated physical state."
                )

        validate_ownership_mapping(
            transition,
            losses
        )

        managed_result = apply_ownership_mapping(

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

            managed_result["Survivors_By_Shell"],

            rtol=1e-6,

            atol=1e-5

        )

        active_residual = (

            opening_legacy.sum()

            + opening_managed.sum()

            - background[:, self.active_column].sum()

            - active_flows.sum()

        )

        if abs(active_residual) > 1e-4:
            raise RuntimeError(
                "Active fleet conservation failed."
            )

        adr_removed = float(

            counters[
                self.counter_index[
                    "Cumulative_ADR_Removals"
                ]
            ]

            - opening_adr

        )

        if (

            adr_removed < -1e-6

            or adr_removed >
                self.base.adr_capacity * duration + 1e-5

        ):

            raise RuntimeError(
                "Funded ADR capacity exceeded."
            )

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

        self.time = start_time + duration

        self.last_solution = solution

        self.last_interval_start = start_time

        self.last_interval_duration = duration

        summary = self.summary()

        if abs(summary["Accounting_Error"]) > 1e-4:
            raise RuntimeError(
                "Regulated physical accounting failed."
            )

        return {

            "Transition": transition.copy(),

            "Loss_Mapping": losses.copy(),

            "Active_Flows": active_flows.copy(),

            "Managed_Losses": managed_result,

            "Active_Accounting_Error": active_residual,

            "Solver_Evaluations": solution.nfev,

            "ADR_Removed": max(0.0, adr_removed),

            "Summary": summary

        }

    def disposal_sink_hazard(self, local_time):

        """
        Reconstruct the physical disposal collision and
        damage hazard along the latest dense trajectory.
        """

        if self.last_solution is None:
            raise RuntimeError(
                "No physical interval available."
            )

        if not (
            0 <= local_time <= self.last_interval_duration
        ):

            raise ValueError(
                "Time outside physical interval."
            )

        vector = self.last_solution.sol(

            self.last_interval_start + local_time

        )

        (
            background,
            disposal,
            _,
            _,
            _,
            _,
            _

        ) = self._unpack(vector)

        population = np.zeros(
            (N_SHELLS, N_SPECIES)
        )

        population[:, BACKGROUND_INDICES] = (
            np.maximum(background, 0)
        )

        combined = sum(

            (
                np.maximum(values, 0)
                for values in disposal.values()
            ),

            np.zeros(self.n_compartments)

        )

        population[:, P] = (
            self.layout.projection @ combined
        )

        events = collision_events_for_population(

            population,

            self.base

        )

        consequences = calculate_collision_consequences(

            events,

            self.base.prepared,

            self.base.fragmentation

        )

        destruction = consequences["Destruction"][:, P]

        damage = calculate_damage_induced_disposal_failure(

            events,

            self.base.fragmentation,

            failure_probability=(
                self.base.disposal_damage_probability
            )

        )

        shell_hazard = np.divide(

            destruction + damage,

            population[:, P],

            out=np.zeros(N_SHELLS),

            where=population[:, P] > 0

        )

        return np.maximum(

            self.layout.projection.T @ shell_hazard,

            0

        )
