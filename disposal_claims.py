"""
ORBIS — Operator-owned refundable disposal claims.

Claims follow the physical disposal transport process
and are settled through completion or forfeiture.
"""

import numpy as np

from scipy.integrate import solve_ivp


class DisposalClaimBook:

    def __init__(self, layouts):

        self.layouts = {
            key: layout
            for key, layout in layouts.items()
            if key != "Legacy"
        }

        self.claims = {
            key: {} for key in self.layouts
        }

    @property
    def outstanding_liability(self):

        return float(sum(

            values.sum()

            for claims in self.claims.values()

            for values in claims.values()

        ))

    def inject(
        self,
        operator_id,
        configuration_id,
        successful_retirements,
        deposit_per_spacecraft
    ):

        layout = self.layouts[configuration_id]

        deposit = float(deposit_per_spacecraft)

        successful = np.asarray(
            successful_retirements, dtype=float
        )

        if (
            not np.isfinite(deposit)
            or deposit < 0
            or successful.shape != (
                layout.injection.shape[1],
            )
            or not np.isfinite(successful).all()
            or np.any(successful < 0)
        ):

            raise ValueError(
                "Invalid disposal deposit claim."
            )

        values = (
            layout.injection @ successful
        ) * deposit

        if values.sum() == 0:
            return

        existing = self.claims[
            configuration_id
        ].get(operator_id)

        if existing is None:

            self.claims[
                configuration_id
            ][operator_id] = values.copy()

        else:

            existing += values

    def advance(
        self,
        duration,
        disposal_sink_function
    ):

        """
        disposal_sink_function(time) returns the physical
        disposal destruction and damage hazard by
        compartment during the annual interval.

        A common linear transport mapping is integrated
        for each technology, then applied to every owner.
        """

        refunds = {}
        forfeitures = {}

        for key, layout in self.layouts.items():

            claims = self.claims[key]

            if not claims:
                continue

            operator_ids = list(claims)

            opening = np.column_stack([
                claims[operator_id]
                for operator_id in operator_ids
            ])

            # Integrate only opening compartments
            # that contain non-zero claims.

            support = np.flatnonzero(
                opening.sum(axis=1) > 0
            )

            if support.size == 0:
                continue

            n = layout.n_compartments
            m = support.size

            transition = np.eye(n)[:, support]

            y0 = np.concatenate([

                transition.ravel(),

                np.zeros(2 * m)

            ])

            def rhs(time, vector):

                transition = vector[
                    :n * m
                ].reshape(n, m)

                sink = np.asarray(
                    disposal_sink_function(time),
                    dtype=float
                )

                if (
                    sink.shape != (n,)
                    or not np.isfinite(sink).all()
                    or np.any(sink < 0)
                ):

                    raise ValueError(
                        "Invalid disposal loss hazard."
                    )

                derivative = (

                    layout.transport @ transition

                    - sink[:, None] * transition

                )

                completed = (
                    layout.removal @ transition
                )

                failed = sink @ transition

                return np.concatenate([

                    derivative.ravel(),

                    completed,

                    failed

                ])

            solution = solve_ivp(

                rhs,

                (0.0, duration),

                y0,

                method="DOP853",

                t_eval=[duration],

                rtol=1e-9,

                atol=1e-11

            )

            if not solution.success:
                raise RuntimeError(solution.message)

            final = solution.y[:, -1]

            transition = final[
                :n * m
            ].reshape(n, m)

            completion = final[
                n * m:n * m + m
            ]

            failure = final[-m:]

            np.testing.assert_allclose(

                transition.sum(axis=0)
                + completion
                + failure,

                1.0,

                rtol=0,

                atol=1e-7

            )

            if final.min() < -1e-7:
                raise RuntimeError(
                    "Negative disposal claim transition."
                )

            opening_supported = opening[support, :]

            closing = np.maximum(
                transition @ opening_supported,
                0
            )

            completed_values = np.maximum(
                completion @ opening_supported,
                0
            )

            failed_values = np.maximum(
                failure @ opening_supported,
                0
            )

            np.testing.assert_allclose(

                opening.sum(axis=0),

                closing.sum(axis=0)
                + completed_values
                + failed_values,

                rtol=1e-8,

                atol=1e-4

            )

            for index, operator_id in enumerate(
                operator_ids
            ):

                self.claims[key][operator_id] = (
                    closing[:, index].copy()
                )

                refunds[operator_id] = (

                    refunds.get(operator_id, 0.0)

                    + float(completed_values[index])

                )

                forfeitures[operator_id] = (

                    forfeitures.get(operator_id, 0.0)

                    + float(failed_values[index])

                )

        return {

            "Refunds": refunds,

            "Forfeitures": forfeitures

        }
