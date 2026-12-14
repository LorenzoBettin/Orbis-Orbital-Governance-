"""
ORBIS — Configuration-specific disposal compartment systems.

Preserves separate disposal transport durations for
legacy and managed spacecraft.

This module implements compartment injection, physical
population reconstruction and transport-only dynamics.

Collision destruction and damage-induced disposal failure
must be incorporated by the coupled physical engine.
"""

import numpy as np

from .configuration import N_SHELLS

from .physical_state import build_physical_layout

from .spatial_cohorts import validate_shell_population


class TechnologyDisposalSystem:

    def __init__(

        self,

        configurations,

        legacy_duration,

        architecture="Linear descent",

        stages_per_shell=1

    ):

        durations = {

            "Legacy": float(legacy_duration),

            **{

                configuration_id:
                    configuration.disposal_duration_years

                for configuration_id, configuration

                in configurations.items()

            }

        }

        self.layouts = {}

        self.compartments = {}

        for key, duration in durations.items():

            self.layouts[key] = build_physical_layout(

                architecture=architecture,

                mean_duration=duration,

                stages_per_shell=stages_per_shell

            )

            self.compartments[key] = np.zeros(

                self.layouts[key].n_compartments,

                dtype=float

            )

    def inject(self, configuration_id, successful_retirements):

        retirement = validate_shell_population(
            successful_retirements
        )

        layout = self.layouts[configuration_id]

        injection = layout.injection @ retirement

        if np.any(injection < -1e-10):

            raise RuntimeError(
                "Negative disposal compartment injection."
            )

        np.testing.assert_allclose(

            injection.sum(),

            retirement.sum(),

            rtol=0,

            atol=1e-8

        )

        self.compartments[configuration_id] += (
            injection
        )

        return injection.copy()

    def population_by_configuration(

        self,

        configuration_id

    ):

        return (

            self.layouts[
                configuration_id
            ].projection

            @ self.compartments[
                configuration_id
            ]

        )

    def total_population_by_shell(self):

        return sum(

            (

                self.population_by_configuration(key)

                for key in self.layouts

            ),

            np.zeros(N_SHELLS)

        )

    @property
    def total_disposal_population(self):

        return float(

            self.total_population_by_shell().sum()

        )

    def transport_dynamics(self, configuration_id):

        """
        Transport-only derivatives and boundary removal
        rates for one disposal population.
        """

        layout = self.layouts[configuration_id]

        population = self.compartments[
            configuration_id
        ]

        derivative = (

            layout.transport @ population

        )

        removal_rate = float(

            layout.removal @ population

        )

        return derivative, removal_rate
