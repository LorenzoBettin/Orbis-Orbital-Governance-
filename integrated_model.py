"""
ORBIS — Integrated annual physical-economic Mesa model.

Economic agents determine spacecraft deployment.
The coupled physical engine determines realised
spacecraft survival and physical population transitions.

Initial scope:
- Reference governance.
- Mandatory sustainability standards.
- No financial regulatory transfers.
"""

import numpy as np
import pandas as pd

from mesa import Model, Agent

from .configuration import N_SHELLS

from .orbital_allocation import (
    allocate_integer_launches,
    validate_orbital_weights
)

from .spatial_cohorts import (
    create_spatial_cohort,
    aggregate_spatial_cohorts,
    calculate_operating_cashflows,
    advance_cohort_age,
    retire_spatial_cohort
)

from .ownership_transport import (
    apply_ownership_mapping
)

from .spatial_decisions import (
    select_spatial_investment
)

from .coupled_physics import (
    CoupledPhysicalEngine
)


FLOW_FIELDS = (

    "Demand",
    "Launches",
    "Sustainable_Launches",
    "Unfulfilled_Demand",
    "External_Funding",
    "Investment_Expenditure",
    "Revenue",
    "Operating_Cost",
    "Disposal_Cost",
    "Structural_Destruction",
    "Operational_Failures",
    "Atmospheric_Removals",
    "Mission_Losses",
    "Retired",
    "Successful_Disposal",
    "Failed_Disposal",
    "Service_Units"

)


class IntegratedOperator(Agent):

    def __init__(
        self,
        model,
        specification,
        weights
    ):

        super().__init__(model)

        self.specification = specification

        self.operator_id = specification.operator_id

        self.archetype_id = specification.archetype_id

        self.jurisdiction = specification.jurisdiction

        self.weights = validate_orbital_weights(
            weights
        )

        self.cash = (

            specification.initial_capital

            * model.initial_capital_multiplier

        )

        self.demand = int(np.floor(

            specification.annual_demand

            * model.market_scale

            + 0.5

        ))

        self.cohorts = []

        self.flows = {

            name: 0.0

            for name in FLOW_FIELDS

        }

        self.selected_configuration = "No launch"

        self.launch_vector = np.zeros(
            N_SHELLS, dtype=int
        )

        self.retirement_records = []

        self.cash_error = 0.0

        self.fleet_error = 0.0

        self.decision = None


    @property
    def active_by_shell(self):

        return aggregate_spatial_cohorts(
            self.cohorts
        )


    @property
    def active_fleet(self):

        return float(
            self.active_by_shell.sum()
        )


    @property
    def financial_distress(self):

        return self.cash < -1e-8


    def prepare_year(self):

        self.opening_cash = self.cash

        self.opening_fleet = self.active_fleet

        self.flows = {

            name: 0.0

            for name in FLOW_FIELDS

        }

        self.flows["Demand"] = self.demand

        self.retirement_records = []

        self.selected_configuration = "No launch"

        self.launch_vector = np.zeros(
            N_SHELLS, dtype=int
        )

        self.policy = (
            self.model.policy_by_jurisdiction[
                self.jurisdiction
            ]
        )

        # Institutional funding follows deployment demand.
        # Nominal demand preserves Phase 2.1 funding.

        nominal_demand = (
            self.specification.annual_demand
        )

        funding = (

            self.specification.annual_external_funding

            * self.demand / nominal_demand

            if nominal_demand > 0

            else 0.0

        )

        self.cash += funding

        self.flows["External_Funding"] = funding


    def plan_investment(self):

        self.decision = select_spatial_investment(

            self.specification,

            self.model.configurations,

            self.policy,

            self.weights,

            self.model.opening_hazards,

            self.cash,

            self.demand

        )


    def commit_investment(self):

        launches = self.decision["Launches"]

        self.flows["Launches"] = launches

        self.flows["Unfulfilled_Demand"] = (

            self.demand - launches

        )

        if launches == 0:

            return

        configuration_id = self.decision[
            "Configuration_ID"
        ]

        configuration = (
            self.model.configurations[
                configuration_id
            ]
        )

        upfront = self.decision[
            "Selected_Metrics"
        ]["Upfront_Private_Cost"]

        investment = launches * upfront

        if investment > self.cash + 1e-6:

            raise RuntimeError(
                "Investment exceeds available cash."
            )

        self.cash -= investment

        self.flows[
            "Investment_Expenditure"
        ] = investment

        self.selected_configuration = (
            configuration_id
        )

        self.launch_vector = (
            allocate_integer_launches(

                launches,

                self.weights,

                self.operator_id,

                year=self.model.year,

                seed=self.model.allocation_seed

            )
        )

        cohort = create_spatial_cohort(

            operator_id=self.operator_id,

            launch_year=self.model.year,

            configuration_id=configuration_id,

            spacecraft=self.specification.economics,

            configuration=configuration,

            allocations=self.launch_vector,

            deposit_per_spacecraft=0.0

        )

        self.cohorts.append(cohort)

        if configuration_id in ("C1", "C2"):

            self.flows[
                "Sustainable_Launches"
            ] = launches


    def reconcile_year(self):

        physical_result = self.model.interval_result

        transition = physical_result["Transition"]

        losses = physical_result["Loss_Mapping"]

        for cohort in self.cohorts:

            # Physical losses are imposed by the
            # common continuous ownership mapping.

            result = apply_ownership_mapping(

                cohort.active_by_shell,

                transition,

                losses

            )

            cohort.active_by_shell = result[
                "Survivors_By_Shell"
            ]

            for field in [

                "Structural_Destruction",

                "Operational_Failures",

                "Atmospheric_Removals"

            ]:

                self.flows[field] += result[field]

            self.flows["Mission_Losses"] += result[
                "Total_Mission_Losses"
            ]

            # End-of-year operating cash flows
            # follow the Phase 1 survival convention.

            operating = calculate_operating_cashflows(
                cohort
            )

            self.flows["Revenue"] += (
                operating["Revenue"]
            )

            self.flows["Operating_Cost"] += (
                operating["Operating_Cost"]
            )

            self.flows["Service_Units"] += (
                operating["Expected_Service_Units"]
            )

            advance_cohort_age(cohort)

            retirement = retire_spatial_cohort(
                cohort
            )

            retired = retirement[
                "Retired_By_Shell"
            ].sum()

            if retired > 0:

                self.retirement_records.append(
                    retirement
                )

            self.flows["Retired"] += retired

            self.flows["Successful_Disposal"] += (

                retirement[
                    "Successful_Disposal_By_Shell"
                ].sum()

            )

            self.flows["Failed_Disposal"] += (

                retirement[
                    "Failed_Disposal_By_Shell"
                ].sum()

            )

            self.flows["Disposal_Cost"] += (
                retirement["Disposal_Cost"]
            )

        # Remove empty or fully retired cohorts.

        self.cohorts = [

            cohort

            for cohort in self.cohorts

            if cohort.active_count > 0

        ]

        self.cash += (

            self.flows["Revenue"]

            - self.flows["Operating_Cost"]

            - self.flows["Disposal_Cost"]

        )

        expected_cash = (

            self.opening_cash

            + self.flows["External_Funding"]

            - self.flows["Investment_Expenditure"]

            + self.flows["Revenue"]

            - self.flows["Operating_Cost"]

            - self.flows["Disposal_Cost"]

        )

        self.cash_error = (
            self.cash - expected_cash
        )

        self.fleet_error = (

            self.opening_fleet

            + self.flows["Launches"]

            - self.flows["Mission_Losses"]

            - self.flows["Retired"]

            - self.active_fleet

        )

        if abs(self.cash_error) > 1e-4:

            raise RuntimeError(
                "Operator cash accounting failed."
            )

        if abs(self.fleet_error) > 1e-4:

            raise RuntimeError(
                "Operator fleet accounting failed."
            )


class IntegratedOrbisModel(Model):

    def __init__(

        self,

        reference_stepper,

        economic_inputs,

        specifications,

        orbital_preferences,

        policy_by_jurisdiction,

        governance_id="G0",

        horizon=25,

        market_scale=1.0,

        initial_capital_multiplier=1.0,

        seed=1001,

        allocation_seed=2027

    ):

        super().__init__(rng=seed)

        if (
            horizon <= 0
            or int(horizon) != horizon
        ):

            raise ValueError(
                "Horizon must be a positive integer."
            )

        if (
            not np.isfinite(market_scale)
            or market_scale < 0
            or not np.isfinite(initial_capital_multiplier)
            or initial_capital_multiplier <= 0
        ):

            raise ValueError(
                "Invalid integrated market parameters."
            )

        self.governance_id = governance_id

        self.horizon = int(horizon)

        self.year = 0

        self.market_scale = float(market_scale)

        self.initial_capital_multiplier = float(
            initial_capital_multiplier
        )

        self.allocation_seed = allocation_seed

        self.configurations = (
            economic_inputs["configurations"]
        )

        self.policy_by_jurisdiction = dict(
            policy_by_jurisdiction
        )

        # Financial regulatory instruments require
        # the additional ledger developed in 2.2.7.

        for policy in (
            self.policy_by_jurisdiction.values()
        ):

            transfers = [

                policy.annual_orbital_fee,

                policy.disposal_deposit,

                policy.mitigation_subsidy_fraction,

                policy.annual_adr_levy

            ]

            if any(
                value != 0 for value in transfers
            ):

                raise ValueError(
                    "Financial regulatory transfers require "
                    "the extended regulatory integration."
                )

        self.physical = CoupledPhysicalEngine(

            reference_stepper,

            self.configurations

        )

        specifications = list(specifications)

        if not specifications:

            raise ValueError(
                "No economic operators supplied."
            )

        if len({

            item.operator_id

            for item in specifications

        }) != len(specifications):

            raise ValueError(
                "Duplicate operator identifiers."
            )

        for specification in specifications:

            IntegratedOperator(

                self,

                specification,

                orbital_preferences[
                    specification.operator_id
                ]

            )

        self.model_records = []

        self.agent_records = []

        self.shell_records = []

        self.cumulative = {

            name: 0.0

            for name in FLOW_FIELDS

        }

        self.interval_result = None

        self.running = True

        self.collect()


    def collect(self):

        agents = list(self.agents)

        summary = self.physical.summary()

        exposure = self.physical.exposure()

        exposure = exposure.sort_values(
            "Shell_Index"
        )

        # Closing exposure becomes the next year's
        # opening investment information.

        self.opening_hazards = exposure[
            "Mission_Loss_Hazard"
        ].to_numpy(dtype=float)

        flows = {

            name: sum(

                agent.flows[name]

                for agent in agents

            )

            for name in FLOW_FIELDS

        }

        active = exposure[
            "Active_Payloads"
        ].to_numpy()

        weighted_hazard = (

            np.dot(
                active,
                self.opening_hazards
            ) / active.sum()

            if active.sum() > 0

            else np.nan

        )

        ownership_population = sum(

            (
                agent.active_by_shell
                for agent in agents
            ),

            np.zeros(N_SHELLS)

        )

        ownership_residual = (

            ownership_population

            - self.physical.managed_population

        )

        self.model_records.append({

            **summary,

            "Governance_ID": self.governance_id,

            "Year": self.year,

            "Operators": len(agents),

            "Active_Fleet": float(
                ownership_population.sum()
            ),

            "Total_Cash": sum(
                agent.cash for agent in agents
            ),

            "Distressed_Operators": sum(

                agent.financial_distress

                for agent in agents

            ),

            "Annual_Launches": flows["Launches"],

            "Annual_Demand": flows["Demand"],

            "Unfulfilled_Demand": (
                flows["Unfulfilled_Demand"]
            ),

            "Sustainable_Launches": (
                flows["Sustainable_Launches"]
            ),

            "EU_Launches": sum(

                agent.flows["Launches"]

                for agent in agents

                if agent.jurisdiction == "EU"

            ),

            "Annual_Mission_Losses": (
                flows["Mission_Losses"]
            ),

            "Annual_Retirements": flows["Retired"],

            "Annual_Service_Units": (
                flows["Service_Units"]
            ),

            "Annual_External_Funding": (
                flows["External_Funding"]
            ),

            "Cumulative_Managed_Mission_Losses": (
                self.cumulative["Mission_Losses"]
            ),

            "Cumulative_Managed_Retirements": (
                self.cumulative["Retired"]
            ),

            "Cumulative_Sustainable_Launches": (
                self.cumulative["Sustainable_Launches"]
            ),

            "Mean_Mission_Hazard": weighted_hazard,

            "Maximum_Shell_Hazard": float(
                self.opening_hazards.max()
            ),

            "Ownership_Error": float(
                np.abs(ownership_residual).max()
            ),

            "Max_Agent_Cash_Error": max(

                abs(agent.cash_error)

                for agent in agents

            ),

            "Max_Agent_Fleet_Error": max(

                abs(agent.fleet_error)

                for agent in agents

            ),

            "Solver_Evaluations": (

                self.interval_result[
                    "Solver_Evaluations"
                ]

                if self.interval_result is not None

                else 0

            )

        })

        for agent in agents:

            self.agent_records.append({

                "Governance_ID": self.governance_id,

                "Year": self.year,

                "Operator_ID": agent.operator_id,

                "Archetype_ID": agent.archetype_id,

                "Jurisdiction": agent.jurisdiction,

                "Configuration": (
                    agent.selected_configuration
                ),

                "Cash": agent.cash,

                "Active_Fleet": agent.active_fleet,

                "Financial_Distress": (
                    agent.financial_distress
                ),

                **agent.flows

            })

        for row in exposure.to_dict("records"):

            shell = row["Shell_Index"]

            self.shell_records.append({

                **row,

                "Governance_ID": self.governance_id,

                "Year": self.year,

                "Legacy_Active": (
                    self.physical.legacy[shell]
                ),

                "Managed_Active": (
                    ownership_population[shell]
                )

            })


    def step(self):

        if self.year >= self.horizon:

            raise RuntimeError(
                "Simulation horizon already reached."
            )

        self.year += 1

        # ----------------------------------------------------
        # 1. Staged Mesa economic decisions
        # ----------------------------------------------------

        self.agents.do("prepare_year")

        self.agents.do("plan_investment")

        self.agents.do("commit_investment")

        aggregate_launches = sum(

            (
                agent.launch_vector

                for agent in self.agents
            ),

            np.zeros(N_SHELLS, dtype=int)

        )

        self.physical.add_launches(
            aggregate_launches
        )

        opening_ownership = sum(

            (
                agent.active_by_shell

                for agent in self.agents
            ),

            np.zeros(N_SHELLS)

        )

        np.testing.assert_allclose(

            opening_ownership,

            self.physical.managed_population,

            rtol=1e-6,

            atol=1e-5

        )

        # ----------------------------------------------------
        # 2. Continuous physical environment
        # ----------------------------------------------------

        self.interval_result = self.physical.advance(
            duration=1.0
        )

        # ----------------------------------------------------
        # 3. Individual economic and fleet reconciliation
        # ----------------------------------------------------

        self.agents.do("reconcile_year")

        managed_losses = sum(

            agent.flows["Mission_Losses"]

            for agent in self.agents

        )

        np.testing.assert_allclose(

            managed_losses,

            self.interval_result["Managed_Losses"][
                "Total_Mission_Losses"
            ],

            rtol=1e-6,

            atol=1e-5

        )

        # Apply scheduled retirement collectively
        # by technology, after all operators reconcile.

        for configuration_id in self.configurations:

            successful = np.zeros(N_SHELLS)

            failed = np.zeros(N_SHELLS)

            for agent in self.agents:

                for record in agent.retirement_records:

                    if record[
                        "Configuration_ID"
                    ] != configuration_id:

                        continue

                    successful += record[
                        "Successful_Disposal_By_Shell"
                    ]

                    failed += record[
                        "Failed_Disposal_By_Shell"
                    ]

            if (successful + failed).sum() > 0:

                self.physical.apply_managed_retirement(

                    configuration_id,

                    successful,

                    failed

                )

        # ----------------------------------------------------
        # 4. Integrated accounting and verification
        # ----------------------------------------------------

        closing_ownership = sum(

            (
                agent.active_by_shell

                for agent in self.agents
            ),

            np.zeros(N_SHELLS)

        )

        np.testing.assert_allclose(

            closing_ownership,

            self.physical.managed_population,

            rtol=1e-6,

            atol=1e-5

        )

        for name in FLOW_FIELDS:

            self.cumulative[name] += sum(

                agent.flows[name]

                for agent in self.agents

            )

        fleet_balance = (

            self.cumulative["Launches"]

            - self.cumulative["Mission_Losses"]

            - self.cumulative["Retired"]

            - closing_ownership.sum()

        )

        if abs(fleet_balance) > 1e-4:

            raise RuntimeError(
                "Integrated managed fleet conservation failed."
            )

        if abs(

            self.physical.summary()["Accounting_Error"]

        ) > 1e-4:

            raise RuntimeError(
                "Integrated physical accounting failed."
            )

        self.collect()

        self.running = (
            self.year < self.horizon
        )


    def run(self):

        while self.running:

            self.step()

        return {

            "Model": pd.DataFrame(
                self.model_records
            ),

            "Agents": pd.DataFrame(
                self.agent_records
            ),

            "Shells": pd.DataFrame(
                self.shell_records
            )

        }
