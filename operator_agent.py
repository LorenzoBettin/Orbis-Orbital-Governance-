import numpy as np

from mesa import Agent

from .operator_decisions import select_operator_configuration
from .fleet_cohorts import FleetCohort, advance_cohort


ANNUAL_FLOW_FIELDS = (
    "External_Funding",
    "Launches",
    "Unfulfilled_Demand",
    "Launch_Resource_Cost",
    "Investment_Expenditure",
    "Deposit_Paid",
    "Mitigation_Subsidy",
    "Revenue",
    "Operating_Cost",
    "Disposal_Cost",
    "Deposit_Refund",
    "Orbital_Fee",
    "ADR_Levy",
    "Mission_Losses",
    "Retired",
    "Successful_Disposal",
    "Failed_Disposal"
)


class OperatorAgent(Agent):

    def __init__(self, model, specification):

        super().__init__(model)

        self.specification = specification

        self.operator_id = specification.operator_id
        self.archetype_id = specification.archetype_id
        self.jurisdiction = specification.jurisdiction

        self.economics = specification.economics

        self.cash = float(specification.initial_capital)

        self.cohorts = []

        self.selected_configuration = "No launch"

        self.planned_launches = 0

        self.planned_metrics = None

        self.policy = None

        self.baseline_hazard = 0.0

        self.flows = {
            field: 0.0
            for field in ANNUAL_FLOW_FIELDS
        }

        self.fleet_balance_error = 0.0
        self.cash_balance_error = 0.0

        self.opening_cash = self.cash
        self.opening_fleet = 0.0


    @property
    def active_fleet(self):

        return float(sum(
            cohort.active_count
            for cohort in self.cohorts
        ))


    @property
    def commercial(self):

        return self.economics.annual_revenue is not None


    @property
    def financial_distress(self):

        return self.cash < -1e-8


    def prepare_year(self):

        self.opening_cash = self.cash

        self.opening_fleet = self.active_fleet

        self.flows = {
            field: 0.0
            for field in ANNUAL_FLOW_FIELDS
        }

        funding = (
            self.specification.annual_external_funding
        )

        self.cash += funding

        self.flows["External_Funding"] = funding

        self.policy = self.model.policy_for(
            self.jurisdiction
        )

        self.baseline_hazard = (
            self.model.current_hazard
            * self.specification.vulnerability
        )


    def plan_investment(self):

        self.planned_launches = 0
        self.planned_metrics = None
        self.selected_configuration = "No launch"

        demand = self.specification.annual_demand

        available_cash = max(0.0, self.cash)

        decision = select_operator_configuration(
            self.economics,
            self.model.configurations,
            self.policy,
            self.baseline_hazard,
            mission_budget=self.specification.mission_budget,
            upfront_budget=available_cash,
            minimum_commercial_npv=self.specification.minimum_npv
        )

        if decision["Launch_Decision"]:

            metrics = decision["Selected_Metrics"]

            unit_cost = metrics["Upfront_Private_Cost"]

            affordable_count = (
                int(np.floor(
                    (available_cash + 1e-8) / unit_cost
                ))
                if unit_cost > 0
                else demand
            )

            self.planned_launches = min(
                demand,
                affordable_count
            )

            if self.planned_launches > 0:

                self.selected_configuration = (
                    decision["Selected_Configuration"]
                )

                self.planned_metrics = metrics

        self.flows["Unfulfilled_Demand"] = (
            demand - self.planned_launches
        )


    def commit_investment(self):

        count = self.planned_launches

        if count <= 0:
            return

        metrics = self.planned_metrics

        configuration = self.model.configurations[
            self.selected_configuration
        ]

        upfront_cost = (
            count * metrics["Upfront_Private_Cost"]
        )

        resource_cost = count * (
            metrics["Baseline_CAPEX"]
            + metrics["Additional_Investment"]
        )

        deposit = count * metrics["Deposit_Paid"]

        subsidy = count * metrics["Mitigation_Subsidy"]

        if upfront_cost > self.cash + 1e-7:
            raise RuntimeError("Investment exceeds available cash.")

        self.cash -= upfront_cost

        self.flows["Launches"] = float(count)

        self.flows["Launch_Resource_Cost"] = resource_cost

        self.flows["Investment_Expenditure"] = upfront_cost

        self.flows["Deposit_Paid"] = deposit

        self.flows["Mitigation_Subsidy"] = subsidy

        self.cohorts.append(
            FleetCohort(
                launch_year=self.model.year,
                configuration_id=self.selected_configuration,
                spacecraft=self.economics,
                configuration=configuration,
                active_count=float(count),
                deposit_per_spacecraft=metrics["Deposit_Paid"]
            )
        )


    def advance_fleet(self):

        surviving_cohorts = []

        for cohort in self.cohorts:

            outcome = advance_cohort(
                cohort,
                self.baseline_hazard
            )

            for field in (
                "Mission_Losses",
                "Retired",
                "Successful_Disposal",
                "Failed_Disposal",
                "Revenue",
                "Operating_Cost",
                "Disposal_Cost",
                "Deposit_Refund"
            ):

                self.flows[field] += outcome[field]

            # Current annual fees apply to all
            # surviving spacecraft, including those
            # that retire at the end of this interval.

            fee_base = outcome[
                "Survivors_Before_Retirement"
            ]

            self.flows["Orbital_Fee"] += (
                fee_base
                * self.policy.annual_orbital_fee
            )

            self.flows["ADR_Levy"] += (
                fee_base
                * self.policy.annual_adr_levy
            )

            if cohort.active_count > 0:

                surviving_cohorts.append(cohort)

        self.cohorts = surviving_cohorts

        self.cash += (
            self.flows["Revenue"]
            + self.flows["Deposit_Refund"]
            - self.flows["Operating_Cost"]
            - self.flows["Disposal_Cost"]
            - self.flows["Orbital_Fee"]
            - self.flows["ADR_Levy"]
        )

        self.fleet_balance_error = (
            self.opening_fleet
            + self.flows["Launches"]
            - self.flows["Mission_Losses"]
            - self.flows["Retired"]
            - self.active_fleet
        )

        expected_cash = (
            self.opening_cash
            + self.flows["External_Funding"]
            - self.flows["Investment_Expenditure"]
            + self.flows["Revenue"]
            + self.flows["Deposit_Refund"]
            - self.flows["Operating_Cost"]
            - self.flows["Disposal_Cost"]
            - self.flows["Orbital_Fee"]
            - self.flows["ADR_Levy"]
        )

        self.cash_balance_error = self.cash - expected_cash
