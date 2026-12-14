from pathlib import Path

import numpy as np
import pandas as pd

from mesa import Model
from mesa.datacollection import DataCollector

from .economic_inputs import load_economic_inputs
from .agent_inputs import load_operator_population
from .operator_agent import OperatorAgent, ANNUAL_FLOW_FIELDS
from .governance import RegulatoryLedger


PROJECT_ROOT = Path(__file__).resolve().parents[2]

AGENT_DATA_DIR = (
    PROJECT_ROOT / "data" / "processed" / "agents"
)


class OrbisAgentModel(Model):

    def __init__(
        self,
        governance_id="G0",
        horizon=25,
        hazard_path=0.001,
        population=None,
        economic_inputs=None,
        seed=1001
    ):

        super().__init__(rng=seed)

        if (
            not isinstance(horizon, (int, np.integer))
            or horizon <= 0
        ):
            raise ValueError("Horizon must be a positive integer.")

        self.horizon = int(horizon)

        self.year = 0

        self.governance_id = governance_id

        self.current_hazard = 0.0

        values = np.asarray(hazard_path, dtype=float)

        if values.ndim == 0:

            values = np.full(
                self.horizon,
                float(values)
            )

        if values.shape != (self.horizon,):
            raise ValueError("Hazard path must match horizon.")

        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError("Invalid hazard path.")

        self.hazard_path = values.copy()

        self.inputs = (
            load_economic_inputs()
            if economic_inputs is None
            else economic_inputs
        )

        self.configurations = self.inputs["configurations"]

        self.policies = self.inputs["policies"]

        registry = pd.read_csv(
            AGENT_DATA_DIR / "governance_registry.csv"
        )

        if not registry["Governance_ID"].is_unique:
            raise ValueError("Duplicate governance identifiers.")

        regime = registry.set_index(
            "Governance_ID"
        ).loc[governance_id]

        self.jurisdiction_policies = {
            "EU": self.policies[regime["EU_Policy"]],
            "Non-EU": self.policies[regime["Non_EU_Policy"]]
        }

        specifications = (
            load_operator_population(
                economic_inputs=self.inputs
            )
            if population is None
            else list(population)
        )

        if not specifications:
            raise ValueError("Empty operator population.")

        if len({
            spec.operator_id
            for spec in specifications
        }) != len(specifications):
            raise ValueError("Duplicate operator identifiers.")

        for specification in specifications:

            OperatorAgent(self, specification)

        self.ledger = RegulatoryLedger()

        self.annual_flows = {
            field: 0.0
            for field in ANNUAL_FLOW_FIELDS
        }

        self.cumulative_launches = 0.0
        self.cumulative_mission_losses = 0.0
        self.cumulative_retirements = 0.0
        self.cumulative_successful_disposal = 0.0
        self.cumulative_failed_disposal = 0.0

        self.fleet_balance_error = 0.0

        self.max_agent_cash_error = 0.0

        self.datacollector = DataCollector(
            model_reporters={
                "Year": "year",
                "Hazard": "current_hazard",
                "Active_Fleet": lambda m: sum(
                    a.active_fleet for a in m.agents
                ),
                "Total_Cash": lambda m: sum(
                    a.cash for a in m.agents
                ),
                "Annual_Launches": lambda m:
                    m.annual_flows["Launches"],
                "Unfulfilled_Demand": lambda m:
                    m.annual_flows["Unfulfilled_Demand"],
                "Annual_Mission_Losses": lambda m:
                    m.annual_flows["Mission_Losses"],
                "Annual_Retirements": lambda m:
                    m.annual_flows["Retired"],
                "Cumulative_Launches": "cumulative_launches",
                "Cumulative_Mission_Losses":
                    "cumulative_mission_losses",
                "Cumulative_Retirements":
                    "cumulative_retirements",
                "Cumulative_Successful_Disposal":
                    "cumulative_successful_disposal",
                "Cumulative_Failed_Disposal":
                    "cumulative_failed_disposal",
                "Distressed_Operators": lambda m: sum(
                    a.financial_distress for a in m.agents
                ),
                "Regulatory_Cash": lambda m:
                    m.ledger.cash_balance,
                "Deposit_Liability": lambda m:
                    m.ledger.outstanding_deposit_liability,
                "ADR_Funds": lambda m:
                    m.ledger.unspent_adr_funds,
                "Unencumbered_Regulatory_Balance": lambda m:
                    m.ledger.unencumbered_balance,
                "Fleet_Balance_Error": "fleet_balance_error",
                "Max_Agent_Cash_Error": "max_agent_cash_error",
                "Regulatory_Balance_Error": lambda m:
                    m.ledger.cash_balance_error
            },
            agent_reporters={
                "Operator_ID": "operator_id",
                "Archetype_ID": "archetype_id",
                "Jurisdiction": "jurisdiction",
                "Cash": "cash",
                "Active_Fleet": "active_fleet",
                "Financial_Distress": "financial_distress",
                "Configuration": "selected_configuration",
                **{
                    field: (
                        lambda agent, key=field:
                            agent.flows[key]
                    )
                    for field in ANNUAL_FLOW_FIELDS
                }
            }
        )

        self.datacollector.collect(self)


    def policy_for(self, jurisdiction):

        return self.jurisdiction_policies[jurisdiction]


    def step(self):

        if self.year >= self.horizon:
            raise RuntimeError("Simulation horizon reached.")

        self.current_hazard = float(
            self.hazard_path[self.year]
        )

        self.year += 1

        self.agents.do("prepare_year")

        self.agents.do("plan_investment")

        self.agents.do("commit_investment")

        self.agents.do("advance_fleet")

        self.annual_flows = {
            field: float(sum(
                agent.flows[field]
                for agent in self.agents
            ))
            for field in ANNUAL_FLOW_FIELDS
        }

        self.ledger.update(self.agents)

        self.cumulative_launches += (
            self.annual_flows["Launches"]
        )

        self.cumulative_mission_losses += (
            self.annual_flows["Mission_Losses"]
        )

        self.cumulative_retirements += (
            self.annual_flows["Retired"]
        )

        self.cumulative_successful_disposal += (
            self.annual_flows["Successful_Disposal"]
        )

        self.cumulative_failed_disposal += (
            self.annual_flows["Failed_Disposal"]
        )

        active = sum(
            agent.active_fleet
            for agent in self.agents
        )

        self.fleet_balance_error = (
            self.cumulative_launches
            - self.cumulative_mission_losses
            - self.cumulative_retirements
            - active
        )

        self.max_agent_cash_error = max(
            abs(agent.cash_balance_error)
            for agent in self.agents
        )

        if abs(self.fleet_balance_error) > 1e-6:
            raise RuntimeError("Fleet conservation failed.")

        if self.max_agent_cash_error > 1e-4:
            raise RuntimeError("Operator cash conservation failed.")

        if self.year == self.horizon:

            self.running = False

        self.datacollector.collect(self)


    def run(self):

        while self.year < self.horizon:

            self.step()

        model_results = (
            self.datacollector
            .get_model_vars_dataframe()
            .reset_index(drop=True)
        )

        agent_results = (
            self.datacollector
            .get_agent_vars_dataframe()
            .reset_index()
        )

        return {
            "Model": model_results,
            "Agents": agent_results
        }
