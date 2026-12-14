from dataclasses import dataclass

import numpy as np


@dataclass
class RegulatoryLedger:

    cash_balance: float = 0.0

    outstanding_deposit_liability: float = 0.0

    cumulative_orbital_fees: float = 0.0

    cumulative_adr_levies: float = 0.0

    cumulative_deposits: float = 0.0

    cumulative_refunds: float = 0.0

    cumulative_subsidies: float = 0.0

    cumulative_adr_expenditure: float = 0.0

    cash_balance_error: float = 0.0


    @property
    def unspent_adr_funds(self):

        return (
            self.cumulative_adr_levies
            - self.cumulative_adr_expenditure
        )


    @property
    def unencumbered_balance(self):

        return (
            self.cash_balance
            - self.outstanding_deposit_liability
            - self.unspent_adr_funds
        )


    def update(self, operators):

        operators = list(operators)

        orbital_fees = sum(
            agent.flows["Orbital_Fee"]
            for agent in operators
        )

        adr_levies = sum(
            agent.flows["ADR_Levy"]
            for agent in operators
        )

        deposits = sum(
            agent.flows["Deposit_Paid"]
            for agent in operators
        )

        refunds = sum(
            agent.flows["Deposit_Refund"]
            for agent in operators
        )

        subsidies = sum(
            agent.flows["Mitigation_Subsidy"]
            for agent in operators
        )

        self.cumulative_orbital_fees += orbital_fees
        self.cumulative_adr_levies += adr_levies
        self.cumulative_deposits += deposits
        self.cumulative_refunds += refunds
        self.cumulative_subsidies += subsidies

        self.cash_balance += (
            orbital_fees
            + adr_levies
            + deposits
            - refunds
            - subsidies
        )

        self.outstanding_deposit_liability = sum(
            cohort.active_count * cohort.deposit_per_spacecraft
            for agent in operators
            for cohort in agent.cohorts
        )

        expected_balance = (
            self.cumulative_orbital_fees
            + self.cumulative_adr_levies
            + self.cumulative_deposits
            - self.cumulative_refunds
            - self.cumulative_subsidies
            - self.cumulative_adr_expenditure
        )

        self.cash_balance_error = (
            self.cash_balance - expected_balance
        )

        if self.outstanding_deposit_liability < -1e-8:
            raise RuntimeError("Negative deposit liability.")

        if not np.isfinite(self.cash_balance):
            raise RuntimeError("Invalid regulatory balance.")
