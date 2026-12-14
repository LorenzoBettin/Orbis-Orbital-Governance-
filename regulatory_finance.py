"""
ORBIS — Integrated regulatory financial accounting.

Separates cash, refundable deposit liabilities,
earmarked ADR funds and unencumbered public resources.
"""

from dataclasses import dataclass, field

import numpy as np


REGULATORY_FLOW_FIELDS = (

    "Orbital_Fees",
    "ADR_Levies",
    "Deposits",
    "Refunds",
    "Forfeitures",
    "Subsidies",
    "ADR_Expenditure"

)


def validate_amount(amount):

    amount = float(amount)

    if not np.isfinite(amount) or amount < 0:
        raise ValueError("Invalid financial amount.")

    return amount


@dataclass
class IntegratedRegulatoryLedger:

    initial_public_funding: float = 0.0

    cash: float = field(init=False)

    deposit_liability: float = 0.0

    adr_funds: float = 0.0

    annual: dict = field(init=False)

    cumulative: dict = field(init=False)

    def __post_init__(self):

        self.initial_public_funding = validate_amount(
            self.initial_public_funding
        )

        self.cash = self.initial_public_funding

        self.annual = {
            key: 0.0 for key in REGULATORY_FLOW_FIELDS
        }

        self.cumulative = self.annual.copy()

    @property
    def unencumbered_cash(self):

        return (
            self.cash
            - self.deposit_liability
            - self.adr_funds
        )

    def begin_year(self):

        self.annual = {
            key: 0.0 for key in REGULATORY_FLOW_FIELDS
        }

    def _record(self, name, amount):

        self.annual[name] += amount
        self.cumulative[name] += amount

    def receive_fees(self, amount):

        amount = validate_amount(amount)

        self.cash += amount
        self._record("Orbital_Fees", amount)

    def receive_adr_levies(self, amount):

        amount = validate_amount(amount)

        self.cash += amount
        self.adr_funds += amount

        self._record("ADR_Levies", amount)

    def receive_deposits(self, amount):

        amount = validate_amount(amount)

        self.cash += amount
        self.deposit_liability += amount

        self._record("Deposits", amount)

    def settle_refunds(self, amount):

        amount = validate_amount(amount)

        if amount > self.deposit_liability + 1e-4:
            raise RuntimeError(
                "Refund exceeds outstanding liability."
            )

        self.cash -= amount
        self.deposit_liability -= amount

        self._record("Refunds", amount)

    def forfeit_deposits(self, amount):

        amount = validate_amount(amount)

        if amount > self.deposit_liability + 1e-4:
            raise RuntimeError(
                "Forfeiture exceeds outstanding liability."
            )

        # The authority already holds the deposit.
        # Forfeiture releases its refund obligation.
        # No new cash is received.

        self.deposit_liability -= amount

        self._record("Forfeitures", amount)

    def pay_subsidy(self, amount):

        amount = validate_amount(amount)

        if amount > self.unencumbered_cash + 1e-4:
            raise RuntimeError(
                "Insufficient unencumbered subsidy funds."
            )

        self.cash -= amount

        self._record("Subsidies", amount)

    def pay_adr(self, amount):

        amount = validate_amount(amount)

        if amount > self.adr_funds + 1e-4:
            raise RuntimeError(
                "ADR expenditure exceeds earmarked funds."
            )

        self.cash -= amount
        self.adr_funds -= amount

        self._record("ADR_Expenditure", amount)

    def verify(self, tolerance=1e-3):

        c = self.cumulative

        expected_cash = (

            self.initial_public_funding

            + c["Orbital_Fees"]
            + c["ADR_Levies"]
            + c["Deposits"]

            - c["Refunds"]
            - c["Subsidies"]
            - c["ADR_Expenditure"]

        )

        expected_liability = (

            c["Deposits"]
            - c["Refunds"]
            - c["Forfeitures"]

        )

        expected_adr = (

            c["ADR_Levies"]
            - c["ADR_Expenditure"]

        )

        errors = {

            "Cash_Error": (
                self.cash - expected_cash
            ),

            "Liability_Error": (
                self.deposit_liability
                - expected_liability
            ),

            "ADR_Error": (
                self.adr_funds - expected_adr
            )

        }

        # Relative scaling accommodates large public
        # financial balances without relaxing the logic
        # of the accounting identities.

        scale = max(
            1.0,
            abs(expected_cash),
            abs(expected_liability),
            abs(expected_adr)
        )

        allowed_error = tolerance + 1e-12 * scale

        if max(map(abs, errors.values())) > allowed_error:
            raise RuntimeError(
                "Regulatory accounting identity failed."
            )

        if min(

            self.cash,
            self.deposit_liability,
            self.adr_funds,
            self.unencumbered_cash

        ) < -allowed_error:

            raise RuntimeError(
                "Regulatory financial constraint violated."
            )

        return errors

    def summary(self):

        errors = self.verify()

        return {

            "Regulatory_Cash": self.cash,

            "Deposit_Liability": (
                self.deposit_liability
            ),

            "ADR_Funds": self.adr_funds,

            "Unencumbered_Public_Cash": (
                self.unencumbered_cash
            ),

            **{
                f"Annual_{key}": value
                for key, value in self.annual.items()
            },

            **{
                f"Cumulative_{key}": value
                for key, value in self.cumulative.items()
            },

            **{
                f"Regulatory_{key}": value
                for key, value in errors.items()
            }

        }
