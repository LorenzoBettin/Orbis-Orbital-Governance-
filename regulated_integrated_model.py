"""
ORBIS — Integrated regulatory physical-economic simulation.

Extends the annual Mesa model with financial instruments,
budget-constrained subsidies, disposal completion refunds
and financed active debris removal.
"""

from dataclasses import replace

import numpy as np

from mesa import Model

from .configuration import N_SHELLS

from .economics import calculate_capex

from .economic_policy import evaluate_policy_economics

from .orbital_allocation import (
    validate_orbital_weights,
    validate_shell_hazards
)

from .integrated_model import (
    IntegratedOperator,
    IntegratedOrbisModel,
    FLOW_FIELDS
)

from .regulatory_finance import (
    IntegratedRegulatoryLedger
)

from .disposal_claims import DisposalClaimBook

from .regulated_physics import (
    RegulatedPhysicalEngine,
    funded_adr_capacity
)


REGULATED_AGENT_FIELDS = (

    "Deposit_Paid",
    "Deposit_Refund",
    "Deposit_Forfeiture",
    "Mitigation_Subsidy",
    "Orbital_Fee",
    "ADR_Levy",
    "Resource_Investment_Expenditure"

)


def discounted_disposal_completion(
    layout,
    discount_rate
):

    """
    Expected discount factor from disposal initiation
    to atmospheric removal, conditional on transport-only
    disposal completion.
    """

    if (
        not np.isfinite(discount_rate)
        or discount_rate < 0
    ):

        raise ValueError("Invalid discount rate.")

    if discount_rate == 0:

        return np.ones(
            layout.injection.shape[1]
        )

    continuous_discount = np.log1p(
        discount_rate
    )

    discounted_residence = np.linalg.solve(

        continuous_discount
        * np.eye(layout.n_compartments)

        - layout.transport,

        layout.injection

    )

    factors = layout.removal @ discounted_residence

    if np.any(
        (factors < -1e-8) | (factors > 1 + 1e-8)
    ):

        raise RuntimeError(
            "Invalid disposal discount factor."
        )

    return np.clip(factors, 0, 1)


def evaluate_regulated_spatial_configuration(

    spacecraft,
    configuration,
    policy,
    weights,
    shell_hazards,
    disposal_layout,
    completion_factors=None

):

    weights = validate_orbital_weights(weights)

    shell_hazards = validate_shell_hazards(
        shell_hazards
    )

    # No extra technological collision protection
    # until supported by the physical kernel.

    physical_configuration = replace(
        configuration,
        hazard_multiplier=1.0
    )

    if policy.disposal_deposit > 0:

        if completion_factors is None:

            completion_factors = (
                discounted_disposal_completion(

                    disposal_layout,

                    spacecraft.discount_rate

                )
            )

    else:

        completion_factors = np.ones(N_SHELLS)

    weighted_npv = 0.0
    weighted_cost = 0.0
    weighted_service = 0.0
    weighted_upfront = 0.0
    weighted_refund = 0.0

    eligible = True

    commercial = (
        spacecraft.annual_revenue is not None
    )

    for shell in np.flatnonzero(weights > 0):

        weight = weights[shell]

        metrics = evaluate_policy_economics(

            spacecraft,

            physical_configuration,

            policy,

            float(shell_hazards[shell])

        )

        old_refund = metrics["Deposit_Refund_PV"]

        # Phase 1 refunded at retirement.
        # Correct the valuation for disposal residence.

        new_refund = (

            old_refund

            * completion_factors[shell]

        )

        delay_cost = old_refund - new_refund

        weighted_upfront += (

            weight * metrics["Upfront_Private_Cost"]

        )

        weighted_cost += weight * (

            metrics["Private_Lifecycle_Cost"]

            + delay_cost

        )

        weighted_service += (

            weight * metrics["Discounted_Service_Years"]

        )

        weighted_refund += weight * new_refund

        if commercial:

            weighted_npv += weight * (

                metrics["Policy_Adjusted_NPV"]

                - delay_cost

            )

        eligible &= bool(metrics["Eligible"])

    return {

        "Eligible": eligible,

        "Upfront_Private_Cost": weighted_upfront,

        "Expected_NPV": (

            weighted_npv if commercial else np.nan

        ),

        "Expected_Private_Lifecycle_Cost": (
            weighted_cost
        ),

        "Expected_Discounted_Service_Years": (
            weighted_service
        ),

        "Expected_Deposit_Refund_PV": (
            weighted_refund
        ),

        "Cost_Effectiveness": (

            weighted_cost / weighted_service

            if weighted_service > 0 else np.inf

        )

    }


class RegulatedOperator(IntegratedOperator):

    def prepare_year(self):

        super().prepare_year()

        self.flows.update({

            key: 0.0

            for key in REGULATED_AGENT_FIELDS

        })

        # The nominal subsidy is reduced if the
        # opening public budget cannot support it.

        nominal_fraction = (
            self.policy.mitigation_subsidy_fraction
        )

        capex = calculate_capex(
            self.specification.economics
        )

        max_premium = max(

            configuration.capex_premium

            for configuration
            in self.model.configurations.values()

        )

        maximum_additional_investment = (

            self.demand * capex * max_premium

        )

        if maximum_additional_investment > 0:

            effective_fraction = min(

                nominal_fraction,

                self.model.subsidy_allowance
                / maximum_additional_investment

            )

        else:

            effective_fraction = 0.0

        self.policy = replace(

            self.policy,

            mitigation_subsidy_fraction=(
                effective_fraction
            )

        )

    def plan_investment(self):

        alternatives = []

        commercial = (

            self.specification.economics.annual_revenue

            is not None

        )

        for configuration_id, configuration in (

            self.model.configurations.items()

        ):

            metrics = (
                evaluate_regulated_spatial_configuration(

                    self.specification.economics,

                    configuration,

                    self.policy,

                    self.weights,

                    self.model.opening_hazards,

                    self.model.physical.disposal.layouts[
                        configuration_id
                    ],

                    completion_factors=(
                        self.model.completion_factor_cache[
                            (
                                self.operator_id,
                                configuration_id
                            )
                        ]
                    )

                )
            )

            upfront = metrics["Upfront_Private_Cost"]

            if not np.isfinite(upfront) or upfront <= 0:

                raise ValueError(
                    "Invalid regulated upfront cost."
                )

            affordable = upfront <= max(0.0, self.cash)

            if commercial:

                viable = (

                    np.isfinite(metrics["Expected_NPV"])

                    and metrics["Expected_NPV"]

                    > self.specification.minimum_npv

                )

            else:

                budget = self.specification.mission_budget

                viable = (

                    budget is not None

                    and np.isfinite(
                        metrics["Cost_Effectiveness"]
                    )

                    and metrics[
                        "Expected_Private_Lifecycle_Cost"
                    ] <= budget

                )

            metrics.update({

                "Configuration_ID": configuration_id,

                "Feasible": (

                    metrics["Eligible"]

                    and affordable

                    and viable

                )

            })

            alternatives.append(metrics)

        feasible = [

            item for item in alternatives

            if item["Feasible"]

        ]

        if not feasible or self.demand == 0:

            self.decision = {

                "Launches": 0,

                "Configuration_ID": None,

                "Selected_Metrics": None,

                "Alternatives": alternatives

            }

            return

        if commercial:

            selected = min(

                feasible,

                key=lambda item: (

                    -item["Expected_NPV"],

                    item["Upfront_Private_Cost"],

                    item["Configuration_ID"]

                )

            )

        else:

            selected = min(

                feasible,

                key=lambda item: (

                    item["Cost_Effectiveness"],

                    item["Upfront_Private_Cost"],

                    item["Configuration_ID"]

                )

            )

        quantity = min(

            self.demand,

            int(np.floor(

                max(0.0, self.cash)

                / selected["Upfront_Private_Cost"]

            ))

        )

        self.decision = {

            "Launches": quantity,

            "Configuration_ID": (
                selected["Configuration_ID"]
            ),

            "Selected_Metrics": selected,

            "Alternatives": alternatives

        }

    def commit_investment(self):

        # The inherited method pays net upfront cost
        # and creates the new spatial cohort.

        super().commit_investment()

        launches = self.flows["Launches"]

        if launches == 0:
            return

        cohort = self.cohorts[-1]

        cohort.deposit_per_spacecraft = (
            self.policy.disposal_deposit
        )

        capex = calculate_capex(
            self.specification.economics
        )

        additional_capex = (

            capex * cohort.configuration.capex_premium

        )

        resource_investment = (

            launches * (capex + additional_capex)

        )

        deposit = (

            launches * self.policy.disposal_deposit

        )

        subsidy = (

            launches

            * additional_capex

            * self.policy.mitigation_subsidy_fraction

        )

        np.testing.assert_allclose(

            self.flows["Investment_Expenditure"],

            resource_investment + deposit - subsidy,

            rtol=1e-10,

            atol=1e-4

        )

        self.model.ledger.receive_deposits(deposit)

        self.model.ledger.pay_subsidy(subsidy)

        self.flows["Deposit_Paid"] = deposit

        self.flows["Mitigation_Subsidy"] = subsidy

        self.flows["Resource_Investment_Expenditure"] = (
            resource_investment
        )

    def reconcile_year(self):

        opening_liability = sum(

            cohort.outstanding_deposit

            for cohort in self.cohorts

        )

        # Policies are fixed within each experiment.
        # This allows a common deposit amount per operator.

        if not all(

            np.isclose(

                cohort.deposit_per_spacecraft,

                self.policy.disposal_deposit

            )

            for cohort in self.cohorts

        ):

            raise RuntimeError(
                "Changing deposit rates require "
                "cohort-specific retirement claims."
            )

        super().reconcile_year()

        survivors = self.flows["Service_Units"]

        orbital_fee = (

            survivors * self.policy.annual_orbital_fee

        )

        adr_levy = (

            survivors * self.policy.annual_adr_levy

        )

        self.cash -= orbital_fee + adr_levy

        self.model.ledger.receive_fees(orbital_fee)

        self.model.ledger.receive_adr_levies(adr_levy)

        self.flows["Orbital_Fee"] = orbital_fee

        self.flows["ADR_Levy"] = adr_levy

        closing_liability = sum(

            cohort.outstanding_deposit

            for cohort in self.cohorts

        )

        transferred_claims = (

            self.flows["Successful_Disposal"]

            * self.policy.disposal_deposit

        )

        forfeiture = (

            opening_liability

            - closing_liability

            - transferred_claims

        )

        if forfeiture < -1e-3:

            raise RuntimeError(
                "Invalid active-fleet deposit accounting."
            )

        forfeiture = max(0.0, forfeiture)

        self.model.ledger.forfeit_deposits(
            forfeiture
        )

        self.flows["Deposit_Forfeiture"] = forfeiture


class RegulatedIntegratedOrbisModel(
    IntegratedOrbisModel
):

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

        initial_public_funding=0.0,

        adr_removal_cost=10_000_000,

        adr_technological_capacity=50,

        seed=1001,

        allocation_seed=2027

    ):

        # Initialise Mesa directly, then reuse the
        # verified annual sequence of IntegratedOrbisModel.

        Model.__init__(self, rng=seed)

        if (
            not np.isfinite(horizon)
            or horizon <= 0
            or int(horizon) != horizon
        ):

            raise ValueError("Invalid horizon.")

        if (
            not np.isfinite(market_scale)
            or market_scale < 0
            or not np.isfinite(initial_capital_multiplier)
            or initial_capital_multiplier <= 0
        ):

            raise ValueError("Invalid market parameters.")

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

        # Validate procurement parameters.

        funded_adr_capacity(

            0,

            adr_removal_cost,

            adr_technological_capacity

        )

        self.adr_removal_cost = float(
            adr_removal_cost
        )

        self.adr_technological_capacity = int(
            adr_technological_capacity
        )

        self.ledger = IntegratedRegulatoryLedger(
            initial_public_funding
        )

        self.physical = RegulatedPhysicalEngine(

            reference_stepper,

            self.configurations

        )

        self.physical.base.adr_capacity = 0.0

        self.claim_book = DisposalClaimBook(

            self.physical.disposal.layouts

        )

        self.funded_capacity = 0

        self.subsidy_allowance = 0.0

        self.model_records = []
        self.agent_records = []
        self.shell_records = []

        self.cumulative = {
            name: 0.0 for name in FLOW_FIELDS
        }

        self.interval_result = None

        specifications = list(specifications)

        if not specifications:

            raise ValueError("No operators supplied.")

        if len({

            specification.operator_id

            for specification in specifications

        }) != len(specifications):

            raise ValueError(
                "Duplicate operator identifiers."
            )

        self.completion_factor_cache = {}

        for specification in specifications:

            policy = self.policy_by_jurisdiction[
                specification.jurisdiction
            ]

            for configuration_id in self.configurations:

                cache_key = (

                    specification.operator_id,

                    configuration_id

                )

                self.completion_factor_cache[
                    cache_key
                ] = (

                    discounted_disposal_completion(

                        self.physical.disposal.layouts[
                            configuration_id
                        ],

                        specification.economics.discount_rate

                    )

                    if policy.disposal_deposit > 0

                    else np.ones(N_SHELLS)

                )

            agent = RegulatedOperator(

                self,

                specification,

                orbital_preferences[
                    specification.operator_id
                ]

            )

            agent.flows.update({

                key: 0.0

                for key in REGULATED_AGENT_FIELDS

            })

        self.running = True

        self.collect()

    def step(self):

        self.ledger.begin_year()

        # ADR uses opening earmarked funds.

        self.funded_capacity = funded_adr_capacity(

            max(0.0, self.ledger.adr_funds),

            self.adr_removal_cost,

            self.adr_technological_capacity

        )

        self.physical.base.adr_capacity = float(
            self.funded_capacity
        )

        # Equal ex-ante subsidy allowances prevent
        # arbitrary agent activation order from
        # determining access to public funding.

        eligible_operators = [

            agent

            for agent in self.agents

            if agent.demand > 0

            and self.policy_by_jurisdiction[
                agent.jurisdiction
            ].mitigation_subsidy_fraction > 0

        ]

        self.subsidy_allowance = (

            max(
                0.0,
                self.ledger.unencumbered_cash
            ) / len(eligible_operators)

            if eligible_operators else 0.0

        )

        # Reuse the complete annual physical-economic cycle.
        # Its final collection call dispatches to our
        # regulated collect() method.

        super().step()

    def collect(self):

        if self.year > 0:

            # First settle claims that existed during
            # the completed continuous physical interval.

            settlements = self.claim_book.advance(

                duration=1.0,

                disposal_sink_function=(
                    self.physical.disposal_sink_hazard
                )

            )

            for agent in self.agents:

                operator_id = agent.operator_id

                refund = settlements[
                    "Refunds"
                ].get(operator_id, 0.0)

                forfeiture = settlements[
                    "Forfeitures"
                ].get(operator_id, 0.0)

                self.ledger.settle_refunds(refund)

                self.ledger.forfeit_deposits(forfeiture)

                agent.cash += refund

                agent.flows["Deposit_Refund"] += refund

                agent.flows[
                    "Deposit_Forfeiture"
                ] += forfeiture

                # End-of-year retirement commitments
                # enter the claims book only after the
                # previous interval has been settled.

                for record in agent.retirement_records:

                    self.claim_book.inject(

                        operator_id,

                        record["Configuration_ID"],

                        record[
                            "Successful_Disposal_By_Shell"
                        ],

                        agent.policy.disposal_deposit

                    )

                expected_cash = (

                    agent.opening_cash

                    + agent.flows["External_Funding"]

                    - agent.flows["Investment_Expenditure"]

                    + agent.flows["Revenue"]

                    - agent.flows["Operating_Cost"]

                    - agent.flows["Disposal_Cost"]

                    - agent.flows["Orbital_Fee"]

                    - agent.flows["ADR_Levy"]

                    + agent.flows["Deposit_Refund"]

                )

                agent.cash_error = (

                    agent.cash - expected_cash

                )

                if abs(agent.cash_error) > 1e-4:

                    raise RuntimeError(
                        "Regulated operator cash "
                        "accounting failed."
                    )

            # Pay for actual expected physical removal.

            adr_expenditure = (

                self.interval_result["ADR_Removed"]

                * self.adr_removal_cost

            )

            self.ledger.pay_adr(adr_expenditure)

        active_liability = sum(

            cohort.outstanding_deposit

            for agent in self.agents

            for cohort in agent.cohorts

        )

        disposal_liability = (
            self.claim_book.outstanding_liability
        )

        liability_residual = (

            self.ledger.deposit_liability

            - active_liability

            - disposal_liability

        )

        np.testing.assert_allclose(

            self.ledger.deposit_liability,

            active_liability + disposal_liability,

            rtol=1e-9,

            atol=1e-3

        )

        ledger_summary = self.ledger.summary()

        # Collect the inherited model, agent and
        # orbital shell observations.

        super().collect()

        self.model_records[-1].update({

            **ledger_summary,

            "Active_Deposit_Liability": (
                active_liability
            ),

            "Disposal_Deposit_Liability": (
                disposal_liability
            ),

            "Deposit_Ownership_Error": (
                liability_residual
            ),

            "Funded_ADR_Capacity": (
                self.funded_capacity
            ),

            "Annual_ADR_Removed": (

                self.interval_result["ADR_Removed"]

                if self.interval_result is not None

                else 0.0

            )

        })
