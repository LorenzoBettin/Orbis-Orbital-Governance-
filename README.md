# ORBIS — Governing the Orbital Commons

**An integrated physical, economic and agent-based exploratory decision-support model for European orbital sustainability policy.**

[Portfolio case study](https://lorenzobettin.github.io/projects/orbis/)

## Research question

How can Europe improve the long-term sustainability of Low Earth Orbit without excessively compromising economic activity, operational services or European space industry participation?

## Overview

ORBIS couples a **reduced-order orbital population model** (12 LEO shells, 7 object classes) with an **agent-based economic model** (250 synthetic commercial/institutional operators), five regulatory instruments and **EMA Workbench** exploration under deep uncertainty.

The 25-year model is designed to investigate *conditional* differences between regulatory portfolios. It is not a forecast of individual collisions, the business performance of particular companies, or empirically validated European policy impacts.

## Architecture

- **Physics:** orbital populations, collisions and breakups, atmospheric drag, retirement and disposal, active debris removal (ADR).
- **Economics:** spacecraft manufacturing and launch CAPEX, operating expenses, revenues, discounted lifecycle values, and capital affordability.
- **Agents (Mesa):** heterogeneous commercial/institutional operators make investment, technology and deployment choices; spacecraft are represented in fleet cohorts.
- **Governance:** annual orbital fees, disposal deposits, technology subsidies, standards and ADR levies, subject to different international participation assumptions.
- **Exploration:** XLRM problem formulation; EMA Workbench; matched scenarios, sensitivity analyses, PRIM/CART, epsilon NSGA-II optimisation and pilot robustness assessment.

## Documented research checkpoints (December 2026 archive)

| Stage | Recorded evidence |
| --- | --- |
| Exploratory analysis | 100 futures × 8 policies = **800 simulations** |
| Scenario discovery | **22 qualified PRIM regions**, **22 qualified CART classifiers**, under the project's quality criteria |
| Optimisation | 25-year evolutionary pilot; **12 candidate policies** subsequently selected for robustness testing |
| Robustness pilot | **100 shared uncertain futures × 20 policies = 2,000 valid experiments** |
| All-future satisficing | **No evaluated policy** satisfied all five thresholds in all 100 sampled futures |
| Highest satisficing frequency | **27% for P4** in this particular pilot and threshold set |

**Important:** these are recorded numerical/simulation results, not external real-world forecasts or scientifically validated recommendations. The source synthesis explicitly records `Scientific_Execution_Authorised = false` and `Empirical_Validation = false`. Some uncertainty mechanisms still require direct downstream verification. Its simulation frequencies are not probabilities of future real-world policy success.

## Research structure

```text
src/orbis/        Main Python model modules
notebooks/        Exploratory analyses and model-development notebooks
config/           Reference settings and exploratory control configuration
requirements.txt  Unpinned indicative dependencies
```

The public source release deliberately excludes original downloaded catalogue data, processed/interim data, large experiment results, local Git history and saved notebook outputs. The original source archive contains historical development notebooks and generated results; this curated distribution is an educational/research code snapshot, **not a reproducible research release**.

## Data, provenance and rights

The original research archive's input inventory identifies **GCAT** orbital catalogues and **CelesTrak** active-object and satellite-catalogue products. These files are **not redistributed** in this public-source package. Users should obtain current/compatible inputs from the official providers and verify the provider's redistribution rules.

The model also contains synthetic agents and exploratory parameters; these must not be confused with observed commercial company data or empirically estimated probabilities.

The **Python code is shared for inspection**. No permissive open-source license is claimed for any upstream data or third-party assets. Dependencies retain their original licenses. Before running or reusing the research, check relevant package licenses and source provenance.

## Running and reproducibility

This snapshot is meant for **code review and methodology inspection**. It is not turnkey. Many notebooks refer to datasets or model-generated intermediate files that are excluded from this public copy, and reproducing full campaigns requires further configuration and computational resources.

Some notebook cells may create files and overwrite analysis outputs when executed. Review code before running, preferably in an isolated Python environment. The requirements file is a starting point, not a fully locked/validated environment specification.

## Technical and scientific limitations

- Aggregate population dynamics cannot predict individual object trajectories or collisions.
- Operators and market economics are synthetic/assumption-driven.
- Full empirical calibration and validation have not been established.
- The pilot uses fixed decision/allocation seeds and a sampled, bounded uncertainty space.
- Evolutionary optimised policies are approximate and are not demonstrated globally optimal.
- Several mechanism activations and their downstream effects remain under verification.
- Financial feasibility refers to the specified terminal regulatory cash constraint and does not guarantee cash-flow sustainability throughout the horizon.

**ORBIS is independent, exploratory decision-support research, not a regulatory recommendation or an authoritative forecast of orbital conditions.**
