# Release Notes

## Introduction

This document contains the release notes of HARK. HARK aims to produce an open source repository of highly modular, easily interoperable code for solving, simulating, and estimating dynamic economic models with heterogeneous agents.

For more information on HARK, see [our Github organization](https://github.com/econ-ark).

## Changes

### 0.18.0 (dev)

Release Date: TBD

#### Before release

Work through this list when preparing the release, then delete it. `pyproject.toml`'s `[tool.setuptools_scm]` section points here: the release's version is the name of its git tag.

- [ ] **sympy ([#1850](https://github.com/econ-ark/HARK/issues/1850)).** The released `requirements/base.txt` must list `sympy`, as `main`'s has since 01d0fce. After publishing, check that `pip install econ-ark` and then `import HARK` work in a clean environment on Python 3.12 or later.
- [ ] **conda-forge.** Add `sympy` to the run requirements in the recipe of [conda-forge/econ-ark-feedstock](https://github.com/conda-forge/econ-ark-feedstock), and make its `python_min` match `requires-python`. Add `setuptools-scm` to its host requirements: without it the package builds as version 0.0.0.
- [ ] **Installation guide.** Once the fix is on PyPI, remove the sympy notes from `docs/guides/installation.md`, and make its "Python versions 3.10 and up" match `requires-python`.
- [ ] **The next cycle.** After the release, tag the first commit on `main` after it with the next release's `.dev0` version (after 0.18.0, `0.19.0.dev0`), so that `main` builds toward it.

#### Release Notes

(None yet)

#### Major Changes

- Raises the minimum supported Python to 3.12 and adds 3.14, following [SPEC 0](https://scientific-python.org/specs/spec-0000/), which drops a Python version three years after release. Python 3.11 left that window in October 2025, and numpy and scipy both already require 3.12 or newer, so installing HARK on 3.10 or 3.11 resolved a dependency stack from two years ago rather than the one HARK is developed against. The CI matrix now sweeps 3.12, 3.13 and 3.14 on Linux and covers 3.13 on macOS and Windows.
- **Breaking (Jacobian tools with a trend):** the agent's `PermGroFacAgg` is the switch between two economies, and the sequence space Jacobian tools now follow it instead of guessing. With `PermGroFacAgg == 1` every cohort is born at the same level and the economy's size is stationary (timeless questions); with any other value each newborn cohort is born that factor richer, so every level grows with calendar time and depends on the date a simulation starts (secular questions), and the age composition of the aggregate differs: about ten percent of the cumulative consumption response on a ten-year truncation of `init_lifecycle`, whose calibration carries a 1.6 percent yearly trend. `make_basic_SSJ` and `calc_impulse_response_manually` refuse to describe an economy the agent does not simulate: `newborn_growth` must imply `PermGroFacAgg`, an agent with a trend must be told which economy is meant (`newborn_growth=agent.PermGroFacAgg`, or set `PermGroFacAgg = 1.0` first), and `norm='PermShk'` without a trend factor, which treats the deterministic growth as a trend that newborns inherit, is refused unless that is the agent's choice (use `norm='G'`). The life-cycle helper applies the newborn trend on its unweighted trend path as a discount by age. A population-style run of the model-file simulator (`symulate` with the dead replaced by newborns) refuses an agent with a trend rather than silently simulating the stationary economy; cohort-style runs place no later cohorts and proceed. The simulator's blocks expose the mass behind each arrival state (`surviving_mass`, `outcome_mass`), read by the replacement of decedents and the life-cycle Jacobians instead of the layout of the `dead` matrix and the row sums of the first outcome array. The discussion is in the module docstring of `HARK.SSJutils`, "Two economies: stationary and secular". Follow-up to [#1822](https://github.com/econ-ark/HARK/pull/1822). [#1842](https://github.com/econ-ark/HARK/pull/1842)
- **Breaking:** `ConsAggIndMarkovModel` is rewritten: `AggIndMrkvConsumerType(MarkovConsumerType)` replaces the former `AggIndMarkovConsumerType(AgentType)` (hierarchical macro+micro Markov states via `shocks["Mrkv"]`, overridable `get_macro_markov_states`/`get_micro_markov_states`, pure-`MarkovConsumerType` fallback when the hierarchical counts are unset). The old name is **removed, not aliased** - the old class's contract (`MrkvCombined`, `AgentType` base) differed enough that a silent alias would mislead; imports fail loudly instead. `KrusellSmithType` reparents onto the new class (with a no-op `sim_death` preserving its no-mortality RNG stream); its default simulation path is unchanged, evidenced by the untouched seeded KS test suite. [#1798](https://github.com/econ-ark/HARK/pull/1798)
- **Changes solutions (Krusell-Smith only):** `KrusellSmithEconomy.solve()` re-solved the agents on every loop with their first beliefs, because `KrusellSmithType`'s solver reads the transition arrays built from `AFunc`, which were never rebuilt when the economy handed the agents a new `AFunc`. `KrusellSmithType.pre_solve` now rebuilds them. With the beliefs taking effect, the default `DampingFac` of 0.1 made the updates alternate between two saving rules without converging, so the default is now 0.7, the weight on the previous rule, and `KrusellSmithEconomy` stops after 50 loops (`max_loops`; at the defaults it converges in 18) instead of `Market`'s 1000. With the default parameters the solution changes: mean capital is 11.62 instead of 6.68, and the saving rules fit the simulated history with an R² of 0.999998 or more in each state. The fault dates from 0.16.0. The verbose output of `KrusellSmithEconomy.calc_AFunc` prints plain numbers. [#1928](https://github.com/econ-ark/HARK/issues/1928)
- **Changes solutions (Krusell-Smith only):** `KrusellSmithType`'s default asset grid has 128 points up to 100, where it had 32 up to 50. At 32 points the simulated wealth distribution was too equal, with a Gini coefficient of about 0.22 where Krusell and Smith (1998) report 0.25; at 128 points it is about 0.24, and finer grids change it little. The top, 100, covers the richest agent's holding on the finer grid: about 43 in a typical period of the simulated history, and at most about 54. The saving rules barely move: with the default parameters, the intercepts are -0.1272 and -0.1285 and the slopes 1.0229 and 1.0233. [#1930](https://github.com/econ-ark/HARK/pull/1930)
- **Changes solutions:** where an artificial borrowing constraint binds, `IndShockConsumerType`'s solver and its fast solver start the end-of-period asset grid at that constraint, with the constraint as a gridpoint, instead of at the natural borrowing limit. No gridpoints are spent where the solution never uses the unconstrained consumption function, and the kink where the constraint stops binding is a node. Results of every model whose artificial constraint binds change slightly, the default consumer's included. [#1871](https://github.com/econ-ark/HARK/issues/1871)
- `ConsumerSolution` records the kink of the consumption function where an artificial borrowing constraint binds: `mNrmKink` (market resources at the kink, below which the consumer ends the period at the constraint), `cNrmKink` (consumption there) and `MPCaboveKink` (the MPC just above it; below it the MPC is one). `IndShockConsumerType`'s solver and its fast solver fill them in, NaN where the natural constraint binds; with the asset grid starting at the constraint, the kink is the endogenous gridpoint of end-of-period assets at the constraint, which `find_kink` checks. Other solvers' solutions, `PortfolioSolution`'s included, mark the kink NaN too, so `np.isnan()` answers for every solver. [#1875](https://github.com/econ-ark/HARK/pull/1875)
- **Breaking (Krusell-Smith only):** the aggregate Markov state key on `KrusellSmithType` and `KrusellSmithEconomy` is renamed `"Mrkv"` → `"MrkvAgg"` (`shock_vars_`, `shocks`, `sow_vars`, `track_vars`, `sow_init`, and `economy.history`). This frees the `"Mrkv"` name for the *idiosyncratic* Markov state in the hierarchical-Markov refactor and removes the collision between agent-level and aggregate-level state keys. `AggShockMarkovConsumerType` and the Cobb-Douglas Markov economies are unchanged. Migration: replace `history["Mrkv"]`/`shocks["Mrkv"]` with `"MrkvAgg"` in KS-based code. [#1797](https://github.com/econ-ark/HARK/pull/1797)
- `Lognormal` is now `LogNormal`, and `MeanOneLogNormal` is now `LogNormalMeanOne`. The old names still work: each is the class under its new name, with a `DeprecationWarning` where it is looked up in `HARK.distributions` or `HARK.distributions.continuous` (an import, an attribute access, or the loading of an object pickled under it), and objects pickled under the old names load as objects of the new classes at every pickle protocol. A star import of `HARK.distributions` no longer binds the old names. The YAML tags `!Lognormal` and `!MeanOneLogNormal` are now `!LogNormal` and `!LogNormalMeanOne`, and the old tags still work, with a warning at the line that loads the YAML.
- Adds `PointMassAtInfimum` to `HARK.distributions`: a law that takes a base law's infimum with a given probability and is otherwise the base law's draws, scaled so that the mean stays one. Adds the option `PermShkMinPrb` to `construct_lognormal_income_process_unemployment` and `BufferStockIncShkDstn`, which puts that probability on the permanent shock's infimum, so that its lowest value has positive probability at every number of atoms. It defaults to `None`, no point mass, which leaves every income distribution as it was.
- **Changes solutions where the shock laws are bounded below:** `KinkedRconsumerType` computes its natural borrowing constraint from the shock laws' infima where they are bounded below away from zero, as `IndShockConsumerType` does, at its borrowing rate `Rboro`, the infima's limit imposed as an artificial constraint is where it is above the atoms'. With the lognormals truncated at three standard deviations and `BoroCnstArt=None`, KinkedR's default, its constraint is −0.4851, where the atoms gave −0.7548. `calc_bounding_values` takes the worst income event from the infima where the solver does, so that its `MPCmax` is the solution's at every number of atoms: 1 with those laws, where at 7, 70 and 700 permanent shocks it gave 0.9252, 0.9763 and 0.9925, and with a point mass of `PermShkMinPrb` at the permanent shock's infimum, 1 − (`UnempPrb` `PermShkMinPrb`)^(1/ρ) times the return patience factor at `Rboro`. HARK's default laws are unbounded below, so KinkedR's default solution and bounding values do not change.
- **Changes solutions where the shock laws are bounded below:** The natural borrowing constraint belongs to the model, not to the method that solves it. Where the true laws of the income shocks are bounded below away from zero, as bounds given to the income constructor make them, `IndShockConsumerType` now computes it from the laws' infima, recorded in each income distribution's `limit["infimum"]`, instead of from the lowest discretized atoms. Each infimum is treated as a realization of infinitesimal but positive probability: positive, so that the consumer must be able to repay there; infinitesimal, so that it carries no weight in any expectation. Every discretization of the same laws then has the same constraint, while the atoms' limit moved with the number of atoms and allowed borrowing that a draw from the true distributions could not repay. With the lognormals truncated at three standard deviations and `BoroCnstArt=None`, the constraint is −0.7709 at 7 or 11 atoms, where the atoms gave −1.504 and −1.329. Where a recorded infimum is zero, as for HARK's default lognormals, which are unbounded below, the infima's constraint would allow no borrowing at all where the atoms allow some, so the atoms' limit stands, as before (`laws_bounded_below`, `calc_boro_const_nat_from_infima`): HARK's default solutions do not change. Where it applies, the constraint is imposed as an artificial one is: the atoms' limit still anchors the unconstrained consumption function, where the constraint is above the atoms' limit the asset grid starts at it and the solution records its kink, and `MPCmax` is 1 at the constraint, in the solution and in `bilt`. A discrete law records its lowest atom as its infimum, so for it the constraint is the atoms' limit, and a distribution with no recorded bounds records its atoms'. A lognormal with `sigma=0` now records its point as both bounds, instead of 0 and infinity, so retirement's permanent shock has infimum 1. The fast solver (`IndShockConsumerTypeFast`) imposes the same constraint, so the two solvers solve one model. `IndShockLabeledType` and the other models' solvers still use the atoms. [#1862](https://github.com/econ-ark/HARK/pull/1862)
- **Changes solutions where the shock laws are bounded below:** `MarkovConsumerType`, `PrefShockConsumerType` and `KinkyPrefConsumerType` now take the natural borrowing constraint from the shock laws' infima where they are bounded below away from zero, as `IndShockConsumerType` does (`calc_boro_const_nat_from_infima`), instead of from the lowest discretized atoms, which move with the number of atoms. In each Markov state it is the highest of the limits that the states reachable next period imply, and in `KinkyPrefConsumerType` it is computed at the borrowing rate. Where it is above the atoms' limit, it is imposed as an artificial constraint is, with `MPCmax` 1 there. With the lognormals truncated at three standard deviations and `BoroCnstArt=None`, the constraint is −0.7709 in `PrefShockConsumerType`, where the atoms gave −1.504; −0.4851 in `KinkyPrefConsumerType`, where they gave −0.7548; and −0.7191 in each state of `MarkovConsumerType`'s default, where they gave −1.341. Where a recorded infimum is zero, as for HARK's default lognormals, the atoms' limit stands, so HARK's default solutions do not change. [#1914](https://github.com/econ-ark/HARK/pull/1914)
- **Changes behavior:** `IndShockConsumerType`'s and `KinkedRconsumerType`'s solvers halt, with an error that explains why, where the natural borrowing limit can bind and unemployment is not the lowest income: where the transitory shock has an unemployment event and no artificial constraint is at or above the natural limit from the shock laws' infima, the employed transitory shock's infimum, by its true law, must be strictly above `IncUnemp` (`check_employed_floor`). HARK's defaults pass. A model with unemployment, no such artificial constraint and a transitory law unbounded below now halts until its law is bounded. `BufferStockConsumerType` already requires this of its laws; the bounds its income distribution records for a discrete law are now that law's atoms', as the class reads them.
- **Changes behavior:** the solvers of `IndShockConsumerType`, `KinkedRconsumerType`, `PrefShockConsumerType`, `KinkyPrefConsumerType`, `MarkovConsumerType` (in every next state) and `PortfolioConsumerType` halt, with an error that explains why, where the natural borrowing limit can bind and unemployment is not the lowest income: where the transitory shock has an unemployment event and no artificial constraint is at or above the natural limit from the shock laws' infima, the employed transitory shock's infimum, by its true law, must be strictly above `IncUnemp` (`check_employed_floor`). This makes the problem the one "Theoretical Foundations of Buffer Stock Saving" states, continuous shocks with a positive infimum and a point mass below it, so that the paper's theorems apply to it. The check reads the unemployment event from the income distribution's record however many components it has (`unemployment_record`). HARK's defaults pass. Calibrations that solve in HARK 0.17 now halt where no artificial constraint is at or above the natural limit: with the default `IncUnemp` of 0.3, a `TranShkStd` above about 0.38, whose employed floor is below the benefit; an `IncUnemp` of 0.8; a transitory law unbounded below. They halt until the transitory law's floor is above the benefit. The portfolio consumer's constraint at zero exempts it. `BufferStockConsumerType` already requires this of its laws; the bounds its income distribution records for a discrete law are now that law's atoms', as the class reads them.
- **Changes behavior:** the solvers of `IndShockConsumerType` (and its fast version), `KinkedRconsumerType`, `PrefShockConsumerType`, `KinkyPrefConsumerType`, `MarkovConsumerType` (in every next state) and `PortfolioConsumerType` halt, with an error that explains why, where the natural borrowing limit can bind and unemployment is not the lowest income: where the transitory shock has an unemployment event and no artificial constraint is at or above the natural limit from the shock laws' infima, the employed transitory shock's infimum, by its true law, must be strictly above `IncUnemp` (`check_employed_floor`). This makes the problem the one "Theoretical Foundations of Buffer Stock Saving" states, continuous shocks with a positive infimum and a point mass below it, so that the paper's theorems apply to it. The check reads the unemployment event from the income distribution's record however many components it has (`unemployment_record`). HARK's defaults pass. Calibrations that solve in HARK 0.17 now halt where no artificial constraint is at or above the natural limit: with the default `IncUnemp` of 0.3, a `TranShkStd` above about 0.38, whose employed floor is below the benefit; an `IncUnemp` of 0.8; a transitory law unbounded below. They halt until the transitory law's floor is above the benefit. The portfolio consumer's constraint at zero exempts it. `BufferStockConsumerType` already requires this of its laws; the bounds its income distribution records for a discrete law are now that law's atoms', as the class reads them.
- **Changes solutions where the shock laws are bounded below:** `KinkedRconsumerType` computes its natural borrowing constraint from the shock laws' infima where they are bounded below away from zero, as `IndShockConsumerType` does, at its borrowing rate `Rboro`, the infima's limit imposed as an artificial constraint is where it is above the atoms'. With the lognormals truncated at three standard deviations and `BoroCnstArt=None`, KinkedR's default, its constraint is −0.4851, where the atoms gave −0.7548.
- **Changes solutions where the shock laws are bounded below:** The natural borrowing constraint belongs to the model, not to the method that solves it. Where the true laws of the income shocks are bounded below away from zero, as bounds given to the income constructor make them, `IndShockConsumerType` now computes it from the laws' infima, recorded in each income distribution's `limit["infimum"]`, instead of from the lowest discretized atoms. Each infimum is treated as a realization of infinitesimal but positive probability: positive, so that the consumer must be able to repay there; infinitesimal, so that it carries no weight in any expectation. Every discretization of the same laws then has the same constraint, while the atoms' limit moved with the number of atoms and allowed borrowing that a draw from the true distributions could not repay. With the lognormals truncated at three standard deviations and `BoroCnstArt=None`, the constraint is −0.7709 at 7 or 11 atoms, where the atoms gave −1.504 and −1.329. Where a recorded infimum is zero, as for a lognormal unbounded below, the infima's constraint would allow no borrowing at all where the atoms allow some, so the atoms' limit stands, as before (`laws_bounded_below`, `calc_boro_const_nat_from_infima`). Where it applies, the constraint is imposed as an artificial one is: the atoms' limit still anchors the unconstrained consumption function, where the constraint is above the atoms' limit the asset grid starts at it and the solution records its kink, and `MPCmax` is 1 at the constraint, in the solution and in `bilt`. A discrete law records its lowest atom as its infimum, so for it the constraint is the atoms' limit, and a distribution with no recorded bounds records its atoms'. A lognormal with `sigma=0` now records its point as both bounds, instead of 0 and infinity, so retirement's permanent shock has infimum 1. The fast solver (`IndShockConsumerTypeFast`) imposes the same constraint, so the two solvers solve one model. `IndShockLabeledType` and the other models' solvers still use the atoms. [#1862](https://github.com/econ-ark/HARK/pull/1862)
- **Changes solutions where the shock laws are bounded below:** `MarkovConsumerType`, `PrefShockConsumerType` and `KinkyPrefConsumerType` now take the natural borrowing constraint from the shock laws' infima where they are bounded below away from zero, as `IndShockConsumerType` does (`calc_boro_const_nat_from_infima`), instead of from the lowest discretized atoms, which move with the number of atoms. In each Markov state it is the highest of the limits that the states reachable next period imply, and in `KinkyPrefConsumerType` it is computed at the borrowing rate. Where it is above the atoms' limit, it is imposed as an artificial constraint is, with `MPCmax` 1 there. With the lognormals truncated at three standard deviations and `BoroCnstArt=None`, the constraint is −0.7709 in `PrefShockConsumerType`, where the atoms gave −1.504; −0.4851 in `KinkyPrefConsumerType`, where they gave −0.7548; and −0.7191 in each state of `MarkovConsumerType`'s default, where they gave −1.341. Where a recorded infimum is zero, as for a lognormal unbounded below, the atoms' limit stands. [#1914](https://github.com/econ-ark/HARK/pull/1914)
- Fixes `MarkovConsumerType`'s limiting human wealth `hNrm`, which left out the `MPCmin**(-CRRA)` weight on each future state, as used in the `MPCmin` recursion. The weights matter where both `MPCmin` and the term they average, `(PermGroFac / Rfree) * (expected income + hNrm)`, differ across the states reachable next: where `Rfree` differs across states, or where `LivPrb` does together with `PermGroFac` or expected income. There `hNrm` was wrong, and with it the limiting lines of `cFunc` and `vFunc` above the grid; in the two states of the new test, `hNrm` was 36 and 41 percent too low. Because expectations reach above the grid, the solution moves inside it too. In the new test's model on the default grid (`aXtraMax = 20`), consumption in the first state, against a grid that reaches a million, goes from 0.06 percent too low to 0.30 percent too high at m = 5, and from 1.19 percent too low to 5.32 percent too high at m = 100. The consumption function approaches its limiting line slowly, while the extrapolation from a grid that ends near 20 reaches the line much sooner, and the old intercept, being too low, offset that. Solving a model whose `Rfree` differs much across states takes a grid that reaches well above the default. [#1853](https://github.com/econ-ark/HARK/pull/1853)
- Adds `ConsBufferStockModel`, whose `BufferStockConsumerType` is the model of "Theoretical Foundations of Buffer Stock Saving" as the paper states it. The probability of the zero-income event is its own parameter; the permanent and transitory shocks are laws with mean one on bounded intervals inside the positive reals; parameters outside the paper's model are refused, each violation named. The paper's conditions are computed from the true laws and reported with what its theorems conclude; the target and the pseudo-target are found by a bracketed search where the theorems guarantee them. With positive income in the zero-income event the verdicts rest on the paper's appendix, [Positive Minimum Income](https://llorracc.github.io/BufferStockTheory/#sec-apndxpositiveminimumincome); `paper_url` gives the place of any label the class cites in the paper's web edition. In the infinite horizon `check_conditions` also runs `IndShockConsumerType`'s own condition check on the agent and returns its conditions, factors and report with the paper's, in the record's `indshock`; in a finite horizon it tests and reports nothing. With positive income in the zero-income event the class by default builds a permanent shock whose lowest value has positive probability, the truncated lognormal with a point mass at its infimum (`PointMassAtInfimum`), so that the lowest value, its probability and the borrowing limit are the same at every number of points; `PermShkMinPrb=0` gives the lognormal itself, with which the borrowing limit can be reached and the MPC at the bottom is one. The consumer may borrow up to minimum human wealth, and the target and the pseudo-target can be negative. Every stable point found is listed. The natural borrowing constraint is the true laws', and in the infinite horizon the recursions for human wealth and the limiting MPCs start at their limits, so the consumption function above the grid converges with it. An artificial borrowing constraint at or below zero is accepted. Where it cannot bind, the model is the paper's. Where it binds, which needs the worst income to be positive (no zero-income event, the paper's "liquidity constrained problem", or positive income in the event), the report claims only what is established there, for the constraint at zero: under perfect foresight, a limiting solution under the RIC (the paper's proposition) or, where the RIC fails, under the PFFVAC, as `calc_perf_foresight_conditions` reports it; and under uncertainty its appendix's results for the liquidity constrained consumer and for a consumer who may not borrow while income in the event is positive. It takes its income shocks from `IndShockConsumerType`'s income constructor, asking for the paper's truncated lognormals by name, and builds no law of its own; it reuses `IndShockConsumerType`'s solver. A shock whose law is bounded below but not above, such as the lognormal truncated below only, is admitted; since every result of the paper assumes bounded shocks, the record then reports them as not established, with that reason.
- **Changes solutions:** HARK's default income shocks are bounded. `IndShockConsumerType`'s income constructor, `construct_lognormal_income_process_unemployment`, now gives the permanent shock and the transitory shock's lognormal part the mean-one lognormal truncated at three standard deviations of the log (`LogNormalTruncatedMeanOne`), where they were unbounded lognormals, and its discretization records the truncation points as the law's infimum and supremum. A bound left `None` takes the default for its tails, `SHOCK_BOUND_DEFAULT` (±3 for `"truncated"`, the default; -3 for `"jumpless"`, which has no upper bound); `-np.inf` or `np.inf` is no bound, which gives the unbounded laws back. `PermShkStd` and `TranShkStd` stay the standard deviations of the logs, after the truncation. Every model built on that constructor gets the bounded laws, so every default solution and simulation moves a little: the default consumer's atoms by at most 8.1e-4 relative. With the default laws bounded below, the natural borrowing constraint comes from their infima (`calc_boro_const_nat_from_infima`): with `BoroCnstArt=None` it is −0.7709 at 7 or 11 atoms, where the atoms gave −1.504 and −1.329, and `KinkedRconsumerType`'s, at its borrowing rate, −0.4851, where the atoms gave −0.7548. The labeled models' example gives `IndShockLabeledType`, whose solver uses the atoms, that constraint as an artificial one where it compares the two. The Markov income constructor, `construct_markov_lognormal_income_process_unemployment`, and the HANK one, `construct_HANK_lognormal_income_process_unemployment`, take the same bounds with the same defaults, so `MarkovConsumerType`'s and `AggShockMarkovConsumerType`'s states and `NewKeynesianConsumerType` get them too. Solutions move toward more saving: `from_sd_log` raises the underlying normal's sigma so that `PermShkStd` and `TranShkStd` stay the standard deviations of the logs, and that widens the seven-atom discretization (at the defaults the standard deviation of log ψ's atoms goes from 0.09667 to 0.09698, and the lowest atom from 0.85043 to 0.85021).
- future item
- future item
- future item
- `MarkovConsumerType`'s solver is now exact at its gridpoints, so a Markov model reproduces `IndShockConsumerType` when the two state the same problem. Five changes. It computed each next state's expected (marginal) value on that state's own asset grid and interpolated it onto the current state's grid, extrapolating linearly beyond the ends; it now evaluates the expectation at the current state's gridpoints. It started the unconstrained consumption function at the binding borrowing constraint rather than the natural one, so when an artificial constraint bound, the function's first two points were out of order. Its lower envelope returned the unconstrained function's value below `mNrmMin`, where the consumption function is undefined; it now returns NaN there, as `IndShockConsumerType`'s does. It now builds the value function as `IndShockConsumerType` does, with its limiting linear function, which had been suppressed in 2024 because of a jump; no jump appears with exact expectations in the cases tested. And each state's end-of-period asset grid starts at its own binding artificial constraint, with the constraint as a gridpoint, as `IndShockConsumerType`'s does with [#1875](https://github.com/econ-ark/HARK/pull/1875). Solutions change whenever the states' natural borrowing constraints differ, an artificial constraint binds, or the value function is computed: on the defaults, the value at m = 5 in the first state moves from -18.15152 to -18.14245 (-18.14258 on a 1,600-point grid). Unemployment stated as a Markov state that is entered with the same probability from either state now reproduces `IndShockConsumerType`'s consumption and value functions to rounding error (tested). `Compare_TBS_and_Markov` now compares the two models only up to `mUpperBnd`, where both are solved. The solution records each state's kink where the artificial constraint binds there, in arrays `mNrmKink`, `cNrmKink` and `MPCaboveKink` (NaN in a state where the natural constraint binds), as `ConsumerSolution` does for `IndShockConsumerType`. [#1858](https://github.com/econ-ark/HARK/pull/1858)
- **Changes solutions where the value function is solved:** `ConsumerSolution.distance_criteria` now names `vFunc` as well as `vPfunc`, so an infinite-horizon solve with `vFuncBool=True` stops only once the value function has converged too. It stopped on `vPfunc` alone, and one more cycle could still move `vFunc`: on the `IndShockConsumerType` defaults, by 9.0e-4 at m = 1. That solve now takes 159 cycles instead of 112, and one more cycle moves `vFunc(1)` by 5.0e-5. Without a value function `vFunc` is a `NullFunc`, at distance zero from another, so those solves are unchanged. `IndShockConsumerTypeFast` likewise compares `vNvrs` when it solves the value function; it measures it on its own grid, so at the default tolerance it may stop a few cycles apart from `IndShockConsumerType` (the tests that compare the two now solve to 1e-8). The expected value functions in the tests of `PrefShockConsumerType`, `KinkyPrefConsumerType`, `WealthUtilityConsumerType` and `KinkedRconsumerType` move toward their converged values, by up to 0.09. [#1931](https://github.com/econ-ark/HARK/pull/1931)

#### Minor Changes

- `KrusellSmithEconomy.calc_AFunc_accuracy()` measures how well the aggregate saving rule describes the simulated history, by two tests, both by default: the R² and the standard error of the regression, by aggregate state, which Krusell and Smith (1998) report (in HARK's form of the rule and in theirs, log K' on log K, whose coefficients can be set beside the paper's); and the dynamic test of Den Haan (2010), the more demanding, which iterates the rule on its own predictions with only the aggregate states as input, and warns where `solve()` stopped before the rule converged. `KrusellSmithEconomy.calc_wealth_distribution()` gives the shares of wealth held by the richest 1, 5, 10, 20 and 30 percent and the poorest 20 percent, the Gini coefficient and the richest holding, averaged over cross-sections of the simulated history. `HARK.utilities.get_gini()` computes the Gini coefficient of (weighted) data. No result changes. [#1930](https://github.com/econ-ark/HARK/pull/1930)
- Fixes `KrusellSmithTestCase` in HARK's tests, which passed `discard_periods=100`, a keyword `KrusellSmithEconomy` does not read: the regressions its tests pin kept the default burn-in of 1000 of the 1100 periods simulated, and fitted 100. It now passes `T_discard=100`, and the pinned slopes move with it. No result changes. [#1935](https://github.com/econ-ark/HARK/pull/1935)
- `Market.solve` records how it stopped: the distance between its last two dynamic rules in `dynamics_distance` (NaN after a single loop) and the number of loops in `completed_loops`. It warns when it stops with that distance not below `tolerance`: at `max_loops`, or on a NaN distance, which ends the loop as if it had converged. It used to stop silently in both cases. [#1929](https://github.com/econ-ark/HARK/pull/1929)
- Fixes `scaled_law`, `step_values`, `law_end`, and `end_probability` treating a `Bernoulli` law as continuous: they tested for a discrete law by type (`DiscreteDistribution`), while `expected_continuous` reads any law with `atoms` and `pmv` as discrete. `expected_continuous(dstns=scaled_law(Bernoulli(0.3), 2.0))` gave 0.615 where the mean is 0.6, and `step_values(Bernoulli(0.3))` raised a `TypeError`. One test for a discrete law and one for a mixture now serve all of these functions. [#1916](https://github.com/econ-ark/HARK/pull/1916)
- Fixes `KinkedRconsumerType.calc_bounding_values` reporting `MPCmax = 1` whenever `BoroCnstArt` is `None`: it read a missing artificial constraint as `+inf`, so the natural constraint always counted as overridden. It now reads it as `-inf`, the way `IndShockConsumerType` does, so it gives the solver's limiting MPC (0.925 with the default parameters). [#1917](https://github.com/econ-ark/HARK/pull/1917)
- HARK's version now comes from git, through `setuptools_scm`. A release's version is its tag, and every commit after a tag has a development version of its own, so pip can tell an install from `main` apart from the release before it and replaces the release. The scheme is `setuptools_scm`'s default: `main` starts each cycle with a tag such as `0.18.0.dev0`, after which its commits build as `0.18.0.dev1+g...`, `0.18.0.dev2+g...` and so on, however HARK is installed; commits after a release tag such as `0.17.2`, as on a maintenance branch, build as `0.17.3.devN+g...`. Only release tags such as `0.17.2`, and those `.dev0` tags, count. `HARK.__version__` is the version of the tree imported, or `0+unknown` for a tree never built or installed. Every workflow fetches the full history, so the tags are there; a new workflow builds wheels at test tags and one commit after them and checks their versions; and the release workflow stops if the version built is not the release's tag. [#1890](https://github.com/econ-ark/HARK/pull/1890)
- Fixes `NewKeynesianConsumerType`'s transition matrices under the neutral measure (`neutral_measure=True`) where no one dies (`LivPrb = 1`). No one is then born, so permanent income growth is a trend that the whole population shares, and survivors carry all of the mass whatever `PermGroFacAgg`, as in the model-file simulator's transition matrices. With growth above `PermGroFacAgg` (1 by default), `calc_transition_matrix` raised "LivPrb * PermGroFac / PermGroFacAgg exceeds one"; with growth below it, newborns took the mass that survivors left, though no one had died. Where mortality is above zero and growth outpaces it, the error now says what to do: lower the growth, raise mortality, or set `PermGroFacAgg` to the growth that newborns inherit. `define_distribution_grid` builds no grid of permanent income under the neutral measure, which uses none, so it no longer divides by zero there at `LivPrb = 1`; without the neutral measure, `LivPrb = 1` now raises a `ValueError` that asks for `dist_pGrid`, where it divided by zero. A survival probability within 1e-12 of one counts as no deaths throughout, where the grid and the neutral measure tested it differently. `calc_ergodic_dist` warns when the top gridpoint of market resources holds more than 0.1 percent of the mass: mass above the grid stays there, and where no one dies nothing trims the top of the distribution. [#1911](https://github.com/econ-ark/HARK/pull/1911)
- Fixes the direct stationary solve (`stationary_method="anderson"`) where the limit of minimum market resources is below zero, with an artificial borrowing constraint below zero or with `BoroCnstArt=None` and positive income in unemployment: it stopped with "returned non-finite values at sweep 1". Its first pass took the terminal solution, defined only above zero, as next period's; it now takes the terminal rule moved to the limit, consumption zero at each state's limit of `mNrmMin` with slope one. `IndShockConsumerType`'s and `MarkovConsumerType`'s direct solves reach the fixed point of backward induction there; where they already did, their solutions move only by rounding. [#1899](https://github.com/econ-ark/HARK/pull/1899)
- Fixes `ValueFuncCRRA.distance`, which returned 1000 for every pair of value functions: its `distance_criteria` named an attribute `func` that the class never sets, so the lookup raised and `MetricObject.distance` returned its fallback. It now compares `vFuncNvrs` and `CRRA`. No solution compared value functions, so no result changes. [#1895](https://github.com/econ-ark/HARK/pull/1895)
- HARK's tests draw with matplotlib's non-interactive Agg backend (`tests/conftest.py`), so none needs a display or Tk. GitHub's Windows runners sometimes fail to load Tk, which failed tests that only make figures. [#1891](https://github.com/econ-ark/HARK/pull/1891)
- `TractableConsumerType` computes the slope and curvature of the MPC at target, `MMPCtarg` and `MMMPCtarg`, from their exact solutions. Each solves an equation that is linear in it, which `scipy.optimize.newton` had been solving numerically; the values are the same to rounding. It also warns when its stable arm stops short of `mLowerBnd` or `mUpperBnd`, as it can when the growth patience factor is close to one: between the arm's last point and that bound the consumption function is then interpolated or extrapolated, not solved. [#1892](https://github.com/econ-ark/HARK/pull/1892)
- `TractableConsumerType` computes the MPC at target and the MPC as market resources go to zero in closed form. The search used before for the MPC at target, started at 0, could converge to the negative root of the quadratic it solves: with `Rfree=1.07`, `DiscFac=1/1.10`, `UnempPrb=0.005`, `PermGroFac=1.0` and `CRRA=2.0` it gave an MPC of -0.0955, and the consumption function passed through 1.521 at target market resources, where target consumption is 1.358. The search for the MPC at zero, on `[PFMPC, 0.99]`, raised a `ValueError` when that MPC exceeds 0.99: with `UnempPrb=0.0005`, `DiscFac=1/1.10`, `Rfree=1.03`, `PermGroFac=1.0` and `CRRA=1.0` it is 0.995. [#1888](https://github.com/econ-ark/HARK/pull/1888)
- **Changes the condition report:** `IndShockConsumerType.check_conditions` takes the probability of the worst income event, `WorstPrb`, from the shocks' distributions, as BufferStockTheory's appendix [Positive Minimum Income](https://llorracc.github.io/BufferStockTheory/#sec-apndxpositiveminimumincome) defines it, not from the discretization's lowest atoms (kept as `WorstPrbAtoms`). Where the worst income is positive and the distributions put no mass at their infima, as HARK's default lognormals do, `WorstPrb` is zero and `MPCmax` is one; with zero income in unemployment nothing changes. The natural limit that `MPCmax` compares with `BoroCnstArt` comes from the distributions too, so `bilt["MPCmax"]` has one source. The solution's `MPCmax` agrees with it wherever the solver takes its natural limit from the distributions; over atoms with a distribution unbounded below, where the solver takes the limit from the lowest atom, the solution's is the atoms' value (with `BoroCnstArt=None` and HARK's defaults, 0.91923 against the report's 1). The conditions are tested and reported only in the infinite horizon: a finite-horizon model gets no conditions and no report. The WRIC's message gives the condition as ℘^(1/ρ) Þ/R < 1.
- `KS-HARK-presentation.ipynb` ends with a Takeaways section: what the sequence-space method answers (the first-order response of aggregates to aggregate shocks, for any model written as blocks) and what it gives up (nonlinearity in the aggregates: large shocks, the effects of aggregate uncertainty itself, regime changes, for which the state-space `KrusellSmithType` remains the tool), and its speed on the notebook's own timings against HARK's classic Krusell-Smith example, with the model-difference caveat. `SSJ_explanation.ipynb` says the same under its advantages and links the classic example. Carries the two editorial points of [#1505](https://github.com/econ-ark/HARK/pull/1505) that main did not already have. [#1844](https://github.com/econ-ark/HARK/pull/1844)
- New example notebook `examples/SequenceSpaceJacobians/TM_or_MC_which_to_use_when.ipynb`: when to push the distribution forward by transition matrices and when by Monte Carlo. Transition matrices for anything that is a property of the distribution (steady-state moments, estimation by matching moments, aggregate responses and Jacobians): deterministic, smooth in the parameters, fast. Monte Carlo for anything that depends on individual histories (realized paths, the distribution of gains across households, statistics that condition on a household's own experience), with common random numbers. Four short demonstrations on the default consumer, including an estimation objective that is smooth by one method and jagged with spurious local minima by the other, and a welfare-by-wealth-quintile calculation that only paired Monte Carlo histories can produce; the practice of HAFiscal (Carroll, Crawley, Frankovic and Tretvoll, 2026) as the worked case. Companion to `Transition_Matrix_Example.ipynb`, which covers the mechanics. Supersedes the example-notebook part of [#1750](https://github.com/econ-ark/HARK/pull/1750). [#1843](https://github.com/econ-ark/HARK/pull/1843)
- `CubicHermiteInterp` keeps `_eval_helper` and `_der_helper`, with their signatures, as the methods every evaluation goes through, so a subclass that changes the extrapolation overrides those two, as the power-law tail classes of [#1818](https://github.com/econ-ark/HARK/pull/1818) do; their bodies are the shared `_fill_outbounds`, so no value changes. Two more tests: `cubic_interp_fast` matches `CubicInterp` at the knots, and a state recorded by the earlier `_linear_segments` mechanism still loads. Two changes of [#1848](https://github.com/econ-ark/HARK/pull/1848) that its entry does not mention: at interior knots `cubic_interp_fast` now evaluates the segment to the right, as `CubicInterp` does, which moves its values within rounding, and it accepts integer limits; and a pickled `CubicHermiteInterp` restores a segment patched by `set_linear_segment` from its `coeffs` table instead of recording the segment and replaying the call, and pickles carrying the old record still load. [#1872](https://github.com/econ-ark/HARK/pull/1872)
- Fixes the upper extrapolation of `CubicInterp`, `CubicHermiteInterp` and `numba_tools.cubic_interp_fast` toward a supplied limiting line `b + m*x`. Above the grid all three use `b + m*x - gap*exp(k*(x - x_top))` with `gap = b + m*x_top - y_top`, which passes through the top gridpoint for any `k`. With `k = (m - dydx_top)/gap` it also matches the top slope. That curve decays toward the line only when the gap and `m - dydx_top` have opposite signs, so `k < 0`. The old rule took that `k` whenever `m - dydx_top` was nonpositive, which gives `k > 0` when the gap is negative, so the extrapolation diverged exponentially from the line. When `m - dydx_top` was positive it dropped the gap, so the function jumped at the top gridpoint, even where a decay existed. The decay is now used exactly when `k < 0`; otherwise the function follows the limiting line shifted to pass through the top gridpoint, with its slope jumping from `dydx_top` to `m`. The segment lookup, the segment cubics and their evaluation, and the extrapolation rule live in plain functions in `HARK.interpolation`, which `HARK.numba_tools` compiles with `njit`. `CubicInterp` and `cubic_interp_fast` share one definition of each, and `CubicHermiteInterp` shares the extrapolation. The extrapolations skip the exponential when `k = 0` and the linear term when its slope is zero, so `f(inf)` and, with lower extrapolation, `f(-inf)` take their limits instead of NaN. `cubic_interp_fast` no longer returns NaN at the bottom gridpoint without lower extrapolation (#1060 had fixed this only in `CubicInterp`). `CubicInterp` evaluates its top gridpoint on the last cubic segment, as `CubicHermiteInterp` does, and accepts column-vector grids with `lower_extrap=True`, which raised before. Passing only one of `intercept_limit` and `slope_limit` to `CubicInterp` or `CubicHermiteInterp` raises a `ValueError` naming both. The generic 1D interpolator tests run on `CubicInterp` again, after a duplicated test class name had replaced them with a second run on `CubicHermiteInterp`. [#1848](https://github.com/econ-ark/HARK/pull/1848)
- Adds `LogNormalTruncated` and `LogNormalTruncatedMeanOne` to `HARK.distributions`: a lognormal truncated in the log, X = exp(mu + sigma Z) with Z a standard normal conditioned on `bot` <= Z <= `top`, in standard deviations of that normal. The bounds default to -3 and 3, and `None` is no bound on that side, so with both `None` it is `LogNormal`. The distribution has closed-form pdf, cdf, quantiles and real raw and partial moments; its `infimum` and `supremum` are the truncation points. `LogNormalTruncatedMeanOne` sets mu so that the mean is one after the truncation, and `LogNormalTruncatedMeanOne.from_sd_log` takes the standard deviation of ln X after the truncation, scaling sigma by `1 / sqrt(truncated_normal_variance(bot, top))` (1.013604 at three either side). Its equiprobable discretization has an exact mean and records the same bounds at every number of atoms. `sigma = 0` gives the single point. Their earlier names, `TruncatedLognormal`, `TruncatedLogNormal` and `MeanOneTruncatedLogNormal`, still work, with a `DeprecationWarning`. No existing distribution or default changes. [#1863](https://github.com/econ-ark/HARK/pull/1863)
- Adds `LogNormalTruncatedJumpless` and `LogNormalTruncatedJumplessMeanOne` to `HARK.distributions`: a lognormal truncated below whose density has no jump at the truncation. With the bound at `bot`, in standard deviations of the underlying normal from its mean (-3 by default; a bound at or above the mean, or a finite upper bound, is refused), the density of the log is the normal density less its reflection in the bound, divided by the probability that leaves. The reflection equals the density at the bound, so the density is zero there, where a truncated lognormal's jumps to a positive value, and rises linearly from it. Above the bound the reflection dies off (half a standard deviation above a bound of -3 it is 5% of the density), so the law is otherwise the lognormal's own, with the lognormal's upper tail and no upper bound. What the reflection takes out is the lognormal's tail below the bound, folded over the bound, so the law leaves out twice that tail's probability (0.27% at -3). The density, the CDF, the survival function and the raw moments are in closed form through the normal distribution function, and quantiles are found by Newton's method inside a bracket, with an error where a quantile is not found. It shares one base class with `LogNormalTruncated`, which takes the law of the log: `LogNormalTruncated`'s values are those it gave before, to rounding, and its draws are the same. `LogNormalTruncatedJumplessMeanOne` sets mu so that the mean is one, and `LogNormalTruncatedJumplessMeanOne.from_sd_log` takes the standard deviation of ln X, scaling sigma by the factor that keeps it (1.011253 at -3). Its equiprobable discretization has an exact mean and records the bound as its infimum. `sigma = 0` gives the point exp(mu).
- `LogNormalTruncatedJumpless` and `LogNormalTruncatedJumplessMeanOne` take an upper bound, `top`, as well, and their density is then zero at both bounds. On [bot, top] the distribution of the underlying normal's coordinate is the standard normal density less its reflections in both bounds, each reflection reflected again in the other bound (the method of images): a single reflection in the upper bound would break the zero at the lower one, which the reflections of the reflections restore. It is the distribution at time one of a Brownian motion started at zero, given that it has touched neither bound; the distribution with a lower bound only is the same with one bound, and is this distribution's limit as `top` grows. Its CDF, survival function, moments, and the expectation of any power of X over any interval are in closed form, as sums over the images, of which all but the first reflection in each bound are below rounding at bounds of three standard deviations; its quantile function is found as the one-sided distribution's is. With `top=None`, the default, the distribution is as before. Bounds that leave the distribution too little mass to be computed accurately, below 1e-6 (bounds narrower than about ±0.3 standard deviations, or one very close to the mean), are refused with an error that says why; with sigma zero, where the distribution is a point, bounds on the wrong side of the mean are refused as they are otherwise. The `"jumpless"` tails of the income shocks (`PermShk_tails`, `TranShk_tails`) take an upper bound too (`PermShk_sup`, `TranShk_sup`), where a finite one was refused; with none given they have none, as before. [#1915](https://github.com/econ-ark/HARK/pull/1915)
- Adds `calc_BegOfPrd_continuous()` to `ConsIndShockModel`: for one next-period state, the expectations over the income shocks that a one-period solver needs, the counterparts of `expected()` over `calc_vp_next`, `calc_vpp_next` and `calc_v_next`, taken against the shocks' continuous laws by `expected_continuous()` instead of summed over atoms. Next period's marginal values come from one evaluation of its consumption function and slope. The integrals are cut where the integrand is not smooth: at the unit steps of the laws' coordinates; the transitory integral where next period's cash-on-hand reaches its kink; and the permanent integral where that point reaches the transitory law's unit steps within three of its center, its ends, or the unemployment point. The knots of next period's consumption function are not cut at: cutting there too moves the solved consumption function and its MPC by small fractions of the grid's own error. `split_at_knots=True` cuts there as well, which multiplies the points each asset's integrand is evaluated at by about the number of knots its landing points cross; the solver does not use it. Each piece takes 4 Gauss-Legendre nodes by default, which reach about 1e-8 where the integrand is smooth on each piece. `get_income_shock_laws()` reads the laws from the `limit` that IndShock's income constructor records, and `get_mNrm_kinks()` a solution's kink, from its `mNrmKinks` or by bisection, none where the natural constraint binds. The laws can be of any family with a quantile function, CDF and density. Where landing points come close to next period's minimum cash-on-hand, as near the natural constraint, both integrals are graded toward the near-pole at the corner of the shocks' support inside the same pieces, cut in the logarithm of the distance to it: in a law's coordinate where its end is finite there, and otherwise in its values.
- Adds `CubicHermiteInterp.set_power_segment()`: it replaces the cubic on one segment by a function whose slope leaves the left knot's like a power of the distance from that knot, f'(x) = s0 - (s0 - s1) t\*\*q with t the fraction of the segment covered, where the power q = (S - s1)/(s0 - S), with S the segment's secant slope, makes the function reach the right knot. Like the cubic it matches the level and the slope at both knots; unlike it, its slope never turns back, so it is concave wherever its data are (s0 > S > s1), and it needs the secant strictly between the two slopes. A cubic's slope leaves a knot linearly, so it cannot follow a slope that leaves like a power far from one. The segment is recorded in `power_segments` and survives pickling and deepcopy; the methods that pass through to scipy (`der_interp`, `antider_interp`, `integrate`, `roots`, `solve`) still see the cubic there.
- Adds the example notebook `examples/ConsIndShockModel/ConcavityViolations.ipynb`: where the cubic consumption function over atoms violates concavity (at the images of next period's kink, on fine grids), how the continuous expectation removes the violations, the natural constraint with the concavity refinement, the atoms' own error, and the accuracy in the nodes a piece.
- Adds the option `IncShkExpectation` to `IndShockConsumerType`. With `"atoms"`, the default, its solver sums over `IncShkDstn`'s atoms as before, bit for bit. With `"continuous"` it solves with `solve_one_period_ConsIndShock_continuous`, which takes the expectation over the income shocks against the laws `IncShkDstn` records, by `calc_BegOfPrd_continuous()` for the employed and the unemployed, with `PermShkQuadCount` and `TranShkQuadCount` Gauss-Legendre nodes a piece, 4 each by default. Next period's kink then leaves no images in this period's consumption function. With `CubicBool`, the consumption function is the plain cubic Hermite through the endogenous gridpoints, with no tension. Where a segment of it would not be concave, as can happen just above a natural limit, the segment's expectations are taken more accurately first (with more nodes a piece), then the asset grid is refined inside it, until it is concave. Each solution records the refinement in `ConcavityRefinement`, and the period before starts from it, so that an infinite horizon converges. Above a kink at the natural borrowing constraint, which binds with a kink where CRRA is below the power with which the permanent shock's probability approaches its lowest value, the MPC falls from its value at the kink like a power of the distance that no cubic follows; the segment from the kink to the next gridpoint takes that power's shape (`CubicHermiteInterp.set_power_segment()`), and the asset grid takes points close above the constraint. Each solution records its kink in `mNrmKinks`: where an artificial constraint binds, the endogenous gridpoint of the constraint itself, which the asset grid includes, so the first-order condition there gives it directly. It takes the natural borrowing constraint from the laws' infima and starts the asset grid at the constraint that binds, artificial or natural: where an artificial one binds, the consumption function has a kink where it stops binding; where the natural one binds, consumption falls to zero at it with no kink, and the grid also takes assets placed by the transition of next period's consumption function, where its MPC falls from near 1: below and across that transition and close to the limit, with its edges moving continuously with that function, so that an infinite horizon converges. Whether the natural limit binds that way, or as a constraint with a kink, follows from how the laws hold probability at their ends, read through their quantile functions and densities, whatever their family. Zero income in unemployment is allowed. The worst income has no mass. Where the natural limit binds (no artificial constraint, or one below it), the worst transitory shock must carry probability, as an unemployment event does; otherwise the solver halts with an error saying so (`check_worst_transitory_point_mass`). Types with their own solvers, such as `KinkedRconsumerType`, raise if it is asked for. With `"continuous"`, income shocks whose tails are left at their default (`PermShk_tails` and `TranShk_tails` are `None`) are jumpless, `LogNormalTruncatedJumplessMeanOne`: bounded below at three standard deviations, with the density zero at that bound and no upper bound; with `"atoms"` they are as before, with no bounds. A truncated law's density jumps at its bound, and the solution inherits the jump: the second derivative of the consumption function jumps at the cash-on-hand from which next period's kink is reached, in unemployment, through that bound. With the jumpless law that derivative is continuous there. Atoms have no density to bring to zero, so the choice bears only on the continuous expectation. The jumpless law's natural borrowing constraint binds, with a kink, for CRRA from 1 up to 2, where the truncated law's does not bind for any CRRA of 1 or more. `PointMassAtInfimum` gives the density of its continuous part, `pdf`, which with the point where that part starts, `breakpoints()` (#1879), lets the continuous expectation take a permanent shock with a point mass at its infimum (`PermShkMinPrb`).
- Fixes `IncShkExpectation` set after an `IndShockConsumerType` is made, with `assign_parameters` or as an attribute: the solver switched at once, while the income shocks' distributions kept the default bounds and tails of the other expectation until `update()`, so one request gave two models, with no warning. The income constructors now record on `IncShkDstn` the expectation it was built for (`IncShkDstn.IncShkExpectation`), and `solve` and `pre_solve` refuse distributions built for the other one, saying to call `update()` (`check_income_process_expectation`). The rule has no exception: distributions whose bounds and tails are given in full are refused too, and `update()` rebuilds them as they were. Distributions set by hand without the record are accepted, and setting `IncShkDstn.IncShkExpectation = None` accepts distributions copied from an agent made under the other expectation. `BufferStockConsumerType` does the same. [#1925](https://github.com/econ-ark/HARK/pull/1925)
- Documents what `IncShkExpectation="continuous"` is for: a reference for the accuracy of the atoms, and the expectation for a cubic consumption function (`CubicBool`), which over the atoms violates concavity at the images of next period's kink. The atoms stay the default for everyday solves. [#1925](https://github.com/econ-ark/HARK/pull/1925)
- `BufferStockConsumerType` takes `IncShkExpectation="continuous"` too: its solver, with the natural constraint from its laws and its extrapolation above the grid, takes the expectations against the laws its income distribution records, with `PermShkQuadCount` and `TranShkQuadCount` Gauss-Legendre nodes a piece. Its default laws there are the jumpless truncated lognormals, as `IndShockConsumerType`'s are, which have no upper bound, so its record there reports the paper's results as not established; over the atoms they stay the paper's truncated laws. The laws must be continuous, so a permanent shock with a point mass at its infimum, the truncated law's default with positive income in the zero-income event, is refused (`PermShkMinPrb=0` gives the law without it). `IndShockConsumerType.expectation_solvers` names each expectation's solver; a subclass whose solver wraps IndShock's names its own pair.
- Adds `"jumpless"` to the treatments of a bounded income shock's tails, `PermShk_tails` and `TranShk_tails` in `construct_lognormal_income_process_unemployment` and the income constructors built on it: `"jumpless"` is `LogNormalTruncatedJumplessMeanOne.from_sd_log`, bounded below only: its lower tail is cut off and its density brought to zero at the bound, so that the density has no jump there, and it has no upper bound, so an upper bound given with it is refused. The shock keeps its mean at one and `PermShkStd` or `TranShkStd` the standard deviation of its log. The default stays `"truncated"`.
- With `IncShkExpectation="continuous"`, the condition check of `IndShockConsumerType` and `BufferStockConsumerType` takes its expectations over the permanent shock against the shock's distribution, as the solver does, and no longer over its discretization: the factors `GPFacMod`, `VAFac` and `GPFacHrm`, `ELogPermShk`, and the target market resources `mNrmTrg`, which move in the third decimal at the default parameters. The targets in the report that `report_convergence` asks for move with it. One method, `expect_PermShk()`, takes these expectations. With `"atoms"`, the default, nothing changes.
- Adds bounded income shocks to `construct_lognormal_income_process_unemployment`, the income constructor of `IndShockConsumerType` and the types built on it: `PermShk_inf` and `PermShk_sup` bound the log permanent shock, and `TranShk_inf` and `TranShk_sup` the log of the transitory shock's lognormal part, in standard deviations of the underlying normal. `PermShk_tails` and `TranShk_tails` say how each shock's tails are treated at its bounds; `"truncated"`, the default, is `LogNormalTruncatedMeanOne.from_sd_log`, whose tails are cut off at the bounds, which are its infimum and supremum. A bounded shock has mean one, `PermShkStd` or `TranShkStd` is the standard deviation of its log, and its discretization records the law's bounds. The bounds and the tails pass through `BufferStockIncShkDstn` and, as `bot`, `top` and `tails`, `LognormPermIncShk` and `MixtureTranIncShk`. The bounds default to `None`, no bound, which leaves every income distribution as it was, bit for bit.
- Adds the income shocks' bounds to `construct_markov_lognormal_income_process_unemployment`, the income constructor of `MarkovConsumerType` and `AggShockMarkovConsumerType`, and to `construct_HANK_lognormal_income_process_unemployment`, `NewKeynesianConsumerType`'s: each takes `PermShk_inf`, `PermShk_sup`, `TranShk_inf`, `TranShk_sup`, `PermShk_tails` and `TranShk_tails`, which mean what they mean in `construct_lognormal_income_process_unemployment`. The Markov constructor gives every state the same bounds; the HANK one passes them on through `IncShkDstn_HANK` and `MixtureTranIncShk_HANK`. The bounds default to `None`, no bound, which leaves every income distribution as it was, bit for bit.
- Speeds up multi-dimensional interpolation by replacing `np.unique(..., axis=0)` in `_iter_unique_pairs` with a packed integer key. The old form built a void-dtype view of the rows and lexsorted it, which dominated solver time: profiling the slowest test in the suite, `argsort` accounted for 71.3s of 143.7s. Most callers pass a single position array, where the row-lexsort machinery was being paid to sort one column. Measured on the same machine: that test 147.62s to 70.11s (2.11x), and the full test suite 413.02s to 242.46s (1.70x). Results are unchanged; the helper is shared by the 2D/3D/4D interpolators, so any model doing multi-dimensional interpolation benefits. [#1817](https://github.com/econ-ark/HARK/pull/1817)
- Fixes `MarkovConsumerType`'s value function ignoring survival: the solver scaled end-of-period marginal value by `LivPrb` for the current state but added end-of-period value unscaled, so `vFunc` was the value of an agent who never dies whenever `LivPrb < 1`. Consumption was unaffected, since it depends only on marginal value.
- Fixes the risk-modified Finite Value of Autarky factor `VAFac` ignoring survival: it discounted by `DiscFac` alone, while the perfect-foresight factor `PFVAFac` uses `DiscFac * LivPrb`, so whenever `LivPrb < 1` the FVAC check overstated the value of autarky and could report a failure the model does not have. It now uses `DiscFac * LivPrb` as well, and the messages for both conditions show the survival factor ℒ. Only the condition report changes; solutions are unaffected.
- Fixes the perfect foresight existence result for a consumer whose borrowing constraint can bind and whose RIC fails: `calc_perf_foresight_conditions` and `PerfForesightConsumerType`'s condition check said a non-degenerate solution exists whenever the GICRaw holds. The consumer then runs market resources down to the constraint and consumes permanent income from then on, so the value is finite only if the value of autarky is: a solution exists if and only if the PFFVAC holds, which implies the GICRaw. Where it fails, consumption still converges to the kinked limit, `solution_exists` is now `False`, and the check warns that the problem has no non-degenerate solution, naming the PFFVAC (or raises, with `on_no_solution="raise"`). Solutions are unaffected. [#1896](https://github.com/econ-ark/HARK/pull/1896)
- Fixes the perfect foresight existence result where the borrowing constraint can bind, the RIC and the GICRaw hold, and CRRA is below one: `calc_perf_foresight_conditions` and `PerfForesightConsumerType`'s condition check said a non-degenerate solution exists. Under the GICRaw the consumer runs market resources down to the constraint and consumes permanent income from then on, so the value is finite only if the PFFVAC holds, and with CRRA below one the RIC and the GICRaw do not imply it. Under the GICRaw a solution now needs the PFFVAC, whatever the RIC; without the GICRaw it needs the RIC. The check now gives one statement wherever the constraint can bind, the GICRaw holds and the PFFVAC fails, whatever the RIC, in place of one for the RIC holding and one for it failing; for CRRA above one that wording is the only change. The docstrings no longer say that the PFFVAC implies the GICRaw, which fails for CRRA below one. [#1924](https://github.com/econ-ark/HARK/pull/1924)
- Fixes the infinite horizon natural borrowing constraint where minimum human wealth is infinite: where the lowest transitory income is positive and `PermGroFac` times the permanent shock's lowest value is not below the interest factor. The formula `-theta k / (1 - k)` gave a positive number there, so `IndShockConsumerType.calc_limiting_values` reported `MPCmax = 1` with no constraint at all, and `KinkedRconsumerType.calc_bounding_values` took an artificial constraint of zero not to bind. The new `calc_boro_const_nat_inf_horizon` gives minus infinity there, so an artificial constraint binds where there is one. Where there is none, `bilt["MPCmax"]` is `nan`, `bilt["BoroCnstNat"]` is minus infinity, and the conditions report says that market resources have no lower limit. The solver is unchanged. [#1922](https://github.com/econ-ark/HARK/pull/1922)
- Fixes `MrkvPrbsInit` never reaching a `MarkovConsumerType` simulation: `sim_birth` drew each newborn's initial state into `state_now["Mrkv"]`, while `get_markov_states` keeps newborns at their `shocks["Mrkv"]` value, so every agent started in state 0 and every agent born after a death inherited the state of the agent it replaced. `sim_birth` now writes the draw to `shocks["Mrkv"]` as well. Models with `global_markov` already worked, since `initialize_sim` writes their single draw into `shocks["Mrkv"]`.
- Fixes `MarkovConsumerType` simulating a time-varying `MrkvArray` or `Rfree` one period ahead of its solution: `get_markov_states` drew with `MrkvArray[t]` and `get_Rport` paid `Rfree[t]` to agents entering period `t`, where the solver uses index `t - 1` for that move (as `get_shocks` already does for `IncShkDstn` and `PermGroFac`). Invisible whenever both are time-invariant.
- Fixes the income-weighted (Harmenberg) transition matrices under mortality with permanent-income growth, in the model-file Simulator (`AgentSimulator.make_transition_matrices`, and so `find_steady_state`, `simulate_shock_by_grids` and `make_basic_SSJ`) and in `NewKeynesianConsumerType.calc_transition_matrix`. Both reweighted survivors by the permanent shock alone and re-injected newborns at the population death rate; with `LivPrb < 1` and `PermGroFac != 1` that is not the income-weighted measure (the young are overweighted at every age), so long-run averages and Jacobians of normalized variables were biased -- at the `IndShockConsumerType` defaults, which the SSJ tutorial uses, consumption 0.5 % and assets 3 % low against Monte Carlo, and an order of magnitude more for very patient households. The weight is now the realized growth of the normalized level (`norm='G'` in the model files, i.e. `PermGroFac * PermShk`) relative to the growth newborns inherit (`newborn_growth`, defaulting to the agent's `PermGroFacAgg`), newborns enter at the complement of the surviving mass, and outcome reads are normalized by the mass growth within the period; `PermGroFacAgg = PermGroFac` reproduces the previous construction as the trend convention (newborns inherit all growth), and `norm='PermShk'` is unchanged (exact only without growth or without mortality). `NewKeynesianConsumerType.calc_transition_matrix` also omitted `PermGroFac` from the normalized transition itself (`m' = R a / (G psi) + theta`); fixed. Both tools now agree on the same primitives to 1e-5 on consumption. Results change only when survival is below one and growth differs from one; the SSJ notebooks now pass `norm='G'`. The life-cycle Jacobian helper `make_flat_LC_SSJ_matrices` (reached through `make_basic_SSJ` when `cycles=1`) is brought under the same weighting: each birth cohort's income-weighted mass is propagated age by age with the per-state surviving mass, so the deterministic growth is carried by the masses and a shock that changes the income process moves them (the shocked masses enter the news term); `newborn_growth` is passed through (defaulting to one, the flat-demographics case the function implements); every period is built without the population-level replacement a cohort model does not need; and the Jacobians are expressed per unit of the newborn cohort's first-period level. `norm='G'` with `trend=None` and `norm='PermShk'` with `trend='PermGroFac'` give the same Jacobians for shocks that leave the income process alone, and the latter is unchanged from before.
- Adds a `ghost` option to `make_basic_SSJ` and `calc_impulse_response_manually` (default `False`, behavior unchanged): when set, the perturbed finite-horizon chain is differenced against an *unperturbed* finite-horizon chain of the same length solved from the same steady state -- a ghost run -- instead of against the steady-state solution itself. The two differ by the residual of the steady-state solve, which the backward chain keeps converging away from: at HARK's default `tolerance` (1e-6) that residual is negligible for an impatient household but for a patient one (growth-patience factor near one) it is divided by `eps` and shows up as spurious mass in the long-horizon columns -- 70 % of the largest entry on a household near the growth-impatience bound, where the ghost-differenced Jacobian matches the one from a steady state converged to 1e-10 to 0.2 %. Costs one extra finite-horizon solve and matrix build per call; the ghost run's drift from the steady state is reported under `verbose`. The life-cycle builder is unaffected (its terminal condition is exact).
- Fixes `calc_impulse_response_manually` under `offset=True`: it dropped the first simulated period from its output but let the finite-horizon agent's period-0 policy respond, so the shock was announced one period before its reported date 0 while `make_basic_SSJ` announces at date 0 -- the two disagreed by 61 % at `s = 0` (a factor of six for a constructed shock), decaying to 1e-5 by `s = 50`, where the existing test compared them. The dropped period now carries the long run policy. Also fixes a `TypeError` for scalar shock parameters (e.g. `DiscFac`) in the same function, and adds tests at `s = 0, 1, 2`. Closes [#1825](https://github.com/econ-ark/HARK/issues/1825).
- Under `norm` with mortality, `make_basic_SSJ` and `calc_impulse_response_manually` now carry the response of the total income mass (`income_mass=True`, default): a shock to survival, to permanent-income growth, or to transitions among states that differ in either changes the survivors' income-mass growth, which moves the level of the normalizing variable -- for a perpetual-youth model until the affected cohorts are replaced -- while the transition matrices, which keep each row stochastic by injecting newborns at the row's deficit, assumed the mass constant. The fake-news algorithm runs on the augmented state (distribution, normalized income mass) with the recurrence linearized: the news carries an income-mass term, the distribution news is renormalized rather than topped up with newborns, and the expectation vectors carry one extra scalar; `return_mass_response=True` also returns the income-mass Jacobian, which for a one-state model has the closed form `LivPrb * (LivPrb * PermGroFac)^k` after a growth shock. Shocks that leave the income-mass growth unchanged (interest factor, discount factor, transitory income) are unaffected to machine precision; `income_mass=False` reproduces the previous construction.
- Adds two utilities beside `make_basic_SSJ` in `HARK.SSJutils`. `check_flow_budget` (with `flow_budget_residuals`) tests sequence space Jacobians against the household flow-budget identity column by column: consumption plus end-of-period assets, less the survivors' return on last period's assets (`Rfree * LivPrb / newborn_growth` per unit of the normalizing level), less labor income, equals what the perturbation injects, which is nothing for a perturbation of income or preferences and the assets brought into the period for one of the return factor; a failure names the date and the column. It is the acceptance test for any construction of these Jacobians and, appealing to no other construction, it also settles their dating (an interest-factor perturbation dated `s` pays on row `s` under `offset=True`). `aggregate_SSJs` adds Jacobians over types with the weights' meaning stated. Illustrated in `SSJ-flow-budget-and-aggregation.ipynb` with four types aggregated.
- Fixes `HARK.dual_measure` indexing the Q income process one period ahead of P whenever `cycles != 1`: `_draw_Q_shocks_indshock` chose `IncShkDstn_Q[t]` where `get_shocks` uses `IncShkDstn[t - 1]`, so an infinite-horizon agent with `T_cycle > 1` drew the Q sample from the wrong period's distribution and scaled it by the wrong `PermGroFac`. Invisible until now because every fixture used `T_cycle == 1`, where indices 0 and -1 name the same element.
- Fixes `MarkovProcess.draw(shuffle=True)` returning uninitialized memory for an agent whose source state has no row in the transition matrix. The output buffer is now sentinel-filled and verified, so those agents raise `IndexError` (as the unshuffled path already did) instead of silently inheriting the previous period's `Mrkv` values.
- Fixes a division by zero at `LivPrb == 1` in `compute_mean_pLvl`, and a wrong limit in the corresponding guard in `compute_pLvl_factor`. Both compute the newborn share of a stationary population; it is now one shared helper returning `1 / T_age` at the no-mortality limit rather than `nan` or `0`.
- Fixes the `KinkedRconsumerType` cubic consumption function (`CubicBool=True`) on the segment between its two zero-asset points, where end-of-period assets stay at zero and consumption equals cash-on-hand. The solver has always meant that segment to be the 45-degree line and wrote linear coefficients into the spline's `coeffs` table, but since `CubicInterp` became the scipy-backed `CubicHermiteInterp` that table is not what the spline evaluates, so the segment was the Hermite cubic through two on-line knots with the unconstrained slopes at both ends: it dipped below cash-on-hand (by 5.2e-3 on the default example, 2.6e-3 with `BoroCnstArt = 0`) with a slope of up to 1.37 inside, and the images of its three slope breaks propagated through the fixed point. `CubicHermiteInterp.set_linear_segment(i)` now replaces a segment by the chord between its knots, keeping the one-sided slopes outside it and surviving pickling and deepcopy; the KinkedR solver uses it. The linear-interpolation branch (`CubicBool=False`) was never affected. [#1846](https://github.com/econ-ark/HARK/pull/1846)
- Adds two grid diagnostics to the model-file simulator's transition-matrix tools and runs them from `find_steady_state()` (warnings, not errors; `check=False` or `grid_mass_tol=None` switch them off): `check_irreducibility()` counts the closed classes of the arrival-state transition chain (strongly connected components that no edge leaves) and warns when there is more than one, because the steady state is then not unique and the eigenvector solve returns an arbitrary mixture -- the symptom of a grid too coarse for the shocks or of discrete states that do not mix; `get_grid_coverage()` reports the stationary mass on the bottom and top node of each continuous arrival grid and warns when the top node carries more than `grid_mass_tol` (default 1e-4, i.e. a top below the (1 - 1e-4) quantile), because mass that belongs above a binding top is piled onto it and biases every average. `find_steady_state()` also stores `steady_state_residual` and warns when the solved vector is not a clean fixed point; `simulate_shock_by_grids()` warns when a shock pushes mass past a grid top.
- `MarkovConsumerType.get_shocks` now records newborn base draws under `("newborn", j)`, the key `HARK.dual_measure` already looked up and nothing wrote, so Markov newborns share their uniforms with the Q measure like every other cell. The P stream is unchanged.
- `setup_Q_measure` refuses, rather than silently mispricing, a composition whose `get_Rport` reads P-side state (`KinkedRconsumerType`, `KinkyPrefConsumerType`, and the `ConsRiskyAssetModel` branch, which would give the Q agent the P agent's realized portfolio share).
- `NewKeynesianConsumerType.calc_transition_matrix` now injects newborns at their first period's income draw -- market resources equal to the transitory shock and permanent income `PermGroFac * PermShk`, where HARK's simulators place them -- instead of at `m = 1, p = 1` ("no assets and permanent income one", which skipped the newborn's first shocks). Small: on the class defaults the stationary aggregates move in the fourth significant figure (the two stored test values are updated); it removes the remaining difference from the model-file simulator's stationary distribution on the same primitives.
- `setup_Q_measure` no longer emits one degenerate-distribution warning per period; a stock `init_lifecycle` produced 25, which hid the aggregate warning that matters. The periods are recorded in `Q_degenerate_periods` instead. A Markov period counts when every state's distribution is degenerate. No Markov period was recorded before, because each period's newly built list of Q distributions was compared with its P list by identity.
- `MarkovConsumerType.get_markov_states` warns and falls back when `balanced_transitions` is set without a `pLvl` to sort on, matching `AggIndMrkvConsumerType` instead of raising a bare `KeyError`; both now share one helper.
- Adds `NewbornPermShk`, the counterpart of `NewbornTransShk` for the permanent shock. In the birth period a newborn draws its permanent shock, which carries expected growth, as every other agent does, so it enters with permanent income `PermGroFac * PermShk` times its draw from `pLvlInitDstn`. With `NewbornPermShk = False` that shock is 1, and newborns enter with permanent income drawn from `pLvlInitDstn` exactly. The default, `True`, keeps the existing behavior and random stream. The flag is read by the simulations of `IndShockConsumerType`, `MarkovConsumerType` and their subclasses, by `HARK.dual_measure`'s Q-measure draws, and by shock normalization, which leaves the pinned newborn shocks alone. `initialize_sym` refuses `False`, since the model-file simulator draws a newborn's shocks like everyone else's. [#1860](https://github.com/econ-ark/HARK/pull/1860)
- Adds `NewbornEmployed`, True by default: a newborn that draws a transitory shock in its first period (`NewbornTransShk=True`) is born employed, its draw coming from the income distribution with the unemployment event left out. `False` lets it draw the event. A newborn that draws no transitory shock (`NewbornTransShk=False`, HARK's default) gets 1 as before, so HARK's default simulations are unchanged. Read by `IndShockConsumerType`'s and `MarkovConsumerType`'s `get_shocks` and by `HARK.dual_measure`'s Q draws; `employed_atoms()` and `restrict_to_atoms()` in `HARK.distributions` find and keep a joint income distribution's employed part, from the unemployment event that `add_discrete_outcome_constant_mean` records.
- `DualMeasureMixin` runs its Q step from an `_sim_period_epilogue` override, where `t_age` and `t_cycle` still hold the values the P step used, and no longer overrides `sim_one_period`. A change to the base pipeline therefore reaches dual mode with no copy to update. Verified bit-identical. Dual-mode `simulate` raises on the first period of a subclass whose own `sim_one_period` never calls `_sim_period_epilogue`, which would otherwise run with a `history_Q` full of NaN.
- `PermanentIncomeNormalizationMixin` caches each age's cumulative log-pLvl moments for the run. It recomputed them from birth for every age present in every period, so the cost of normalizing grew with the cube of the simulation's length. Simulated output is unchanged.
- Declares `init_shuffle` in `PerfForesightConsumerType_simulation_defaults` and `init_indshk_markov`, where its readers live; it was declared only on `IndShockConsumerType` and worked through a `getattr` fallback.
- Restores ruff's default file discovery (`extend-include` rather than `include`), so `ruff check <dir>` no longer reports "All checks passed" after inspecting zero Python files.
- `AgentType.get_states` now raises when `transition()` returns more values than there are states. States are assigned by position, so the loop silently dropped the tail. A return *shorter* than the state list stays legal, because it is deliberate: `GenIncProcessConsumerType` declares five states and returns three, writing the rest by name in `get_poststates`. The comment there now also records that reordering `state_vars` silently reassigns every value, which is how three models came to declare an `aNrm` that nothing wrote.
- **Changes simulated values under `markov_shuffle=True`.** `AggIndMrkvConsumerType.get_micro_markov_states` drew each transition cell's `MarkovProcess` seed from `self.RNG` *inside* a loop whose length and order depend on which cells are occupied, so a cell's seed was set by its position among populated cells rather than by which cell it is. That defeats the common-random-numbers property `MarkovProcess.draw` spawns one sub-RNG per source state to provide: a counterfactual that perturbs a few agents shifted every later cell's seed and redrew micro states for agents it never touched. Measured on a 400-agent fixture, adding 100 agents in a previously empty macro pair changed the micro state of 140 agents in untouched cells; a separate measurement put it at 15.5%. Seeds now come from the cell's own `(macro_prev, macro_next, micro_prev)` identity. Hoisting the draw above the loop is not a fix and the regression test rejects it (150 of 400 under that variant), because drawing one seed per *occupied* cell still indexes by position. Quota-exact transition counts are unchanged, being seed-invariant.
- `MarkovProcess.draw(shuffle=True)` now warns when a source state has too few agents for deterministic counts and falls back to iid. The exact transition counts the shuffled path advertises were silently withdrawn for those agents while the rest of the population kept them; both normalization mixins already warn on their analogous skips. Aggregated into one warning naming the affected source states, rather than one per state per period.
- `AgentType._sim_period_prologue` now blanks each period's ndarray states with `nan` instead of `np.empty`. A state that no later step writes previously held whatever was in the freed buffer, which in practice is usually the previous period's values, so the gap read as plausible data rather than as a defect; it now surfaces as `nan` rather than as plausible numbers. The same change in `AgentSimulator`'s newborn path (`HARK.simulator`) replaces an `np.empty` under a comment promising to "clear" the variable; both now route through one type-dispatching blank helper, which was already `nan`-filling elsewhere in that file. [#1809](https://github.com/econ-ark/HARK/issues/1809)
- Fixes three models reporting an uninitialized `aNrm`: `GenIncProcessConsumerType`, `MedShockConsumerType`, and `MedExtMargConsumerType`. The variable is declared in `state_vars` but these models work in levels, so nothing in `transition` writes it and only `sim_birth` ever touched it; every continuing agent carried whatever the per-period blanking left behind. On a 100-agent, 10-period `GenIncProcess` run, 998 of 1000 tracked cells disagreed with `aLvl / pLvl`, taking values like `3.96e-319` -- subnormals, i.e. freed memory. `MedShockConsumerType` was worse: all 1600 cells of a 200-agent, 8-period run. The definition now lives in one place, `GenIncProcessConsumerType.set_aNrm_from_levels`, which the two `get_poststates` overrides call, so a further override cannot silently reopen it. Found because the `nan` blanking above made the second and third instances visible.
- Removes a duplicate `"mLvl"` from `MedShockConsumerType.state_vars`, which appended a name the inherited list already contained.
- `setup_Q_measure` now also refuses an agent with `normalize_pLvl=True`, and `PermanentIncomeNormalizationMixin` refuses an agent already in dual mode. Same class of defect as `normalize_shocks` below by a different mechanism: the per-cohort `pLvl` adjustment runs in `post_state_hook` and the Q pipeline does not mirror it at all. Measured at 1000 agents over 10 periods, enabling it moves the P history by 1.45e-2 and leaves the Q history *bit-identical*; across 10 seeds at 2000 agents the standard deviation of the final-period mean `pLvl` falls from 9.71e-3 to 5.91e-4 for P while Q stays at 1.03e-2. Both refusal messages now say the other flag is not a workaround, since the previous one-sided guard told users to turn off `normalize_shocks` and the module's own docstring example enables both.
- `setup_Q_measure` now refuses an agent with `normalize_shocks=True`, and `ShockNormalizationMixin` refuses an agent already in dual mode. Composing the two variance-reduction features reversed the result dual mode exists to demonstrate: normalization rescales `shocks["PermShk"]` in place after the base uniforms were recorded and before the Q pipeline inverts them, so P's cross-sectional shock mean was pinned exactly while Q kept all of its sampling noise. Measured over 12 seeds at 2000 agents, the cross-seed standard deviation of the period-mean deviation is 2.03e-3 for both measures with normalization off, and 6.1e-17 for P against 2.03e-3 for Q with it on -- so a user enabling both, which nothing warned against, would have concluded the neutral measure increases variance. Making them genuinely composable requires normalizing the Q draws to the Q measure's own mean, `PermGroFac * E[psi^2] / E[psi]^2`, which is a design decision rather than a fix, so this refuses instead of guessing.
- `ShockNormalizationMixin`'s zero-mean guard is now relative to the shock scale rather than an absolute `1e-16`. The guard protects a division by the empirical mean, so what matters is the mean's size next to the values it came from: the absolute form skipped a group whose shocks were legitimately all near `1e-18`, and accepted a mean of `1e-10` among values of order `1e6`, where the rescale factor is order `1e16`. No shipped calibration reaches either end; the simulation fingerprint is unchanged.
- Removes the unreachable first branch of `AggIndMrkvConsumerType.get_macro_markov_states`. Its docstring advertised `self.EconomyMrkvNow` as the primary lookup, but nothing in HARK assigns that attribute, so the `hasattr` guard always fell through to `shocks["MrkvAgg"]`.
- Renames the `examples` workflow from "Test examples as a cron job" to "Test examples", which is what it does: besides the nightly run it also fires on every push to `main` and every PR against `main`. Those pre-merge runs are the ones that catch a change breaking an example notebook, so the name was corrected rather than the triggers.
- Declares the public API of the recently added modules: `__all__` for `HARK.simulation.normalization` and `HARK.ConsumptionSaving.ConsAggIndMarkovModel`, and an API-reference section for `HARK.simulation.normalization` on the Simulation tools page. [#1811](https://github.com/econ-ark/HARK/pull/1811)
- Excludes scipy 1.18.0, whose `PPoly`-family objects (e.g. `CubicHermiteSpline`) cannot be `deepcopy`-ed (`TypeError: cannot pickle 'module' object`), breaking `ValueFuncCRRA` construction and the existing test suite wherever that scipy version is resolved. [#1788](https://github.com/econ-ark/HARK/pull/1788)
- Adds opt-in `markov_shuffle` and `balanced_transitions` parameters to `MarkovConsumerType.get_markov_states`: quota-exact Markov transitions via `MarkovProcess.draw(shuffle=True)`, optionally with systematic sampling by pLvl. Default False; the default call is unchanged. [#1793](https://github.com/econ-ark/HARK/pull/1793)
- Adds opt-in low-variance draw modes to the distributions layer: `MarkovProcess.draw(shuffle=, sort_key=, draws=)` (quota-exact state transitions with optional stratified rank assignment), `DiscreteDistribution.draw_events(shuffle=)`, and `DiscreteDistribution.draw(replicates=)` (exact full-coverage samples). The leftover-slot allocation that all of these share now lives in one function, `HARK.distributions.base.allocate_remainder_slots`, rather than being written out once per call site: the two earlier copies diverged, with the `MarkovProcess` one still allocating leftovers proportional to the transition row instead of to the fractional remainders, which overweighted the modal target by up to 6.5% and starved the rarest by 15% whenever `N_j * P[j,k]` was not an integer. `replicates` now rejects non-positive values instead of silently returning an empty sample, accepts zero-probability atoms, and warns only when the minimal sample is larger than the rarest atom alone requires. `sort_key=`/`draws=` warn when passed with `shuffle=False` rather than being silently ignored. Every default path is textually identical to the previous code and pinned by RNG-stream golden tests. [#1786](https://github.com/econ-ark/HARK/pull/1786)
- Adds `HARK.simulation.normalization`: opt-in mixins that pin simulated cross-sectional moments to their analytical values, removing sampling noise from aggregates without requiring special population sizes. `ShockNormalizationMixin` rescales each period's drawn shocks so their cross-sectional means are exact; because HARK stores `psi * PermGroFac` in `shocks["PermShk"]` (growth is folded into the permanent "shock"), the target for `PermShk` is `PermGroFac`, not 1.0 - normalizing it to 1.0 would delete permanent income growth rather than sampling noise. `PermanentIncomeNormalizationMixin` pins per-cohort log-`pLvl` moments; a cohort reading `t_age == k` inside `post_state_hook` has already taken `k + 1` permanent shocks (newborns are not exempt: `get_shocks` redraws a random `PermShk` for them and pins only `TranShk`), and the targets accumulate period by period over each cohort's realized income-process history, so life-cycle calibrations with age-varying `PermGroFac` or `PermShkStd` get the right age profile instead of period 0's parameters extrapolated. Both are Markov-capable, with per-state targets and an automatic mean-only mode under state-dependent growth, and both warn rather than degrade silently when they cannot deliver exactness (small groups or cohorts, `read_shocks` replay, staggered entry, a model whose `sim_one_period` never reaches `post_state_hook`). Wiring is through `AgentType.post_state_hook` rather than an overridden `sim_one_period`, so models with their own simulation pipeline are not shadowed. Purely additive: defaults change no behavior and no existing file is modified. [#1784](https://github.com/econ-ark/HARK/pull/1784)
- `make_hierarchical_mrkv_array` auto-detects a general nested `[i][j]` conditional-matrix format (source-and-destination conditioning, Krusell-Smith style) alongside the existing flat destination-conditioned format (unchanged for existing callers); adds its inverse `extract_cond_mrkv_arrays`; `KrusellSmithEconomy.make_MrkvArray` now also stores `MacroMrkvArray`/`CondMrkvArrays` and the KS agent's `market_vars` distributes them (additive plumbing for the hierarchical refactor). `extract_cond_mrkv_arrays` validates its input: it raises `ValueError` if `MrkvIndArray` is not `(M*N) x (M*N)`, or if any block is not the macro probability times a row-stochastic matrix, which is the necessary and sufficient condition for the extracted arrays to be transition matrices. [#1796](https://github.com/econ-ark/HARK/pull/1796)
- Adds an opt-in `init_shuffle` parameter (`PerfForesightConsumerType.sim_birth`, mirrored for `MarkovConsumerType`'s initial Markov states): exact-marginal initial-state draws via `DiscreteDistribution.draw(shuffle=True)`, removing sampling noise in the initial cross-section. Default False; the kwarg is passed only when enabled, so duck-typed continuous init distributions keep working; pinned by a behavior-golden test. [#1791](https://github.com/econ-ark/HARK/pull/1791)
- Makes `CubicHermiteInterp` `deepcopy`-able and picklable independent of scipy internals: the wrapped scipy spline is excluded from serialized state and deterministically rebuilt on restore, so attribute caching like scipy 1.18.0's unpicklable module objects (scipy issue #25489) can no longer break serialization of HARK solutions. [#1802](https://github.com/econ-ark/HARK/pull/1802)
- Removes the `!=1.18.0` scipy exclusion added in [#1788](https://github.com/econ-ark/HARK/pull/1788), which was a stopgap for the deepcopy failure the entry above fixes at its root. Note that pickles written by this version cannot be loaded by earlier HARK, since `_chs` is no longer stored in serialized state. [#1802](https://github.com/econ-ark/HARK/pull/1802)
- Restores `calc_expectation` as a `DeprecationWarning`-bearing alias of `expected_with_loop` (renamed in 0.17.2), preserving import compatibility for downstream code pinned to earlier versions - including frozen reproduction archives that cannot be edited. Slated for removal in a future release. [#1800](https://github.com/econ-ark/HARK/pull/1800)
- Exports `KrusellSmithType`, `KrusellSmithEconomy`, `init_KS_agents`, `init_KS_economy` in `HARK.ConsumptionSaving.ConsAggShockModel.__all__` (they were defined but unlisted); fixes a stale sentence in the KrusellSmithType example notebook. [#1795](https://github.com/econ-ark/HARK/pull/1795)
- Adds `AgentType.post_state_hook()`: a no-op extension point invoked by `sim_one_period` between `get_states()` and `get_controls()`, for mixins that adjust states before controls are computed (e.g. variance-reduction normalization). Default behavior is bit-identical (pinned by a behavior-golden test). [#1787](https://github.com/econ-ark/HARK/pull/1787)
- Adds an opt-in `death_shuffle` parameter (`PerfForesightConsumerType.sim_death`, mirrored in `MarkovConsumerType`): for each distinct death probability, the number of deaths is set by floor-plus-remainder and the agents who die are drawn uniformly at random from that group. Each agent's marginal death probability is still `DiePrb` and the expected number of deaths is unchanged; deaths within a group become negatively correlated (`-1/(N-1)`), which is what removes the binomial noise. The reduction scales with `N_group * DiePrb`, so it is exact only for a single large group with `T_age=None` (death count constant at every period) and partial otherwise: on a 65-age lifecycle calibration the variance falls 34% at `AgentCount=1000` and 96% at `AgentCount=20000`, and with `T_age` set, old-age deaths are added afterward and are not de-noised. Default False; the default RNG path is preserved verbatim and pinned by a behavior-golden test. [#1790](https://github.com/econ-ark/HARK/pull/1790)
- Fixes `DiscreteDistribution.draw(shuffle=True)`, which distributed the leftover slots after `floor(N*pmv)` in proportion to `pmv` itself rather than to the fractional remainders, so `E[count_j]` was not `N*pmv[j]`. The remainder is now allocated by systematic sampling, whose inclusion probability is exactly the remainder. The error was `O(M/N)`: invisible at population-sized draws, and large for the small cohorts `sim_birth` redraws, where the rarest atom came out about half as often as it should. `draw(0, shuffle=True)` also raised rather than returning an empty array, which `sim_birth` hits in any period with no deaths. Because `ConsAggShockModel` draws shuffled income shocks, the simulated Krusell-Smith economy changes slightly and `AFunc[0].slope` in `testAggShockMarkovConsumerType` moves from 1.05654 to 1.06030.
- Adds `HARK.dual_measure`: opt-in Harmenberg neutral-measure (Q) parallel tracking via `DualMeasureMixin`, plus standalone aggregation helpers (`compute_mean_pLvl`, `compute_pLvl_factor`). Purely additive: no existing class or default behavior changes, and the default-off path is bit-identical to the plain agent including RNG stream position. `simulate()` delegates each period's P-measure recording to `AgentType.simulate` instead of reimplementing its loop, so enabling dual mode cannot change what the P pipeline records; an earlier draft dropped the base loop's `getattr` fall-through and left `history["MPCnow"]` all-NaN whenever `dual_measure` was on. `_transition_Q` stores `kNrm` and `bNrm` rather than computing `bNrm` and discarding it, and `_lag_Q_states` blanks with `np.nan` rather than `np.empty`, so a Q state nobody writes reads back as NaN instead of as recycled buffer contents that are finite and in range for the variable they are standing in for. Markov newborns redraw their Q permanent shock from `IncShkDstn_Q[0][j]` and gate `TranShk` on `NewbornTransShk`, matching `MarkovConsumerType.get_shocks` rather than pinning psi to 1. `make_Q_measure_dstn` and `setup_Q_measure` warn when the permanent shock is degenerate, instead of quietly handing back a Q measure equal to P. [#1783](https://github.com/econ-ark/HARK/pull/1783)
- Adds `HARK.stationary`, a plug-in structure for solving infinite-horizon problems directly for their stationary solution: a model poses its solution as the fixed point of a map on a vector (`StationaryProblem`), a registered method finds it (`iterate`, `anderson`; more with `register_stationary_method`), and `solve_stationary_problem` runs the method with an admissibility check and a fallback to plain iteration. `IndShockConsumerType` and `MarkovConsumerType` gain the parameters `stationary_method` (`"iterate"`, the default backward induction, or `"anderson"`) and `stationary_options`; with `"anderson"`, `solve()` on a `cycles=0` problem applies the model's own per-period solver to consumption at the asset nodes and accelerates the iteration by Anderson mixing (`HARK.utilities.anderson_accelerate`, also new), reaching the fixed point backward induction converges to in far fewer cycles when the growth impatience condition is nearly binding: about 65 against about 1,950 on a quarterly calibration with a limiting MPC near one percent, at a tolerance of 1e-10. Cubic interpolation and the value function are covered for both models. `solve_agent` dispatches through a new `AgentType.solve_stationary` hook when `stationary_method` is not `"iterate"`; the default path is unchanged.
- `AgentType.make_shock_history` gains an opt-in `shuffle=` keyword (default False): the pre-drawn shock history can be generated with the low-variance draw modes temporarily enabled. The original body survives verbatim as `_make_shock_history`; the default path delegates to it unchanged and is pinned by a stream-golden test. [#1794](https://github.com/econ-ark/HARK/pull/1794)
- `AggIndMrkvConsumerType.get_micro_markov_states` gains the opt-in `markov_shuffle` branch: quota-exact micro-state transitions per (macro, source-micro) cell via `MarkovProcess.draw(shuffle=True)`, supporting both conditional-matrix formats, with `balanced_transitions` (systematic sampling by pLvl) available. Default remains iid `RNG.choice`, unchanged. A macro transition that carries agents but has zero probability under `MacroMrkvArray` now raises `ValueError` naming the `(macro_prev, macro_next)` cell, instead of leaving those agents with uninitialised micro states; `balanced_transitions=True` without a `pLvl` in `state_now` now warns rather than silently falling back to unbalanced shuffling. [#1801](https://github.com/econ-ark/HARK/pull/1801)
- Extends `income_shuffle` to `MarkovConsumerType.get_shocks` (per-state and newborn draws). Default False; original RNG paths preserved verbatim. [#1792](https://github.com/econ-ark/HARK/pull/1792)
- Adds an opt-in `income_shuffle` parameter to `IndShockConsumerType.get_shocks`: exact floor-plus-leftover shock frequencies per period (via `DiscreteDistribution.draw(shuffle=True)`) instead of iid sampling. Default False; the default RNG path is preserved verbatim and pinned by a stream-golden test. [#1789](https://github.com/econ-ark/HARK/pull/1789)
- Wires `HARK.dual_measure`'s base-draw cache through `IndShockConsumerType.get_shocks` and `MarkovConsumerType.get_shocks`: under the `_cache_base_shock_draws` flag, income-shock uniforms are recorded for Q-CDF inversion using the same draws and the same inversion as the default path; the P-stream is bit-identical with the flag on or off (tested). `setup_Q_measure` now turns the flag on and registers `IncShkDstn_Q` with `self.distributions`, so the shared base draws the module documents actually happen and survive repeated `initialize_sim()` calls; pass `_cache_base_shock_draws = False` afterwards for independent Q draws. Setting `income_shuffle` and the cache together records no uniforms, and now warns instead of silently decoupling P from Q (this covers the `income_shuffle` collision specifically, not every way P and Q can decouple; see the `normalize_shocks` entry below for the other one). `initialize_sim` clears `_base_shock_draws` so a later run cannot consume a previous run's uniforms. [#1799](https://github.com/econ-ark/HARK/pull/1799)
- Fixes `solve_agent` taking a distance between iterates that is not finite for convergence: `nan > tolerance` is False, so an infinite-horizon solve whose distance came out nan stopped as if it had converged (`BasicHealthConsumerType` after two cycles, whatever the tolerance). A distance that is not finite now counts as not converged, and a nan one is warned about, once per solve. [#1864](https://github.com/econ-ark/HARK/issues/1864)
- Fixes `Curvilinear2DInterp` giving a point a value that depended on the other points in the same call. The sector search started each point where the previous point's search ended, and a search that reaches a sector with a nan vertex can stop there, whatever the point's coordinates, since comparisons with nan are false; every later point in the call could then land in that sector and come back nan. Each point's search now starts at the middle of the grid. `BasicHealthConsumerType`'s solution, which holds nans near zero health, showed it: evaluated after a point at the grid's corner, a point that is finite alone came back nan. [#1864](https://github.com/econ-ark/HARK/issues/1864)
- Fixes `BasicHealthConsumerType`'s solution holding nans near zero health. Ending a period with no assets and no health leaves nothing for the next one (no wealth, and no income from health), where both end-of-period marginal values are infinite and their ratio is undefined; the health investment at that corner came out nan, and so did every constrained point of the zero-health column, which the solver scales from it. Consumption and health investment were nan at low market resources near zero health (at zero health, up to about 0.058), in finite-horizon solves too, and with `cycles=0` the nan distance between iterates stopped the solve after two cycles. A bottom node of the end-of-period health grid at zero is now moved just above it, to a millionth of the grid's first step. The policy away from zero health is unchanged, and with `cycles=0` the default type now converges. [#1864](https://github.com/econ-ark/HARK/issues/1864)
- Adds `calc_mpc_min_closed_form` and `calc_human_wealth_closed_form` to `ConsIndShockModel`: the perfect foresight consumer's MPC lower bound and normalized human wealth with any number of periods left (or the infinite horizon limit), in closed form. They are the closed-form counterparts of the one-step `calc_mpc_min` and `calc_human_wealth` for time-invariant parameters, and agree with `PerfForesightConsumerType`'s solution to 1e-12.
- `PerfForesightConsumerType` now says when an infinite-horizon problem has no solution: `solve` warns, or raises an error with `on_no_solution="raise"`, and `quiet=True` silences the warning. The verdict is recorded in `degenerate` and `bilt["solution_verdict"]` at every `verbose`, and the condition check no longer changes the level of HARK's logger. Corrects the verdicts the report gave: with the RIC and the FHWC both failing, the Growth Patience Factor decides whether consumption goes to infinity or to zero. A `BoroCnstArt` at or below minus human wealth no longer counts as binding, `cNrmPDV` is infinite when the RIC fails, and `mNrmTrg` equals `mNrmStE` under perfect foresight. ([#1873](https://github.com/econ-ark/HARK/pull/1873))
- Adds `calc_perf_foresight_conditions`, which needs no agent, and `PerfForesightConsumerType.get_perf_foresight_conditions`: an optional way to get all of the perfect foresight conditions, each with its factor, its log, whether it holds and what that implies, together with the limit of the solution, as a frozen dataclass with `to_dict`. Nothing in HARK calls them. ([#1873](https://github.com/econ-ark/HARK/pull/1873))
- Fixes the bounds that a discretized distribution records in `limit["infimum"]` and `limit["supremum"]`: the bounds of the true distribution, which can lie beyond its outermost atoms. `Uniform` reported 0 and infinity whatever `bot` and `top` were, and now reports `bot` and `top`. `add_discrete_outcome_constant_mean` rescales the original atoms by `(1 - p x)/(1 - p)` but kept the original bounds, so with finite bounds an atom could lie above the recorded supremum. It now rescales the bounds with the atoms, and so does `MixtureTranIncShk_HANK` when it applies its tax, labor and wage factor. `DiscreteDistribution.make_univariate`, which makes `PermShkDstn` and `TranShkDstn` from `IncShkDstn`, recomputed the bounds from the kept atoms. It now keeps that dimension's bounds from the joint distribution, and that dimension's own distribution as `limit["dist"]` when the joint one was combined from independent distributions. Atoms, probabilities and random draws are unchanged. With the default lognormal shocks, the bounds of `PermShkDstn` and `TranShkDstn` become those of the lognormal, 0 and infinity, instead of their extreme atoms. A lognormal with `sigma` zero, such as retirement's permanent shock, is the single point `exp(mu)`, and records that point as both bounds instead of 0 and infinity. [#1861](https://github.com/econ-ark/HARK/pull/1861)
- Adds `expected_continuous()` to `HARK.distributions`, beside `expected()` and with its calling convention: the expectation of a function over independent distributions by Gauss-Legendre quadrature, in pieces split at points the caller gives as functions of the earlier variables and the arguments, so that a kink in the integrand, such as next period's borrowing constraint, need not fall inside a piece. A continuous law is integrated in a standard-normal coordinate: the one it supplies through its method `normal_coordinate()`, which `Normal`, `LogNormal` and `LogNormalTruncated` now have, or else its normal score, reached through its quantile function; mixtures (objects with `weights` and `components`) component by component; and discrete distributions by summing over their atoms. Every integral is also cut at each unit step of the coordinate, so that a few nodes a piece resolve the normal density: the nodes a piece are a parameter, 4 by default, which integrate the normal density to 6e-12 and smooth integrands to about 1e-8. A law that is not the standard normal in the coordinate it supplies also gives that coordinate's density under the law, through a method `coordinate_density()`, as `LogNormalTruncatedJumpless` does, and is integrated against it. `HARK.distributions` also gives the tools behind it for laws in general: the ends of a law's support (`law_bounds`) and how it holds probability at each (`law_end`, `end_order`, `end_probability`), the law of a scaled variable (`scaled_law`), the values at which a law's integral is cut (`step_values`), and Gauss-Legendre nodes and weights graded toward a near-pole of the integrand beyond an end of the support (`graded_quadrature`).
- Adds `breakpoints()` to HARK's distributions: the values inside a law's support at which it is not smooth, where its density jumps or has a kink, or where its quantile function jumps across a gap that holds no probability. A law has none unless it says so; `PointMassAtInfimum` has one, where its continuous part starts and its quantile function jumps from the infimum. `expected_continuous()` cuts its pieces at them, so that no piece holds a step in a law's density or a jump of its quantile function.
- **Changes solutions with a point mass in the permanent shock, under the continuous expectation:** `PointMassAtInfimum` records its two parts as a mixture, in `weights` and `components`: its infimum, a `DiscreteDistribution` with one atom, and its base distribution scaled. The distribution tools (`expected_continuous`, `scaled_law`, `step_values`, `law_end`, `end_probability`) read it as they read any mixture, summing the point exactly and integrating only the continuous part, where they had integrated its quantile function across the jump at the infimum. For the lognormal truncated at three standard deviations, with standard deviation 0.1 and a mass of 0.05, the mean at the default 4 nodes a piece is right to 2e-9 instead of 1.3e-5, and at 8 nodes to rounding. The solver this reaches is `IndShockConsumerType`'s with `IncShkExpectation="continuous"` and `PermShkMinPrb` above zero: its consumption function moves by up to 5e-5 at the default nodes, toward its value at 32 nodes. Solutions over the atoms, `BufferStockConsumerType`'s included, do not change. [#1927](https://github.com/econ-ark/HARK/pull/1927)
- future item
- future item
- future item
- `AggIndMrkvConsumerType` reads `num_micro_states` and `num_macro_states` from the arrays it holds (the block size and length of `CondMrkvArrays`, else the size of `MrkvArray` over the micro count) instead of trusting the constructor's values, so a chain installed after construction changes the counts with it; a count that is passed is checked against the installed arrays and a disagreement raises. Both counts are now optional when `CondMrkvArrays` is installed. [#1854](https://github.com/econ-ark/HARK/pull/1854)
- Fixes `IndShockConsumerType(cycles=0, quiet=True).solve()` raising `ValueError`: `pre_solve` skipped `check_conditions` under `quiet`, but `post_solve` needs the conditions for `calc_stable_points`. `quiet` now silences the conditions report and its per-condition log messages, and the conditions are still computed. [#1877](https://github.com/econ-ark/HARK/pull/1877)
- Adds a `max_cycles` argument to `AgentType`, default 5000, for the cap on the cycles of an infinite-horizon solve, which was a fixed local variable in `solve_agent`. `solve_agent` now warns when the cap stops a solve that has not converged, instead of returning the unconverged solution silently. A cap that is not a number of at least 1 raises a `ValueError`. [#1876](https://github.com/econ-ark/HARK/pull/1876)
- `KinkedRconsumerType.calc_limiting_values` raises a `NotImplementedError` that says why, where it raised an `AttributeError` for the missing `Rfree`: the limiting values and conditions of `IndShockConsumerType` read one interest factor, and this type has two, `Rboro` and `Rsave`. Its `check_conditions` still checks no conditions, and now leaves `conditions` empty and, in the infinite horizon with a cycle of one period, says so in the conditions report, where a solved agent had no `conditions` and no report; in a finite horizon there is no report, as for the other types, and its `verbose` is optional, as for them. `KinkyPrefConsumerType`, which has the same two factors, gives the same reason, where its `calc_limiting_values` and `check_conditions` raised a bare `NotImplementedError`. `calc_bounding_values` gives human wealth and the limiting MPCs, as before. [#1923](https://github.com/econ-ark/HARK/pull/1923)


### 0.17.2

Release Date: May 1, 2026

- Adds two options to `AgentType` for infinite-horizon solves. `stopping_rule='contraction'` stops on the distance to the fixed point that the per-cycle contraction rate implies (the last step times r / (1 - r), r floored over the last three ratios) rather than on the last step itself; near the growth-impatience edge r is close to one and the last step understates the remaining distance by 40 to 160 times, so the default rule ('step', unchanged) stops with consumption 1e-4 to 1e-3 from the fixed point at the default tolerance while the new rule brings it under 1e-6 for 1.05 to 1.5 times the cycles. `report_convergence=True` attaches a report to the agent and to `solution[0]` (and prints it under verbose): the last step, the contraction rate and the implied distance, and for `IndShockConsumerType` the two target levels of market resources (E[m'|m] = m, and the mortality-adjusted level at which the population's mean is stationary under perpetual youth), the knots spanning each, the last step and the implied distance there, and a flag when a target lies above the grid; the targets come from a sign test along the knots (compare (m_i - E[theta]) / Rbar with a_i, Rbar the growth-corrected return, mortality-adjusted for the population target), exact between knots because the consumption function is linear there. Measured on the default and two quarterly calibrations the largest step always sits at the top of the grid, where the ergodic mass is nil, while the knots at the target are converged orders of magnitude tighter; the report makes that visible. Under a kinked interest rate each knot takes the factor that applies to its assets. The report does not compute the targets, and says so in a note, for state-dependent solutions, without income shocks, with a risky asset, for the representative agent, and for a solution without `cFunc`; with a risky asset and for the representative agent a target exists, but its location is not yet worked out. The implied distance is zero after a zero step, and not available (None, with a note) when the last steps show no contraction; `stopping_rule='contraction'` then falls back on the step rule, and the report says so.
#### Release Notes

This is a moderately sized release with several exciting new features, as well as many small improvements and fixes.
Most of the breaking changes (see below) are very small adjustments to parameter names or formats; two functions also had their name change.
The only significant breaking change is a reworking of the interaction between `AgentType` instances and their associated `Market` with respect to aggregate-level parameters.

The new features are headlined by the addition of two models with consumption habits in the new `ConsHabitModel` module.
Additionally, HARK's automatic HA-SSJ construction method has been extended to life-cycle models, rather than only infinite horizon models.

There are some breaking changes:

- `AgentType` subclasses that had a `get_economy_data` method now use the general `AgentType.get_market_params` method, which exactly replicates their prior operation. See #1719
- As a consequence of the above, random seeds on the distributions of some `AgentType` subclasses will change because the order in which they are created during instantiation has changed.
- Parameter `PortfolioBool` has been deprecated. To allow portfolio choice for `RiskyAssetConsumerType`, just set `RiskyShareFixed=None`. #1740
- The parameter `BeqCRRA` has been deprecated; agents with a warm glow bequest motive must use the same CRRA as their ordinary utility function. #1758
- "Terminal bequest parameters" have been deprecated; agents have the same bequest motive in period T as they do in all other periods. #1758
- `calc_expectation` has been renamed to `expected_with_loop`; use `expected` and pass `vectorized=False` for this functionality. #1763
- The argument `dist` in `expected` has been renamed to `dstn`. #1763
- The function `make_exponential_grid` has been renamed to `make_polynomial_grid` to reduce confusion with `make_grid_exp_mult`. #1762

#### Major Changes

- The new way to set up `AgentType` instances with an associated `Market` is to create them (with the agents in the `Market`'s `agents` attribute), then invoke the `Market`'s new `give_agent_params()` method. #1719
- The above method calls each `agent`'s `get_market_params()` method, which references the `market_vars` class attribute for the names of objects to take from the associated `Market`.
- All interpolator classes now have default derivative methods using finite differences. These are fallback methods, and are already overridden by most subclasses. #1723
- New consumption-saving model with habit formation has been added; extends IndShockConsumerType model. #1739
- Added habit-formation model with portfolio allocation, along with example notebooks. #1748
- Simulator class has new method `simulate_shock_by_grids` to perturb the steady state distribution and then simulate by matrix transition methods. #1754
- Simplify parameters in `ConsBequestModel.py` to eliminate "terminal" bequest parameters and different CRRA for bequests than consumption. #1758
- The `make_basic_SSJ` method can now handle life-cycle models (`cycles=1`) as well as standard infinite horizon models. #1718

#### Minor Changes

- The special constructor `get_it_from` can now interpret the referenced attribute being a single value (any numeric or string) and will simply copy it to the new name. #1719
- A `Market`'s `calc_dynamics` function/method can now use arguments other than those named in `track_vars`; HARK will look for those names as attributes of the `Market`. #1719
- The _derY method for `LowerEnvelope2D` and `LowerEnvelope3D` were previously bugged and returned nonsense, now fixed. #1723
- Updated syntax in a few places that tried to convert singleton array to a float, to ensure compatibility with NumPy 2.4+ #1725
- Add new income shock constructor that incorporates Velasquez-Giraldo's representation of medical expenses as negative transitory income shocks. #1724
- Add parameter dictionary with Fulford and Low's estimates for *all* expenses (not just medical) for use by MedShockConsumerType. #1724
- Refactoring of representative agent model solver and the "labeled" submodule. #1727
- Example notebooks for all models with portfolio choice have been significantly expanded and improved. #1740
- Example notebooks for models in `ConsAggShockModel.py` have been improved and expanded from their prior form. #1738
- The `labels` argument now works as intended with `distribution.expected`. #1742
- Example notebook `Transition_Matrix_Example.ipynb` has been cleaned up and expanded. #1744
- `AggIndMarkovConsumerType` added for models with both aggregate (shared) and idiosyncratic discrete states; `KrusellSmithType` refactored to extend it. #1747
- Light safety fixes to the new `HabitConsumerType`. #1753
- Example notebooks for models in `ConsBequestModel.py` have been improved and expanded from their prior form. #1754
- Example notebooks for KinkedRconsumerType, MarkovConsumerType, LaborIntMargConsumerType, and TractableBufferStockConsumerType have been improved and expanded. #1743
- Handling of income shocks for model "newborns" has been made consistent across models, with transitory shocks optional. #1760
- Tests added to handle a variety of unusual corner cases. #1761
- Computing expectations now always uses `expected`; if the function cannot accept vector arguments, pass `vectorized=False`. #1763
- Matrix transition methods (including HA-SSJ) now support multi-exponential grids, as well as fully custom grids. #1762
- `HARK.interpolation` refactored to reduce repetition and code clutter. #1765
- Small documentation notebook for life-cycle HA-SSJ construction has been added. #1718
- `HARK.simulator` and experimental Monte Carlo submodule refactored to reduce repetition. #1766
- `HARK.distributions` refactored to reduce repetition and improve structures. #1767
- Additional refactoring in `Labeled`, `SSJutils`, `utilities`, and `metric` to reduce code repetition. #1768


### 0.17.1

Release Date: February 2, 2026

#### Release Notes

This is a relatively small release that includes various adjustments and improvements (see Minor Changes), as well as several new features and an algebraic revision to some models (Major Changes).

There are some breaking changes:

- The `exact_match` option for `DiscreteDistribution.draw` has been renamed to `shuffle`, and its behavior has changed slightly. See #1691.
- Both `AgentType` subclasses in ConsPrefShockModel have had their utility function adjusted, moving the preference shock inside the CRRA term. See #1708.
- If `calc_expectation` is used with a `DiscreteDistributionLabeled`, the function must reference indices of the distribution by name, not position number. See #1713.
- Method `NewKeynesianConsumerType.compute_steady_state` has been renamed to `compute_pe_steady_state`. See #1711.

#### Major Changes

- Added `find_target` method to `AgentType`, automating search for target value of state variables. [#1698](https://github.com/econ-ark/HARK/pull/1698)
- Utility function for `PrefShockConsumerType` and `KinkyPrefConsumerType` was algebraically rearranged. There is no functional difference, but the scale of preference shocks that yields a given level of consumption variation will be different. [#1708](https://github.com/econ-ark/HARK/pull/1708/)
- The format of the utility function for `MedShockConsumerType` has been revised; prior distributions of MedShk will need to be adjusted. See #1706.
- The policy function representation for `MedShockConsumerType` has been revised, and old classes have been moved to LegacyOOsolvers.
- The utility function for `MedShockConsumerType` has been algebraically rearranged, moving MedShk inside of the second CRRA term and adding a new parameter MedShift (default near zero). [#1706](https://github.com/econ-ark/HARK/pull/1706)
- Function `plot_func_slices` has been added to `HARK.utilities` for convenient in-line plotting of multivariate functions [#1695](https://github.com/econ-ark/HARK/pull/1695)
- New method `AgentType.export_to_df` added to flexibly export simulated `history` to a `pandas.DataFrame`. [#1712](https://github.com/econ-ark/HARK/pull/1712)

#### Minor Changes

- Revised `exact_match` option for `DiscreteDistribution.draw` to `shuffle` to be more robust to population draw size. [#1691](https://github.com/econ-ark/HARK/pull/1691)
- multi_thread_commands[_fake] no longer requires empty parentheses to be included with each method name (now optional). [#1692](https://github.com/econ-ark/HARK/pull/1692)
- Added __repr__ method for DiscreteDistribution (and subclasses) to display basic information about itself.
- All AgentTypes now have sensible defaults for track_vars if none is provided. [#1693](https://github.com/econ-ark/HARK/pull/1693)
- `AgentType.unpack` and the new simulation structure appropriately handle solutions represented as dictionaries. [#1709](https://github.com/econ-ark/HARK/pull/1709)
- `calc_expectation` now works with `DiscreteDistributionLabeled` instances when `func` references RVs by name, but *not* by position numbers. [#1713](https://github.com/econ-ark/HARK/pull/1713)
- Repository now includes AI prompts to aid users when updating their project code from one version of HARK to another. [#1696](https://github.com/econ-ark/HARK/pull/1696)
- 2D, 3D, and 4D interpolator classes no longer require that their arguments have the same size/shape; now they must only be jointly broadcastable. [#1701](https://github.com/econ-ark/HARK/pull/1701)
- Method name change for `NewKeynesianConsumerType`: `compute_steady_state` is now `compute_pe_steady_state`. [#1711](https://github.com/econ-ark/HARK/pull/1711)
- Life-cycle parameter calibrations from Carroll 1997 (QJE) have been added to `ConsIndShockModel`. [#1715](https://github.com/econ-ark/HARK/pull/1715)


### 0.17.0

Release Date: January 4, 2026

#### Release Notes

This release has many small improvements and fixes to existing HARK capabilities, listed below under Minor Changes. It also includes expanded and improved documentation/learning materials in examples/Gentle-Intro. To copy those example notebooks into a local working directory for easy use, simply execute these two commands in a Python environment and then follow the prompts:

`from HARK import install_examples`
`install_examples()`

Four new consumption-saving models have been added, listed below under Major Changes.

There are some breaking changes:

- TimeVaryingDiscreteDistribution has been removed; use IndexDistribution instead, and see #1592.
- FixedPortfolioShareRiskyAssetConsumerType is removed, but now incorporated as RiskyAssetConsumerType with PortfolioBool=False. Default behavior of latter class is unchanged; see #1607.
- The content of HARK.parallel has been moved to HARK.core, and the former is deprecated. Import from HARK.core and see #1614.
- parse_ssa_life_table now returns one fewer survival probability by default, to match output length of parse_income_spec; pass terminal=True to restore old behavior. Argument min_age has been renamed to age_min for consistency. See #1629.
- The parameter tau in RiskyContribModel has been renamed to WithdrawTax to match HARK notation style; see #1639.
- Simulation method get_Rfree() has been renamed to get_Rport(), but no functional changes; see #1646.
- The parameter DeprFac has been renamed to DeprRte to reflect its actual usage.
- All distributions now default to using a random seed if none is provided. If your code relied on HARK defaulting to a specific seed, it will not reproduce exactly. See #1641.
- The function apply_flat_income_tax has been removed, but it has not been used at all since 2016.
- Content from ConsLabeledModel has been split up into files in the Labeled submodule. See #1684.

#### Major Changes

- Basic health investment model added in new module ConsHealthModel. [#1567](https://github.com/econ-ark/HARK/pull/1567)
- Extensive margin medical care choice model added to ConsMedModel. [#1595](https://github.com/econ-ark/HARK/pull/1595)
- TRP-style wealth-in-utility model *without* portfolio choice added in new module ConsWealthUtilityModel. [#1634](https://github.com/econ-ark/HARK/pull/1634)
- "Capitalist spirit" style wealth-in-utility model added in new module ConsWealthUtilityModel. [#1634](https://github.com/econ-ark/HARK/pull/1634)

#### Minor Changes

- Fixed terminal solution initialization in IndShockConsumerTypeFast for proper numba compatibility, added CRRA=1 validation with clear error message, and expanded test coverage. [#1649](https://github.com/econ-ark/HARK/pull/1649)
- Turns off use_infimum feature in ConsIndShock solver because it did not work properly when vFunc=True [#1589](https://github.com/econ-ark/HARK/pull/1589)
- Consolidates `TimeVaryingDiscreteDistribution` into `IndexDistribution`. For time-varying discrete behavior, use `IndexDistribution(distributions=[...])`. [#1592](https://github.com/econ-ark/HARK/pull/1592)
- Krusell-Smith model guide added to documentation. [#1594](https://github.com/econ-ark/HARK/pull/1594)
- Added additional options and simplified syntax for non-default constructors when instantiating agents. [#1591](https://github.com/econ-ark/HARK/pull/1591)
- Added options for custom indexer and pre-computation of coefficients to LinearInterp. [#1593](https://github.com/econ-ark/HARK/pull/1593)
- Fixed bug that prevented combine_indep_dstn from working with Bernoulli distributions. [#1581](https://github.com/econ-ark/HARK/pull/1581)
- Introductory / instructional notebooks significantly expanded. [#1597](https://github.com/econ-ark/HARK/pull/1597)
- Lognormal discrete approximation math has been simplified. [#1598](https://github.com/econ-ark/HARK/pull/1598)
- Directory structure for consumption-saving examples regularized. [#1596](https://github.com/econ-ark/HARK/pull/1596)
- Fixed share model has been combined with RiskyAssetConsumerType's PortfolioBool=False option. [#1607](https://github.com/econ-ark/HARK/pull/1607)
- Deprecate HARK.parallel, moving the three functions there to HARK.core. [#1614](https://github.com/econ-ark/HARK/pull/1614)
- Test coverage expanded to cover almost all content #1606 #1610 #1617 #1619 #1623 #1624 #1625 #1626 #1628 #1684
- Consumption-saving models now aliased at HARK.models and HARK.ConsumptionSaving; some calibration tools also aliased at HARK.Calibration [#1629](https://github.com/econ-ark/HARK/pull/1629)
- AgentType.solve() can be passed postsolve=False to skip post-processing call to post_solve(). [#1631](https://github.com/econ-ark/HARK/pull/1631)
- The /examples directory can be copied to a directory of user's choice with HARK.install_examples() [#1630](https://github.com/econ-ark/HARK/pull/1630)
- Improved and expanded features for Parameters class in HARK.core [#1627](https://github.com/econ-ark/HARK/pull/1627)
- Fixed the representation of the terminal period solution in ConsPrefShock [#1638](https://github.com/econ-ark/HARK/pull/1638)
- Renamed tau to WithdrawTax in RiskyContribModel [#1639](https://github.com/econ-ark/HARK/pull/1639)
- Valid bounds checking on make_grid_exp_mult [#1640](https://github.com/econ-ark/HARK/pull/1640)
- Ensure utility functions return NaN for negative consumption [#1640](https://github.com/econ-ark/HARK/pull/1640)
- Fixed a bug with resetting the RNG of IndexDistributions, restoring replicability of simulations [#1643](https://github.com/econ-ark/HARK/pull/1643)
- Legacy simulation methods now use get_Rport() instead of get_Rfree() [#1646](https://github.com/econ-ark/HARK/pull/1646)
- Fixed a bug that occured when changing an AgentType's AgentCount attribute after simulating [#1647](https://github.com/econ-ark/HARK/pull/1647)
- Add describe_distance() method to MetricObject, generating text description of how "distance" is calculated for an object [#1648](https://github.com/econ-ark/HARK/pull/1648)
- Default behavior of seeds for distribution classes has been revised. [#1641](https://github.com/econ-ark/HARK/pull/1641)
- Terminal solution representation for the "fast" solvers (using numba) has been cleaned up. [#1649](https://github.com/econ-ark/HARK/pull/1649)
- Refactored ConsLabeledModel to use new HARK.Labeled subpackage with modular architecture (config, factories, transitions, solvers, solution, agents). Added comprehensive input validation, runtime warnings for numerical issues, and expanded test coverage. [#1650](https://github.com/econ-ark/HARK/pull/1650)


### 0.16.1

Release Date: July 24, 2025

This release includes various small changes and improvements, as well as one significant new feature: (almost) all AgentType subclasses can now construct HA-SSJs (for use with the sequence_jacobian toolkit) in standard infinite horizon problems for arbitrary shock variables and arbitrary model outputs. This capability is powered by a new simulation structure that uses YAML-based model files to define dynamics, which in turn can be used to automatically transform HARK's model solution representations (policy functions over continuous spaces) into the grid-based representation needed for efficient computation of the fake news algorithm. Don't worry, that all happens under the hood.

See documentation notebooks in /examples/SequenceSpaceJacobians/ . The capabilities of our SSJ calculator will be expanded in the near future to include lifecycle models.

#### Major Changes

- Adds a new simulator structure based on YAML model files, replicating legacy simulation results [#1545](https://github.com/econ-ark/HARK/pull/1545)
- Can convert solved HARK models into transition matrix-based discretized grid representations [#1545](https://github.com/econ-ark/HARK/pull/1545)
- Can produce sequence-space Jacobians for infinite horizon problems for all HARK AgentType subclasses for which this is appropriate [#1545](https://github.com/econ-ark/HARK/pull/1545)

#### Minor Changes

- Allows lifecycle models to be solved backward starting from non-terminal period (with custom solution) [#1545](https://github.com/econ-ark/HARK/pull/1545)
- Adds new interpolator class IndexedInterp with alternative notation for functions with mixed discrete-continuous domain [#1545](https://github.com/econ-ark/HARK/pull/1545)
- New notebook with tutorial for (old and new) simulation methods [#1545](https://github.com/econ-ark/HARK/pull/1545)
- Constructor make_grid_exp_mult allows linearly spaced grid with timestonest=-1 [#1545](https://github.com/econ-ark/HARK/pull/1545)
- Adds documentation for new simulator structure and basic SSJ calculator [#1545](https://github.com/econ-ark/HARK/pull/1545)
- Fixed a rare bug that could occur with unusual constructor dependencies resulting in incomplete updates. [#1575](https://github.com/econ-ark/HARK/pull/1575/)
- Added a reference to a trivial constructor that was missing from the WealthPortfolio model. [#1583](https://github.com/econ-ark/HARK/pull/1583)
- Documentation files have been moved from /Documentation/ to /docs/ [#1579](https://github.com/econ-ark/HARK/pull/1579)
- All tests have been consolidated into a single directory, rather than being scattered about. [#1578](https://github.com/econ-ark/HARK/pull/1578)
- Add a special README so that the robots know we're on their side when the singularity arrives. [#1577](https://github.com/econ-ark/HARK/pull/1577)


### 0.16.0

Release Date: June 9, 2025

The items listed as "Developmental Features" are an independent system that is not connected to HARK's existing model structure.

The most likely code-breaking change in this release is the reorganization of `HARK.distribution`. If your project code tells you that it can't find the module `HARK.distribution`, just change the import name to `HARK.distributions` (note the plural s).

Additionally, several parameters have been lightly renamed:

aNrmInitMean --> kLogInitMean
aNrmInitStd --> kLogInitStd
pLvlInitMean --> pLogInitMean
pLvlInitStd --> pLogInitStd

Finally, the legacy option for Rfree to be time-invariant has been removed from most models to allow the code to be simplified. If you used time-invariant Rfree, you will need to change your parameterization from Rfree = Rfree_value to T_cycle*[Rfree_value].

#### Major Changes

- Reorganizes the `HARK.distribution` file into `HARK.distributions` submodule with various files for readability and extensibility [#1496](https://github.com/econ-ark/HARK/pull/1496)
- Regularizes `AgentType` initialization methods and moves all constructed model objects to `constructors` [#1529](https://github.com/econ-ark/HARK/pull/1529) and [#1530](https://github.com/econ-ark/HARK/pull/1529)

#### Developmental Features

- Adds a discretize method to DBlocks and RBlocks [#1460](https://github.com/econ-ark/HARK/pull/1460)
- Allows structural equations in model files to be provided in string form [#1427](https://github.com/econ-ark/HARK/pull/1427)
- Introduces `HARK.parser' module for parsing configuration files into models [#1427](https://github.com/econ-ark/HARK/pull/1427)
- Allows construction of shocks with arguments based on mathematical expressions [#1464](https://github.com/econ-ark/HARK/pull/1464)
- YAML configuration file for the normalized consumption and portolio choice [#1465](https://github.com/econ-ark/HARK/pull/1465)

#### Minor Changes

- Fixes bug in `AgentPopulation` that caused discretization of distributions to not work. [#1275](https://github.com/econ-ark/HARK/pull/1275)
- Adds support for distributions, booleans, and callables as parameters in the `Parameters` class. [#1387](https://github.com/econ-ark/HARK/pull/1387)
- Removes a specific way of accounting for ``employment'' in the idiosyncratic-shocks income process. [#1473](https://github.com/econ-ark/HARK/pull/1473)
- Adds income process constructor for the discrete Markov state consumption-saving model. [#1484](https://github.com/econ-ark/HARK/pull/1484)
- Changes the behavior of make_lognormal_RiskyDstn so that the standard deviation represents the standard deviation of log(returns)
- Adds detailed parameter and LaTeX documentation to most models.
- Add PermGroFac constructor that explicitly combines idiosyncratic and aggregate sources of growth. [1489](https://github.com/econ-ark/HARK/pull/1489)
- Suppress warning from calc_stable_points when it would be raised by inapplicable AgentType subclasses. [1493](https://github.com/econ-ark/HARK/pull/1493)
- Fixes notation errors in IndShockConsumerType.make_euler_error_func from prior changes. [1495](https://github.com/econ-ark/HARK/pull/1495)
- Fixes typos in IdentityFunction interpolator class. [1492](https://github.com/econ-ark/HARK/pull/1492)
- Expands functionality of Cobb-Douglas aggregator for CRRA utility. [1363](https://github.com/econ-ark/HARK/pull/1363)
- Improved tracking of the bounds of support for distributions, and (some) solvers now respect those bounds when computing the "worst outcome". [1524](https://github.com/econ-ark/HARK/pull/1524)
- Adds a new function for using Tauchen's method to approximate an AR1 process. [#1521](https://github.com/econ-ark/HARK/pull/1521)
- Adds additional functionality to the CubicHermiteInterp class, imported from scipy.interpolate. [#1020](https://github.com/econ-ark/HARK/pull/1020/)
- Allows users to pass a generic solution object to agent solvers to be used as the initial condition of backward induction. [#1543](https://github.com/econ-ark/HARK/pull/1543)
- Adds support for Python 3.13 and related package updates. [#1549](https://github.com/econ-ark/HARK/pull/1549)
- Move sim_birth methods to constructed distributions, lightly rename parameters. [#1553](https://github.com/econ-ark/HARK/pull/1553)
- Cleans up warnings for the distance metric and prevents simulation history from being returned as output. [#1563](https://github.com/econ-ark/HARK/pull/1563)
- Assorted small code cleanup tasks proposed by codex. [#1555] [#1556] [#1557] [#1558] [#1559] [#1560] [#1561] [#1562]
- Updated and expanded documentation of sequence space Jacobian examples. [#1564] [#1568] [#1501] [#1490] [#1481] [#1475]
- Improved documentation of cycles and timing of microeconomic models. [#1571](https://github.com/econ-ark/HARK/pull/1571)

### 0.15.1

Release Date: June 15, 2024

This minor release was produced prior to CEF 2024 to enable public usage of HARK with the SSJ toolkit.

#### Major Changes

none

#### Minor Changes

- Adds example of integration of HARK with SSJ toolkit. [#1447](https://github.com/econ-ark/HARK/pull/1447)
- Maintains compatibility between EconForge interpolation and numba [#1457](https://github.com/econ-ark/HARK/pull/1457)
- Renanmes 'SSJ_example' to 'HANKFiscal_example' so that it is more informative. [#1509](https://github.com/econ-ark/HARK/pull/1509)

### 0.15.0

Release Date: June 4, 2024

Note: Due to major changes on this release, you may need to adjust how AgentTypes are instantiated in your projects using HARK. If you are manually constructing "complicated" objects like MrkvArray, they should be assigned to your instances *after* initialization, not passed as part of the parameter dictionary. See also the new constructor methodology for how to pass parameters for such constructed inputs.

This release drops support for Python 3.8 and 3.9, consistent with SPEC 0, and adds support for Python 3.11 and 3.12. We expect that all HARK features still work with the older versions, but they are no longer part of our testing regimen.

#### Major Changes

- Drop official support for Python 3.8 and 3.9, add support for 3.11 and 3.12. [#1415](https://github.com/econ-ark/HARK/pull/1415)
- Replace object-oriented solvers with single function versions. [#1394](https://github.com/econ-ark/HARK/pull/1394)
- Object-oriented solver code has been moved to /HARK/ConsumptionSaving/LegacyOOsolvers.py, for legacy support of downstream projects.
- AgentTypeMonteCarloSimulator now requires model shock, parameter, and dynamics information to be organized into 'blocks'. The DBlock object is introduced. [#1411](https://github.com/econ-ark/HARK/pull/1411)
- RBlock object allows for recursive composition of DBlocks in models, as demonstrated by the AgentTypeMonteCarloSimulator [#1417](https://github.com/econ-ark/HARK/pull/1417/)
- Transtion, reward, state-rule value function, decision value function, and arrival value function added to DBlock [#1417](https://github.com/econ-ark/HARK/pull/1417/)
- All methods that construct inputs for solvers are now functions that are specified in the dictionary attribute `constructors`. [#1410](https://github.com/econ-ark/HARK/pull/1410)
- Such constructed inputs can use alternate parameterizations / formats by changing the `constructor` function and providing its arguments in `parameters`.
- Move `HARK.datasets` to `HARK.Calibration` for better organization of data and calibration tools. [#1430](https://github.com/econ-ark/HARK/pull/1430)

#### Minor Changes

- Add option to pass pre-built grid to `LinearFast`. [1388](https://github.com/econ-ark/HARK/pull/1388)
- Moves calculation of stable points out of ConsIndShock solver, into method called by post_solve [#1349](https://github.com/econ-ark/HARK/pull/1349)
- Adds cubic spline interpolation and value function construction to "warm glow bequest" models.
- Fixes cubic spline interpolation for ConsMedShockModel.
- Moves computation of "stable points" from inside of ConsIndShock solver to a post-solution method. [#1349](https://github.com/econ-ark/HARK/pull/1349)
- Corrects calculation of "human wealth" under risky returns, providing correct limiting linear consumption function. [#1403](https://github.com/econ-ark/HARK/pull/1403)
- Removed 'parameters' from new block definitions; these are now 'calibrations' provided separately.
- Create functions for well-known and repeated calculations in single-function solvers. [1395](https://github.com/econ-ark/HARK/pull/1395)
- Re-work WealthPortfolioSolver to use approximate EGM method [#1404](https://github.com/econ-ark/HARK/pull/1404)
- Default parameter dictionaries for AgentType subclasses have been "flattened": all parameters appear in one place for each model, rather than inheriting from parent models' dictionaries. The only exception is submodels *within* a file when only 1 or 2 parameters are added or changed. [#1425](https://github.com/econ-ark/HARK/pull/1425)
- Fix minor bug in `HARK.distributions.Bernoulli` to allow conversion into `DiscreteDistributionLabeled`. [#1432](https://github.com/econ-ark/HARK/pull/1432)

### 0.14.1

Release date: February 28, 2024

#### Major Changes

none

#### Minor Changes

- Fixes a bug in make_figs arising from the metadata argument being incompatible with jpg. [#1386](https://github.com/econ-ark/HARK/pull/1386)
- Reverts behavior of the repr method of the Model class, so that long strings aren't generated. Full description is available with describe(). [#1390](https://github.com/econ-ark/HARK/pull/1390)

### 0.14.0

Release Date: February 12, 2024

#### Major Changes

- Adds `HARK.core.AgentPopulation` class to represent a population of agents with ex-ante heterogeneous parametrizations as distributions. [#1237](https://github.com/econ-ark/HARK/pull/1237)
- Adds `HARK.core.Parameters` class to represent a collection of time varying and time invariant parameters in a model. [#1240](https://github.com/econ-ark/HARK/pull/1240)
- Adds `HARK.simulation.monte_carlo` module for generic Monte Carlo simulation functions using Python model configurations. [1296](https://github.com/econ-ark/HARK/pull/1296)

#### Minor Changes

- Adds option `sim_common_Rrisky` to control whether risky-asset models draw common or idiosyncratic returns in simulation. [#1250](https://github.com/econ-ark/HARK/pull/1250),[#1253](https://github.com/econ-ark/HARK/pull/1253)
- Addresses [#1255](https://github.com/econ-ark/HARK/issues/1255). Makes age-varying stochastic returns possible and draws from their discretized version. [#1262](https://github.com/econ-ark/HARK/pull/1262)
- Fixes bug in the metric that compares dictionaries with the same keys. [#1260](https://github.com/econ-ark/HARK/pull/1260)

### 0.13.0

Release Date: February 16, 2023

#### Major Changes

- Updates the DCEGM tools to address the flaws identified in [issue #1062](https://github.com/econ-ark/HARK/issues/1062). PR: [1100](https://github.com/econ-ark/HARK/pull/1100).
- Updates `IndexDstn`, introducing the option to use an existing RNG instead of creating a new one, and creating and storing all the conditional distributions at initialization. [1104](https://github.com/econ-ark/HARK/pull/1104)
- `make_shock_history` and `read_shocks == True` now store and use the random draws that determine newborn's initial states [#1101](https://github.com/econ-ark/HARK/pull/1101).
- `FrameModel` and `FrameSet` classes introduced for more modular construction of framed models. `FrameAgentType` dedicated to simulation. [#1117](https://github.com/econ-ark/HARK/pull/1117)
- General control transitions based on decision rules in `FrameAgentType`. [#1117](https://github.com/econ-ark/HARK/pull/1117)
- Adds `distr_of_function` tool to calculate the distribution of a function of a discrete random variable. [#1144](https://github.com/econ-ark/HARK/pull/1144)
- Changes the `DiscreteDistribution` class to allow for arbitrary array-valued random variables. [#1146](https://github.com/econ-ark/HARK/pull/1146)
- Adds `IndShockRiskyAssetConsumerType` as agent which can invest savings all in safe asset, all in risky asset, a fixed share in risky asset, or optimize its portfolio. [#1107](https://github.com/econ-ark/HARK/issues/1107)
- Updates all HARK models to allow for age-varying interest rates. [#1150](https://github.com/econ-ark/HARK/pull/1150)
- Adds `DiscreteDistribution.expected` method which expects vectorized functions and is faster than `HARK.distributions.calc_expectation`. [#1156](https://github.com/econ-ark/HARK/pull/1156)
- Adds `DiscreteDistributionXRA` class which extends `DiscreteDistribution` to allow for underlying data to be stored in a `xarray.DataArray` object. [#1156](https://github.com/econ-ark/HARK/pull/1156)
- Adds keyword argument `labels` to `expected()` when using `DiscreteDistributionXRA` to allow for expressive functions that use labeled xarrays. [#1156](https://github.com/econ-ark/HARK/pull/1156)
- Adds a wrapper for [`interpolation.py`](https://github.com/EconForge/interpolation.py) for fast multilinear interpolation. [#1151](https://github.com/econ-ark/HARK/pull/1151)
- Adds support for the calculation of dreivatives in the `interpolation.py` wrappers. [#1157](https://github.com/econ-ark/HARK/pull/1157)
- Adds class `DecayInterp` to `econforgeinterp.py`. It implements interpolators that "decay" to some limiting function when extrapolating. [#1165](https://github.com/econ-ark/HARK/pull/1165)
- Add methods to non stochastically simulate an economy by computing transition matrices. Functions to compute transition matrices and ergodic distribution have been added [#1155](https://github.com/econ-ark/HARK/pull/1155).
- Fixes a bug that causes `t_age` and `t_cycle` to get out of sync when reading pre-computed mortality. [#1181](https://github.com/econ-ark/HARK/pull/1181)
- Adds Methods to calculate Heterogenous Agent Jacobian matrices. [#1185](https://github.com/econ-ark/HARK/pull/1185)
- Enhances `combine_indep_dstns` to work with labeled distributions (`DiscreteDistributionLabeled`). [#1191](https://github.com/econ-ark/HARK/pull/1191)
- Updates the `numpy` random generator from `RandomState` to `Generator`. [#1193](https://github.com/econ-ark/HARK/pull/1193)
- Turns the income and income+return distributions into `DiscreteDistributionLabeled` objects. [#1189](https://github.com/econ-ark/HARK/pull/1189)
- Creates `UtilityFuncCRRA` which is an object oriented utility function with a coefficient of constant relative risk aversion and includes derivatives and inverses. Also creates `UtilityFuncCobbDouglas`, `UtilityFuncCobbDouglasCRRA`, and `UtilityFuncConstElastSubs`. [#1168](https://github.com/econ-ark/HARK/pull/1168)
- Reorganizes `HARK.distributions`. All distributions now inherit all features from `scipy.stats`. New `ContinuousFrozenDistribution` and `DiscreteFrozenDistribution` to use `scipy.stats` distributions not yet implemented in HARK. New `Distribution.discretize(N, method = "***")` replaces `Distribution.approx(N)`. New `DiscreteDistribution.limit` attribute describes continuous origin and discretization method. [#1197](https://github.com/econ-ark/HARK/pull/1197).
- Creates new class of _labeled_ models under `ConsLabeledModel` that use xarray for more expressive modeling of underlying mathematical and economics variables. [#1177](https://github.com/econ-ark/HARK/pull/1177)

#### Minor Changes

- Updates the lognormal-income-process constructor from `ConsIndShockModel.py` to use `IndexDistribution`. [#1024](https://github.com/econ-ark/HARK/pull/1024), [#1115](https://github.com/econ-ark/HARK/pull/1115)
- Allows for age-varying unemployment probabilities and replacement incomes with the lognormal income process constructor. [#1112](https://github.com/econ-ark/HARK/pull/1112)
- Option to have newborn IndShockConsumerType agents with a transitory income shock in the first period. Default is false, meaning they only have a permanent income shock in period 1 and permanent AND transitory in the following ones. [#1126](https://github.com/econ-ark/HARK/pull/1126)
- Adds `benchmark` utility to profile the performance of `HARK` solvers. [#1131](https://github.com/econ-ark/HARK/pull/1131)
- Fixes scaling bug in Normal equiprobable approximation method. [1139](https://github.com/econ-ark/HARK/pull/1139)
- Removes the extra-dimension that was returned by `calc_expectations` in some instances. [#1149](https://github.com/econ-ark/HARK/pull/1149)
- Adds `HARK.distributions.expected` alias for `DiscreteDistribution.expected`. [#1156](https://github.com/econ-ark/HARK/pull/1156)
- Renames attributes in `DiscreteDistribution`: `X` to `atoms` and `pmf` to `pmv`. [#1164](https://github.com/econ-ark/HARK/pull/1164), [#1051](https://github.com/econ-ark/HARK/pull/1151), [#1159](https://github.com/econ-ark/HARK/pull/1159).
- Remove or replace automated tests that depend on brittle simulation results. [#1148](https://github.com/econ-ark/HARK/pull/1148)
- Updates asset grid constructor from `ConsIndShockModel.py` to allow for linearly-spaced grids when `aXtraNestFac == -1`. [#1172](https://github.com/econ-ark/HARK/pull/1172)
- Renames `DiscreteDistributionXRA` to `DiscreteDistributionLabeled` and updates methods [#1170](https://github.com/econ-ark/HARK/pull/1170)
- Renames `HARK.numba` to `HARK.numba_tools` [#1183](https://github.com/econ-ark/HARK/pull/1183)
- Adds the RNG seed as a property of `DiscreteDistributionLabeled` [#1184](https://github.com/econ-ark/HARK/pull/1184)
- Updates the `approx` method of `HARK.distributions.Uniform` to include the endpoints of the distribution with infinitesimally small (zero) probability mass. [#1180](https://github.com/econ-ark/HARK/pull/1180)
- Refactors tests to incorporate custom precision `HARK_PRECISION = 4`. [#1193](https://github.com/econ-ark/HARK/pull/1193)
- Cast `DiscreteDistribution.pmv` attribute as a `np.ndarray`. [#1199](https://github.com/econ-ark/HARK/pull/1199)
- Update structure of dynamic interest rate. [#1221](https://github.com/econ-ark/HARK/pull/1221)

### 0.12.0

Release Date: December 14, 2021

#### Major Changes

- FrameAgentType for modular definitions of agents [#865](https://github.com/econ-ark/HARK/pull/865) [#1064](https://github.com/econ-ark/HARK/pull/1064)
- Frame relationships with backward and forward references, with plotting example [#1071](https://github.com/econ-ark/HARK/pull/1071)
- PortfolioConsumerFrameType, a port of PortfolioConsumerType to use Frames [#865](https://github.com/econ-ark/HARK/pull/865)
- Input parameters for cyclical models now indexed by t [#1039](https://github.com/econ-ark/HARK/pull/1039)
- A IndexDistribution class for representing time-indexed probability distributions [#1018](https://github.com/econ-ark/HARK/pull/1018/).
- Adds new consumption-savings-portfolio model `RiskyContrib`, which represents an agent who can save in risky and risk-free assets but faces
  frictions to moving funds between them. To circumvent these frictions, he has access to an income-deduction scheme to accumulate risky assets.
  PR: [#832](https://github.com/econ-ark/HARK/pull/832). See [this forthcoming REMARK](https://github.com/Mv77/RiskyContrib) for the model's details.
- 'cycles' agent property moved from constructor argument to parameter [#1031](https://github.com/econ-ark/HARK/pull/1031)
- Uses iterated expectations to speed-up the solution of `RiskyContrib` when income and returns are independent [#1058](https://github.com/econ-ark/HARK/pull/1058).
- `ConsPortfolioSolver` class for solving portfolio choice model replaces `solveConsPortfolio` method [#1047](https://github.com/econ-ark/HARK/pull/1047)
- `ConsPortfolioDiscreteSolver` class for solving portfolio choice model when allowed share is on a discrete grid [#1047](https://github.com/econ-ark/HARK/pull/1047)
- `ConsPortfolioJointDistSolver` class for solving portfolio chioce model when the income and risky return shocks are not independent [#1047](https://github.com/econ-ark/HARK/pull/1047)

#### Minor Changes

- Using Lognormal.from_mean_std in the forward simulation of the RiskyAsset model [#1019](https://github.com/econ-ark/HARK/pull/1019)
- Fix bug in DCEGM's primary kink finder due to numpy no longer accepting NaN in integer arrays [#990](https://github.com/econ-ark/HARK/pull/990).
- Add a general class for consumers who can save using a risky asset [#1012](https://github.com/econ-ark/HARK/pull/1012/).
- Add Boolean attribute 'PerfMITShk' to consumption models. When true, allows perfect foresight MIT shocks to be simulated. [#1013](https://github.com/econ-ark/HARK/pull/1013).
- Track and update start-of-period (pre-income) risky and risk-free assets as states in the `RiskyContrib` model [1046](https://github.com/econ-ark/HARK/pull/1046).
- distribute_params now uses assign_params to create consistent output [#1044](https://github.com/econ-ark/HARK/pull/1044)
- The function that computes end-of-period derivatives of the value function was moved to the inside of `ConsRiskyContrib`'s solver [#1057](https://github.com/econ-ark/HARK/pull/1057)
- Use `np.fill(np.nan)` to clear or initialize the arrays that store simulations. [#1068](https://github.com/econ-ark/HARK/pull/1068)
- Add Boolean attribute 'neutral_measure' to consumption models. When true, simulations are more precise by allowing permanent shocks to be drawn from a neutral measure (see Harmenberg 2021). [#1069](https://github.com/econ-ark/HARK/pull/1069)
- Fix mathematical limits of model example in `example_ConsPortfolioModel.ipynb` [#1047](https://github.com/econ-ark/HARK/pull/1047)
- Update `ConsGenIncProcessModel.py` to use `calc_expectation` method [#1072](https://github.com/econ-ark/HARK/pull/1072)
- Fix bug in `calc_normal_style_pars_from_lognormal_pars` due to math error. [#1076](https://github.com/econ-ark/HARK/pull/1076)
- Fix bug in `distribute_params` so that `AgentCount` parameter is updated. [#1089](https://github.com/econ-ark/HARK/pull/1089)
- Fix bug in 'vFuncBool' option for 'MarkovConsumerType' so that the value function may now be calculated. [#1095](https://github.com/econ-ark/HARK/pull/1095)

### 0.11.0

Release Date: March 4, 2021

#### Major Changes

- Converts non-mathematical code to PEP8 compliant form [#953](https://github.com/econ-ark/HARK/pull/953)
- Adds a constructor for LogNormal distributions from mean and standard deviation [#891](https://github.com/econ-ark/HARK/pull/891/)
- Uses new LogNormal constructor in ConsPortfolioModel [#891](https://github.com/econ-ark/HARK/pull/891/)
- calcExpectations method for taking the expectation of a distribution over a function [#884](<https://github.com/econ-ark/HARK/pull/884/>] (#897)[https://github.com/econ-ark/HARK/pull/897/)
- Implements the multivariate normal as a supported distribution, with a discretization method. See [#948](https://github.com/econ-ark/HARK/pull/948).
- Centralizes the definition of value, marginal value, and marginal marginal value functions that use inverse-space
  interpolation for problems with CRRA utility. See [#888](https://github.com/econ-ark/HARK/pull/888).
- MarkovProcess class used in ConsMarkovModel, ConsRepAgentModel, ConsAggShockModel [#902](https://github.com/econ-ark/HARK/pull/902) [#929](https://github.com/econ-ark/HARK/pull/929)
- replace HARKobject base class with MetricObject and Model classes [#903](https://github.com/econ-ark/HARK/pull/903/)
- Add **repr** and **eq** methods to Model class [#903](https://github.com/econ-ark/HARK/pull/903/)
- Adds SSA life tables and methods to extract survival probabilities from them [#986](https://github.com/econ-ark/HARK/pull/906).
- Adds the U.S. CPI research series and tools to extract inflation adjustments from it [#930](https://github.com/econ-ark/HARK/pull/930).
- Adds a module for extracting initial distributions of permanent income (`pLvl`) and normalized assets (`aNrm`) from the SCF [#932](https://github.com/econ-ark/HARK/pull/932).
- Fix the return fields of `dcegm/calcCrossPoints`[#909](https://github.com/econ-ark/HARK/pull/909).
- Corrects location of constructor documentation to class string for Sphinx rendering [#908](https://github.com/econ-ark/HARK/pull/908)
- Adds a module with tools for parsing and using various income calibrations from the literature. It includes the option of using life-cycle profiles of income shock variances from [Sabelhaus and Song (2010)](https://www.sciencedirect.com/science/article/abs/pii/S0304393210000358). See [#921](https://github.com/econ-ark/HARK/pull/921), [#941](https://github.com/econ-ark/HARK/pull/941), [#980](https://github.com/econ-ark/HARK/pull/980).
- remove "Now" from model variable names [#936](https://github.com/econ-ark/HARK/pull/936)
- remove Model.**call**; use Model init in Market and AgentType init to standardize on parameters dictionary [#947](https://github.com/econ-ark/HARK/pull/947)
- Moves state MrkvNow to shocks['Mrkv'] in AggShockMarkov and KrusellSmith models [#935](https://github.com/econ-ark/HARK/pull/935)
- Replaces `ConsIndShock`'s `init_lifecycle` with an actual life-cycle calibration [#951](https://github.com/econ-ark/HARK/pull/951).

#### Minor Changes

- Move AgentType constructor parameters docs to class docstring so it is rendered by Sphinx.
- Remove uses of deprecated time.clock [#887](https://github.com/econ-ark/HARK/pull/887)
- Change internal representation of parameters to Distributions to ndarray type
- Rename IncomeDstn to IncShkDstn
- AgentType simulate() method now returns history. [#916](https://github.com/econ-ark/HARK/pull/916)
- Rename DiscreteDistribution.drawDiscrete() to draw()
- Update documentation and warnings around IncShkDstn [#955](https://github.com/econ-ark/HARK/pull/955)
- Adds csv files to `MANIFEST.in`. [957](https://github.com/econ-ark/HARK/pull/957)

### 0.10.8

Release Date: Nov. 05 2020

#### Major Changes

- Namespace variables for the Market class [#765](https://github.com/econ-ark/HARK/pull/765)
- We now have a Numba based implementation of PerfForesightConsumerType model available as PerfForesightConsumerTypeFast [#774](https://github.com/econ-ark/HARK/pull/774)
- Namespace for exogenous shocks [#803](https://github.com/econ-ark/HARK/pull/803)
- Namespace for controls [#855](https://github.com/econ-ark/HARK/pull/855)
- State and poststate attributes replaced with state_now and state_prev namespaces [#836](https://github.com/econ-ark/HARK/pull/836)

#### Minor Changes

- Use shock_history namespace for pre-evaluated shock history [#812](https://github.com/econ-ark/HARK/pull/812)
- Fixes seed of PrefShkDstn on initialization and add tests for simulation output
- Reformat code style using black

### 0.10.7

Release Date: 08-08-2020

#### Major Changes

- Add a custom KrusellSmith Model [#762](https://github.com/econ-ark/HARK/pull/762)
- Simulations now uses a dictionary `history` to store state history instead of `_hist` attributes [#674](https://github.com/econ-ark/HARK/pull/674)
- Removed time flipping and time flow state, "forward/backward time" through data access [#570](https://github.com/econ-ark/HARK/pull/570)
- Simulation draw methods are now individual distributions like `Uniform`, `Lognormal`, `Weibull` [#624](https://github.com/econ-ark/HARK/pull/624)

#### Minor Changes

- unpackcFunc is deprecated, use unpack(parameter) to unpack a parameter after solving the model [#784](https://github.com/econ-ark/HARK/pull/784)
- Remove deprecated Solution Class, use HARKObject across the codebase [#772](https://github.com/econ-ark/HARK/pull/772)
- Add option to find crossing points in the envelope step of DCEGM algorithm [#758](https://github.com/econ-ark/HARK/pull/758)
- Fix reset bug in the behaviour of AgentType.resetRNG(), implemented individual resetRNG methods for AgentTypes [#757](https://github.com/econ-ark/HARK/pull/757)
- Seeds are set at initialisation of a distribution object rather than draw method [#691](https://github.com/econ-ark/HARK/pull/691) [#750](https://github.com/econ-ark/HARK/pull/750), [#729](https://github.com/econ-ark/HARK/pull/729)
- Deal with portfolio share of 'bad' assets [#749](https://github.com/econ-ark/HARK/pull/749)
- Fix bug in make_figs utilities function [#755](https://github.com/econ-ark/HARK/pull/755)
- Fix typo bug in Perfect Foresight Model solver [#743](https://github.com/econ-ark/HARK/pull/743)
- Add initial support for logging in ConsIndShockModel [#714](https://github.com/econ-ark/HARK/pull/714)
- Speed up simulation in AggShockMarkovConsumerType [#702](https://github.com/econ-ark/HARK/pull/702)
- Fix logic bug in DiscreteDistribution draw method [#715](https://github.com/econ-ark/HARK/pull/715)
- Implemented distributeParams to distributes heterogeneous values of one parameter to a set of agents [#692](https://github.com/econ-ark/HARK/pull/692)
- NelderMead is now part of estimation [#693](https://github.com/econ-ark/HARK/pull/693)
- Fix typo bug in parallel [#682](https://github.com/econ-ark/HARK/pull/682)
- Fix DiscreteDstn to make it work with multivariate distributions [#646](https://github.com/econ-ark/HARK/pull/646)
- BayerLuetticke removed from HARK, is now a REMARK [#603](https://github.com/econ-ark/HARK/pull/603)
- cstwMPC removed from HARK, is now a REMARK [#666](https://github.com/econ-ark/HARK/pull/666)
- SolvingMicroDSOPs removed from HARK, is now a REMARK [#651](https://github.com/econ-ark/HARK/pull/651)
- constructLogNormalIncomeProcess is now a method of IndShockConsumerType [#661](https://github.com/econ-ark/HARK/pull/661)
- Discretize continuous distributions [#657](https://github.com/econ-ark/HARK/pull/657)
- Data used in cstwMPC is now in HARK.datasets [#622](https://github.com/econ-ark/HARK/pull/622)
- Refactor checkConditions by adding a checkCondition method instead of writing custom checks for each condition [#568](https://github.com/econ-ark/HARK/pull/568)
- Examples update [#768](https://github.com/econ-ark/HARK/pull/768), [#759](https://github.com/econ-ark/HARK/pull/759), [#756](https://github.com/econ-ark/HARK/pull/756), [#727](https://github.com/econ-ark/HARK/pull/727), [#698](https://github.com/econ-ark/HARK/pull/698), [#697](https://github.com/econ-ark/HARK/pull/697), [#561](https://github.com/econ-ark/HARK/pull/561), [#654](https://github.com/econ-ark/HARK/pull/654), [#633](https://github.com/econ-ark/HARK/pull/633), [#775](https://github.com/econ-ark/HARK/pull/775)

### 0.10.6

Release Date: 17-04-2020

#### Major Changes

- Add Bellman equations for cyclical model example [#600](https://github.com/econ-ark/HARK/pull/600)

- read_shocks now reads mortality as well [#613](https://github.com/econ-ark/HARK/pull/613)

- Discrete probability distributions are now classes [#610](https://github.com/econ-ark/HARK/pull/610)

#### Minor Changes

### 0.10.5

Release Date: 24-03-2020

#### Major Changes

- Default parameters dictionaries for ConsumptionSaving models have been moved from ConsumerParameters to nearby the classes that use them. [#527](https://github.com/econ-ark/HARK/pull/527)

- Improvements and cleanup of ConsPortfolioModel, and adding the ability to specify an age-varying list of RiskyAvg and RiskyStd. [#577](https://github.com/econ-ark/HARK/pull/527)

- Rewrite and simplification of ConsPortfolioModel solver. [#594](https://github.com/econ-ark/HARK/pull/594)

#### Minor Changes

### 0.10.4

Release Date: 05-03-2020

#### Major Changes

- Last release to support Python 2.7, future releases of econ-ark will support Python 3.6+ [#478](https://github.com/econ-ark/HARK/pull/478)
- Move non-reusable model code to examples directory, BayerLuetticke, FashionVictim now in examples instead of in HARK code [#442](https://github.com/econ-ark/HARK/pull/442)
- Load default parameters for ConsumptionSaving models [#466](https://github.com/econ-ark/HARK/pull/466)
- Improved implementaion of parallelNelderMead [#300](https://github.com/econ-ark/HARK/pull/300)

#### Minor Changes

- Notebook utility functions for determining platform, GUI, latex (installation) are available in HARK.utilities [#512](https://github.com/econ-ark/HARK/pull/512)
- Few DemARKs moved to examples [#472](https://github.com/econ-ark/HARK/pull/472)
- MaxKinks available in ConsumerParameters again [#486](https://github.com/econ-ark/HARK/pull/486)

### 0.10.3

Release Date: 12-12-2019

#### Major Changes

- Added constrained perfect foresight model solution. ([#299](https://github.com/econ-ark/HARK/pull/299)

#### Minor Changes

- Fixed slicing error in minimizeNelderMead. ([#460](https://github.com/econ-ark/HARK/pull/460))
- Fixed matplotlib GUI error. ([#444](https://github.com/econ-ark/HARK/pull/444))
- Pinned sphinx dependency. ([#436](https://github.com/econ-ark/HARK/pull/436))
- Fixed bug in ConsPortfolioModel in which the same risky rate of return would be drawn over and over. ([#433](https://github.com/econ-ark/HARK/pull/433))
- Fixed sphinx dependency errors. ([#411](https://github.com/econ-ark/HARK/pull/411))
- Refactored simultation.py. ([#408](https://github.com/econ-ark/HARK/pull/408))
- AgentType.simulate() now throws informative errors if
  attributes required for simulation do not exist, or initializeSim() has
  never been called. ([#320](https://github.com/econ-ark/HARK/pull/320))

### 0.10.2

Release Date: 10-03-2019

#### Minor Changes

- Add some bugfixes and unit tests to HARK.core. ([#401](https://github.com/econ-ark/HARK/pull/401))
- Fix error in discrete portfolio choice's AdjustPrb. ([#391](https://github.com/econ-ark/HARK/pull/391))

### 0.10.1.dev5

Release Date: 09-25-2019

#### Minor Changes

- Added portfolio choice between risky and safe assets (ConsPortfolioModel). ([#241](https://github.com/econ-ark/HARK/pull/241))

### 0.10.1.dev4

Release Date: 09-19-2019

#### Minor Changes

- Fixes cubic interpolation in KinkedRSolver. ([#386](https://github.com/econ-ark/HARK/pull/386))
- Documentes the procedure for constructing value function inverses and fixes bug in which survival rate was not included in absolute patience factor. ([#383](https://github.com/econ-ark/HARK/pull/383))
- Fixes problems that sometimes prevented multiprocessing from working. ([#377](https://github.com/econ-ark/HARK/pull/377))

### 0.10.1.dev3

Release Date: 07-23-2019

#### Minor Changes

- Missed pre-solve fix (see [#363](https://github.com/econ-ark/HARK/pull/363) for more context). ([#367](https://github.com/econ-ark/HARK/pull/367))

### 0.10.1.dev2

Release Date: 07-22-2019

#### Minor Changes

- Revert pre-solve commit due to bug. ([#363](https://github.com/econ-ark/HARK/pull/363))

### 0.10.1.dev1

Release Date: 07-20-2019

#### Breaking Changes

- See #302 under minor changes.

#### Major Changes

- Adds BayerLuetticke notebooks and functionality. ([#328](https://github.com/econ-ark/HARK/pull/328))

#### Minor Changes

- Fixes one-asset HANK models for endowment economy (had MP wired in as the shock). ([#355](https://github.com/econ-ark/HARK/pull/355))
- Removes jupytext \*.py files. ([#354](https://github.com/econ-ark/HARK/pull/354))
- Reorganizes documentation and configures it to work with Read the Docs. ([#353](https://github.com/econ-ark/HARK/pull/353))
- Adds notebook illustrating dimensionality reduction in Bayer and Luetticke. ([#345](https://github.com/econ-ark/HARK/pull/345))
- Adds notebook illustrating how the Bayer & Luetticke invoke the discrete cosine transformation(DCT) and fixed copula to reduce dimensions of the problem.([#344](https://github.com/econ-ark/HARK/pull/344))
- Makes BayerLuetticke HANK tools importable as a module. ([#342](https://github.com/econ-ark/HARK/pull/342))
- Restores functionality of SGU_solver. ([#341](https://github.com/econ-ark/HARK/pull/341))
- Fixes datafile packaging issue. ([#332](https://github.com/econ-ark/HARK/pull/332))
- Deletes .py file from Bayer-Luetticke folder. ([#329](https://github.com/econ-ark/HARK/pull/329))
- Add an empty method for preSolve called checkRestrictions that can be overwritten in classes inheriting from AgentType to check for illegal parameter values. ([#324](https://github.com/econ-ark/HARK/pull/324))
- Adds a call to updateIncomeProcess() in preSolve() to avoid solutions being based on wrong income process specifications if some parameters change between two solve() calls. ([#323](https://github.com/econ-ark/HARK/pull/323))
- Makes checkConditions() less verbose when the checks are not actually performed by converting a print statement to an inline comment. ([#321](https://github.com/econ-ark/HARK/pull/321))
- Raises more readable exception when simultate() is called without solving first. ([#315](https://github.com/econ-ark/HARK/pull/315))
- Removes testing folder (part of ongoing test restructuring). ([#304](https://github.com/econ-ark/HARK/pull/304))
- Fixes unintended behavior in default simDeath(). Previously, all agents would die off in the first period, but they were meant to always survive. ([#302](https://github.com/econ-ark/HARK/pull/302)) **Warning**: Potentially breaking change.

### 0.10.1

Release Date: 05-30-2019

No changes from 0.10.0.dev3.

### 0.10.0.dev3

Release Date: 05-18-2019

#### Major Changes

- Fixes multithreading problems by using Parallels(backend='multiprocessing'). ([287](https://github.com/econ-ark/HARK/pull/287))
- Fixes bug caused by misapplication of check_conditions. ([284](https://github.com/econ-ark/HARK/pull/284))
- Adds functions to calculate quadrature nodes and weights for numerically evaluating expectations in the presence of (log-)normally distributed random variables. ([258](https://github.com/econ-ark/HARK/pull/258))

#### Minor Changes

- Adds method decorator which validates that arguments passed in are not empty. ([282](https://github.com/econ-ark/HARK/pull/282)
- Lints a variety of files. These PRs include some additional/related minor changes, like replacing an exec function, removing some lambdas, adding some files to .gitignore, etc. ([274](https://github.com/econ-ark/HARK/pull/274), [276](https://github.com/econ-ark/HARK/pull/276), [277](https://github.com/econ-ark/HARK/pull/277), [278](https://github.com/econ-ark/HARK/pull/278), [281](https://github.com/econ-ark/HARK/pull/281))
- Adds vim swp files to gitignore. ([269](https://github.com/econ-ark/HARK/pull/269))
- Adds version dunder in init. ([265](https://github.com/econ-ark/HARK/pull/265))
- Adds flake8 to requirements.txt and config. ([261](https://github.com/econ-ark/HARK/pull/261))
- Adds some unit tests for IndShockConsumerType. ([256](https://github.com/econ-ark/HARK/pull/256))

### 0.10.0.dev2

Release Date: 04-18-2019

#### Major Changes

None

#### Minor Changes

- Fix verbosity check in ConsIndShockModel. ([250](https://github.com/econ-ark/HARK/pull/250))

#### Other Changes

None

### 0.10.0.dev1

Release Date: 04-12-2019

#### Major Changes

- Adds [tools](https://github.com/econ-ark/HARK/blob/master/HARK/dcegm.py) to solve problems that arise from the interaction of discrete and continuous variables, using the [DCEGM](https://github.com/econ-ark/DemARK/blob/master/notebooks/DCEGM-Upper-Envelope.ipynb) method of [Iskhakov et al.](https://onlinelibrary.wiley.com/doi/abs/10.3982/QE643), who apply the their discrete-continuous solution algorithm to the problem of optimal endogenous retirement; their results are replicated using our new tool [here](https://github.com/econ-ark/EndogenousRetirement/blob/master/Endogenous-Retirement.ipynb). ([226](https://github.com/econ-ark/HARK/pull/226))
- Parameters of ConsAggShockModel.CobbDouglasEconomy.updateAFunc and ConsAggShockModel.CobbDouglasMarkovEconomy.updateAFunc that govern damping and the number of discarded 'burn-in' periods were previously hardcoded, now proper instance-level parameters. ([244](https://github.com/econ-ark/HARK/pull/244))
- Improve accuracy and performance of functions for evaluating the integrated value function and conditional choice probabilities for models with extreme value type I taste shocks. ([242](https://github.com/econ-ark/HARK/pull/242))
- Add calcLogSum, calcChoiceProbs, calcLogSumChoiceProbs to HARK.interpolation. ([209](https://github.com/econ-ark/HARK/pull/209), [217](https://github.com/econ-ark/HARK/pull/217))
- Create tool to produce an example "template" of a REMARK based on SolvingMicroDSOPs. ([176](https://github.com/econ-ark/HARK/pull/176))

#### Minor Changes

- Moved old utilities tests. ([245](https://github.com/econ-ark/HARK/pull/245))
- Deleted old files related to "cstwMPCold". ([239](https://github.com/econ-ark/HARK/pull/239))
- Set numpy floating point error level to ignore. ([238](https://github.com/econ-ark/HARK/pull/238))
- Fixed miscellaneous imports. ([212](https://github.com/econ-ark/HARK/pull/212), [224](https://github.com/econ-ark/HARK/pull/224), [225](https://github.com/econ-ark/HARK/pull/225))
- Improve the tests of buffer stock model impatience conditions in IndShockConsumerType. ([219](https://github.com/econ-ark/HARK/pull/219))
- Add basic support for Travis continuous integration testing. ([208](https://github.com/econ-ark/HARK/pull/208))
- Add SciPy to requirements.txt. ([207](https://github.com/econ-ark/HARK/pull/207))
- Fix indexing bug in bilinear interpolation. ([194](https://github.com/econ-ark/HARK/pull/194))
- Update the build process to handle Python 2 and 3 compatibility. ([172](https://github.com/econ-ark/HARK/pull/172))
- Add MPCnow attribute to ConsGenIncProcessModel. ([170](https://github.com/econ-ark/HARK/pull/170))
- All standalone demo files have been removed. The content that was in these files can now be found in similarly named Jupyter notebooks in the DEMARK repository. Some of these notebooks are also linked from econ-ark.org. ([229](https://github.com/econ-ark/HARK/pull/229), [243](https://github.com/econ-ark/HARK/pull/243))

#### Other Notes

- Not all changes from 0.9.1 may be listed in these release notes. If you are having trouble addressing a breaking change, please reach out to us.
