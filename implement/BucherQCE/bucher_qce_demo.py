"""CPU statevector implementation of Bucher et al.'s IF+XY ansatz (QCE 2025)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

if __package__:
    from .lp_instance import Instance, load_lp
else:
    from lp_instance import Instance, load_lp


DATA = Path(__file__).resolve().parent / "data"
MAX_STATES = 2**18
Matching = tuple[np.ndarray, np.ndarray]


def ring_matchings(size: int) -> tuple[Matching, ...]:
    """Pair indices in the order U_even, U_odd, U_last (paper, §IV-B1)."""
    even = [(i, i + 1) for i in range(0, size - 1, 2)]
    odd = [(i, i + 1) for i in range(1, size - 1, 2)]
    last = []
    if size > 2:
        (odd if size % 2 == 0 else last).append((size - 1, 0))
    return tuple(tuple(np.asarray(edges).T) for edges in (even, odd, last) if edges)


def rotate_pair_set(state: np.ndarray, axis: int, matching: Matching, beta: float) -> None:
    view = np.moveaxis(state, axis, 0)
    left, right = matching
    a, b = view[left], view[right]
    cosine, sine = math.cos(beta), -1j * math.sin(beta)
    view[left] = cosine * a + sine * b
    view[right] = sine * a + cosine * b


def exchange_inner_product(
    adjoint: np.ndarray, state: np.ndarray, axis: int, matching: Matching,
) -> complex:
    source = np.moveaxis(state, axis, 0)
    dual = np.moveaxis(adjoint, axis, 0)
    left, right = matching
    return np.vdot(dual[left], source[right]) + np.vdot(dual[right], source[left])


@dataclass
class Sector:
    instance: Instance
    options: tuple[tuple[int | None, ...], ...]
    costs: np.ndarray
    violations: np.ndarray
    gates: tuple[tuple[int, Matching], ...]
    default_rho: float
    active_budgets: int
    binary_mean_violations: float | None

    @classmethod
    def from_instance(cls, instance: Instance, *, max_states: int = MAX_STATES) -> Sector:
        options = tuple((None, bit) for bit in instance.free_bits) + instance.groups
        shape = tuple(map(len, options))
        size = math.prod(shape)
        if size > max_states:
            raise ValueError(f"One-hot sector has {size:,} states; limit is {max_states:,}")

        def linear_values(coefficients: np.ndarray, offset: float = 0) -> np.ndarray:
            result = np.full(shape, offset, dtype=float)
            for axis, choices in enumerate(options):
                values = np.array([0 if i is None else coefficients[i] for i in choices])
                broadcast_shape = [1] * len(shape)
                broadcast_shape[axis] = len(choices)
                result += values.reshape(broadcast_shape)
            return result

        costs = linear_values(instance.objective, instance.offset)
        if not np.all(np.isfinite(costs)):
            raise ValueError("Objective energies must be finite")
        violations = np.zeros(shape, dtype=int)
        active_budgets = 0
        for coefficients, bound in zip(instance.coefficients, instance.bounds, strict=True):
            violated = linear_values(coefficients) > bound
            active_budgets += int(violated.any())
            violations += violated
        feasible_indices = np.flatnonzero(violations.ravel() == 0)
        if not feasible_indices.size:
            raise ValueError("No feasible state exists")

        # Without budgets the LP relaxation is a product of simplexes and intervals.
        lower_bound = float(costs.min())
        incumbent = float(costs.flat[feasible_indices[0]])
        # Eq. (19) gives a non-strict bound; add a numerical margin to avoid ties.
        margin = 1e-9 * max(1.0, abs(lower_bound), abs(incumbent))
        gates = tuple((axis, edges) for axis, d in enumerate(shape) for edges in ring_matchings(d))
        return cls(
            instance, options, costs, violations, gates, incumbent - lower_bound + margin,
            active_budgets, binary_mean_violations(instance),
        )

    def selected_variables(self, index: int) -> list[str]:
        state = np.unravel_index(index, self.costs.shape)
        selected = (choices[choice] for choices, choice in zip(self.options, state, strict=True))
        return [self.instance.names[i] for i in selected if i is not None]

    def evolve(self, diagonal: np.ndarray, gammas: np.ndarray, betas: np.ndarray) -> np.ndarray:
        state = np.full(self.costs.shape, 1 / math.sqrt(self.costs.size), dtype=np.complex128)
        for gamma, beta in zip(gammas, betas, strict=True):
            state *= np.exp(-1j * gamma * diagonal)
            for axis, matching in self.gates:
                rotate_pair_set(state, axis, matching, beta)
        return state

    def expectation_gradient(
        self, parameters: np.ndarray, diagonal: np.ndarray, evaluation: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        gammas, betas = np.split(parameters, 2)
        state = self.evolve(diagonal, gammas, betas)
        adjoint = evaluation * state
        value = float(np.vdot(state, adjoint).real)
        grad_gamma = np.zeros_like(gammas)
        grad_beta = np.zeros_like(betas)
        # Reverse each unitary on both vectors. Each pair generator swaps amplitudes.
        for layer in reversed(range(len(gammas))):
            for axis, matching in reversed(self.gates):
                product = exchange_inner_product(adjoint, state, axis, matching)
                grad_beta[layer] += 2 * product.imag
                rotate_pair_set(state, axis, matching, -betas[layer])
                rotate_pair_set(adjoint, axis, matching, -betas[layer])
            grad_gamma[layer] = 2 * np.vdot(adjoint, diagonal * state).imag
            inverse_phase = np.exp(1j * gammas[layer] * diagonal)
            state *= inverse_phase
            adjoint *= inverse_phase
        return value, np.concatenate((grad_gamma, grad_beta))

    def metrics(self, probabilities: np.ndarray, evaluation: np.ndarray, eta: float) -> dict:
        feasible = self.violations == 0
        optimum = float(self.costs[feasible].min())
        optimal = feasible & np.isclose(self.costs, optimum, rtol=0, atol=1e-9)
        optimum_index = int(np.flatnonzero(optimal.ravel())[0])
        expected = float(np.sum(probabilities * evaluation))
        random_mean = float(evaluation.mean())
        binary_random_mean = None
        if self.binary_mean_violations is not None:
            binary_random_mean = self.instance.offset + float(self.instance.objective.sum()) / 2
            binary_random_mean += eta * self.binary_mean_violations
        return {
            "exact_optimum": optimum,
            "optimum_example": self.selected_variables(optimum_index),
            "optimal_states": int(optimal.sum()),
            "p_opt": float(probabilities[optimal].sum()),
            "p_feasible": float(probabilities[feasible].sum()),
            "p90": float(probabilities[feasible & (self.costs <= 0.9 * optimum)].sum()) if optimum < 0 else None,
            "expected_f": expected,
            "raar_one_hot": random_adjusted_ratio(random_mean, expected, optimum),
            "raar_binary": random_adjusted_ratio(binary_random_mean, expected, optimum),
            "shots_99": shots_to_solution(float(probabilities[optimal].sum())),
        }


def binary_mean_violations(instance: Instance) -> float | None:
    """Exact expected violation count under independent uniform bits, on small rows."""
    total = sum(1 - math.ldexp(len(group), -len(group)) for group in instance.groups)
    for coefficients, bound in zip(instance.coefficients, instance.bounds, strict=True):
        nonzero = coefficients[coefficients != 0]
        if 2**nonzero.size > MAX_STATES:
            return None
        sums = np.zeros(1)
        for coefficient in nonzero:
            sums = np.concatenate((sums, sums + coefficient))
        total += float((sums > bound).mean())
    return total


def random_adjusted_ratio(mean: float | None, expected: float, optimum: float) -> float | None:
    if mean is None or math.isclose(mean, optimum, rel_tol=1e-12, abs_tol=1e-12):
        return None
    return (mean - expected) / (mean - optimum)


def shots_to_solution(p_opt: float) -> int | None:
    if p_opt <= 0:
        return None
    if p_opt >= 1:
        return 1
    return math.ceil(math.log(0.01) / math.log1p(-p_opt))


def interpolate_next(parameters: np.ndarray) -> np.ndarray:
    blocks = np.split(parameters, 2)
    p = len(blocks[0])
    grid = np.linspace(0, p - 1, p + 1)
    return np.concatenate([np.interp(grid, np.arange(p), angles) for angles in blocks])


def fit_schedule(
    sector: Sector, diagonal: np.ndarray, evaluation: np.ndarray, depth: int, maxiter: int, seed: int,
    *, diagnostics: list[dict] | None = None,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    yield 0, np.empty(0), np.empty(0)
    # Optimize rescaled coordinates, then return gamma in the original objective units.
    scale = float(np.ptp(diagonal)) or 1.0
    normalized = (diagonal - diagonal.min()) / scale
    evaluation_scale = float(np.ptp(evaluation)) or 1.0
    target = (evaluation - evaluation.min()) / evaluation_scale
    parameters = np.random.default_rng(seed).uniform(0.25, 0.75, size=2)
    for p in range(1, depth + 1):
        fitted = minimize(
            sector.expectation_gradient, parameters, args=(normalized, target),
            method="BFGS", jac=True, options={"maxiter": maxiter, "gtol": 1e-7},
        )
        if diagnostics is not None:
            diagnostics.append({
                "depth": p,
                "objective_evaluations": int(fitted.nfev),
                "gradient_evaluations": int(fitted.njev),
                "iterations": int(fitted.nit),
                "status": int(fitted.status),
                "success": bool(fitted.success),
            })
        gammas, betas = np.split(fitted.x, 2)
        yield p, gammas / scale, betas
        if p < depth:
            parameters = interpolate_next(fitted.x)


def load_archive(path: Path) -> dict:
    archives = json.loads((DATA / "upstream_reference.json").read_text(encoding="utf-8"))["instances"]
    archive = archives.get(path.name)
    if archive is None or hashlib.sha256(path.read_bytes()).hexdigest() != archive["source_lp_sha256"]:
        raise ValueError("Replay requires an unchanged LP from the bundled Aqarios data")
    return archive


def archive_phase_scale(sector: Sector, rho: float) -> float:
    span = float(np.ptp(sector.costs)) + rho * sector.active_budgets
    return len(sector.instance.names) / span


def archive_angles(sector: Sector, row: dict) -> tuple[np.ndarray, np.ndarray]:
    """Convert the inferred Aqarios CSV convention to the paper's gate convention."""
    raw_beta, raw_gamma = np.split(np.asarray(row["angles"]), 2)
    return raw_gamma * archive_phase_scale(sector, row["phase_penalty"]), -raw_beta


def archive_penalties(archive: dict, row: dict) -> tuple[float, float]:
    rho = row["phase_penalty"]
    eta = row["cqm_to_bqm_penalty"] if archive["source_lp"].startswith("instances/prosumer_problem/") else rho
    return rho, eta


def run(sector: Sector, gammas: np.ndarray, betas: np.ndarray, rho: float, eta: float) -> dict:
    diagonal = sector.costs + rho * sector.violations
    evaluation = sector.costs + eta * sector.violations
    state = sector.evolve(diagonal, gammas, betas)
    probabilities = np.abs(state)**2
    probabilities /= probabilities.sum()
    return sector.metrics(probabilities, evaluation, eta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, default=DATA / "scenario_10.lp")
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--maxiter", type=int, default=100, help="BFGS iterations per depth")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rho", type=float, help="penalty per violated inequality in phase")
    parser.add_argument("--eta", type=float, help="penalty per violated inequality in evaluation")
    parser.add_argument("--replay", action="store_true", help="apply archived Aqarios angles without BFGS")
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    args = parser.parse_args()
    if args.depth < 0 or args.maxiter < 1 or args.seed < 0:
        parser.error("depth and seed must be nonnegative and maxiter must be positive")
    if args.replay and (args.rho is not None or args.eta is not None):
        parser.error("--replay uses the archived penalties; omit --rho and --eta")
    try:
        sector = Sector.from_instance(load_lp(args.instance))
        reference = None
        if args.replay:
            archive = load_archive(args.instance)
            reference = next((row for row in archive["rows"] if row["depth"] == args.depth), None)
            if reference is None:
                depths = ", ".join(str(row["depth"]) for row in archive["rows"])
                raise ValueError(f"No archived angles for p={args.depth}. Available depths: {depths}")
            rho, eta = archive_penalties(archive, reference)
            gammas, betas = archive_angles(sector, reference)
        else:
            rho = sector.default_rho if args.rho is None else args.rho
            eta = rho if args.eta is None else args.eta
            if any(not math.isfinite(value) or value < 0 for value in (rho, eta)):
                raise ValueError("rho and eta must be finite and nonnegative")
            diagonal = sector.costs + rho * sector.violations
            evaluation = sector.costs + eta * sector.violations
            for _, gammas, betas in fit_schedule(sector, diagonal, evaluation, args.depth, args.maxiter, args.seed):
                pass
        result = run(sector, gammas, betas, rho, eta)
        uniform = run(sector, np.empty(0), np.empty(0), rho, eta)
    except ValueError as error:
        parser.error(str(error))

    result.update(
        instance=args.instance.name, binary_variables=len(sector.instance.names),
        group_sizes=list(map(len, sector.instance.groups)), free_bits=len(sector.instance.free_bits),
        inequalities=len(sector.instance.bounds), sector_states=sector.costs.size,
        rho=rho, eta=eta, depth=args.depth, mode="replay" if reference else "BFGS",
        maxiter=None if reference else args.maxiter, seed=None if reference else args.seed,
        gammas=gammas.tolist(), betas=betas.tolist(), uniform=uniform,
    )
    if reference is not None:
        result["archive"] = {
            key: reference[key] for key in ("csv_index", "csv_row_number", "p_opt", "p_feasible", "p90", "tts")
        }
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    print(f"{args.instance.name} | {result['binary_variables']} binary variables | {result['sector_states']} sector states")
    print(f"Exact minimum {result['exact_optimum']:g} | example: {', '.join(result['optimum_example'])}")
    source = f"Aqarios angles, CSV line {reference['csv_row_number']}" if reference else f"BFGS seed={args.seed}"
    print(f"IF+XY p={args.depth} | rho={rho:.9g}, eta={eta:.9g} | {source}")
    print(f"{'Metric':<18} {'Uniform':>13} {'IF+XY':>13}")
    for key, label in (("p_feasible", "P_F"), ("p_opt", "P*"), ("p90", "P90"),
                       ("expected_f", "E[F]"), ("raar_binary", "RAAR (all bits)"),
                       ("raar_one_hot", "RAAR (one-hot)"), ("shots_99", "Shots at 99%")):
        if result[key] is not None and uniform[key] is not None:
            print(f"{label:<18} {uniform[key]:>13.8g} {result[key]:>13.8g}")
    if reference:
        print(f"Aqarios CSV P*={reference['p_opt']:.8g} | P_F={reference['p_feasible']:.8g}")


if __name__ == "__main__":
    main()
