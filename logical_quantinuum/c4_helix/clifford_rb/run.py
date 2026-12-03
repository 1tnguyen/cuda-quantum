# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Sample logical two-qubit Cliffords and apply their recovery as in Figure 2.

Noah Berthusen et al., “Experimental validation of a compact fault-tolerant
architecture for trapped ions” (2026). https://arxiv.org/abs/2609.03194
"""
import json
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import xlog1py, xlogy
from scipy.stats import chi2
import cudaq
import stim
from ..codes import helix, physical_qubit
from ..experiment import arguments, lower, validate
from ..statistics import sample


@cudaq.kernel
def benchmark(instructions: list[int]):
    q = cudaq.qvector(2)
    for i in range(len(instructions)):
        op = instructions[i]
        if op == 0:
            h(q[0])
        elif op == 1:
            h(q[1])
        elif op == 2:
            s(q[0])
        elif op == 3:
            s(q[1])
        elif op == 4:
            x.ctrl(q[0], q[1])
        elif op == 5:
            x.ctrl(q[1], q[0])
        else:
            cudaq.idle(q[1])
            cudaq.idle(q[0])
    mz(q)


def sequence(length, rng, cliffords):
    total = stim.Tableau(2)
    gates = [
        cliffords[i] for i in rng.integers(len(cliffords), size=length - 1)
    ]
    for g in gates:
        total = total.then(g)
    gates.append(total.inverse())
    instructions = []
    for gate in gates:
        for inst in gate.to_circuit():
            targets = [q.value for q in inst.targets_copy()]
            if inst.name in ("H", "S"):
                instructions.extend(
                    (0 if inst.name == "H" else 2) + q for q in targets)
            elif inst.name == "CX":
                instructions.extend(4 + q for q in targets[::2])
            else:
                raise ValueError(inst)
        instructions.append(6)
    return instructions


def fit_clifford_error(rows):
    """Binomial Fig. 2 fit, conditional on the supplied circuits and shot counts."""
    lengths = np.array([r["length"] for r in rows])
    shots = np.array([r["shots"] for r in rows])
    failed = np.array([r["failures"] for r in rows])
    if not len(shots) or np.any((lengths < 2) | (shots <= 0) | (failed < 0) |
                                (failed > shots)):
        raise ValueError("expected RB lengths >= 2 and valid binomial counts")

    def loss(e):
        prob = .5 if e == .5 else -np.expm1(lengths * np.log1p(-2 * e)) / 2
        return -np.sum(xlogy(failed, prob) + xlog1py(shots - failed, -prob))

    if not np.any(failed):
        estimate = 0.
    elif np.all(2 * failed >= shots):
        estimate = .5
    else:
        interior = minimize_scalar(loss,
                                   bounds=(0, .5),
                                   method="bounded",
                                   options={
                                       "xatol": 1e-14
                                   }).x
        estimate = min((.5, interior), key=loss)
    target = loss(estimate) + chi2.ppf(.95, 1) / 2

    def endpoint(edge):
        if loss(edge) <= target:
            return edge
        a, b = sorted((edge, estimate))
        return brentq(lambda e: loss(e) - target, a, b)

    return estimate, [endpoint(0.), endpoint(.5)]


def main():
    parser = arguments(__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--adaptive",
        dest="adaptive",
        action="store_true",
        help=
        "condition upper checks and whole-circuit DEM on each shot (default)")
    mode.add_argument(
        "--fixed",
        dest="adaptive",
        action="store_false",
        help="measure four independent upper generators of each type every round"
    )
    mode.add_argument(
        "--bare",
        action="store_true",
        help="unencoded two-qubit RB control using the same logical sequences")
    parser.set_defaults(adaptive=True, shots=10)
    parser.add_argument(
        "--sequences",
        type=int,
        default=1,
        help="independent circuits per length; shots is per circuit")
    parser.add_argument("--lengths",
                        type=int,
                        nargs="+",
                        default=(5, 7, 13),
                        help="includes final inverse; Fig. 12 uses 7")
    args = parser.parse_args()
    validate(args)
    if args.bare:
        args.adaptive = False
    if min(args.lengths) < 2:
        parser.error("lengths must include a random Clifford and its inverse")
    if args.sequences < 1:
        parser.error("sequences must be positive")
    rng = np.random.default_rng(args.seed)
    group = list(stim.Tableau.iter_all(2))
    rows = []
    for m in args.lengths:
        for i in range(args.sequences):
            script = sequence(m, rng, group)

            def build(path):
                return lower(benchmark, (script,), [physical_qubit()] *
                             2 if args.bare else [helix(6)],
                             cliffords=True,
                             decisions=path,
                             bare=args.bare,
                             flagged_preparation=args.flagged_preparation)

            options = dict(idle_ratio=args.idle_ratio,
                           helios=args.noise_profile == "helios",
                           crosstalk_ratio=args.crosstalk_ratio,
                           workers=args.workers,
                           gamma=args.gamma,
                           beam=args.beam,
                           dem_dir=args.dem_dir,
                           name=f"rb-{m}-{i}")
            seed = int(rng.integers(2**32))
            if args.adaptive:
                from .adaptive import sample_paths
                row = sample_paths(build, args.p, args.shots, seed, **options)
            else:
                row = sample(build(None), args.p, args.shots, seed, **options)
            rows.append({"length": m, "sequence": i, **row})

    estimate, interval = fit_clifford_error(rows)
    print(
        json.dumps(vars(args) | {
            "runs": rows,
            "error_per_clifford": estimate,
            "conditional_profile_interval95": interval
        },
                   default=str))


if __name__ == "__main__":
    main()
