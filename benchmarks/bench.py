"""Benchmark tables for feeddecode-lab (exact oracle, stdlib only).

Run: python3 -m benchmarks.bench
"""

import math
import random

from feeddecode.core import (
    bivariate_bicycle,
    cylinder,
    fault_histogram,
    hook_fault_patterns,
    ler_from_histogram,
    ler_mismatched,
    perturbed_ensemble_ler,
    popcount,
    steane,
    toric,
)


def table1_census(codes):
    print("== Table 1: code census ==")
    print(f"{'code':10s} {'n':>3s} {'k':>2s} {'d':>2s} {'syndromes':>9s} "
          f"{'class size':>10s} {'saddle-tie frac':>15s} {'moves':>5s}")
    for c in codes:
        print(f"{c.name:10s} {c.n:3d} {c.k:2d} {c.distance():2d} "
              f"{len(c.syndromes):9d} {c.class_size():10d} "
              f"{c.tie_fraction():15.3f} {len(c.moves):5d}")
    print()


def table2_ler(codes):
    print("== Table 2: logical error rate, exact and ratios to exact ==")
    for c in codes:
        print(c.name)
        for p in (0.001, 0.003, 0.01, 0.03, 0.05):
            lers = c.logical_error_rates(p)
            ex = lers["exact"]
            print(f"  p={p:<6g} exact={ex:.3e} saddle/ex={lers['saddle']/ex:.3f} "
                  f"deg/ex={lers['deg']/ex:.3f} trunc1/ex={lers['trunc1']/ex:.3f} "
                  f"trunc2/ex={lers['trunc2']/ex:.3f}")
    print()


def table3_flips(codes):
    print("== Table 3: decision flips vs exact + free-energy error ==")
    for c in codes:
        print(c.name)
        for p in (0.003, 0.01, 0.03, 0.1):
            t_eff = 1 / math.log((1 - p) / p)
            errs = c.free_energy_errors(p)
            print(f"  p={p:<6g} T_eff={t_eff:.3f} "
                  f"flip saddle={c.flip_probability(p, 'saddle'):.3e} "
                  f"deg={c.flip_probability(p, 'deg'):.3e} "
                  f"|dF| saddle={errs['saddle']:.3f} deg={errs['deg']:.3f} "
                  f"trunc1={errs['trunc1']:.4f}")
    print()


def table4_truncation(codes):
    print("== Table 4: truncation cost (configs examined) vs accuracy ==")
    for c in codes:
        for p in (0.01, 0.03):
            lers = c.logical_error_rates(p)
            ex = lers["exact"]
            # probability-weighted mean examined count per class decision
            examined = {t: 0.0 for t in (0, 1, 2, 3)}
            tot = 0.0
            for _s, ztot, classes in c.analyse(p):
                for t in examined:
                    examined[t] += ztot * sum(
                        cl[f"examined{t}"] for cl in classes.values()
                    ) / len(classes)
                tot += ztot
            cells = " ".join(
                f"t={t}: {examined[t]/tot:.1f} cfg, "
                f"LER/ex={lers['deg' if t == 0 else f'trunc{t}']/ex:.3f}"
                for t in (0, 1, 2, 3)
            )
            print(f"{c.name:10s} p={p:<6g} class={c.class_size():7d}  {cells}")
    print()


def table5_ball(codes):
    print("== Table 5: fluctuation ball around saddle set vs weight window ==")
    for c in codes:
        for p in (0.01, 0.03):
            ex = c.logical_error_rates(p)["exact"]
            cells = []
            for r in (1, 2, 3):
                ler, frac = c.ball_estimates(p, r)
                cells.append(f"R={r}: {frac*100:.2f}% cfg, LER/ex={ler/ex:.3f}")
            print(f"{c.name:10s} p={p:<6g} " + "  ".join(cells))
    print()


def table6_descent(codes):
    print("== Table 6: greedy descent to the saddle (sampled errors) ==")
    rng = random.Random(42)
    for c in codes:
        reps = c.coset_reps()
        hist = c.histogram()
        for p in (0.01, 0.03):
            trials = 2000
            reach = gap_sum = steps_sum = decisions = 0
            reach_pert = decisions_pert = 0
            err = err_restart = 0
            for _ in range(trials):
                e = 0
                for j in range(c.n):
                    if rng.random() < p:
                        e |= 1 << j
                s, true_l = c.syndrome(e), c.logical_class(e)
                # propose a config in every class from the syndrome only
                # (particular solution + coset rep), descend each valley
                e0 = c.particular_solution(s)
                l0 = c.logical_class(e0)
                found = {}
                found_restart = {}
                for l in range(1 << c.k):
                    start = e0 ^ reps[l ^ l0]
                    d, steps = c.descent(start)
                    found[l] = popcount(d)
                    best_restart = popcount(d)
                    for _ in range(8):
                        pert = start
                        for _ in range(3):
                            pert ^= rng.choice(c.moves)
                        d_r, _ = c.descent(pert)
                        best_restart = min(best_restart, popcount(d_r))
                    found_restart[l] = best_restart
                    wmin = hist[(s, l)][0][0]
                    reach += popcount(d) == wmin
                    gap_sum += popcount(d) - wmin
                    steps_sum += steps
                    decisions += 1
                    # perturbed proposal: 3 random stabilizer moves away
                    pert = start
                    for _ in range(3):
                        pert ^= rng.choice(c.moves)
                    d2, _ = c.descent(pert)
                    reach_pert += popcount(d2) == wmin
                    decisions_pert += 1
                for found_map, is_restart in ((found, False),
                                              (found_restart, True)):
                    best = min(found_map.values())
                    chosen = [l for l, w in found_map.items() if w == best]
                    add = 0.0
                    if true_l not in chosen:
                        add = 1.0
                    elif len(chosen) > 1:
                        add = 1 - 1 / len(chosen)
                    if is_restart:
                        err_restart += add
                    else:
                        err += add
            oracle = c.logical_error_rates(p)
            print(f"{c.name:10s} p={p:<6g} reach saddle "
                  f"{reach/decisions:.3f} (perturbed start "
                  f"{reach_pert/decisions_pert:.3f}) mean gap "
                  f"{gap_sum/decisions:.2f} mean steps "
                  f"{steps_sum/decisions:.1f} "
                  f"descent LER={err/trials:.3e} "
                  f"restart8 LER={err_restart/trials:.3e} "
                  f"(oracle saddle {oracle['saddle']:.3e}, "
                  f"exact {oracle['exact']:.3e})")
    print()


def table7_hooks(codes):
    print("== Table 7: circuit-level hook faults ==")
    for c in codes:
        patterns = hook_fault_patterns(c)
        true_hist = fault_histogram(c, patterns)
        assumed = c.histogram()
        print(f"{c.name}: {len(patterns)} fault locations "
              f"({c.n} data + {len(patterns)-c.n} hook)")
        for p in (0.003, 0.01, 0.03):
            lers = ler_from_histogram(true_hist, c.k, p)
            ex = lers["exact"]
            mismatch = ler_mismatched(true_hist, assumed, c.k, p)
            mismatch_saddle = ler_mismatched(true_hist, assumed, c.k, p,
                                             mode="saddle")
            print(f"  p={p:<6g} exact={ex:.3e} minfault/ex={lers['saddle']/ex:.3f} "
                  f"deg/ex={lers['deg']/ex:.3f} trunc1/ex={lers['trunc1']/ex:.3f} "
                  f"data-only-model/ex={mismatch/ex:.3f} "
                  f"data-only-saddle/ex={mismatch_saddle/ex:.3f}")
    print()


def table8_perturbed(codes):
    print("== Table 8: perturbed-prior restarts (sigma sweep) ==")
    for c in codes:
        p = 0.01
        oracle = c.logical_error_rates(p)
        ex = oracle["exact"]
        print(f"{c.name} p={p} exact={ex:.3e} saddle/ex={oracle['saddle']/ex:.3f}")
        for sigma in (0.25, 0.5, 1.0, 2.0):
            single = perturbed_ensemble_ler(c, p, sigma, restarts=1, seed=5)
            vote = perturbed_ensemble_ler(c, p, sigma, restarts=16, seed=5,
                                          combine="vote")
            meanf = perturbed_ensemble_ler(c, p, sigma, restarts=16, seed=5,
                                           combine="meanF")
            print(f"  sigma={sigma:<5g} single/ex={single/ex:.3f} "
                  f"vote16/ex={vote/ex:.3f} meanF16/ex={meanf/ex:.3f}")
    print()


def main():
    codes = [steane(), toric(3), cylinder(4, 2), cylinder(3, 3),
             bivariate_bicycle(2, 6), bivariate_bicycle(3, 4)]
    table1_census(codes)
    table2_ler(codes)
    table3_flips([codes[2], codes[4]])
    table4_truncation([codes[2], codes[4], codes[5]])
    table5_ball([codes[1], codes[2]])
    table6_descent([codes[1], codes[2], codes[4]])
    table7_hooks([codes[2], codes[1]])
    table8_perturbed([codes[2], codes[4]])


if __name__ == "__main__":
    main()
