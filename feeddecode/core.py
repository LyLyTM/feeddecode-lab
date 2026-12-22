"""Free-energy (FEED-style) decoding vs saddle-point decoding, exact oracle.

Reconstruction from the abstract of arXiv:2612.35012 (He, Gu, Xu,
"FEED: free energy estimator for decoding qLDPC codes under circuit-level
noise", submitted 21 Dec 2026). Only the abstract was read; this is an
explicit small-scale reconstruction, not a reproduction of the paper.

Model
-----
A CSS-like code is given abstractly by check rows ``H`` and logical rows
``L`` over GF(2), acting on an error bitmask ``e`` on ``n`` qubits.
The syndrome is ``s = H e`` and the logical class is ``l = L e``; the
rows of ``L`` must be independent of the rows of ``H`` so that every
syndrome has all ``2**k`` classes non-empty.  Errors are i.i.d. with
rate ``p``; with ``q = p / (1 - p)`` a configuration of weight ``w``
has probability proportional to ``q**w``, i.e. energy
``w * ln(1/q)`` at unit temperature, or weight ``w`` at effective
temperature ``T_eff = 1 / ln((1-p)/p)`` as in the abstract.

The optimal decoder picks the class of lowest free energy
``F(s, l) = -ln sum_{e: H e = s, L e = l} q**|e|``.  Estimators compared:

- ``saddle``:  ``F ~= w_min * ln(1/q)`` (lowest configuration only);
- ``deg``:     saddle plus degeneracy entropy ``-ln g`` where ``g`` is
  the number of minimum-weight configurations;
- ``trunc t``: exact sum over configurations of weight ``<= w_min + t``
  (low-lying fluctuations in an energy window);
- ``ball R``:  exact sum over configurations within Hamming distance
  ``R`` of the saddle set (fluctuations around the saddle point);
- ``exact``:   full sum (oracle).

Everything is computed exactly by Gray-code enumeration of all ``2**n``
configurations (n <= 25) or by DP over fault locations / qubits, so
logical error rates are exact expectations over all syndromes, not
Monte Carlo estimates (except the greedy-descent table, which samples
error configurations but scores decisions against the exact oracle).
"""

import math
import random
from collections import defaultdict

# ---------------------------------------------------------------- GF(2)


def popcount(x):
    return bin(x).count("1")


def gf2_rank(rows):
    piv = {}
    for r in rows:
        x = r
        while x:
            b = x.bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                piv[b] = x
                break
    return len(piv)


def gf2_nullspace(rows, n):
    """Basis of {x in F2^n : dot(r, x) = 0 for all r in rows}."""
    piv = {}
    for r in rows:
        x = r
        while x:
            b = x.bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                piv[b] = x
                break
    basis = []
    for f in range(n):
        if f in piv:
            continue
        x = 1 << f
        for b, row in piv.items():
            if (row >> f) & 1:
                x |= 1 << b
        basis.append(x)
    return basis


def quotient_reps(ker_basis, sub_rows):
    """Representatives of span(ker_basis) modulo span(sub_rows)."""
    piv = {}

    def reduce_(x):
        while x:
            b = x.bit_length() - 1
            if b in piv:
                x ^= piv[b]
            else:
                return x, b
        return 0, None

    for r in sub_rows:
        x, b = reduce_(r)
        if x:
            piv[b] = x
    reps = []
    for v in ker_basis:
        x, b = reduce_(v)
        if x:
            piv[b] = x
            reps.append(v)
    return reps


# ------------------------------------------------------------------ code


class Code:
    """Abstract CSS-like code: checks H, logicals L, stabilizer moves."""

    def __init__(self, name, n, checks, logicals, moves=None):
        self.name = name
        self.n = n
        self.checks = list(checks)
        self.logicals = list(logicals)
        self.k = len(logicals)
        if gf2_rank(self.checks + self.logicals) != gf2_rank(self.checks) + self.k:
            raise ValueError("logical rows must be independent of check rows")
        # descent moves must preserve (syndrome, class); drop any that
        # do not (e.g. truncated boundary stars of the cylinder)
        self.moves = [
            mv for mv in (moves or [])
            if self.syndrome(mv) == 0 and self.logical_class(mv) == 0
        ]
        self._hist = None
        self._configs = None

    # -- basic maps ------------------------------------------------------
    def syndrome(self, e):
        s = 0
        for i, h in enumerate(self.checks):
            if popcount(e & h) & 1:
                s |= 1 << i
        return s

    def logical_class(self, e):
        l = 0
        for i, r in enumerate(self.logicals):
            if popcount(e & r) & 1:
                l |= 1 << i
        return l

    def columns(self):
        cols = []
        for j in range(self.n):
            s = l = 0
            for i, h in enumerate(self.checks):
                if (h >> j) & 1:
                    s |= 1 << i
            for i, r in enumerate(self.logicals):
                if (r >> j) & 1:
                    l |= 1 << i
            cols.append((s, l))
        return cols

    # -- exact enumeration ----------------------------------------------
    def histogram(self):
        """{(syndrome, class): tuple of (weight, count)} via Gray code."""
        if self._hist is not None:
            return self._hist
        cols = self.columns()
        hist = defaultdict(lambda: [0] * (self.n + 1))
        hist[(0, 0)][0] = 1
        s = l = w = prev = 0
        for i in range(1, 1 << self.n):
            g = i ^ (i >> 1)
            j = (g ^ prev).bit_length() - 1
            cs, cl = cols[j]
            s ^= cs
            l ^= cl
            w += 1 if (g >> j) & 1 else -1
            hist[(s, l)][w] += 1
            prev = g
        self._hist = {
            key: tuple((w, c) for w, c in enumerate(row) if c)
            for key, row in hist.items()
        }
        self._syndromes = sorted({s for s, _ in self._hist})
        return self._hist

    def configs_by_class(self):
        """{(syndrome, class): list of error masks}.  Only for n <= 21."""
        if self._configs is not None:
            return self._configs
        if self.n > 21:
            raise ValueError("config listing only for n <= 21")
        out = defaultdict(list)
        for e in range(1 << self.n):
            out[(self.syndrome(e), self.logical_class(e))].append(e)
        self._configs = dict(out)
        return self._configs

    @property
    def syndromes(self):
        self.histogram()
        return self._syndromes

    def distance(self):
        hist = self.histogram()
        return min(
            w
            for (s, l), row in hist.items()
            if s == 0 and l != 0
            for w, _ in row
        )

    def class_size(self):
        hist = self.histogram()
        return sum(c for _, c in hist[(0, 0)])

    # -- free energies ----------------------------------------------------
    @staticmethod
    def _estimates(row, q, lnq):
        """All free-energy estimates for one class weight histogram."""
        wmin, g = row[0]
        z = sum(c * q ** w for w, c in row)
        est = {
            "exact": -math.log(z),
            "saddle": wmin * lnq,
            "deg": wmin * lnq - math.log(g),
            "z": z,
            "wmin": wmin,
            "g": g,
        }
        for t in (1, 2, 3):
            zt = sum(c * q ** w for w, c in row if w <= wmin + t)
            est[f"trunc{t}"] = -math.log(zt)
            est[f"examined{t}"] = sum(c for w, c in row if w <= wmin + t)
        est["examined0"] = g
        return est

    def analyse(self, p):
        """Per-syndrome exact class probabilities and all estimates."""
        cache = getattr(self, "_analyse_cache", None)
        if cache is None:
            cache = self._analyse_cache = {}
        if p in cache:
            return cache[p]
        q = p / (1 - p)
        lnq = math.log(1 / q)
        hist = self.histogram()
        out = []
        for s in self.syndromes:
            classes = {}
            for l in range(1 << self.k):
                row = hist.get((s, l))
                if row is not None:
                    classes[l] = self._estimates(row, q, lnq)
            ztot = sum(c["z"] for c in classes.values())
            for c in classes.values():
                c["prob"] = c["z"] / ztot
            out.append((s, ztot, classes))
        cache[p] = out
        return out

    @staticmethod
    def _decision(classes, mode):
        best = min(c[mode] for c in classes.values())
        return [l for l, c in classes.items() if c[mode] <= best + 1e-12]

    def logical_error_rates(self, p, modes=("exact", "saddle", "deg",
                                            "trunc1", "trunc2", "trunc3")):
        """Exact LER of each estimator mode at physical rate p."""
        err = {m: 0.0 for m in modes}
        tot = 0.0
        for _s, ztot, classes in self.analyse(p):
            for m in modes:
                chosen = self._decision(classes, m)
                good = sum(classes[l]["z"] for l in chosen) / len(chosen)
                err[m] += ztot - good
            tot += ztot
        return {m: err[m] / tot for m in modes}

    def flip_probability(self, p, mode):
        """Prob. (over true syndrome distribution) that mode's chosen set
        differs from the exact decoder's chosen set."""
        flip = tot = 0.0
        for _s, ztot, classes in self.analyse(p):
            if set(self._decision(classes, mode)) != set(
                self._decision(classes, "exact")
            ):
                flip += ztot
            tot += ztot
        return flip / tot

    def free_energy_errors(self, p):
        """Syndrome-probability-weighted mean |F_est - F_exact| over the
        exact decoder's chosen class, per mode."""
        modes = ("saddle", "deg", "trunc1", "trunc2")
        acc = {m: 0.0 for m in modes}
        tot = 0.0
        for _s, ztot, classes in self.analyse(p):
            chosen = self._decision(classes, "exact")[0]
            c = classes[chosen]
            for m in modes:
                acc[m] += ztot * abs(c[m] - c["exact"])
            tot += ztot
        return {m: acc[m] / tot for m in modes}

    def tie_fraction(self):
        """Fraction of syndromes where >=2 classes share the saddle weight."""
        hist = self.histogram()
        ties = 0
        for s in self.syndromes:
            wmins = [
                hist[(s, l)][0][0]
                for l in range(1 << self.k)
                if (s, l) in hist
            ]
            if wmins.count(min(wmins)) > 1:
                ties += 1
        return ties / len(self.syndromes)

    # -- fluctuation ball around the saddle set --------------------------
    def ball_estimates(self, p, radius):
        """F estimate summing configs within Hamming `radius` of any
        minimum-weight config of the class.  Returns (ler, mean examined
        fraction of the class).  n <= 21 only."""
        q = p / (1 - p)
        by_class = self.configs_by_class()
        hist = self.histogram()
        err = tot = examined = 0.0
        for s in self.syndromes:
            classes = {}
            for l in range(1 << self.k):
                cfgs = by_class.get((s, l))
                if not cfgs:
                    continue
                wmin = hist[(s, l)][0][0]
                saddles = [e for e in cfgs if popcount(e) == wmin]
                z_exact = sum(c * q ** w for w, c in hist[(s, l)])
                z_ball = 0.0
                cnt = 0
                for e in cfgs:
                    if any(popcount(e ^ sd) <= radius for sd in saddles):
                        z_ball += q ** popcount(e)
                        cnt += 1
                classes[l] = {"z": z_exact, "ball": -math.log(z_ball)}
                examined += cnt / len(cfgs)
            ztot = sum(c["z"] for c in classes.values())
            best = min(c["ball"] for c in classes.values())
            chosen = [l for l, c in classes.items() if c["ball"] <= best + 1e-12]
            err += ztot - sum(classes[l]["z"] for l in chosen) / len(chosen)
            tot += ztot
        n_classes = sum(
            1 for s in self.syndromes for l in range(1 << self.k)
            if (s, l) in hist
        )
        return err / tot, examined / n_classes

    # -- greedy descent within a class (FEED saddle search) --------------
    def descent(self, e):
        """Steepest descent by stabilizer moves; returns (config, steps)."""
        steps = 0
        while True:
            w = popcount(e)
            best_e, best_w = e, w
            for mv in self.moves:
                cand = e ^ mv
                cw = popcount(cand)
                if cw < best_w:
                    best_e, best_w = cand, cw
            if best_e == e:
                return e, steps
            e = best_e
            steps += 1

    def particular_solution(self, s):
        """One config e with H e = s (GF(2) elimination, free vars = 0).

        Depends only on the syndrome, so descent proposals built from it
        do not leak the true logical class.
        """
        rows = []
        for i, h in enumerate(self.checks):
            rows.append([h, (s >> i) & 1])
        piv = {}
        for mask, rhs in rows:
            x, r = mask, rhs
            while x:
                b = x.bit_length() - 1
                if b in piv:
                    px, pr = piv[b]
                    x ^= px
                    r ^= pr
                else:
                    piv[b] = (x, r)
                    break
            else:
                if r:
                    return None
        e = 0
        for b in sorted(piv):
            mask, r = piv[b]
            # value of pivot bit given already-chosen lower bits
            val = r ^ (popcount(mask & e & ((1 << b) - 1)) & 1)
            if val:
                e |= 1 << b
        return e

    def coset_reps(self):
        """Min-weight config in ker(H) for each logical class."""
        hist = self.histogram()
        reps = {}
        # search increasing weight over ker(H) via enumeration of classes
        by_class = None
        for l in range(1 << self.k):
            wmin = hist[(0, l)][0][0]
            if self.n <= 21:
                if by_class is None:
                    by_class = self.configs_by_class()
                reps[l] = next(
                    e for e in by_class[(0, l)] if popcount(e) == wmin
                )
            else:
                reps[l] = self._find_config(0, l, wmin)
        return reps

    def _find_config(self, s, l, w):
        # DFS over qubits with pruning by remaining weight (n <= 25, w small)
        cols = self.columns()
        order = list(range(self.n))

        def dfs(i, e, cs, cl, cw):
            if cw > w:
                return None
            if i == self.n:
                return e if (cs == s and cl == l and cw == w) else None
            if cw + (self.n - i) < w:
                return None
            r = dfs(i + 1, e, cs, cl, cw)
            if r is not None:
                return r
            ds, dl = cols[order[i]]
            return dfs(i + 1, e | (1 << order[i]), cs ^ ds, cl ^ dl, cw + 1)

        return dfs(0, 0, 0, 0, 0)


# ------------------------------------------------------------- code zoo


def steane():
    """[[7,1,3]] Steane code, X-error decoding (Hamming checks)."""
    checks = [0, 0, 0]
    for j in range(7):
        for i in range(3):
            if (j + 1) >> i & 1:
                checks[i] |= 1 << j
    # moves: weight-4 simplex codewords (X stabilizers)
    moves = []
    for a in range(1, 8):
        mask = 0
        for j in range(7):
            if popcount(a & (j + 1)) & 1:
                mask |= 1 << j
        moves.append(mask)
    return Code("steane7", 7, checks, [0b1111111], moves)


def toric(d):
    """[[2 d^2, 2, d]] toric code, plaquette checks, star moves."""
    n = 2 * d * d
    h = lambda x, y: (y % d) * d + (x % d)
    v = lambda x, y: d * d + (y % d) * d + (x % d)
    checks, moves = [], []
    for y in range(d):
        for x in range(d):
            m = 0
            for qq in (h(x, y), h(x, y + 1), v(x, y), v(x + 1, y)):
                m |= 1 << qq
            checks.append(m)
            star = 0
            for qq in (h(x, y), h(x - 1, y), v(x, y), v(x, y - 1)):
                star |= 1 << qq
            moves.append(star)
    l1 = sum(1 << h(x, 0) for x in range(d))
    l2 = sum(1 << v(0, y) for y in range(d))
    return Code(f"toric{d}", n, checks, [l1, l2], moves)


def cylinder(width, height):
    """Cylinder (wrap in x, open in y): plaquette checks, star moves.

    Boundaries break the translation symmetry of the toric code, so
    class degeneracies are asymmetric.
    """
    W, Hh = width, height
    n = W * (Hh + 1) + W * Hh
    h = lambda x, y: y * W + (x % W)
    v = lambda x, y: W * (Hh + 1) + y * W + (x % W)
    checks, moves = [], []
    for y in range(Hh):
        for x in range(W):
            m = 0
            for qq in (h(x, y), h(x, y + 1), v(x, y), v(x + 1, y)):
                m |= 1 << qq
            checks.append(m)
    for y in range(Hh + 1):
        for x in range(W):
            star = (1 << h(x, y)) | (1 << h(x - 1, y))
            if y < Hh:
                star |= 1 << v(x, y)
            if y > 0:
                star |= 1 << v(x, y - 1)
            moves.append(star)
    l1 = sum(1 << h(x, 0) for x in range(W))
    l2 = sum(1 << v(0, y) for y in range(Hh))
    return Code(f"cyl{W}x{Hh}", n, checks, [l1, l2], moves)


def bivariate_bicycle(l, m, a_terms=((3, 0), (0, 1), (0, 2)),
                      b_terms=((0, 3), (1, 0), (2, 0))):
    """Bivariate bicycle code on Z_l x Z_m (same monomials as the
    [[144,12,12]] / [[288,12,18]] family in the abstract, tiny l, m).

    H_X = [A | B], H_Z = [B^T | A^T]; decode X errors with checks H_Z,
    logical Z representatives from ker(H_X) mod rowspace(H_Z), moves =
    rows of H_X.
    """
    N = l * m

    def block(terms):
        rows = [0] * N
        for dx, dy in terms:
            for y in range(m):
                for x in range(l):
                    i = y * l + x
                    j = ((y + dy) % m) * l + ((x + dx) % l)
                    rows[i] |= 1 << j
        return rows

    def transpose(rows):
        out = [0] * N
        for i, r in enumerate(rows):
            for j in range(N):
                if (r >> j) & 1:
                    out[j] |= 1 << i
        return out

    A, B = block(a_terms), block(b_terms)
    hx = [a | (b << N) for a, b in zip(A, B)]
    at, bt = transpose(A), transpose(B)
    hz = [b | (a << N) for a, b in zip(at, bt)]
    reps = quotient_reps(gf2_nullspace(hx, 2 * N), hz)
    return Code(f"bb{l}x{m}", 2 * N, hz, reps, hx)


# ------------------------------------------- fault (circuit-level) model


def fault_histogram(code, fault_patterns):
    """DP over fault locations: {(syndrome, class): ((faults, count),)}.

    Each fault location independently fires with rate p and XORs its
    error pattern into the data.  Hook faults (ancilla fault spreading
    to a pair of data qubits) are patterns of weight 2 costing one fault.
    """
    dp = {(0, 0): [1]}
    for pat in fault_patterns:
        ds, dl = code.syndrome(pat), code.logical_class(pat)
        ndp = defaultdict(list)
        for (s, l), row in dp.items():
            for key in ((s, l), (s ^ ds, l ^ dl)):
                tgt = ndp[key]
                if len(tgt) < len(row) + 1:
                    tgt.extend([0] * (len(row) + 1 - len(tgt)))
            for f, c in enumerate(row):
                if not c:
                    continue
                ndp[(s, l)][f] += c
                ndp[(s ^ ds, l ^ dl)][f + 1] += c
        dp = ndp
    return {
        key: tuple((f, c) for f, c in enumerate(row) if c)
        for key, row in dp.items()
    }


def hook_fault_patterns(code):
    """Data faults (weight-1 patterns) + one hook fault per check,
    spreading to the first two qubits of the check support."""
    patterns = [1 << j for j in range(code.n)]
    for h in code.checks:
        support = [j for j in range(code.n) if (h >> j) & 1]
        if len(support) >= 2:
            patterns.append((1 << support[0]) | (1 << support[1]))
    return patterns


def ler_from_histogram(hist, k, p, modes=("exact", "saddle", "deg", "trunc1")):
    """Exact LERs for a {(syndrome, class): weight histogram} model."""
    q = p / (1 - p)
    lnq = math.log(1 / q)
    err = {m: 0.0 for m in modes}
    tot = 0.0
    syndromes = sorted({s for s, _ in hist})
    for s in syndromes:
        classes = {
            l: Code._estimates(hist[(s, l)], q, lnq)
            for l in range(1 << k)
            if (s, l) in hist
        }
        ztot = sum(c["z"] for c in classes.values())
        for m in modes:
            chosen = Code._decision(classes, m)
            err[m] += ztot - sum(classes[l]["z"] for l in chosen) / len(chosen)
        tot += ztot
    return {m: err[m] / tot for m in modes}


def ler_mismatched(true_hist, assumed_hist, k, p, mode="exact"):
    """LER when the decoder estimates free energies from `assumed_hist`
    but errors follow `true_hist` (both at rate p)."""
    q = p / (1 - p)
    lnq = math.log(1 / q)
    err = tot = 0.0
    syndromes = sorted({s for s, _ in true_hist})
    for s in syndromes:
        true_classes = {
            l: Code._estimates(true_hist[(s, l)], q, lnq)
            for l in range(1 << k)
            if (s, l) in true_hist
        }
        assumed = {
            l: Code._estimates(assumed_hist[(s, l)], q, lnq)
            for l in range(1 << k)
            if (s, l) in assumed_hist
        }
        ztot = sum(c["z"] for c in true_classes.values())
        chosen = Code._decision(assumed, mode)
        err += ztot - sum(true_classes[l]["z"] for l in chosen) / len(chosen)
        tot += ztot
    return err / tot


# -------------------------------------- heterogeneous / perturbed priors


def dp_free_energies(code, q_per_qubit):
    """Exact F(s, l) for per-qubit odds q_j, by DP over qubits.

    Returns {(syndrome, class): F}.  Also returns saddle energies
    (min sum of ln(1/q_j)) via a min-plus DP in the same pass structure.
    """
    cols = code.columns()
    z = {(0, 0): 1.0}
    best = {(0, 0): 0.0}
    for j, (cs, cl) in enumerate(cols):
        qj = q_per_qubit[j]
        ej = math.log(1 / qj)
        nz = defaultdict(float)
        for (s, l), val in z.items():
            nz[(s, l)] += val
            nz[(s ^ cs, l ^ cl)] += val * qj
        z = nz
        nbest = dict(best)
        for (s, l), val in best.items():
            key = (s ^ cs, l ^ cl)
            cand = val + ej
            if key not in nbest or cand < nbest[key]:
                nbest[key] = cand
        best = nbest
    free = {key: -math.log(val) for key, val in z.items()}
    return free, best


def perturbed_ensemble_ler(code, p, sigma, restarts, seed=0, combine="meanF"):
    """Decoder restarts with per-qubit priors perturbed by
    q_j' = q * exp(sigma * g_j), g_j ~ N(0, 1) (perturbed-prior restarts
    as in perturbed BP-FEED).  Each restart estimates exact free energies
    under its perturbed priors; decisions combine by mean F or majority
    vote.  LER is exact over the true syndrome distribution.
    """
    rng = random.Random(seed)
    q = p / (1 - p)
    hist = code.histogram()
    # true class probabilities per syndrome
    true = {}
    for s in code.syndromes:
        classes = {
            l: Code._estimates(hist[(s, l)], q, math.log(1 / q))
            for l in range(1 << code.k)
            if (s, l) in hist
        }
        true[s] = classes
    votes = {s: defaultdict(float) for s in code.syndromes}
    mean_f = {s: defaultdict(float) for s in code.syndromes}
    for _ in range(restarts):
        q_pert = [q * math.exp(sigma * rng.gauss(0, 1)) for _ in range(code.n)]
        free, _saddle = dp_free_energies(code, q_pert)
        for s in code.syndromes:
            cand = {l: free[(s, l)] for l in true[s]}
            best = min(cand.values())
            chosen = [l for l, f in cand.items() if f <= best + 1e-12]
            for l in chosen:
                votes[s][l] += 1.0 / len(chosen)
            for l, f in cand.items():
                mean_f[s][l] += f / restarts
    err = tot = 0.0
    for s in code.syndromes:
        classes = true[s]
        ztot = sum(c["z"] for c in classes.values())
        scores = votes[s] if combine == "vote" else mean_f[s]
        if combine == "vote":
            best = max(scores[l] for l in classes)
            chosen = [l for l in classes if scores[l] >= best - 1e-12]
        else:
            best = min(scores[l] for l in classes)
            chosen = [l for l in classes if scores[l] <= best + 1e-12]
        err += ztot - sum(classes[l]["z"] for l in chosen) / len(chosen)
        tot += ztot
    return err / tot
