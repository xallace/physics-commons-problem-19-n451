"""Local Bernasconi search, run 4: optimize supports of exactly six, seven or eight spins."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft

N = 451
REFERENCE = 12625
SEED = 451042026
INDEX = np.arange(N, dtype=np.int32)
SIZES = (6, 7, 8)


def direct_correlations(spins):
    x = np.asarray(spins, dtype=np.int64)
    if x.shape != (N,) or not np.all((x == -1) | (x == 1)):
        raise ValueError('Expected 451 signs.')
    return np.correlate(x, x, mode='full')[N - 1:]


def exact_energy(spins):
    c = direct_correlations(spins)[1:]
    return int(c @ c)


def bit_correlations(spins):
    bits = sum((int(v) > 0) << i for i, v in enumerate(spins))
    return [N] + [N - k - 2 * (((bits ^ (bits >> k)) & ((1 << (N-k))-1)).bit_count())
                  for k in range(1, N)]


def confirmed_energy(spins):
    c = direct_correlations(spins).tolist()
    assert c == bit_correlations(spins)
    return sum(v * v for v in c[1:])


def flipped(spins, support):
    sites = np.asarray(support, dtype=np.int32)
    assert len(np.unique(sites)) == len(sites) and np.all((0 <= sites) & (sites < N))
    out = np.asarray(spins, dtype=np.int32).copy()
    out[sites] *= -1
    return out


def integers(values):
    rounded = np.rint(values)
    if np.max(np.abs(values - rounded)) > 1e-5:
        raise ArithmeticError('FFT estimate is not sufficiently close to an integer.')
    return rounded.astype(np.int32)


def all_insertion_energies(rows):
    """For each row return the absolute energy after one more specified flip."""
    spec = rfft(rows.astype(np.float64), n=1024, axis=1, workers=1)
    power = spec * spec.conj()
    c = integers(irfft(power, n=1024, axis=1, workers=1)[:, 1:N])
    e = np.einsum('ij,ij->i', c, c)
    triple = integers(irfft(power * spec, n=1024, axis=1, workers=1)[:, :N])
    mirror = integers(irfft(spec * spec, n=1024, axis=1, workers=1)[:, 0:2*N:2])
    return e[:, None] + 4 * (2*N - 2 + mirror - rows * triple)


def swap_table(origin, support):
    """Drop any one member, insert any nonmember. All proposals retain size k."""
    y = flipped(origin, support)
    rows = np.tile(y, (len(support), 1))
    rows[np.arange(len(support)), support] *= -1
    return all_insertion_energies(rows)


def validate_tables(origin):
    rng = np.random.default_rng(86451)
    tested = 0
    for k in SIZES:
        for _ in range(2):
            support = np.sort(rng.choice(N, size=k, replace=False))
            table = swap_table(origin, support)
            for row in range(k):
                options = np.setdiff1d(INDEX, support)
                for site in rng.choice(options, size=8, replace=False):
                    moved = support.copy()
                    moved[row] = site
                    assert table[row, site] == confirmed_energy(flipped(origin, moved))
                    tested += 1
    return tested


def support_search(origin, first, rng, steps, banned=None):
    support = np.array(first, dtype=np.int32)
    k = len(support)
    assert k in SIZES
    allowed = np.ones(N, dtype=bool) if banned is None else ~banned.copy()
    assert np.all(allowed[support])
    entry_lock = np.zeros(N, dtype=np.int32)
    best = exact_energy(flipped(origin, support))
    winner = support.copy()
    stale = 0
    counted = 0
    for t in range(steps):
        if stale >= 15:
            support = winner.copy()
            locations = rng.choice(k, size=3, replace=False)
            pool = allowed.copy()
            pool[support] = False
            support[locations] = rng.choice(np.flatnonzero(pool), size=3, replace=False)
            entry_lock.fill(0)
            stale = 0
        scores = swap_table(origin, support)
        eligible = allowed.copy()
        eligible[support] = False
        counted += k * int(np.count_nonzero(eligible))
        valid = eligible[None, :] & ((entry_lock[None, :] <= t) | (scores < best))
        scores[~valid] = 100000000
        flat = scores.ravel()
        if t % 9 == 7:
            # Rank bands add diversity, but never replace a better documented incumbent.
            positions = np.argpartition(flat, 11)[:12]
            move = int(rng.choice(positions))
            lowest = int(np.argmin(flat))
        else:
            minimum = int(flat.min())
            ties = np.flatnonzero(flat == minimum)
            move = int(rng.choice(ties))
            lowest = move
        if int(flat[lowest]) < best:
            row, site = divmod(lowest, N)
            winner = support.copy()
            winner[row] = site
            best = int(flat[lowest])
            stale = 0
        else:
            stale += 1
        row, site = divmod(move, N)
        entry_lock[support[row]] = t + int(rng.integers(3, 8))
        support[row] = site
    winner = np.sort(winner)
    assert best == confirmed_energy(flipped(origin, winner))
    return best, winner, counted


def direct_support_search(origin, prior_groups, restarts=48, steps=72):
    rng = np.random.default_rng(SEED)
    field_order = np.argsort(all_insertion_energies(origin[None, :])[0], kind='stable')
    here = exact_energy(origin)
    report = {}
    for k in SIZES:
        old = np.asarray(prior_groups[k], dtype=np.int32)
        best = confirmed_energy(flipped(origin, old))
        starting_best = best
        winner = old.copy()
        counted = 0
        run_bests = []
        for restart in range(restarts):
            if restart == 0:
                seed = old.copy()
            elif restart % 4 < 2:
                seed = winner.copy()
                replacement = 2 + restart % (k-2)
                out = rng.choice(k, size=replacement, replace=False)
                possible = np.setdiff1d(field_order[:200], seed)
                seed[out] = rng.choice(possible, size=replacement, replace=False)
            elif restart % 4 == 2:
                seed = rng.choice(field_order[:72], size=k, replace=False)
            else:
                seed = rng.choice(N, size=k, replace=False)
            e, found, evaluated = support_search(origin, seed, rng, steps)
            counted += evaluated
            run_bests.append(e)
            if e < best:
                best = e
                winner = found.copy()
        report[str(k)] = {
            'energy': best, 'delta_from_fixed_origin': best - here, 'previous_witness_energy': starting_best,
            'sites_zero_based': np.sort(winner).tolist(), 'restarts': restarts, 'sweeps_per_restart': steps,
            'ranked_support_exchanges_including_repeats': counted, 'restart_best_energies': run_bests,
        }
    return report


def committed_chains(origin, direct, chains=12, steps=36):
    rng = np.random.default_rng(SEED + 1)
    champion = origin.copy()
    incumbent = exact_energy(origin)
    for k in SIZES:
        y = flipped(origin, direct[str(k)]['sites_zero_based'])
        value = confirmed_energy(y)
        if value < incumbent:
            incumbent, champion = value, y.copy()
    accepted = {str(k): 0 for k in SIZES}
    proposal_counts = {str(k): 0 for k in SIZES}
    uphill = 0
    paths = []
    best_seen_by_size = {str(k): None for k in SIZES}
    for chain in range(chains):
        current = (champion if chain % 3 == 0 else origin).copy()
        start = current.copy()
        lock = np.zeros(N, dtype=np.int32)
        trace = []
        for t in range(steps):
            k = SIZES[(t + chain) % len(SIZES)]
            banned = lock > t
            free = np.flatnonzero(~banned)
            field = all_insertion_energies(current[None, :])[0]
            ranked = free[np.argsort(field[free], kind='stable')]
            starting_sets = [rng.choice(ranked[:55], size=k, replace=False),
                             rng.choice(free, size=k, replace=False)]
            if t == 0:
                starting_sets.append(np.array(direct[str(k)]['sites_zero_based'], dtype=np.int32))
            trials = []
            for seed in starting_sets:
                e, found, counted = support_search(current, seed, rng, 9, banned)
                proposal_counts[str(k)] += counted
                trials.append((e, tuple(found.tolist())))
            trials.sort()
            best_proposal, proposal = trials[0]
            if best_proposal < incumbent:
                champion = flipped(current, proposal)
                incumbent = confirmed_energy(champion)
                assert incumbent == best_proposal
            choice = 1 if t % 11 == 6 else 0
            predicted, group = trials[choice]
            before = exact_energy(current)
            updated = flipped(current, group)
            assert np.count_nonzero(updated != current) == k
            after = confirmed_energy(updated)
            assert predicted == after
            cluster = list(group)
            trace.append({'k': k, 'sites_zero_based': cluster, 'before': before, 'after': after})
            accepted[str(k)] += 1
            if best_seen_by_size[str(k)] is None or after < best_seen_by_size[str(k)]:
                best_seen_by_size[str(k)] = after
            uphill += int(after > before)
            lock[cluster] = t + int(rng.integers(2, 5))
            current = updated
        paths.append({'chain': chain + 1, 'start_spins': start.tolist(), 'moves': trace})
    return champion, {'accepted_by_size': accepted, 'uphill': uphill, 'paths': paths,
                      'ranked_support_exchanges_by_size_including_repeats': proposal_counts,
                      'lowest_accepted_endpoint_by_size': best_seen_by_size}


def initial_interactions(x):
    x = np.asarray(x, dtype=np.int32)
    lags = np.arange(1, N, dtype=np.int32)
    padded = np.append(x, np.int32(0))
    lower = np.where(INDEX[:, None] >= lags, INDEX[:, None] - lags, N)
    higher = np.where(INDEX[:, None] + lags < N, INDEX[:, None] + lags, N)
    d = -2 * x[:, None] * (padded[lower] + padded[higher])
    corr = direct_correlations(x)
    a = (2 * (d @ corr[1:]) + np.einsum('ik,ik->i', d, d)).astype(np.int32)
    i, j = np.triu_indices(N, 1)
    h = j - i
    repair = 4 * x[i] * x[j]
    cross = d @ d.T
    b = np.zeros((N, N), dtype=np.int32)
    b[i, j] = 2 * cross[i, j] + 2 * repair * (corr[h] + d[i, h-1] + d[j, h-1]) + repair ** 2
    b[j, i] = b[i, j]
    ext = np.zeros(3 * N, dtype=np.int32)
    ext[N:2*N] = x
    return a, b, ext


def cubic_term(ext, i, u, v):
    p, q, r = i + u - v, i + v - u, u + v - i
    completions = ext[N+p] * (p != v) + ext[N+q] * (q != u) + ext[N+r] * (r != i)
    return -32 * ext[N+i] * ext[N+u] * ext[N+v] * completions


def remainder_bound(r):
    # Conservative absolute bound for the terms beyond the pair degree, at
    # *any* current spin state, including states changed by an entire prefix.
    return 96 * math.comb(r, 3) + 64 * math.comb(r, 4)


class StopAudit(Exception):
    """Reproducible cell budget reached; do not claim completeness."""


def fixed_size_audit(x, k, known_group, cell_budget, target=None, domain=None):
    # target=None certifies the attained minimum when complete; target=1
    # looks for any non-increasing move (all energies here are integers).
    baseline = confirmed_energy(x)
    witness = list(map(int, known_group))
    assert len(witness) == k
    best = confirmed_energy(flipped(x, witness)) - baseline
    initial_upper = best
    before_a, before_b, before_ext = initial_interactions(x)
    domain = INDEX.copy() if domain is None else np.asarray(domain, dtype=np.int32)
    assert len(set(domain.tolist())) == len(domain) and set(witness).issubset(set(domain.tolist()))
    counts = {'nodes': 0, 'pair_cells': 0, 'covered': 0, 'terminal_evaluations': 0,
              'bound_prunes': 0, 'incumbent_improvements': 0}

    def cutoff():
        return best if target is None else min(best, target)

    def update(value, sites):
        nonlocal best, witness
        if value < best:
            assert confirmed_energy(flipped(x, sites)) - baseline == value
            best = int(value)
            witness = list(map(int, sites))
            counts['incumbent_improvements'] += 1

    def visit(prefix, e, ids, a, b, ext, r):
        m = len(ids)
        if counts['pair_cells'] + m * m > cell_budget:
            raise StopAudit()
        counts['pair_cells'] += m * m
        counts['nodes'] += 1
        if r == 1:
            w = int(np.argmin(a))
            update(e + int(a[w]), prefix + [int(ids[w])])
            counts['covered'] += m
            counts['terminal_evaluations'] += m
            return
        if r == 2:
            u, v = np.triu_indices(m, 1)
            values = e + a[u] + a[v] + b[u, v]
            w = int(np.argmin(values))
            update(int(values[w]), prefix + [int(ids[u[w]]), int(ids[v[w]])])
            counts['covered'] += len(values)
            counts['terminal_evaluations'] += len(values)
            return
        # Each selected vertex needs r-1 distinct partners. Sum its least
        # r-1 possible incident edge weights, then divide by two for overlap.
        bd = b.copy()
        np.fill_diagonal(bd, 1000000)
        low = np.partition(bd, r - 2, axis=1)[:, :r-1]
        stars = low.sum(axis=1, dtype=np.int32)
        weights = 2 * a + stars
        minimum = int(np.partition(weights, r - 1)[:r].sum())
        potential = a // (r - 1)
        shifted = bd + potential[:, None] + potential[None, :]
        low_shifted = np.partition(shifted, r - 2, axis=1)[:, :r-1]
        star_shifted = low_shifted.sum(axis=1, dtype=np.int32)
        w_shifted = 2 * (a - (r - 1) * potential) + star_shifted
        alternative = int(np.partition(w_shifted, r - 1)[:r].sum())
        minimum = max(minimum, alternative)
        if 2 * e + minimum - 2 * remainder_bound(r) >= 2 * cutoff():
            counts['covered'] += math.comb(m, r)
            counts['bound_prunes'] += 1
            return
        # A unique partition of all completions: at this node designate the
        # least (in this local ordering) selected site as the next anchor.
        order = np.lexsort((ids, weights))
        stars_minus = (stars - low.max(axis=1))[order]
        ids = ids[order]
        a = a[order]
        b = b[np.ix_(order, order)]
        rr = r - 1
        allowed_anchors = m - r + 1
        conditional_single = a[None, :] + b[:allowed_anchors, :]
        child_terms = 2 * conditional_single + stars_minus[None, :]
        excluded = np.arange(m)[None, :] <= np.arange(allowed_anchors)[:, None]
        child_terms[excluded] = 1000000
        smallest = np.partition(child_terms, rr - 1, axis=1)[:, :rr]
        lower2 = 2 * (e + a[:allowed_anchors]) + smallest.sum(axis=1)
        # For the child, redistribute the singles for selecting rr sites.
        # The dynamic suffix minima only use potential partners later than p.
        transfer = a // (rr - 1)
        edge = b + transfer[:, None] + transfer[None, :]
        np.fill_diagonal(edge, 1000000)
        suffix = np.zeros_like(edge)
        for iteration in range(rr - 1):
            along = edge.copy()
            if iteration:
                along[:, :-1] += suffix[:, 1:]
                along[:, -1] = 1000000
            suffix = np.minimum.accumulate(along[:, ::-1], axis=1)[:, ::-1]
        stronger = (2 * (conditional_single - (rr-1) * transfer[None, :])
                    + suffix.T[1:allowed_anchors + 1])
        stronger[excluded] = 1000000
        improved = np.partition(stronger, rr - 1, axis=1)[:, :rr].sum(axis=1)
        lower2 = np.maximum(lower2, 2 * (e + a[:allowed_anchors]) + improved)
        lower2 -= 2 * (96 * math.comb(rr, 2) + remainder_bound(rr))
        pass_mask = lower2 < 2 * cutoff()
        # Count all certified branches before working on the unresolved ones,
        # so that a budget stop never discards already proved exclusions.
        for p in np.flatnonzero(~pass_mask):
            counts['covered'] += math.comb(m - int(p) - 1, rr)
            counts['bound_prunes'] += 1
        for pp in np.flatnonzero(pass_mask):
            p = int(pp)
            if int(lower2[p]) >= 2 * cutoff():
                counts['covered'] += math.comb(m - p - 1, rr)
                counts['bound_prunes'] += 1
                continue
            site = int(ids[p])
            tail = ids[p+1:]
            additions = cubic_term(ext, site, tail[:, None], tail[None, :])
            next_b = b[p+1:, p+1:] + additions
            next_a = conditional_single[p, p+1:]
            next_ext = ext.copy()
            next_ext[N+site] *= -1
            visit(prefix + [site], e + int(a[p]), tail, next_a, next_b, next_ext, rr)

    try:
        visit([], 0, domain.copy(), before_a[domain], before_b[np.ix_(domain, domain)], before_ext, k)
    except StopAudit:
        pass
    total = math.comb(len(domain), k)
    assert 0 <= counts['covered'] <= total
    complete = counts['covered'] == total
    assert confirmed_energy(flipped(x, witness)) == baseline + best
    return {'size': k, 'total_groups': total, 'complete': complete,
            'uncertified_groups': total - counts['covered'], 'cutoff_target': target,
            'exact_minimum_increment': best if complete and (target is None or best <= target) else None,
            'proved_strict_increase_for_all': bool(complete and best > 0 and (target is None or target > 0)),
            'initial_attained_increment': initial_upper, 'best_attained_increment': best,
            'sites_zero_based': sorted(witness), 'pair_cell_budget': cell_budget, **counts}


def verify_pruning_on_small_domains(origin, direct):
    from itertools import combinations
    rng = np.random.default_rng(70451)
    # One block includes the low energy witnesses, the other has many equally
    # spaced indices, stressing the arithmetic-progression interaction terms.
    important = sorted(set(i for k in SIZES for i in direct[str(k)]['sites_zero_based']))
    pool = np.setdiff1d(INDEX, np.asarray(important))
    important.extend(map(int, rng.choice(pool, size=14-len(important), replace=False)))
    domains = [np.asarray(important), np.arange(115, 129, dtype=np.int32)]
    base = exact_energy(origin)
    rows = []
    for number, domain in enumerate(domains, 1):
        for k in SIZES:
            # Direct, unpruned, integer evaluation independent of the stored
            # derivatives, the spectral scoring, and the branch ordering.
            lowest = None
            amount = 0
            for group in combinations(domain.tolist(), k):
                score = exact_energy(flipped(origin, group)) - base
                lowest = score if lowest is None else min(lowest, score)
                amount += 1
            report = fixed_size_audit(origin, k, domain[:k], 10000000, target=None, domain=domain)
            assert report['complete'] and report['exact_minimum_increment'] == lowest
            assert amount == report['total_groups']
            rows.append({'domain': number, 'sites_zero_based': domain.tolist(), 'size': k,
                         'integer_cases': amount, 'matching_min_increment': lowest})
    return rows


def build_result(input_bytes, origin, champion, direct, walks, audits, table_checks, subset_tests):
    rap = 0
    for chain in walks['paths']:
        x = np.array(chain['start_spins'], dtype=np.int32)
        for step in chain['moves']:
            assert exact_energy(x) == step['before']
            sites = step['sites_zero_based']
            assert len(set(sites)) == len(sites) == step['k'] and step['k'] in SIZES
            x = flipped(x, sites)
            b = bit_correlations(x)
            assert sum(v*v for v in b[1:]) == step['after']
            rap += 1
    assert rap == sum(walks['accepted_by_size'].values())
    initial = confirmed_energy(origin)
    best = champion.copy()
    for k in SIZES:
        for g in (direct[str(k)]['sites_zero_based'], audits[str(k)]['sites_zero_based']):
            y = flipped(origin, g)
            if confirmed_energy(y) < exact_energy(best):
                best = y
    e = confirmed_energy(best)
    return {
        'problem': 'Physics Commons 19: Bernasconi model', 'run': 4, 'length': N,
        'input_run3_sha256': hashlib.sha256(input_bytes).hexdigest(), 'rng_seed': SEED,
        'initial_energy': initial, 'energy': e, 'reference_energy': REFERENCE,
        'energy_minus_reference': e - REFERENCE, 'merit_factor': N*N / (2*e),
        'unchanged_sequence': bool(np.array_equal(origin, best)),
        'spins': [int(s) for s in best], 'aperiodic_autocorrelations_for_lags_1_to_450': bit_correlations(best)[1:],
        'direct_support_optimization_from_initial_sequence': direct,
        'multi_step_chains': walks, 'full_or_budget_limited_integer_audits_from_initial_sequence': audits,
        'checks': {'insertion_table_integer_controls': table_checks, 'bitwise_move_replays': rap,
                   'brute_force_small_domains': subset_tests},
        'official_checker_run': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parent.parent / 'Problem-19-n451-Lauf03' / 'ergebnis.json'
    parser.add_argument('--start', type=Path, default=default)
    args = parser.parse_args()
    raw = args.start.read_bytes()
    previous = json.loads(raw)
    origin = np.asarray(previous['spins'], dtype=np.int32)
    assert confirmed_energy(origin) == previous['energy'] == 16133
    old_groups = {k: previous['deep_search_on_initial_sequence_best_found'][str(k)]['sites_zero_based'] for k in SIZES}
    table_checks = validate_tables(origin)
    direct = direct_support_search(origin, old_groups)
    champion, paths = committed_chains(origin, direct)
    audits = {}
    for k, limit, target in ((6, 250000000, None), (7, 180000000, 1), (8, 180000000, 1)):
        audits[str(k)] = fixed_size_audit(origin, k, direct[str(k)]['sites_zero_based'], limit, target)
    tests = verify_pruning_on_small_domains(origin, direct)
    result = build_result(raw, origin, champion, direct, paths, audits, table_checks, tests)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
