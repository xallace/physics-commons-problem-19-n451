"""Bernasconi n=451, run 3. Only groups of five to eight spins are committed."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import math

import numpy as np
from scipy.fft import rfft, irfft

N = 451
REFERENCE = 12625
SEED = 451032026
INDICES = np.arange(N, dtype=np.int32)
LAGS = np.arange(1, N, dtype=np.int32)
PAIR_A, PAIR_B = np.triu_indices(N, k=1)
PAIR_A = PAIR_A.astype(np.int32)
PAIR_B = PAIR_B.astype(np.int32)
LOW = np.where(INDICES[:, None] >= LAGS, INDICES[:, None] - LAGS, N)
HIGH = np.where(INDICES[:, None] + LAGS < N, INDICES[:, None] + LAGS, N)


def autocorr(s):
    x = np.asarray(s, dtype=np.int64)
    if x.shape != (N,) or not np.all((x == 1) | (x == -1)):
        raise ValueError('Expected exactly 451 spins of value -1 or +1.')
    return np.correlate(x, x, 'full')[N - 1:]


def exact_energy(s):
    c = autocorr(s)[1:]
    return int(c @ c)


def bit_corr(s):
    bits = sum((int(a) > 0) << i for i, a in enumerate(s))
    return [N] + [N - k - 2 * (((bits ^ (bits >> k)) & ((1 << (N - k)) - 1)).bit_count())
                  for k in range(1, N)]


def flipped(s, group):
    out = np.asarray(s, dtype=np.int32).copy()
    sites = np.array(group, dtype=np.int32)
    assert len(np.unique(sites)) == len(sites)
    out[sites] *= -1
    return out


def interaction_tables(s):
    x = np.asarray(s, dtype=np.int32)
    padded = np.append(x, np.int32(0))
    c = autocorr(x)
    change = -2 * x[:, None] * (padded[LOW] + padded[HIGH])
    single = (2 * (change @ c[1:]) + np.einsum('ih,ih->i', change, change)).astype(np.int32)
    cross = change @ change.T
    lag = PAIR_B - PAIR_A
    repair = 4 * x[PAIR_A] * x[PAIR_B]
    b_values = (2 * cross[PAIR_A, PAIR_B] + 2 * repair *
                (c[lag] + change[PAIR_A, lag - 1] + change[PAIR_B, lag - 1]) + repair ** 2)
    pair = np.zeros((N, N), dtype=np.int32)
    pair[PAIR_A, PAIR_B] = b_values
    pair[PAIR_B, PAIR_A] = b_values
    extended = np.zeros(3 * N, dtype=np.int32)
    extended[N:2 * N] = x
    return single, pair, extended


def cubic(x, ext, a, b, c):
    # Every true quartic term consists of four distinct sites with equal
    # opposing pair sums. There are at most three completing sites for a triple.
    t1 = a + b - c
    t2 = a + c - b
    t3 = b + c - a
    rest = (ext[N + t1] * (t1 != c) + ext[N + t2] * (t2 != b)
            + ext[N + t3] * (t3 != a))
    return -32 * x[a] * x[b] * x[c] * rest


def quartic(x, a, b, c, d):
    match = ((a + b == c + d) | (a + c == b + d) | (a + d == b + c))
    return 64 * x[a] * x[b] * x[c] * x[d] * match


def exact_group_delta(x, tables, group):
    single, pair, ext = tables
    total = sum(int(single[i]) for i in group)
    total += sum(int(pair[i, j]) for i, j in combinations(group, 2))
    total += sum(int(cubic(x, ext, i, j, k)) for i, j, k in combinations(group, 3))
    total += sum(int(quartic(x, i, j, k, l)) for i, j, k, l in combinations(group, 4))
    return total


def check_formulas(s):
    tables = interaction_tables(s)
    initial = exact_energy(s)
    rng = np.random.default_rng(548451)
    checks = 0
    for k in range(3, 9):
        samples = [rng.choice(N, k, replace=False).tolist() for _ in range(50)]
        samples.extend([list(range(k)), list(range(50, 50 + 8 * k, 8))])
        for group in samples:
            score = exact_group_delta(s, tables, group)
            assert exact_energy(flipped(s, group)) == initial + score
            checks += 1
    return checks


def retain_diverse(groups, scores, width, rng):
    if groups.shape[1] > 1:
        groups = np.sort(groups, axis=1)
        groups, index = np.unique(groups, axis=0, return_index=True)
        scores = scores[index]
    ranked = np.argsort(scores, kind='stable')
    if len(ranked) > width:
        n_elite = max(1, 3 * width // 4)
        tail = ranked[n_elite:min(len(ranked), 6 * width)]
        survivors = rng.choice(tail, size=width - n_elite, replace=False)
        ranked = np.concatenate((ranked[:n_elite], survivors))
    return groups[ranked], scores[ranked]


def triple_seeds(x, tables, rng, width):
    single, pair, ext = tables
    base = exact_energy(x)
    triples = []
    values = []
    for i in range(N - 2):
        offset = np.searchsorted(PAIR_A, i + 1)
        j = PAIR_A[offset:]
        k = PAIR_B[offset:]
        result = base + single[i] + single[j] + single[k] + pair[i, j] + pair[i, k] + pair[j, k]
        result += cubic(x, ext, i, j, k)
        selected = np.argsort(result, kind='stable')[:180]
        triples.append(np.column_stack((np.full(len(selected), i, dtype=np.int32), j[selected], k[selected])))
        values.append(result[selected])
    return retain_diverse(np.vstack(triples), np.concatenate(values), width, rng)[0]


def next_candidates(x, prefixes, width, branch, forbidden, rng):
    groups = []
    results = []
    probed = 0
    for first in range(0, len(prefixes), 64):
        current = prefixes[first:first + 64]
        count = len(current)
        row_index = np.arange(count)[:, None]
        states = np.tile(x, (count, 1))
        states[row_index, current] *= -1
        transform = rfft(states.astype(np.float64), n=1024, axis=1, workers=1)
        power = transform * transform.conj()
        corr = np.rint(irfft(power, n=1024, axis=1, workers=1)[:, 1:N]).astype(np.int32)
        here = np.einsum('ik,ik->i', corr, corr)
        tri = irfft(power * transform, n=1024, axis=1, workers=1)[:, :N]
        mirror = irfft(transform * transform, n=1024, axis=1, workers=1)[:, 0:2 * N:2]
        # Zero padding prevents wraparound in the two required convolutions.
        tri = np.rint(tri).astype(np.int32)
        mirror = np.rint(mirror).astype(np.int32)
        scores = here[:, None] + 4 * (2 * N - 2 + mirror - states * tri)
        scores[row_index, current] = 100000000
        scores[:, forbidden] = 100000000
        probed += count * (N - current.shape[1] - np.count_nonzero(forbidden))
        # Deterministic tie break on the site number, without a full sort.
        keys = scores.astype(np.int64) * 512 + INDICES
        choices = np.argpartition(keys, branch - 1, axis=1)[:, :branch]
        pool = np.repeat(current, branch, axis=0)
        grown = np.column_stack((pool, choices.ravel())).astype(np.int32)
        groups.append(grown)
        results.append(scores[row_index, choices].ravel())
    kept, kept_scores = retain_diverse(np.vstack(groups), np.concatenate(results), width, rng)
    return kept, kept_scores, int(probed)


def confirmed_candidate(s, group, predicted):
    positions = sorted(int(i) for i in group)
    candidate = flipped(s, positions)
    actual = exact_energy(candidate)
    assert actual == int(predicted)
    corr2 = bit_corr(candidate)
    assert actual == sum(value * value for value in corr2[1:])
    return {'sites_zero_based': positions, 'energy': actual, 'delta': actual - exact_energy(s)}


def deep_origin_search(s):
    # Prefixes of length 1--4 are scaffolding, never accepted group moves.
    rng = np.random.default_rng(SEED + 1)
    width = 4096
    prefixes = triple_seeds(s, interaction_tables(s), rng, width)
    forbidden = np.zeros(N, dtype=bool)
    visits = {}
    found = {}
    for k in range(4, 9):
        prefixes, values, probed = next_candidates(s, prefixes, width, 10, forbidden, rng)
        if k >= 5:
            visits[str(k)] = probed
            index = int(np.argmin(values))
            found[str(k)] = confirmed_candidate(s, prefixes[index], int(values[index]))
    return found, visits


def group_walks(s, chains=16, steps=40, width=28):
    rng = np.random.default_rng(SEED + 2)
    best_value = exact_energy(s)
    champion = s.copy()
    moves = {str(k): 0 for k in range(5, 9)}
    visits = {str(k): 0 for k in range(5, 9)}
    by_size = {}
    logs = []
    uphill = 0
    for chain in range(chains):
        x = champion.copy() if chain % 3 == 0 else s.copy()
        lock_until = np.zeros(N, dtype=np.int32)
        best_in_chain = exact_energy(x)
        trace = []
        for step in range(steps):
            k = 5 + (step + chain) % 4
            forbidden = lock_until > step
            available = np.flatnonzero(~forbidden)
            force = 0
            if step % 7 == 0 or (step == 1 and chain % 2):
                force = 1 + (chain % 2)
            if force:
                prefixes = np.sort(rng.choice(available, size=force, replace=False)).reshape(1, force)
            else:
                prefixes = np.empty((1, 0), dtype=np.int32)
            for depth in range(prefixes.shape[1] + 1, k + 1):
                branch = 2 * width if len(prefixes) == 1 else 6
                prefixes, values, scanned = next_candidates(x, prefixes, width, branch, forbidden, rng)
                if depth >= 5:
                    visits[str(depth)] += scanned
            best_index = int(values.argmin())
            proposed = int(values[best_index])
            if str(k) not in by_size or proposed < by_size[str(k)]['energy']:
                checked = confirmed_candidate(x, prefixes[best_index], proposed)
                by_size[str(k)] = {'chain': chain + 1, 'step': step + 1, **checked}
            if proposed < best_value:
                champion = flipped(x, prefixes[best_index])
                best_value = exact_energy(champion)
                assert best_value == proposed
            rank = int(rng.integers(0, 8)) if step % 5 == 2 else 0
            chosen = int(np.argsort(values, kind='stable')[rank])
            group = prefixes[chosen]
            before = exact_energy(x)
            updated = flipped(x, group)
            assert np.count_nonzero(updated != x) == k
            after = exact_energy(updated)
            assert after == int(values[chosen])
            x = updated
            lock_until[group] = step + int(rng.integers(2, 6))
            uphill += int(after > before)
            moves[str(k)] += 1
            best_in_chain = min(best_in_chain, after)
            trace.append({'k': k, 'sites_zero_based': group.tolist(), 'before': before, 'after': after})
        logs.append({'chain': chain + 1, 'best_including_start': best_in_chain, 'steps': trace})
    return champion, {'accepted_by_size': moves, 'ranked_extensions_by_size': visits,
                      'uphill': uphill, 'best_terminal_proposals_by_size': by_size, 'chain_traces': logs}


def five_audit(x, upper_group):
    base = exact_energy(x)
    witness = sorted(int(v) for v in upper_group)
    assert len(witness) == 5
    upper = exact_energy(flipped(x, witness)) - base
    start_upper = upper
    single, pair, ext = interaction_tables(x)
    big = 1000000
    # This ordering only speeds up pruning; every quintet has one sorted order.
    incident_min = np.where(np.eye(N, dtype=bool), big, pair).min(axis=1)
    order = np.argsort(2 * single + 3 * incident_min, kind='stable').astype(np.int32)
    a0 = single[order]
    b0 = pair[order[:, None], order[None, :]]
    counted = 0
    prefix_survivors = 0
    refined_survivors = 0
    evaluated = 0
    updates = 0
    for i in range(N - 4):
        pi = order[i]
        b1 = b0 + cubic(x, ext, pi, order[:, None], order[None, :])
        np.fill_diagonal(b1, big)
        a1 = a0 + b0[i]
        a2 = a1[None, :] + b1
        suffix_b = np.minimum.accumulate(b1[:, ::-1], axis=1)[:, ::-1]
        z = 2 * a2 + suffix_b[:, i + 1][None, :]
        suffix_z = np.minimum.accumulate(z[:, ::-1], axis=1)[:, ::-1]
        valid = (PAIR_A > i) & (PAIR_B < N - 2)
        j = PAIR_A[valid]
        k = PAIR_B[valid]
        tri = a0[i] + a1[j] + a2[j, k]
        rem = (N - 1 - k).astype(np.int64)
        counted += int(np.sum(rem * (rem - 1) // 2))
        first_lower = tri + suffix_z[j, k + 1] + 2 * suffix_b[k, k + 1] - 704
        active = np.flatnonzero(first_lower < upper)
        prefix_survivors += len(active)
        for start in range(0, len(active), 96):
            rows = active[start:start + 96]
            js = j[rows]
            ks = k[rows]
            pj = order[js][:, None]
            pk = order[ks][:, None]
            pu = order[None, :]
            # Exact marginal cost to add u after the prefix i,j,k.
            a3 = a2[js] + b1[ks] + cubic(x, ext, pj, pk, pu) + quartic(x, pi, pj, pk, pu)
            h = 2 * a3 + suffix_b.T[ks + 1]
            h[INDICES[None, :] <= ks[:, None]] = big
            least = np.partition(h, 1, axis=1)[:, :2]
            promising = np.flatnonzero(2 * tri[rows] + least.sum(axis=1) - 768 < 2 * upper)
            refined_survivors += len(promising)
            for t in promising:
                partial = int(tri[rows[t]])
                threshold = 2 * (upper - partial + 384)
                pool = np.flatnonzero(h[t] + int(least[t].min()) < threshold)
                if len(pool) < 2:
                    continue
                aa, bb = np.triu_indices(len(pool), 1)
                ur, vr = pool[aa], pool[bb]
                allowed = (h[t, ur] + h[t, vr]) < threshold
                ur, vr = ur[allowed], vr[allowed]
                not_yet = partial + a3[t, ur] + a3[t, vr] + b1[ur, vr]
                keep = not_yet - 384 < upper
                if not np.any(keep):
                    continue
                left, right = order[ur[keep]], order[vr[keep]]
                pj0, pk0 = order[js[t]], order[ks[t]]
                change = (not_yet[keep] + cubic(x, ext, pj0, left, right)
                          + cubic(x, ext, pk0, left, right)
                          + quartic(x, pi, pj0, left, right)
                          + quartic(x, pi, pk0, left, right)
                          + quartic(x, pj0, pk0, left, right))
                evaluated += len(change)
                win = int(np.argmin(change))
                if int(change[win]) < upper:
                    upper = int(change[win])
                    witness = sorted(map(int, [pi, pj0, pk0, left[win], right[win]]))
                    assert exact_energy(flipped(x, witness)) - base == upper
                    updates += 1
    assert counted == math.comb(N, 5)
    assert exact_energy(flipped(x, witness)) == base + upper
    return {'source_energy': base, 'quintets_covered': counted,
            'explicitly_evaluated_in_pruned_search': evaluated,
            'pruned_in_search': counted - evaluated,
            'prefixes_surviving_coarse_bound': prefix_survivors,
            'prefixes_surviving_refined_bound': refined_survivors,
            'initial_attainable_upper_increment': start_upper,
            'incumbent_updates': updates, 'minimum_increment_exact': upper,
            'minimum_energy_exact': base + upper, 'sites_zero_based': witness}


def check_five_lower_bounds(x, winning_group):
    a0, b0, ext = interaction_tables(x)
    order = np.argsort(2 * a0 + 3 * np.where(np.eye(N, dtype=bool), 1000000, b0).min(axis=1), kind='stable')
    rank = np.argsort(order)
    base = exact_energy(x)
    rng = np.random.default_rng(418451)
    samples = [rng.choice(N, 5, replace=False) for _ in range(220)]
    samples.extend([np.arange(5), np.arange(5) * 25, np.array(winning_group)])
    for group in samples:
        i, j, k, u, v = group[np.argsort(rank[group])]

        def b1(p, q):
            return int(b0[p, q] + cubic(x, ext, i, p, q))

        def a2(p):
            return int(a0[p] + b0[i, p] + b1(j, p))

        def a3(p):
            return int(a2(p) + b1(k, p) + cubic(x, ext, j, k, p) + quartic(x, i, j, k, p))

        tri = (int(a0[i] + a0[j] + b0[i, j]) + a2(k))
        first = tri + a2(u) + b1(k, u) + a2(v) + b1(k, v) + b1(u, v) - 704
        last = tri + a3(u) + a3(v) + b1(u, v)
        actual = exact_energy(flipped(x, group)) - base
        exact = (last + cubic(x, ext, j, u, v) + cubic(x, ext, k, u, v)
                 + quartic(x, i, j, u, v) + quartic(x, i, k, u, v) + quartic(x, j, k, u, v))
        assert first <= last - 384 <= actual
        assert int(exact) == actual
    return len(samples)


def record(input_bytes, origin, champion, deep, deep_counts, walks, five, formula_checks, bound_checks):
    # The referenced run-2 input is fixed; verify the replay rather than
    # assuming that rounding or bookkeeping preserved all accepted energies.
    replayed = 0
    for chain in walks['chain_traces']:
        x = origin.copy()
        for step in chain['steps']:
            assert exact_energy(x) == step['before']
            positions = step['sites_zero_based']
            assert len(set(positions)) == len(positions) == step['k'] and 5 <= len(positions) <= 8
            x = flipped(x, positions)
            c = bit_corr(x)
            assert sum(v * v for v in c[1:]) == step['after']
            replayed += 1
    assert replayed == sum(walks['accepted_by_size'].values())
    final_corr = autocorr(champion).tolist()
    assert final_corr == bit_corr(champion)
    score = sum(v * v for v in final_corr[1:])
    witness_corr = bit_corr(flipped(origin, five['sites_zero_based']))
    assert sum(v * v for v in witness_corr[1:]) == five['minimum_energy_exact']
    for size, evidence in deep.items():
        assert len(evidence['sites_zero_based']) == int(size)
        c = bit_corr(flipped(origin, evidence['sites_zero_based']))
        assert sum(v * v for v in c[1:]) == evidence['energy']
    return {
        'problem': 'Physics Commons 19, Bernasconi n=451', 'run': 3,
        'input_run2_sha256': hashlib.sha256(input_bytes).hexdigest(),
        'starting_energy': exact_energy(origin), 'length': N, 'energy': score,
        'merit_factor': N ** 2 / (2 * score), 'reference_energy': REFERENCE,
        'energy_minus_reference': score - REFERENCE, 'unchanged_sequence': bool(np.array_equal(origin, champion)),
        'spins': [int(v) for v in champion], 'aperiodic_autocorrelations_for_lags_1_to_450': final_corr[1:],
        'random_seed_base': SEED, 'deep_search_on_initial_sequence_best_found': deep,
        'deep_search_extension_evaluations_by_size_including_duplicates': deep_counts,
        'walk_summary_and_replayable_moves': walks,
        'exact_initial_five_flip_audit': five, 'exhaustive_at_sizes_6_to_8': False,
        'checks': {'interaction_scores_checked_against_direct_energy': formula_checks,
                   'pruning_bound_and_score_checks': bound_checks, 'independently_replayed_accepted_moves': replayed},
        'official_checker_run': False,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parent.parent / 'Problem-19-n451-Lauf02' / 'ergebnis.json'
    parser.add_argument('--start', type=Path, default=default)
    args = parser.parse_args()
    data = args.start.read_bytes()
    prior = json.loads(data)
    original = np.asarray(prior['spins'], dtype=np.int32)
    assert exact_energy(original) == prior['energy'] == 16133
    formula_checks = check_formulas(original)
    deep, counts = deep_origin_search(original)
    champion, walks = group_walks(original)
    five = five_audit(original, deep['5']['sites_zero_based'])
    bound_checks = check_five_lower_bounds(original, five['sites_zero_based'])
    output = record(data, original, champion, deep, counts, walks, five, formula_checks, bound_checks)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
