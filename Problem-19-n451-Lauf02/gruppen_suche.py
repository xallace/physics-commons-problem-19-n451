"""Bernasconi n=451. Second local run: exact triple audit and simultaneous block moves."""
from pathlib import Path
import hashlib
import json
import math
import time

import numpy as np
from scipy.fft import rfft, irfft

N = 451
M = N // 2
SEED = 45102026
REFERENCE = 12625
I = np.arange(N, dtype=np.int32)
LAGS = np.arange(1, N, dtype=np.int32)
START, STOP = np.triu_indices(N, k=1)
START = START.astype(np.int32)
STOP = STOP.astype(np.int32)
PAIR_LAG = STOP - START
LOW = np.where(I[:, None] >= LAGS, I[:, None] - LAGS, N)
HIGH = np.where(I[:, None] + LAGS < N, I[:, None] + LAGS, N)


def correlations(s):
    x = np.asarray(s, dtype=np.int64)
    if x.shape != (N,) or not np.all((x == 1) | (x == -1)):
        raise ValueError('Expected 451 signs.')
    return np.correlate(x, x, mode='full')[N - 1:]


def energy(s):
    c = correlations(s)[1:]
    return int(c @ c)


def popcount_corr(s):
    bits = sum((int(value) > 0) << i for i, value in enumerate(s))
    return [N] + [N - k - 2 * (((bits ^ (bits >> k)) & ((1 << (N - k)) - 1)).bit_count())
                  for k in range(1, N)]


def single_pair_tables(s):
    x = np.asarray(s, dtype=np.int32)
    padded = np.append(x, np.int32(0))
    c = correlations(x)
    d = -2 * x[:, None] * (padded[LOW] + padded[HIGH])
    one = (2 * (d @ c[1:]) + np.einsum('ik,ik->i', d, d)).astype(np.int32)
    cross = d @ d.T
    h = PAIR_LAG
    repair = 4 * x[START] * x[STOP]
    pair = (one[START] + one[STOP] + 2 * cross[START, STOP]
            + 2 * repair * (c[h] + d[START, h - 1] + d[STOP, h - 1]) + repair ** 2)
    two = np.zeros((N, N), dtype=np.int32)
    two[START, STOP] = pair
    two[STOP, START] = pair
    return d, one, two


def score_triples(s, d, one, two, i, j, k):
    # Inclusion-exclusion for the squared norm of the lag vector. The last
    # term is needed for equally spaced triples, whose two pair repairs overlap.
    return (two[i, j] + two[i, k] + two[j, k] - one[i] - one[j] - one[k]
            + 8 * (s[j] * s[k] * d[i, k - j - 1]
                   + s[i] * s[k] * d[j, k - i - 1]
                   + s[i] * s[j] * d[k, j - i - 1])
            + 32 * s[i] * s[k] * (j - i == k - j))


def exact_triple_audit(s):
    x = np.asarray(s, dtype=np.int32)
    here = energy(x)
    d, one, two = single_pair_tables(x)
    best = None
    negative = 0
    equal = 0
    counted = 0
    for i in range(N - 2):
        offset = np.searchsorted(START, i + 1)
        j, k = START[offset:], STOP[offset:]
        changes = score_triples(x, d, one, two, i, j, k)
        index = int(np.argmin(changes))
        candidate = (int(changes[index]), (i, int(j[index]), int(k[index])))
        if best is None or candidate < best:
            best = candidate
        negative += int(np.count_nonzero(changes < 0))
        equal += int(np.count_nonzero(changes == 0))
        counted += len(changes)
    assert counted == math.comb(N, 3)
    audit_rng = np.random.default_rng(300451)
    samples = [tuple(sorted(audit_rng.choice(N, size=3, replace=False).tolist())) for _ in range(72)]
    samples.extend([(0, 1, 2), (0, 225, 450), (44, 54, 64), best[1]])
    for a, b, c in samples:
        trial = x.copy()
        trial[[a, b, c]] *= -1
        predicted = int(score_triples(x, d, one, two, a, b, c))
        assert energy(trial) == here + predicted
    return {
        'energy': here, 'groups_checked': counted, 'improving_triples': negative,
        'energy_preserving_triples': equal, 'minimum_three_spin_increment': best[0],
        'argmin_sites_zero_based': list(best[1]),
        'minimum_one_spin_increment': int(one.min()),
        'minimum_two_spin_increment': int(two[START, STOP].min()),
        'independent_three_spin_checks': len(samples),
    }


def primes_between(lo, hi):
    return [p for p in range(max(2, lo), hi + 1)
            if all(p % d for d in range(2, math.isqrt(p) + 1))]


def legendre(p, zero):
    word = np.full(p, -1, dtype=np.int8)
    residues = (np.arange(1, p, dtype=np.int64) ** 2) % p
    word[residues] = 1
    word[0] = zero
    return word


def batch_energy(rows):
    spectrum = rfft(rows.astype(np.float64), n=1024, axis=1, workers=1)
    data = irfft(spectrum * spectrum.conj(), n=1024, axis=1, workers=1)[:, 1:N]
    rounded = np.rint(data)
    assert np.max(np.abs(data - rounded)) < 1e-5
    counts = rounded.astype(np.int64)
    return np.einsum('ik,ik->i', counts, counts)


def structured_starts(original):
    candidates = [(energy(original), 'incumbent from run 1', original.astype(np.int8).copy())]
    stats = {}
    def screen(word, mask, label, family):
        for start in range(0, len(word), 96):
            offsets = np.arange(start, min(start + 96, len(word)))
            rows = word[(offsets[:, None] + I) % len(word)] * mask
            scores = batch_energy(rows)
            account = stats.setdefault(family, {'count': 0, 'best': 10 ** 9})
            account['count'] += len(rows)
            account['best'] = min(account['best'], int(scores.min()))
            for index in np.argsort(scores, kind='stable')[:2]:
                candidates.append((int(scores[index]), f'{label}; shift {int(offsets[index])}', rows[index].copy()))
    unity = np.ones(N, dtype=np.int8)
    for p in primes_between(71, 571):
        if 317 <= p <= 571:
            masks = [(unity, 'unmasked', 'prime')]
        elif 163 <= p <= 293:
            masks = [(np.where((I + phase) % 4 < 2, 1, -1).astype(np.int8), f'++-- phase {phase}', 'negaperiodic')
                     for phase in range(2)]
        elif 71 <= p <= 157:
            masks = [(np.where((I + phase) % 4 == 3, -1, 1).astype(np.int8), f'+++- phase {phase}', 'periodic-four')
                     for phase in range(4)]
        else:
            continue
        for zero in (-1, 1):
            word = legendre(p, zero)
            for mask, name, family in masks:
                screen(word, mask, f'prime {p}; zero {zero}; {name}', family)
    all_primes = primes_between(3, 191)
    for p in all_primes:
        for q in all_primes:
            if p >= q or not (365 <= p * q <= 525):
                continue
            indices = np.arange(p * q)
            for zero_p in (-1, 1):
                for zero_q in (-1, 1):
                    word = legendre(p, zero_p)[indices % p] * legendre(q, zero_q)[indices % q]
                    screen(word, unity, f'product {p}x{q}; zeros {zero_p},{zero_q}', 'product')
    chosen = [candidates[0]]
    orbits = []
    alternate = np.where(I % 2 == 0, 1, -1).astype(np.int8)
    def record_orbit(s):
        for direction in (s, s[::-1]):
            for v in (direction, direction * alternate):
                orbits.extend([v.copy(), -v.copy()])
    record_orbit(original)
    for e, label, s in sorted(candidates, key=lambda row: (row[0], row[1])):
        if any(np.count_nonzero(s != v) < 20 for v in orbits):
            continue
        assert e == energy(s)
        chosen.append((e, label, s.copy()))
        record_orbit(s)
        if len(chosen) >= 18:
            break
    return chosen, stats

BLOCK_BITS = 16
FULL_MASK = 1 << BLOCK_BITS
SMALL_MASKS = np.array([0] + [1 << t for t in range(BLOCK_BITS)], dtype=np.int32)
U, V = np.triu_indices(BLOCK_BITS, 1)
PAIR_MASKS = SMALL_MASKS[U + 1] ^ SMALL_MASKS[V + 1]
SMALL_XOR = (SMALL_MASKS[:, None] ^ SMALL_MASKS[None, :]).ravel()
CROSS_XOR = (SMALL_MASKS[:, None] ^ PAIR_MASKS[None, :]).ravel()
MASK_WEIGHT = np.fromiter((i.bit_count() for i in range(FULL_MASK)), dtype=np.int32, count=FULL_MASK)


def walsh_scores(s, sites):
    # With 16 variable sites, every lag correlation is a degree-two polynomial
    # in 16 signs. Multiply polynomials (XOR of masks) and apply the Walsh
    # transform to evaluate the energy for all 65536 assignments at once.
    sites = np.array(sites, dtype=np.int32)
    assert len(np.unique(sites)) == BLOCK_BITS
    x = np.asarray(s, dtype=np.int32)
    c = correlations(x)[1:].astype(np.int32)
    fixed = np.append(x, np.int32(0))
    fixed[sites] = 0
    single = x[sites, None] * (fixed[LOW[sites]] + fixed[HIGH[sites]])
    cols = np.abs(sites[U] - sites[V]) - 1
    vals = x[sites[U]] * x[sites[V]]
    constant = c - single.sum(axis=0, dtype=np.int32)
    np.subtract.at(constant, cols, vals)
    h = np.vstack((constant, single)).astype(np.int32)
    small_gram = h @ h.T
    cross_gram = 2 * h[:, cols] * vals[None, :]
    aa, bb = np.nonzero(cols[:, None] == cols[None, :])
    keys = np.concatenate((SMALL_XOR, CROSS_XOR, PAIR_MASKS[aa] ^ PAIR_MASKS[bb]))
    terms = np.concatenate((small_gram.ravel(), cross_gram.ravel(), vals[aa] * vals[bb]))
    # Integer weights are accumulated exactly in binary64 here. All absolute
    # Walsh partial sums are bounded by sum(k*k for k in 1..450) < 2**31.
    table = np.bincount(keys, weights=terms, minlength=FULL_MASK).astype(np.int32)
    span = 1
    while span < FULL_MASK:
        view = table.reshape(-1, 2 * span)
        left = view[:, :span].copy()
        right = view[:, span:].copy()
        view[:, :span] = left + right
        view[:, span:] = left - right
        span *= 2
    assert table[0] == int(c.astype(np.int64) @ c.astype(np.int64))
    return table


def subset(sites, mask):
    return [int(value) for j, value in enumerate(sites) if (int(mask) >> j) & 1]


def apply_group(s, sites, mask):
    changed = subset(sites, mask)
    out = s.copy()
    out[changed] *= -1
    return out, changed


def fast_gains(s):
    spectrum = rfft(s.astype(np.float64), n=1024, workers=1)
    tri = np.rint(irfft(spectrum * spectrum.conj() * spectrum, n=1024, workers=1)[:N]).astype(np.int32)
    mirror = np.rint(irfft(spectrum * spectrum, n=1024, workers=1)[2 * I]).astype(np.int32)
    return 4 * (2 * N - 2 + mirror - s * tri)


def validate_walsh(initial):
    rng = np.random.default_rng(160451)
    count = 0
    for data in (initial.copy(), rng.choice(np.array([-1, 1], dtype=np.int8), size=N)):
        sites = rng.choice(N, size=BLOCK_BITS, replace=False)
        predicted = walsh_scores(data, sites)
        masks = [0, FULL_MASK - 1, int(predicted.argmin())]
        masks.extend([1 << j for j in range(BLOCK_BITS)])
        masks.extend(rng.integers(0, FULL_MASK, size=100).tolist())
        for mask in masks:
            y, _ = apply_group(data, sites, mask)
            assert int(predicted[mask]) == energy(y)
            count += 1
    return count


def append_refinements(starts):
    # Shift a window, then change the newly exposed end positions. Additional
    # low-cost sites fill blocks of less than 16 ends. Score every assignment.
    rows = []
    blocks = 0
    best_event = None
    for start_index, (e, label, data) in enumerate(starts[:12]):
        best = (e, label, data.copy())
        for direction in (-1, 1):
            for length in range(1, BLOCK_BITS + 1):
                shifted = np.roll(data, direction * length)
                tail = I[:length] if direction == 1 else I[N - length:]
                gains = fast_gains(shifted)
                gains[tail] = 10 ** 8
                extra = np.argsort(gains, kind='stable')[:BLOCK_BITS - length]
                sites = np.concatenate((tail, extra))
                table = walsh_scores(shifted, sites)
                mask = int(np.argmin(table))
                value = int(table[mask])
                blocks += 1
                if value < best[0]:
                    y, changed = apply_group(shifted, sites, mask)
                    assert energy(y) == value
                    origin = f'{label}; window shift {direction * length}; exact end block'
                    best = (value, origin, y)
                    if best_event is None or value < best_event['energy_after']:
                        best_event = {'source_index': start_index, 'window_shift': direction * length,
                                      'energy_before_shift': int(e), 'shifted_energy': int(table[0]),
                                      'changed_sites_after_shift_zero_based': changed, 'energy_after': value}
        rows.append(best)
    return rows, blocks, best_event


def choose_block(s, locked, rng, step):
    available = np.flatnonzero(locked <= step)
    if len(available) < BLOCK_BITS:
        available = I
    weights = fast_gains(s)
    rank = available[np.argsort(weights[available], kind='stable')]
    style = step % 5
    if style == 0:
        return rng.choice(rank[:40], size=BLOCK_BITS, replace=False)
    if style == 1:
        anchor = int(rng.choice(rank[:40]))
        nearby = [int(a) for a in rank if abs(int(a) - anchor) <= 35]
        sites = nearby[:9]
        for a in rank:
            if a not in sites:
                sites.append(int(a))
            if len(sites) == BLOCK_BITS:
                break
        return np.array(sites)
    if style == 2:
        picked = rng.choice(rank[:70], size=11, replace=False)
        far = np.setdiff1d(available, picked)
        return np.concatenate((picked, rng.choice(far, size=BLOCK_BITS - len(picked), replace=False)))
    # The choice of *which* sites to jointly optimize is informed by a
    # provisional path. No provisional flip is committed to the incumbent.
    y = s.copy()
    available_mask = np.zeros(N, dtype=bool)
    available_mask[available] = True
    picked = []
    for j in range(BLOCK_BITS):
        scores = weights.copy() if j == 0 else fast_gains(y)
        scores[~available_mask] = 10 ** 8
        breadth = 2 if style == 3 else (15 if j < 3 else 6)
        alternatives = np.argsort(scores, kind='stable')[:breadth]
        site = int(rng.choice(alternatives))
        available_mask[site] = False
        y[site] *= -1
        picked.append(site)
    return np.array(picked)


def run_group_walks(starts, refined, walks=28, steps=80):
    rng = np.random.default_rng(SEED)
    seeds = sorted(list(starts) + list(refined), key=lambda row: (row[0], row[1]))
    unique = []
    seen = set()
    for row in seeds:
        key = tuple(row[2].tolist())
        if key not in seen:
            unique.append(row)
            seen.add(key)
    champion = (unique[0][0], unique[0][1], unique[0][2].copy())
    walk_log = []
    histogram = np.zeros(BLOCK_BITS + 1, dtype=np.int64)
    uphill = 0
    witness_events = []
    for walk in range(walks):
        if walk % 4 == 0:
            start_e, label, s = champion
        elif walk % 4 == 1:
            start_e, label, s = starts[0]
        else:
            start_e, label, s = unique[(walk // 2) % len(unique)]
        x = s.copy()
        local_e, local_best = start_e, x.copy()
        locked = np.zeros(N, dtype=int)
        stale = 0
        for step in range(steps):
            if stale >= 15:
                x = local_best.copy()
                locked.fill(0)
                stale = 0
            sites = choose_block(x, locked, rng, step)
            table = walsh_scores(x, sites)
            mask_best = int(table.argmin())
            block_best = int(table[mask_best])
            if block_best < local_e:
                local_best, selected = apply_group(x, sites, mask_best)
                assert energy(local_best) == block_best
                local_e = block_best
                stale = 0
                if block_best < champion[0]:
                    name = f'group walk {walk + 1}, step {step + 1} from {label}'
                    champion = (block_best, name, local_best.copy())
                    witness_events.append({'walk': walk + 1, 'step': step + 1,
                                           'before': int(table[0]), 'after': block_best,
                                           'group_sites_zero_based': selected})
            else:
                stale += 1
            # The actual chain takes only genuine multi-spin moves, including
            # uphill escapes. Global incumbents are never thrown away.
            min_bits = 3 if step % 9 < 6 else (6 if step % 9 < 8 else 10)
            valid = np.flatnonzero(MASK_WEIGHT >= min_bits)
            if step % 7 == 5:
                top = np.argpartition(table[valid], 6)[:6]
                mask = int(valid[int(rng.choice(top))])
            else:
                mask = int(valid[int(np.argmin(table[valid]))])
            before = int(table[0])
            x, moved = apply_group(x, sites, mask)
            assert energy(x) == int(table[mask])
            histogram[len(moved)] += 1
            uphill += int(table[mask] > before)
            locked[moved] = step + 3
        walk_log.append({'walk': walk + 1, 'start_label': label, 'start_energy': start_e,
                         'steps': steps, 'best_energy': local_e})
    return champion, walk_log, histogram.tolist(), uphill, witness_events


def triple_term(x, d, i, j, k):
    return (8 * (x[j] * x[k] * d[i, k - j - 1]
                 + x[i] * x[k] * d[j, k - i - 1]
                 + x[i] * x[j] * d[k, j - i - 1])
            + 32 * x[i] * x[k] * (j - i == k - j))


def quartet_rest(x, d, i, j, k, last):
    return (triple_term(x, d, i, j, last) + triple_term(x, d, i, k, last)
            + triple_term(x, d, j, k, last)
            + 64 * x[i] * x[j] * x[k] * x[last] * (i + last == j + k))


def quartet_audit(s, triple_audit):
    x = np.asarray(s, dtype=np.int32)
    initial = energy(x)
    d, one, two = single_pair_tables(x)
    interaction = two - one[:, None] - one[None, :]
    first_witness = list(triple_audit['argmin_sites_zero_based'])
    seed = x.copy()
    seed[first_witness] *= -1
    last_gains = fast_gains(seed)
    last_gains[first_witness] = 2 ** 29
    last_index = int(last_gains.argmin())
    witness = sorted(first_witness + [last_index])
    seed[last_index] *= -1
    best = energy(seed) - initial  # an exact, attainable starting upper bound
    min_interaction_later = np.where(I[:, None] < I[None, :], interaction, 2 ** 29).min(axis=1)
    counted = 0
    evaluated = 0
    upper_updates = 0
    for i in range(N - 3):
        base = one[None, :] + interaction[i, :][None, :] + interaction
        tail_min = np.minimum.accumulate(base[:, ::-1], axis=1)[:, ::-1]
        valid = (START > i) & (STOP < N - 1)
        j, k = START[valid], STOP[valid]
        delta3 = score_triples(x, d, one, two, i, j, k)
        counted += int(np.sum(N - 1 - k, dtype=np.int64))
        # Each missing cubic interaction has absolute value <=128; the quartic
        # is zero or +/-64, so the remaining total is always >= -448.
        prefix_lower = delta3 + tail_min[j, k + 1] + min_interaction_later[k] - 448
        for position in np.flatnonzero(prefix_lower < best):
            a, b = int(j[position]), int(k[position])
            last = I[b + 1:]
            linear = int(delta3[position]) + base[a, last] + interaction[b, last]
            viable = linear - 448 < best
            if not np.any(viable):
                continue
            last = last[viable]
            changes = linear[viable] + quartet_rest(x, d, i, a, b, last)
            evaluated += len(last)
            where = int(np.argmin(changes))
            gain = int(changes[where])
            if gain < best:
                best = gain
                witness = [i, a, b, int(last[where])]
                upper_updates += 1
    assert counted == math.comb(N, 4)
    audit_rng = np.random.default_rng(400451)
    samples = [sorted(audit_rng.choice(N, size=4, replace=False).tolist()) for _ in range(72)]
    samples.extend([[0, 1, 2, 3], [0, 100, 350, 450], [12, 15, 18, 21], witness])
    for i, j, k, last in samples:
        predicted = int(score_triples(x, d, one, two, i, j, k) + one[last]
                        + interaction[i, last] + interaction[j, last] + interaction[k, last]
                        + quartet_rest(x, d, i, j, k, last))
        trial = x.copy()
        trial[[i, j, k, last]] *= -1
        assert energy(trial) == initial + predicted
    trial = x.copy()
    trial[witness] *= -1
    assert energy(trial) == initial + best
    return {
        'energy': initial, 'groups_covered': counted,
        'explicit_evaluations_in_bound_search': evaluated,
        'excluded_by_bounds_in_search': counted - evaluated,
        'minimum_four_spin_increment': best, 'argmin_sites_zero_based': witness,
        'upper_bound_updates': upper_updates, 'independent_four_spin_checks': len(samples),
    }


def crosscheck_interactions(s):
    import itertools
    rng = np.random.default_rng(451400)
    x = np.asarray(s, dtype=np.int32)
    d, one, two = single_pair_tables(x)
    interaction = two - one[:, None] - one[None, :]
    initial = energy(x)
    checked = 0
    for sites in (np.arange(115, 131), np.sort(rng.choice(N, size=BLOCK_BITS, replace=False))):
        table = walsh_scores(x, sites)
        for count in (3, 4):
            local = np.array(list(itertools.combinations(range(BLOCK_BITS), count)), dtype=int)
            masks = np.sum(1 << local, axis=1)
            involved = sites[local]
            i, j, k = involved[:, 0], involved[:, 1], involved[:, 2]
            predicted = score_triples(x, d, one, two, i, j, k)
            if count == 4:
                last = involved[:, 3]
                predicted += one[last] + interaction[i, last] + interaction[j, last] + interaction[k, last]
                lower = predicted - 448
                predicted += quartet_rest(x, d, i, j, k, last)
                assert np.all(lower <= predicted)
            assert np.array_equal(predicted + initial, table[masks])
            checked += len(masks)
    return checked


def make_record(input_bytes, start, before, four, seed_stats, append_count, append_event,
                winner, walk_log, histogram, uphill, events, checks, interaction_checks):
    best_e, origin, s = winner
    c = correlations(s).tolist()
    assert popcount_corr(s) == c
    assert best_e == sum(value * value for value in c[1:])
    assert energy(start) == before['energy'] == four['energy']
    total_blocks = append_count + sum(row['steps'] for row in walk_log)
    return {
        'problem': 'Physics Commons 19, Bernasconi model: second local search',
        'length': N, 'run': 2, 'rng_seed': SEED,
        'input_run1_sha256': hashlib.sha256(input_bytes).hexdigest(),
        'initial_energy': energy(start), 'energy': int(best_e), 'merit_factor': N ** 2 / (2 * best_e),
        'reference_energy': REFERENCE, 'energy_minus_reference': int(best_e - REFERENCE),
        'best_origin': origin, 'unchanged_sequence': bool(np.array_equal(s, start)),
        'spins': [int(v) for v in s], 'aperiodic_autocorrelations_for_lags_1_to_450': c[1:],
        'run1_sequence_triple_audit': before, 'run1_sequence_quartet_audit': four,
        'additional_structured_seed_screen': seed_stats, 'shifted_end_blocks': append_count,
        'best_shift_refinement_event': append_event, 'walks': walk_log,
        'simultaneous_moves_by_size': {str(i): n for i, n in enumerate(histogram) if n},
        'uphill_moves_in_walks': uphill, 'global_improvement_events_in_walks': events,
        'sixteen_site_blocks_evaluated': total_blocks,
        'block_assignments_including_overlaps': total_blocks * FULL_MASK,
        'independently_tested_walsh_masks': checks,
        'triple_and_quartet_scores_crosschecked_against_walsh': interaction_checks,
        'official_checker_run': False,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    default_start = Path(__file__).resolve().parent.parent / 'Problem-19-n451-Lauf01' / 'ergebnis.json'
    parser.add_argument('--start', type=Path, default=default_start)
    args = parser.parse_args()
    data = args.start.read_bytes()
    previous = json.loads(data)
    s = np.array(previous['spins'], dtype=np.int32)
    assert energy(s) == previous['energy'] == 16133
    before = exact_triple_audit(s)
    starts, seed_stats = structured_starts(s)
    checks = validate_walsh(s)
    refined, append_count, append_event = append_refinements(starts)
    winner, walk_log, histogram, uphill, events = run_group_walks(starts, refined)
    four = quartet_audit(s, before)
    interactions_checked = crosscheck_interactions(s)
    result = make_record(data, s, before, four, seed_stats, append_count, append_event,
                         winner, walk_log, histogram, uphill, events, checks, interactions_checked)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
