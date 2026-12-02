"""First reproducible local LABS search for n=451. Python 3, NumPy, SciPy; no network."""
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.fft import rfft, irfft

N = 451
MID = N // 2
FFT_LENGTH = 1024
RECORD = 12625
RNG_SEED = 4512026
WALKS = 14
STEPS = 2000
INDICES = np.arange(N)
MIRROR_FACTOR = np.where(np.arange(1, MID + 1) % 2 == 0, 1, -1)


def exact_corr(spins):
    values = np.asarray(spins, dtype=np.int64)
    if values.shape != (N,) or not np.all((values == 1) | (values == -1)):
        raise ValueError('Expected exactly 451 signs.')
    return np.correlate(values, values, mode='full')[N - 1:]


def energy_from_corr(correlation):
    return int(correlation[1:] @ correlation[1:])


def bitwise_corr(spins):
    bits = sum((int(value) > 0) << index for index, value in enumerate(spins))
    output = [N]
    for lag in range(1, N):
        overlap = N - lag
        mismatch = (bits ^ (bits >> lag)) & ((1 << overlap) - 1)
        output.append(overlap - 2 * mismatch.bit_count())
    return output


def rounded_integer(values):
    rounded = np.rint(values)
    if np.max(np.abs(values - rounded)) > 1e-5:
        raise ArithmeticError('FFT output too far from an integer.')
    return rounded.astype(np.int64)


def screen_energy(batch):
    spectrum = rfft(batch.astype(np.float64), n=FFT_LENGTH, axis=1, workers=1)
    correlations = irfft(spectrum * spectrum.conj(), n=FFT_LENGTH, axis=1, workers=1)[:, 1:N]
    correlations = rounded_integer(correlations)
    return np.einsum('ij,ij->i', correlations, correlations)


def skew_fold(batch):
    folded = batch.copy()
    folded[:, MID + 1:] = folded[:, :MID][:, ::-1] * MIRROR_FACTOR
    return folded


def is_prime(number):
    return number >= 2 and all(number % divisor != 0 for divisor in range(2, math.isqrt(number) + 1))


def distinct_starts(rows, number):
    chosen = []
    symmetry_orbit = []
    alternating = np.where(INDICES % 2 == 0, 1, -1).astype(np.int8)
    for energy, label, signs in sorted(rows, key=lambda row: (row[0], row[1])):
        if any(np.count_nonzero(signs != prior) < 16 for prior in symmetry_orbit):
            continue
        if energy_from_corr(exact_corr(signs)) != energy:
            raise AssertionError('Incorrect seed energy.')
        chosen.append((energy, label, signs.copy()))
        for orientation in (signs, signs[::-1]):
            for modulated in (orientation.copy(), orientation * alternating):
                symmetry_orbit.extend((modulated.copy(), -modulated.copy()))
        if len(chosen) == number:
            break
    return chosen


def seed_screen():
    keep = {'free': [], 'skew': []}
    counts = {'free': 0, 'skew': 0}
    # All shifts and both signs at the zero residue. No downloaded sequences.
    primes = [p for p in range(331, 522) if is_prime(p)]
    period_four = np.where(INDICES % 4 < 2, 1, -1).astype(np.int8)
    for p in primes:
        residues = (np.arange(1, p, dtype=np.int64) ** 2) % p
        character = np.full(p, -1, dtype=np.int8)
        character[residues] = 1
        for zero in (-1, 1):
            character[0] = zero
            for first in range(0, p, 64):
                shifts = np.arange(first, min(p, first + 64))
                base = character[(shifts[:, None] + INDICES) % p]
                for transform, sequences in (('plain', base), ('period4', base * period_four)):
                    for mode, batch in (('free', sequences), ('skew', skew_fold(sequences))):
                        scores = screen_energy(batch)
                        counts[mode] += len(scores)
                        # Keep the best two from each block, not only from a single prime.
                        for index in np.argsort(scores, kind='stable')[:2]:
                            label = f'p={p}, shift={int(shifts[index])}, zero={zero}, {transform}, {mode}'
                            keep[mode].append((int(scores[index]), label, batch[index].copy()))
    starts = {mode: distinct_starts(rows, 20) for mode, rows in keep.items()}
    return starts, counts, primes

LEFT = np.arange(MID)
PARTNER = N - 1 - LEFT
PAIR_LAG = PARTNER - LEFT
FAR_LEFT = np.where(LEFT >= PAIR_LAG, LEFT - PAIR_LAG, N)
PARITY_SIZE = np.where(INDICES % 2 == 0, MID + 1, MID)


def neighborhood(spins, skew):
    values = spins.astype(np.int64)
    spectrum = rfft(values.astype(np.float64), n=FFT_LENGTH, workers=1)
    power = spectrum * spectrum.conj()
    corr = rounded_integer(irfft(power, n=FFT_LENGTH, workers=1)[:N])
    total = energy_from_corr(corr)
    neighbors = rounded_integer(irfft(power * spectrum, n=FFT_LENGTH, workers=1)[:N]) - N * values
    if not skew:
        mirror = rounded_integer(irfft(spectrum * spectrum, n=FFT_LENGTH, workers=1)[2 * INDICES])
        gains = 4 * (N - 2 + mirror - values * neighbors)
        return total, gains
    if np.any(corr[1::2] != 0):
        raise AssertionError('A non-skew sequence entered the skew neighborhood.')
    # On the skew manifold odd lags vanish. Pair reflection allows scoring all
    # two-spin moves using their even-lag contribution and the shared-edge term.
    mirror_parity = np.empty(N, dtype=np.int64)
    for parity in (0, 1):
        segment = values[parity::2]
        transform = rfft(segment.astype(np.float64), n=512, workers=1)
        squared = irfft(transform * transform, n=512, workers=1)
        mirror_parity[parity::2] = rounded_integer(squared[0:2 * len(segment):2])
    padded = np.append(values, 0)
    base = PARITY_SIZE - 2 + mirror_parity
    gains = np.empty(MID + 1, dtype=np.int64)
    gains[:MID] = (
        16 * base[:MID] - 8 * values[:MID] * neighbors[:MID]
        + 8 * values[:MID] * values[PARTNER] * corr[PAIR_LAG]
        - 32 * values[PARTNER] * padded[FAR_LEFT] - 16
    )
    gains[MID] = 4 * (base[MID] - values[MID] * neighbors[MID])
    return total, gains


def flip_move(spins, index, skew):
    spins[index] *= -1
    if skew and index < MID:
        spins[N - 1 - index] *= -1


def check_neighborhoods():
    rng = np.random.default_rng(16019)
    checked = 0
    for mode in ('free', 'skew'):
        for case in range(2):
            if case == 0:
                spins = np.ones(N, dtype=np.int8)
            else:
                spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
            if mode == 'skew':
                spins = skew_fold(spins[None, :])[0]
            energy, gains = neighborhood(spins, mode == 'skew')
            assert energy == energy_from_corr(exact_corr(spins))
            for index, gain in enumerate(gains):
                trial = spins.copy()
                flip_move(trial, index, mode == 'skew')
                if energy_from_corr(exact_corr(trial)) != energy + int(gain):
                    raise AssertionError(f'Move scoring failed for {mode}, index {index}.')
                checked += 1
    return checked


def tabu_walk(initial, skew, rng):
    spins = initial.copy()
    best_spins = spins.copy()
    best = energy_from_corr(exact_corr(spins))
    taboo = np.zeros(MID + 1 if skew else N, dtype=np.int64)
    expected = best
    stale = 0
    shakes = 0
    for step in range(STEPS):
        if stale >= 300:
            spins = best_spins.copy()
            number = int(rng.integers(3, 12))
            for index in rng.choice(len(taboo), size=number, replace=False):
                flip_move(spins, int(index), skew)
            taboo.fill(0)
            expected = None
            stale = 0
            shakes += 1
        current, gains = neighborhood(spins, skew)
        if expected is not None and current != expected:
            raise AssertionError('Move score inconsistent with recomputed energy.')
        if current < best:
            best = current
            best_spins = spins.copy()
            stale = 0
        next_energies = current + gains
        allowed = (taboo <= step) | (next_energies < best)
        minimum = int(next_energies[allowed].min())
        tied = np.flatnonzero(allowed & (next_energies == minimum))
        move = int(tied[int(rng.integers(len(tied)))]) if len(tied) > 1 else int(tied[0])
        flip_move(spins, move, skew)
        taboo[move] = step + int(rng.integers(6, 20))
        expected = minimum
        stale += 1
        if expected < best:
            best = expected
            best_spins = spins.copy()
            stale = 0
    if energy_from_corr(exact_corr(best_spins)) != best:
        raise AssertionError('Incumbent fails direct integer verification.')
    return best, best_spins, shakes


def run_walks(starts):
    rng = np.random.default_rng(RNG_SEED)
    walk_log = []
    pool = []
    skew_elites = []
    for mode in ('skew', 'free'):
        for restart in range(WALKS):
            if restart == WALKS - 1:
                spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
                if mode == 'skew':
                    spins = skew_fold(spins[None, :])[0]
                label = 'random signs'
            elif mode == 'free' and 1 <= restart <= 3:
                _, origin, spins = skew_elites[restart - 1]
                label = 'released symmetry from ' + origin
            else:
                _, label, spins = starts[mode][restart]
            initial_energy = energy_from_corr(exact_corr(spins))
            best, candidate, shakes = tabu_walk(spins, mode == 'skew', rng)
            name = f'{mode} walk {restart + 1}: {label}'
            pool.append((best, name, candidate.copy()))
            walk_log.append({
                'mode': mode, 'walk': restart + 1, 'start': label,
                'initial_energy': initial_energy, 'best_energy': best,
                'steps': STEPS, 'perturbations': shakes,
            })
        if mode == 'skew':
            skew_elites = distinct_starts(pool, 4)
            if len(skew_elites) < 3:
                raise AssertionError('Too few distinct skew candidates.')
    for mode in ('skew', 'free'):
        pool.append(starts[mode][0])
    best = min(pool, key=lambda row: (row[0], row[1]))
    return best, walk_log

PAIR_I, PAIR_J = np.triu_indices(N, k=1)
ALL_LAGS = np.arange(1, N)
LOW_NEIGHBORS = np.where(INDICES[:, None] >= ALL_LAGS, INDICES[:, None] - ALL_LAGS, N)
HIGH_NEIGHBORS = np.where(INDICES[:, None] + ALL_LAGS < N, INDICES[:, None] + ALL_LAGS, N)


def all_integer_moves(spins):
    """Exact changes for every one- and two-spin flip; diagonals omitted."""
    values = np.asarray(spins, dtype=np.int32)
    padded = np.append(values, np.int32(0))
    corr = exact_corr(values)
    d = -2 * values[:, None] * (padded[LOW_NEIGHBORS] + padded[HIGH_NEIGHBORS])
    one = 2 * (d @ corr[1:]) + np.einsum('ij,ij->i', d, d)
    cross = d @ d.T
    # Two flips restore their mutual product, which both one-spin deltas counted.
    lag = PAIR_J - PAIR_I
    repair = 4 * values[PAIR_I] * values[PAIR_J]
    two = (one[PAIR_I] + one[PAIR_J] + 2 * cross[PAIR_I, PAIR_J]
           + 2 * repair * (corr[lag] + d[PAIR_I, lag - 1] + d[PAIR_J, lag - 1])
           + repair ** 2)
    return energy_from_corr(corr), one, two


def polish(spins):
    spins = spins.copy()
    history = []
    while True:
        energy, one, two = all_integer_moves(spins)
        # Independently verify a fixed spread of pair moves and both minimum moves.
        for idx in np.unique(np.append(np.linspace(0, len(two) - 1, 12, dtype=int), np.argmin(two))):
            trial = spins.copy()
            trial[[PAIR_I[idx], PAIR_J[idx]]] *= -1
            assert energy_from_corr(exact_corr(trial)) == energy + int(two[idx])
        i_min = int(np.argmin(one))
        trial = spins.copy()
        trial[i_min] *= -1
        assert energy_from_corr(exact_corr(trial)) == energy + int(one[i_min])
        one_min, two_min = int(one.min()), int(two.min())
        if min(one_min, two_min) >= 0:
            return spins, history, one_min, two_min
        if one_min <= two_min:
            move = [i_min]
            gain = one_min
        else:
            pair = int(np.argmin(two))
            move = [int(PAIR_I[pair]), int(PAIR_J[pair])]
            gain = two_min
        spins[move] *= -1
        history.append({'energy_before': energy, 'zero_based_flip_sites': move, 'energy_after': energy + gain})


def verify_neighbor_minima(spins):
    """Independent screening of complete neighbors from their full spin arrays."""
    original = energy_from_corr(exact_corr(spins))
    minima = []
    for first_sites, second_sites in ((INDICES, None), (PAIR_I, PAIR_J)):
        best = None
        for first in range(0, len(first_sites), 128):
            count = min(128, len(first_sites) - first)
            positions = np.arange(count)
            rows = np.tile(spins, (count, 1))
            rows[positions, first_sites[first:first + count]] *= -1
            if second_sites is not None:
                rows[positions, second_sites[first:first + count]] *= -1
            smallest = int(screen_energy(rows).min()) - original
            best = smallest if best is None else min(best, smallest)
        minima.append(best)
    return tuple(minima)


def make_report(starts, counts, primes, best_walk, walk_log, final, polish_history, one_min, two_min, tests):
    direct = exact_corr(final).tolist()
    bit_counts = bitwise_corr(final)
    plain = [sum(int(final[i]) * int(final[i + k]) for i in range(N - k)) for k in range(N)]
    if direct != bit_counts or direct != plain:
        raise AssertionError('Integer correlation methods disagree on the saved sequence.')
    energy = sum(x * x for x in direct[1:])
    independent_min = verify_neighbor_minima(final)
    if independent_min != (one_min, two_min):
        raise AssertionError('Complete neighbor rescan does not match integer move enumeration.')
    return {
        'problem': 'Commons 19, Bernasconi model, independent local exploratory run',
        'length': N, 'energy': energy, 'merit_factor': N ** 2 / (2 * energy),
        'reference_energy': RECORD, 'energy_minus_reference': energy - RECORD,
        'beats_reference': bool(energy < RECORD), 'official_checker_run': False,
        'spins': [int(value) for value in final],
        'aperiodic_autocorrelations_for_lags_1_to_450': direct[1:],
        'search': {
            'rng_seed': RNG_SEED, 'primes': primes, 'seed_evaluations_by_mode': counts,
            'best_start_energy_by_mode': {mode: rows[0][0] for mode, rows in starts.items()},
            'best_tabu_origin': best_walk[1], 'best_tabu_energy': best_walk[0],
            'walks': walk_log, 'exact_polish_steps': polish_history,
            'scored_local_moves': sum((MID + 1 if row['mode'] == 'skew' else N) * row['steps'] for row in walk_log),
        },
        'checks': {
            'energy_methods': ['direct integer correlation', 'integer XOR/popcount', 'Python integer scalar sum'],
            'unit_tested_moves': tests,
            'one_flip_neighbors': N, 'minimum_one_flip_increment': one_min,
            'two_flip_neighbors': len(PAIR_I), 'minimum_two_flip_increment': two_min,
            'independently_rescanned_neighbors': N + len(PAIR_I),
        },
    }


def main():
    starts, counts, primes = seed_screen()
    tests = check_neighborhoods()
    best, walk_log = run_walks(starts)
    final, history, one_min, two_min = polish(best[2])
    report = make_report(starts, counts, primes, best, walk_log, final, history, one_min, two_min, tests)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
