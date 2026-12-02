"""Complete fixed-cardinality audit for the 451-spin sequence. No search-cell cutoff."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

N = 451
K = 8
SITES = np.arange(N, dtype=np.int32)
BIT_HASH = '5d20b80b32921420235756fb73f2c68222773568a0b02c3aed88b828b9690f65'
BIG = 1000000


def autocorrelations(spins):
    x = np.asarray(spins, dtype=np.int64)
    assert x.shape == (N,) and np.all((x == 1) | (x == -1))
    return np.correlate(x, x, mode='full')[N-1:]


def energy(spins):
    c = autocorrelations(spins)[1:]
    return int(c @ c)


def bit_energy(spins):
    bits = sum((int(value) > 0) << i for i, value in enumerate(spins))
    return sum((N-k-2*(((bits^(bits>>k)) & ((1 << (N-k))-1)).bit_count()))**2 for k in range(1,N))


def flip(spins, sites):
    indices = np.asarray(sites, dtype=np.int32)
    assert len(indices) == len(np.unique(indices))
    out = np.asarray(spins, dtype=np.int32).copy()
    out[indices] *= -1
    return out


def initial_tables(spins):
    x = np.asarray(spins, dtype=np.int32)
    lags = np.arange(1, N, dtype=np.int32)
    padded = np.append(x, np.int32(0))
    lo = np.where(SITES[:, None] >= lags, SITES[:, None] - lags, N)
    hi = np.where(SITES[:, None] + lags < N, SITES[:, None] + lags, N)
    d = -2*x[:,None]*(padded[lo] + padded[hi])
    corr = autocorrelations(x)
    singles = (2*(d @ corr[1:]) + np.einsum('ih,ih->i',d,d)).astype(np.int32)
    i, j = np.triu_indices(N, 1)
    h = j-i
    repair = 4*x[i]*x[j]
    cross = d @ d.T
    b = np.zeros((N,N), dtype=np.int32)
    b[i,j] = 2*cross[i,j] + 2*repair*(corr[h]+d[i,h-1]+d[j,h-1]) + repair**2
    b[j,i] = b[i,j]
    ext = np.zeros(3*N, dtype=np.int32)
    ext[N:2*N] = x
    return singles, b, ext


def cubic(ext, i, u, v):
    p = i+u-v
    q = i+v-u
    h = u+v-i
    completions = ext[N+p]*(p != v) + ext[N+q]*(q != u) + ext[N+h]*(h != i)
    return -32*ext[N+i]*ext[N+u]*ext[N+v]*completions


def high_bound(r):
    # See proof: internal quartets contribute -64 times their sign product
    # beyond the pair degree, not an independently adverse fourth-order term.
    return 96*math.comb(r, 3)


def inclusion_bounds(a, b, compat, r, prefix):
    # Twice an integer lower bound for all possible r-sets containing each
    # row's anchor, on an arbitrary candidate graph. Self-edges are forbidden.
    m = len(a)
    need = r-1
    assert r >= 3 and m >= r
    allowed = compat
    edge_transfer = a // (need-1)
    edge = b + edge_transfer[:,None] + edge_transfer[None,:]
    edge = np.where(allowed, edge, BIG)
    low = np.partition(edge, need-2, axis=1)[:, :need-1]
    star = low.sum(axis=1, dtype=np.int32)
    base = 2*(a[None,:]+b-(need-1)*edge_transfer[None,:]) + star[None,:]
    base[~allowed] = BIG
    minimum = np.partition(base, need-1, axis=1)[:, :need].sum(axis=1, dtype=np.int64)
    return 2*(prefix+a) + minimum - 2*high_bound(r)



def partial_min(values, number):
    return np.partition(values, number-1, axis=1)[:, :number].sum(axis=1, dtype=np.int32)


def vertex_data(e, a, b, r, upper):
    m = len(a)
    rr = r-1
    edge = b.copy()
    np.fill_diagonal(edge, BIG)
    stars = partial_min(edge, rr)
    score = 2*a + stars
    transfer = a // rr
    shifted = edge + transfer[:,None] + transfer[None,:]
    stars2 = partial_min(shifted, rr)
    score2 = 2*(a-rr*transfer) + stars2
    basic = max(int(np.partition(score, r-1)[:r].sum()), int(np.partition(score2, r-1)[:r].sum()))
    if 2*e + basic - 2*high_bound(r) >= 2*upper:
        return np.zeros(m, dtype=bool), score2
    # Screen every site by the cost of a completion that MUST contain it.
    # No suffix restrictions here: a failed site can be removed globally.
    transfer = a // (rr-1)
    shifted = edge + transfer[:,None] + transfer[None,:]
    stars3 = partial_min(shifted, rr-1)
    cost = 2*(a[None,:] + b - (rr-1)*transfer[None,:]) + stars3[None,:]
    np.fill_diagonal(cost, BIG)
    forced = 2*(e+a) + partial_min(cost, rr) - 2*high_bound(r)
    return forced < 2*upper, forced


def suffix_children(e, a, b, r, upper):
    m = len(a)
    anchors = m-r+1
    q = r-1
    transfer = a // (q-1)
    edge = b + transfer[:,None] + transfer[None,:]
    np.fill_diagonal(edge, BIG)
    suffix = np.minimum.accumulate(edge[:, ::-1], axis=1)[:, ::-1]
    for _ in range(2, q):
        padded = edge.copy()
        padded[:, :-1] += suffix[:, 1:]
        padded[:, -1] = BIG
        suffix = np.minimum.accumulate(padded[:, ::-1], axis=1)[:, ::-1]
    cost = 2*(a[None,:]+b[:anchors,:]-(q-1)*transfer[None,:]) + suffix.T[1:anchors+1]
    cost[np.arange(m)[None,:] <= np.arange(anchors)[:,None]] = BIG
    lower = 2*(e+a[:anchors]) + partial_min(cost, q) - 2*high_bound(r)
    return lower


class Audit:
    def __init__(self, x, witness):
        self.x = x
        self.base = energy(x)
        self.witness = tuple(map(int, witness))
        self.upper = bit_energy(flip(x, self.witness)) - self.base
        self.covered = 0
        self.nodes = 0
        self.explicit = 0

    def improve(self, value, places):
        if value < self.upper:
            group = tuple(sorted(map(int, places)))
            assert len(group) == K
            trial = flip(self.x, group)
            assert energy(trial) == bit_energy(trial) == self.base+value
            self.upper = int(value)
            self.witness = group

    def three(self, prefix, e, ids, a, b, ext):
        m = len(ids)
        self.covered += math.comb(m,3)
        bd = b.copy()
        np.fill_diagonal(bd, BIG)
        row_min = np.minimum.accumulate(bd[:, ::-1], axis=1)[:, ::-1]
        z = a[None,:] + b[:m-2,:]
        h = 2*z + row_min.T[1:m-1]
        h[np.arange(m)[None,:] <= np.arange(m-2)[:,None]] = BIG
        low = 2*(e + a[:m-2]-96) + partial_min(h,2)
        for p in np.flatnonzero(low < 2*self.upper):
            threshold = 2*(self.upper-e-int(a[p])+96)
            group = np.flatnonzero(h[p]+int(h[p].min()) < threshold)
            if len(group) < 2:
                continue
            ii, jj = np.triu_indices(len(group),1)
            u, v = group[ii], group[jj]
            v0 = e + a[p] + z[p,u] + z[p,v] + b[u,v]
            test = v0-96 < self.upper
            if not np.any(test):
                continue
            u, v = u[test],v[test]
            result = v0[test] + cubic(ext,ids[p],ids[u],ids[v])
            self.explicit += len(result)
            n = int(np.argmin(result))
            self.improve(int(result[n]), prefix+(int(ids[p]),int(ids[u[n]]), int(ids[v[n]])))

    def visit(self, prefix, e, ids, a, b, ext, r):
        self.nodes += 1
        m = len(ids)
        assert m >= r
        if m == r:
            self.covered += 1
            self.explicit += 1
            group = prefix + tuple(map(int, ids))
            self.improve(energy(flip(self.x, group))-self.base, group)
            return
        if r == 3:
            self.three(prefix,e,ids,a,b,ext)
            return
        # Monotone deletion of sites that cannot occur in any strictly better
        # completion. Count discarded groups separately before reordering.
        for iteration in range(3):
            keep, ranks = vertex_data(e,a,b,r,self.upper)
            survivors = np.flatnonzero(keep)
            n = len(survivors)
            self.covered += math.comb(m,r)-math.comb(n,r)
            if n < r:
                return
            if n == m or iteration == 2 or n > 0.82*m:
                perm = survivors[np.lexsort((ids[survivors], ranks[survivors]))]
                ids = ids[perm]
                a = a[perm]
                b = b[np.ix_(perm,perm)]
                m = n
                break
            ids = ids[survivors]
            a = a[survivors]
            b = b[np.ix_(survivors,survivors)]
            m = n
        lower = suffix_children(e,a,b,r,self.upper)
        for p in range(m-r+1):
            if int(lower[p]) >= 2*self.upper:
                self.covered += math.comb(m-p-1,r-1)
                continue
            site = int(ids[p])
            tail = ids[p+1:]
            next_a = a[p+1:] + b[p,p+1:]
            next_b = b[p+1:,p+1:] + cubic(ext,site,tail[:,None],tail[None,:])
            next_ext = ext.copy()
            next_ext[N+site] *= -1
            self.visit(prefix+(site,),e+int(a[p]),tail,next_a,next_b,next_ext,r-1)


def set_worker(spins, witness, domain=None):
    global X, WIT, ORDER, A, B, EXT
    X = np.asarray(spins, dtype=np.int32)
    WIT = tuple(witness)
    A,B,EXT = initial_tables(X)
    ids = SITES if domain is None else np.asarray(domain, dtype=np.int32)
    graph = ~np.eye(len(ids), dtype=bool)
    lower = inclusion_bounds(A[ids], B[np.ix_(ids,ids)], graph, len(witness), 0)
    ORDER = ids[np.lexsort((ids,lower))]


def solve_anchor(rank):
    started = time.monotonic()
    n = len(ORDER)
    auditor = Audit(X,WIT)
    site = int(ORDER[rank])
    tail = ORDER[rank+1:]
    a = A[tail]+B[site,tail]
    b = B[np.ix_(tail,tail)] + cubic(EXT,site,tail[:,None],tail[None,:])
    ext = EXT.copy()
    ext[N+site] *= -1
    auditor.visit((site,),int(A[site]),tail,a,b,ext,K-1)
    assert auditor.covered == math.comb(n-rank-1,K-1)
    return {'rank':int(rank),'anchor_site_zero_based':site,'groups_covered':auditor.covered,
            'nodes':auditor.nodes, 'explicit':auditor.explicit,
            'attained_upper_delta':auditor.upper, 'attaining_group':list(auditor.witness),
            'seconds':round(time.monotonic()-started,3)}


def validate(x, witness):
    rng = np.random.default_rng(451052026)
    blocks = [np.arange(101,117,dtype=np.int32), np.sort(rng.choice(N,size=15,replace=False))]
    free = np.setdiff1d(SITES, witness)
    blocks.append(np.array(list(witness)+rng.choice(free, size=8, replace=False).tolist(), dtype=np.int32))
    records = []
    base = energy(x)
    for n, block in enumerate(blocks):
        best = 10**9
        count = 0
        for group in combinations(block.tolist(), K):
            val = energy(flip(x, group))-base
            best = min(best, val)
            count += 1
        set_worker(x, block[-K:], block)
        results = [solve_anchor(i) for i in range(len(block)-K+1)]
        assert sum(row['groups_covered'] for row in results) == count
        actual = min(row['attained_upper_delta'] for row in results)
        assert actual == best
        records.append({'test':n+1, 'sites':block.tolist(), 'unpruned_integer_cases':count, 'matching_minimum_delta':best})
    # Validate prefix-conditioned Möbius coefficients against physical energies.
    a,b,ext = initial_tables(x)
    direct_checks = 0
    for _ in range(80):
        sites = sorted(map(int,rng.choice(N, size=K, replace=False)))
        ids = np.array(sites, dtype=np.int32)
        root = x.copy()
        aa = a[ids].copy()
        bb = b[np.ix_(ids,ids)].copy()
        ee = ext.copy()
        e = 0
        for level in range(K):
            site = int(ids[0])
            e += int(aa[0])
            root[site] *= -1
            assert bit_energy(root)-base == e
            direct_checks += 1
            tail = ids[1:]
            aa = aa[1:]+bb[0,1:]
            bb = bb[1:,1:]+cubic(ee,site,tail[:,None],tail[None,:])
            ee[N+site] *= -1
            ids = tail
    return {'unpruned_subdomains':records, 'bitwise_prefix_checks':direct_checks}


def save_atomic(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parent
    parser.add_argument('--start', type=Path, default=folder.parent/'Problem-19-n451-Lauf04'/'ergebnis.json')
    parser.add_argument('--output', type=Path, default=folder/'ergebnis.json')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    raw = args.start.read_bytes()
    previous = json.loads(raw)
    x = np.asarray(previous['spins'],dtype=np.int32)
    bits = ''.join('1' if s == 1 else '0' for s in x)
    assert hashlib.sha256(bits.encode('ascii')).hexdigest() == BIT_HASH
    assert energy(x) == bit_energy(x) == previous['energy'] == 16133
    witness = previous['full_or_budget_limited_integer_audits_from_initial_sequence']['8']['sites_zero_based']
    seed_e = bit_energy(flip(x,witness))
    assert seed_e == energy(flip(x,witness)) == 18201
    workers = max(1, min(args.workers, 4, os.cpu_count() or 1))
    code_id = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data_id = hashlib.sha256(raw).hexdigest()
    start = time.monotonic()
    if args.output.exists():
        summary = json.loads(args.output.read_text(encoding='utf-8'))
        if summary['script_sha256'] != code_id or summary['input_sha256'] != data_id:
            raise ValueError('Checkpoint and source/input mismatch.')
    else:
        print('Independent small-domain checks ...', flush=True)
        checks = validate(x,witness)
        summary = {'run':5,'problem':'Physics Commons 19 / Bernasconi, length 451',
                   'input_sha256':data_id, 'script_sha256':code_id,'sequence_sha256':BIT_HASH,
                   'starting_energy':int(previous['energy']), 'initial_witness':witness,
                   'spins':x.tolist(), 'total_groups':math.comb(N,K), 'tests':checks,
                   'finished_anchors':{}, 'anchor_count':N-K+1, 'complete':False,
                   'covered':0,'attained_upper_delta':seed_e-previous['energy'], 'elapsed_seconds':0.0,
                   'official_checker_run':False}
        save_atomic(args.output,summary)
    finished = summary['finished_anchors']
    prior_time = float(summary['elapsed_seconds'])
    set_worker(x,witness)
    for rank, item in finished.items():
        p = int(rank)
        assert 0 <= p < N-K+1 and item['rank'] == p and int(ORDER[p]) == item['anchor_site_zero_based']
        assert item['groups_covered'] == math.comb(N-p-1,K-1)
        assert bit_energy(flip(x,item['attaining_group'])) == previous['energy'] + item['attained_upper_delta']
    remaining = [rank for rank in range(N-K+1) if str(rank) not in finished]
    print(f'Running {len(remaining)} pending anchors with {workers} workers; no search cutoff.', flush=True)

    def checkpoint():
        summary['covered'] = sum(row['groups_covered'] for row in finished.values())
        summary['elapsed_seconds'] = round(prior_time + time.monotonic()-start,3)
        summary['attained_upper_delta'] = min([seed_e-previous['energy']] + [row['attained_upper_delta'] for row in finished.values()])
        save_atomic(args.output,summary)

    last_save = time.monotonic()
    last_report = last_save
    if remaining:
        with ProcessPoolExecutor(max_workers=workers, initializer=set_worker, initargs=(x,witness)) as pool:
            pending = {pool.submit(solve_anchor,rank):rank for rank in remaining}
            try:
                for future in as_completed(pending):
                    item = future.result()
                    rank = item['rank']
                    assert rank == pending[future] and item['groups_covered'] == math.comb(N-rank-1,K-1)
                    finished[str(rank)] = item
                    now = time.monotonic()
                    if now-last_save >= 5 or len(finished)==N-K+1:
                        checkpoint()
                        last_save = now
                    if now-last_report >= 20 or len(finished)==N-K+1:
                        covered = sum(row['groups_covered'] for row in finished.values())
                        print(f'{len(finished)}/{N-K+1} anchors; {covered}/{math.comb(N,K)} groups covered.', flush=True)
                        last_report = now
            finally:
                checkpoint()
    assert set(map(int,finished.keys())) == set(range(N-K+1))
    assert sum(row['groups_covered'] for row in finished.values()) == math.comb(N,K)
    winner = min(finished.values(),key=lambda row:(row['attained_upper_delta'],sorted(row['attaining_group'])))
    group = sorted(winner['attaining_group'])
    candidate = flip(x,group)
    exact = energy(candidate)
    assert confirmed_distance(x,candidate,K) and exact == bit_energy(candidate)
    assert exact - previous['energy'] == winner['attained_upper_delta']
    summary.update({'complete':True, 'groups_remaining':0, 'minimum_eight_flip_energy':exact,
                    'minimum_eight_flip_increment':exact-int(previous['energy']), 'argmin_sites_zero_based':group,
                    'best_radius_eight_candidate_merit_factor':N*N/(2*exact),
                    'nodes':sum(row['nodes'] for row in finished.values()),
                    'explicit_terminal_evaluations':sum(row['explicit'] for row in finished.values()),
                    'workers':workers})
    checkpoint()
    print(f'COMPLETE: {summary["covered"]} groups; minimum delta {exact-previous["energy"]}, energy {exact}, sites {group}',flush=True)


def confirmed_distance(x, y, k):
    return int(np.count_nonzero(x!=y)) == k


if __name__ == '__main__':
    main()
