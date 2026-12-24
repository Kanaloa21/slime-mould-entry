"""Shortest railway that still passes 3 targets set from the population map.  python entry.py city.json network.json

Simulated annealing directly on the network: nodes slide, tracks appear, vanish, rewire and merge. The cost is
km of track plus a price for falling short of the targets (people near, detour, cut off). Peaks weigh in by the odds
that they are counted. The targets come from the map alone, by rules set on 51 cities on 6 continents.
Six independent seeds run on 2 processors and the shortest valid network wins. Work is counted in steps, never in
seconds, so the same city always gives the same answer.
"""
import json, math, sys, time
import numpy as np
from numba import njit
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

# Targets. The real railway is unknown at run time, so these must beat a good real railway with a margin.
REACH = 0.997                    # km; safe under the scorer's 1.0 (0.05 km sampling -> 0.9973 <= 1.0)
SEEDS = (1, 2, 3, 4, 5, 6)       # shared out over 2 processors
CHUNKS, CHUNK = 130, 20_000      # annealing steps = CHUNKS * CHUNK, for every seed
T0, T1 = 1.0, 0.02               # temperature, km
CAP, MD, HALF, G = 1200, 8, 30.0, 62
# how often each kind of change is tried, see propose()
MIX = np.array([.34, .08, .08, .08, .05, .07, .03, .07, .05, .05, .03, .03, .04])


def latitude(people):
    """Degrees from the equator: the map's cells are 1/120 degree wide, so they get narrower towards the poles."""
    X = np.array(people, float); row = np.round(X[:, 1], 2); q = np.lexsort((X[:, 0], row))
    gap = np.diff(X[q, 0])[np.diff(row[q]) == 0]
    return math.degrees(math.acos(min(1.0, float(np.median(gap)) * 120 / 111.19))) if len(gap) else 40.0


def counted(people, peaks):
    """Odds that a real station lies within 2 km of a peak: better near the centre, in a crowd, and far from the equator."""
    X, F = np.array(people, float), np.array(peaks, float)
    crowd = np.array([X[q, 2].sum() for q in cKDTree(X[:, :2]).query_ball_point(F, 3.0)])
    z = -10.64 - .0197 * np.hypot(F[:, 0], F[:, 1]) + .8368 * np.log(np.maximum(crowd, 1.0)) + .0625 * latitude(people)
    return np.clip(1 / (1 + np.exp(-z)), .05, .98)


def targets(people):
    """What to aim for on the 3 tests, from the map alone. Returns the share of people near track, the detour over all
    peaks, the detour weighted by the odds that a peak is counted, and the expected share of weak track.
    Dense cities have the railways that are hardest to beat on people, up to a limit that is a little higher away from the
    equator. Bigger cities, and those further from the equator, have railways with fewer weak spots."""
    X = np.array(people, float); P, w = X[:, :2], X[:, 2]; size, lat = math.log(w.sum() / 1e6), latitude(people)
    around = np.array([w[q].sum() for q in cKDTree(P).query_ball_point(P, 2.0)]) / (4 * math.pi)
    dense = float(w[around >= 6000].sum() / w.sum())                # over 6,000 per square km within 2 km of home
    near = min(.565 + .41 * dense, .6875 + .0025 * lat)
    detour = min(1.385, max(1.34, 1.439 - .03 * size))
    weak = min(.32, max(0.0, .745 - .121 * size - .0091 * lat)) ** 2
    return near, detour + .03, detour, weak


@njit
def cover(S, cnt, cx, cw, bs, bi, xa, ya, xb, yb, delta):
    """Add (+1) or take away (-1) one straight track from the cell counts, S[0] = km, S[1] = people share."""
    dx, dy = xb - xa, yb - ya
    q = dx * dx + dy * dy
    S[0] += delta * math.sqrt(q)
    x0 = max(0, int(min(xa, xb) - REACH + 31)); x1 = min(G - 1, int(max(xa, xb) + REACH + 31))
    y0 = max(0, int(min(ya, yb) - REACH + 31)); y1 = min(G - 1, int(max(ya, yb) + REACH + 31))
    for gx in range(x0, x1 + 1):
        for gy in range(y0, y1 + 1):
            b = gx * G + gy
            for z in range(bs[b], bs[b + 1]):
                c = bi[z]
                px, py = cx[c, 0] - xa, cx[c, 1] - ya
                t = 0.0 if q == 0 else min(1.0, max(0.0, (px * dx + py * dy) / q))
                ex, ey = px - t * dx, py - t * dy
                if ex * ex + ey * ey <= REACH * REACH:
                    if delta > 0:
                        if cnt[c] == 0:
                            S[1] += cw[c]
                        cnt[c] += 1
                    else:
                        cnt[c] -= 1
                        if cnt[c] == 0:
                            S[1] -= cw[c]


@njit
def link(net, geo, a, b):
    xy, deg, adj, S, cnt, hi = net
    cx, cw, bs, bi = geo
    if a == b or deg[a] >= MD or deg[b] >= MD:
        return False
    for z in range(deg[a]):
        if adj[a, z] == b:
            return False
    adj[a, deg[a]] = b; deg[a] += 1
    adj[b, deg[b]] = a; deg[b] += 1
    hi[0] = max(hi[0], a + 1, b + 1)                                # every node in use is below hi
    cover(S, cnt, cx, cw, bs, bi, xy[a, 0], xy[a, 1], xy[b, 0], xy[b, 1], 1)
    return True


@njit
def unlink(net, geo, a, b):
    xy, deg, adj, S, cnt, hi = net
    cx, cw, bs, bi = geo
    for u, v in ((a, b), (b, a)):
        for z in range(deg[u]):
            if adj[u, z] == v:
                deg[u] -= 1
                adj[u, z] = adj[u, deg[u]]
                break
    cover(S, cnt, cx, cw, bs, bi, xy[a, 0], xy[a, 1], xy[b, 0], xy[b, 1], -1)


# every change goes through these three, so that undo() can play the log backwards
@njit
def do_link(net, geo, log, pos, a, b):
    if not link(net, geo, a, b):
        return False
    n = log[0, 0] + 1; log[0, 0] = n
    log[n, 0] = 1; log[n, 1] = a; log[n, 2] = b
    return True


@njit
def do_unlink(net, geo, log, pos, a, b):
    unlink(net, geo, a, b)
    n = log[0, 0] + 1; log[0, 0] = n
    log[n, 0] = 2; log[n, 1] = a; log[n, 2] = b


@njit
def do_place(net, log, pos, u, x, y):
    """Only for a node without links."""
    xy = net[0]
    n = log[0, 0] + 1; log[0, 0] = n
    log[n, 0] = 3; log[n, 1] = u
    pos[n, 0] = xy[u, 0]; pos[n, 1] = xy[u, 1]
    xy[u, 0] = min(HALF, max(-HALF, x)); xy[u, 1] = min(HALF, max(-HALF, y))


@njit
def undo(net, geo, log, pos):
    xy = net[0]
    for n in range(log[0, 0], 0, -1):
        if log[n, 0] == 1:
            unlink(net, geo, log[n, 1], log[n, 2])
        elif log[n, 0] == 2:
            link(net, geo, log[n, 1], log[n, 2])
        else:
            xy[log[n, 1], 0] = pos[n, 0]; xy[log[n, 1], 1] = pos[n, 1]
    log[0, 0] = 0


@njit
def shape(net, k, W):
    """Check that everything hangs together, peel off dead ends that reach no peak, and squeeze the chains of what is
    left (the core) into single links. Returns the number of hubs, or -1 if the network is in pieces."""
    xy, deg, adj, S, cnt, hi = net
    core, hid, hub, ptr, to, km, left, st = W
    top = 1; st[0] = 0; reached = 1; alive = 0; n = hi[0]
    for u in range(n):
        core[u] = False; hid[u] = -1; left[u] = deg[u]
        alive += u < k or deg[u] > 0
    core[0] = True
    while top:
        top -= 1; u = st[top]
        for z in range(deg[u]):
            v = adj[u, z]
            if not core[v]:
                core[v] = True; reached += 1; st[top] = v; top += 1
    if reached != alive:
        return -1
    for u in range(k, n):
        v = u
        while v >= k and core[v] and left[v] == 1:
            core[v] = False
            for z in range(deg[v]):
                if core[adj[v, z]]:
                    v = adj[v, z]; left[v] -= 1
                    break
    H = 0
    for u in range(n):
        if u < k or (core[u] and left[u] >= 3):
            hid[u] = H; hub[H] = u; H += 1
    m = 0
    for h in range(H):
        ptr[h] = m; u = hub[h]
        for z in range(deg[u]):
            prev, cur = u, adj[u, z]
            if not core[cur]:
                continue
            d = math.hypot(xy[prev, 0] - xy[cur, 0], xy[prev, 1] - xy[cur, 1])
            while hid[cur] < 0:
                nxt = -1
                for y in range(deg[cur]):
                    if adj[cur, y] != prev and core[adj[cur, y]]:
                        nxt = adj[cur, y]
                d += math.hypot(xy[nxt, 0] - xy[cur, 0], xy[nxt, 1] - xy[cur, 1])
                prev = cur; cur = nxt
            if cur != u:                             # loops help no trip and strand no peak
                to[m] = hid[cur]; km[m] = d; m += 1
    ptr[H] = m
    return H


@njit
def stranded(k, H, W, B, lone):
    """Expected km of track where one break strands a counted peak. lone[i] = log(chance that peak i is not counted)."""
    core, hid, hub, ptr, to, km, left, st = W
    disc, low, it, par, below, skipped, pk, none = B; every = 0.0
    for h in range(H):
        disc[h] = -1; it[h] = ptr[h]; par[h] = -1; skipped[h] = 0; below[h] = 0; none[h] = lone[h] if h < k else 0.0
        every += none[h]
    disc[0] = 0; low[0] = 0; clock = 1; st[0] = 0; top = 1; below[0] = 1; lost = 0.0       # hub 0 is peak 0
    while top:
        v = st[top - 1]
        if it[v] < ptr[v + 1]:
            z = it[v]; it[v] += 1; w = to[z]
            if disc[w] < 0:
                disc[w] = clock; low[w] = clock; clock += 1
                par[w] = v; pk[w] = km[z]; below[w] = 1 if w < k else 0
                st[top] = w; top += 1
            elif w == par[v] and not skipped[v]:
                skipped[v] = 1                       # a second, parallel link does count as a way back
            else:
                low[v] = min(low[v], disc[w])
        else:
            top -= 1; p = par[v]
            if p >= 0:
                low[p] = min(low[p], low[v]); below[p] += below[v]
                none[p] += none[v]                           # log chance that no peak out here is counted
                if low[v] > disc[p] and 0 < below[v] < k:
                    lost += pk[v] * (1 - math.exp(none[v])) * (1 - math.exp(every - none[v]))
    return lost


@njit
def detour(k, H, W, inv, odds):
    """Mean network km / straight km over all pairs of peaks (hubs 0..k-1), plain and weighted by the odds of being counted.
    Exact shortest paths by elimination: take hubs out one by one, always the one with fewest neighbours, joining its
    neighbours to each other; then put them back in reverse, when each needs to look only at those neighbours."""
    ptr, to, km = W[3], W[4], W[5]
    D = np.full((H, H), np.inf); L = np.empty((H, H), np.int64); c = np.zeros(H, np.int64)
    for h in range(H):
        for z in range(ptr[h], ptr[h + 1]):
            v = to[z]
            if D[h, v] == np.inf:
                L[h, c[h]] = v; c[h] += 1
            if km[z] < D[h, v]:
                D[h, v] = km[z]
    order = np.empty(H, np.int64); at = np.full(H, -1, np.int64)
    for p in range(H - 1, -1, -1):
        q, few = -1, H + 1
        for h in range(H):
            if at[h] < 0 and c[h] < few:
                q = h; few = c[h]
        order[p] = q; at[q] = p
        for x in range(few):
            i = L[q, x]
            for z in range(c[i]):
                if L[i, z] == q:
                    c[i] -= 1; L[i, z] = L[i, c[i]]
                    break
            for y in range(x):
                j = L[q, y]; d = D[q, i] + D[q, j]
                if d < D[i, j]:
                    if D[i, j] == np.inf:
                        L[i, c[i]] = j; c[i] += 1; L[j, c[j]] = i; c[j] += 1
                    D[i, j] = d; D[j, i] = d
    F = np.full((H, H), np.inf); F[0, 0] = 0.0
    for p in range(1, H):
        h = order[p]; row = F[p]
        for x in range(c[h]):
            i = L[h, x]; d = D[h, i]; other = F[at[i]]
            for j in range(p):
                e = d + other[j]
                row[j] = e if e < row[j] else row[j]
        row[p] = 0.0
        for j in range(p):
            F[j, p] = row[j]
    total = likely = m = 0.0
    for a in range(1, k):
        row = F[at[a]]
        for b in range(a):
            e = row[at[b]] * inv[a, b]; total += e
            w = odds[a] * odds[b]; likely += w * e; m += w
    return total / (k * (k - 1) / 2), likely / m


@njit
def pick(net, lo):
    """A random node in use, index lo or higher."""
    deg, hi = net[1], net[5]
    if hi[0] <= lo:
        return -1
    for _ in range(200):
        u = np.random.randint(lo, hi[0])
        if deg[u] > 0:
            return u
    return -1


@njit
def spare(deg, k):
    for u in range(k, CAP):
        if deg[u] == 0:
            return u
    return -1


@njit
def nearby(net, u, r):
    xy, deg, n = net[0], net[1], net[5][0]
    got, m = -1, 0
    for v in range(n):
        dx = xy[v, 0] - xy[u, 0]
        if -r < dx < r and v != u and deg[v] > 0:
            dy = xy[v, 1] - xy[u, 1]
            if dx * dx + dy * dy < r * r:
                m += 1
                if np.random.randint(0, m) == 0:
                    got = v
    return got


@njit
def middle(net, u):
    """One step towards the point with the least total track to all neighbours of u."""
    xy, deg, adj = net[0], net[1], net[2]
    sx = sy = sw = 0.0
    for z in range(deg[u]):
        v = adj[u, z]
        w = 1.0 / (.02 + math.hypot(xy[v, 0] - xy[u, 0], xy[v, 1] - xy[u, 1]))
        sx += w * xy[v, 0]; sy += w * xy[v, 1]; sw += w
    return sx / sw, sy / sw


@njit
def move(net, geo, log, pos, u, x, y):
    n = net[1][u]; nb = net[2][u, :n].copy()
    for v in nb:
        do_unlink(net, geo, log, pos, u, v)
    do_place(net, log, pos, u, x, y)
    for v in nb:
        do_link(net, geo, log, pos, u, v)


@njit
def fuse(net, geo, log, pos, u, w):
    """Hand all tracks of node u to node w."""
    nb = net[2][u, :net[1][u]].copy()
    for v in nb:
        do_unlink(net, geo, log, pos, u, v)
    for v in nb:
        if v != w:
            do_link(net, geo, log, pos, w, v)


@njit
def drop(net, geo, log, pos, k, u, v):
    """Take away a track and whatever is left dangling at its ends."""
    deg, adj = net[1], net[2]
    do_unlink(net, geo, log, pos, u, v)
    for end in (u, v):
        c = end
        while c >= k and deg[c] == 1:
            n = adj[c, 0]
            do_unlink(net, geo, log, pos, c, n); c = n


@njit
def propose(net, geo, log, pos, k, heat, mix):
    """Try one random change. False: nothing sensible came up (the caller undoes any half-done change)."""
    xy, deg, adj = net[0], net[1], net[2]
    r = np.random.random(); kind = 0
    while kind < len(mix) - 1 and r >= mix[kind]:
        r -= mix[kind]; kind += 1
    if kind in (0, 1, 3, 11):
        u = pick(net, k)
        if u < 0:
            return False
    else:
        u = pick(net, 0)
        if u < 0:
            return False
    if kind == 0:                                                   # slide a node
        s = (.05 + 1.0 * heat) * math.exp(np.random.normal(0.0, .7))
        move(net, geo, log, pos, u, xy[u, 0] + np.random.normal(0.0, s), xy[u, 1] + np.random.normal(0.0, s))
        return True
    if kind == 1:                                                   # pull a node towards its neighbours
        x, y = middle(net, u); t = np.random.uniform(.1, 1.0)
        move(net, geo, log, pos, u, xy[u, 0] + t * (x - xy[u, 0]), xy[u, 1] + t * (y - xy[u, 1]))
        return True
    v = adj[u, np.random.randint(0, deg[u])]
    if kind == 2:                                                   # bend a track
        n = spare(deg, k)
        if n < 0:
            return False
        t = np.random.uniform(.2, .8); s = .1 + .7 * heat
        do_unlink(net, geo, log, pos, u, v)
        do_place(net, log, pos, n, xy[u, 0] + t * (xy[v, 0] - xy[u, 0]) + np.random.normal(0.0, s),
                 xy[u, 1] + t * (xy[v, 1] - xy[u, 1]) + np.random.normal(0.0, s))
        return do_link(net, geo, log, pos, u, n) and do_link(net, geo, log, pos, n, v)
    if kind == 3:                                                   # straighten a bend
        if deg[u] != 2:
            return False
        a, b = adj[u, 0], adj[u, 1]
        do_unlink(net, geo, log, pos, u, a); do_unlink(net, geo, log, pos, u, b)
        do_link(net, geo, log, pos, a, b)
        return True
    if kind == 4:                                                   # new track between neighbours
        w = nearby(net, u, 4.0)
        return w >= 0 and do_link(net, geo, log, pos, u, w)
    if kind == 5:                                                   # drop a track
        do_unlink(net, geo, log, pos, u, v)
        return True
    if kind == 6:                                                   # drop a whole line between junctions
        drop(net, geo, log, pos, k, u, v)
        return True
    if kind == 7:                                                   # rewire one end
        w = nearby(net, u, 3.0) if np.random.random() < .5 else adj[v, np.random.randint(0, deg[v])]
        if w < 0 or w == u or w == v:
            return False
        do_unlink(net, geo, log, pos, u, v)
        return do_link(net, geo, log, pos, u, w)
    if kind == 8:                                                   # branch out
        n = spare(deg, k)
        if n < 0:
            return False
        turn, far = np.random.uniform(0.0, 2 * math.pi), np.random.uniform(.4, 2.5)
        do_place(net, log, pos, n, xy[u, 0] + far * math.cos(turn), xy[u, 1] + far * math.sin(turn))
        return do_link(net, geo, log, pos, u, n)
    if kind == 9:                                                   # join a track side-on
        a = nearby(net, u, 4.0); n = spare(deg, k)
        if a < 0 or n < 0:
            return False
        b = adj[a, np.random.randint(0, deg[a])]
        if b == u:
            return False
        dx, dy = xy[b, 0] - xy[a, 0], xy[b, 1] - xy[a, 1]
        t = ((xy[u, 0] - xy[a, 0]) * dx + (xy[u, 1] - xy[a, 1]) * dy) / max(1e-12, dx * dx + dy * dy)
        if t < .05 or t > .95:
            return False
        do_unlink(net, geo, log, pos, a, b)
        do_place(net, log, pos, n, xy[a, 0] + t * dx, xy[a, 1] + t * dy)
        if not (do_link(net, geo, log, pos, a, n) and do_link(net, geo, log, pos, n, b)
                and do_link(net, geo, log, pos, u, n)):
            return False
        if np.random.random() < .5 and v != n:
            for z in range(deg[u]):
                if adj[u, z] == v:
                    do_unlink(net, geo, log, pos, u, v)
                    break
        return True
    if kind == 10:                                                  # swap the ends of two tracks
        a = nearby(net, u, 3.0)
        if a < 0 or a == v:
            return False
        b = adj[a, np.random.randint(0, deg[a])]
        if b == u or b == v:
            return False
        do_unlink(net, geo, log, pos, u, v); do_unlink(net, geo, log, pos, a, b)
        return do_link(net, geo, log, pos, u, a) and do_link(net, geo, log, pos, v, b)
    if kind == 11:                                                  # merge a node into a neighbour or one close by
        w = v if np.random.random() < .5 else nearby(net, u, 1.2)
        if w < 0:
            return False
        fuse(net, geo, log, pos, u, w)
        return True
    if deg[u] < 2:                                                  # two tracks leave u as one, then fork
        return False
    w = adj[u, np.random.randint(0, deg[u])]; n = spare(deg, k)
    if w == v or n < 0:
        return False
    a, b, c = np.random.random(), np.random.random(), np.random.random(); s = a + b + c
    x = (a * xy[u, 0] + b * xy[v, 0] + c * xy[w, 0]) / s; y = (a * xy[u, 1] + b * xy[v, 1] + c * xy[w, 1]) / s
    do_unlink(net, geo, log, pos, u, v); do_unlink(net, geo, log, pos, u, w)
    do_place(net, log, pos, n, x, y)
    return (do_link(net, geo, log, pos, u, n) and do_link(net, geo, log, pos, n, v)
            and do_link(net, geo, log, pos, n, w))


@njit
def seed(s):
    np.random.seed(s)


@njit
def cost(net, k, goal, price, thr, W, B, inv, odds, lone, log, old, now):
    """Km plus the price of missing (or credit for beating) the targets; inf once it is sure to pass thr.
    old = [detour, likely detour, stranded km] of the network before the change, now = the same after it.
    price = [people below, people above, detour above, detour below, stranded]."""
    S = net[3]; W[0][net[5][0]:] = False
    short = goal[0] - S[1]
    c = S[0] + (price[0] if short > 0 else price[1]) * short
    # one change seldom makes trips more than .02 shorter, so most hopeless ones need no detour count
    over = max(old[0] - goal[1], old[1] - goal[2]) - .02
    hope = (price[2] if over > 0 else price[3]) * over if thr < np.inf else 0.0
    if c + hope > thr:
        return np.inf
    H = shape(net, k, W[:8])
    if H < 0:
        return np.inf
    # if no track of the core came or went, the core is the same as before, and so are its 3 numbers
    same = log[0, 0] > 0; core, before = W[0], W[8]
    for n in range(1, log[0, 0] + 1):
        a, b = log[n, 1], log[n, 2]
        if (log[n, 0] == 1 and core[a] and core[b]) or (log[n, 0] == 2 and before[a] and before[b]):
            same = False
            break
    if same:
        now[:] = old
    else:
        now[2] = stranded(k, H, W[:8], B, lone)
        if c + price[4] * max(0.0, now[2] - goal[3] * S[0]) + hope > thr:
            return np.inf
        now[0], now[1] = detour(k, H, W[:8], inv, odds)
    over = max(now[0] - goal[1], now[1] - goal[2])
    return c + price[4] * max(0.0, now[2] - goal[3] * S[0]) + (price[2] if over > 0 else price[3]) * over


@njit
def desk():
    """Scratch space for shape(), stranded() and the undo log."""
    i = np.int64
    W = (np.zeros(CAP, np.bool_), np.empty(CAP, i), np.empty(CAP, i), np.empty(CAP + 1, i), np.empty(CAP * MD, i),
         np.empty(CAP * MD), np.empty(CAP, i), np.empty(CAP, i), np.zeros(CAP, np.bool_))
    B = (np.empty(CAP, i), np.empty(CAP, i), np.empty(CAP, i), np.empty(CAP, i), np.empty(CAP, i), np.empty(CAP, i),
         np.empty(CAP), np.empty(CAP))
    return W, B, np.zeros((4000, 3), i), np.zeros((4000, 2))


@njit
def missed(goal, S, now):
    """How far the targets are missed, in all. 0 = every target met."""
    return max(0.0, goal[0] - S[1]) + max(0.0, now[0] - goal[1], now[1] - goal[2]) + max(0.0, now[2] - goal[3] * S[0])


@njit
def anneal(net, geo, best, k, goal, worth, f0, f1, steps, inv, odds, lone, mix, warm):
    """Cool from progress f0 to f1 (0..1). best = (xy, deg, adj, [missed, km]). worth = running prices per unit of
    people share and of detour."""
    xy, deg, adj, S, cnt, hi = net
    W, B, log, pos = desk()
    old, now = np.zeros(3), np.zeros(3); price = np.zeros(5)
    hard = 1.0 + 4.0 * f0 * f0; soft = max(0.0, 1.0 - f0 / .8)
    price[0] = worth[0] * hard; price[1] = worth[0] * soft
    price[2] = worth[1] * hard; price[3] = worth[1] * soft; price[4] = 1.5 * hard
    cur = cost(net, k, goal, price, np.inf, W, B, inv, odds, lone, log, old, now)
    old[:] = now; W[8][:] = W[0]
    near = det = 0.0; took = 0
    for s in range(steps):
        f = f0 + (f1 - f0) * s / steps
        T = warm * (T1 / warm) ** f
        log[0, 0] = 0
        if propose(net, geo, log, pos, k, (1 - f) ** 2, mix):
            thr = cur - T * math.log(1.0 - np.random.random())
            c = cost(net, k, goal, price, thr, W, B, inv, odds, lone, log, old, now)
        else:
            c = np.inf
        if c == np.inf or c > thr:
            undo(net, geo, log, pos)
        else:
            cur = c; old[:] = now; W[8][:] = W[0]; took += 1
            if S[0] < best[3][1] - 1e-6 or best[3][0] > 0:
                miss = missed(goal, S, now)
                if miss < best[3][0] - 1e-9 or (miss <= best[3][0] + 1e-9 and S[0] < best[3][1] - 1e-6):
                    best[0][:] = xy; best[1][:] = deg; best[2][:] = adj
                    best[3][0] = miss; best[3][1] = S[0]
        near += goal[0] - S[1]; det += max(old[0] - goal[1], old[1] - goal[2])
    # a target missed on average gets dearer, one beaten on average cheaper
    worth[0] = min(20000.0, max(100.0, worth[0] * math.exp(min(.2, max(-.2, 20 * near / steps)))))
    worth[1] = min(20000.0, max(30.0, worth[1] * math.exp(min(.2, max(-.2, 10 * det / steps)))))
    return took


@njit
def weld(net, geo, k):
    """Put a junction where 2 tracks cross: same track, shorter trips, fewer weak spots."""
    xy, deg, adj, S, cnt, hi = net
    a = 0; welds = 0
    while a < hi[0] and welds < 64:
        z = 0
        while z < deg[a] and welds < 64:
            b = adj[a, z]; z += 1
            if b < a:
                continue
            x1, y1, x2, y2 = xy[a, 0], xy[a, 1], xy[b, 0], xy[b, 1]; hit = False
            for c in range(hi[0]):
                if c == a or c == b:
                    continue
                for y in range(deg[c]):
                    d = adj[c, y]
                    if d < c or d == a or d == b:
                        continue
                    x3, y3, x4, y4 = xy[c, 0], xy[c, 1], xy[d, 0], xy[d, 1]
                    if (max(x1, x2) < min(x3, x4) or max(x3, x4) < min(x1, x2)
                            or max(y1, y2) < min(y3, y4) or max(y3, y4) < min(y1, y2)):
                        continue
                    den = (x2 - x1) * (y4 - y3) - (y2 - y1) * (x4 - x3)
                    if abs(den) < 1e-10:
                        continue
                    t = ((x3 - x1) * (y4 - y3) - (y3 - y1) * (x4 - x3)) / den
                    s = ((x3 - x1) * (y2 - y1) - (y3 - y1) * (x2 - x1)) / den
                    if 1e-4 < t < 1.0 - 1e-4 and 1e-4 < s < 1.0 - 1e-4:
                        nx_ = x1 + t * (x2 - x1); ny_ = y1 + t * (y2 - y1)
                        if (min((nx_ - x1) ** 2 + (ny_ - y1) ** 2, (nx_ - x2) ** 2 + (ny_ - y2) ** 2,
                                (nx_ - x3) ** 2 + (ny_ - y3) ** 2, (nx_ - x4) ** 2 + (ny_ - y4) ** 2) < 1e-4):
                            continue
                        n = spare(deg, k)
                        if n < 0:
                            return
                        unlink(net, geo, a, b); unlink(net, geo, c, d)
                        xy[n, 0] = nx_; xy[n, 1] = ny_
                        link(net, geo, a, n); link(net, geo, n, b); link(net, geo, c, n); link(net, geo, n, d)
                        welds += 1; hit = True
                        break
                if hit:
                    break
            if hit:
                z = 0
        a += 1


@njit
def recount(net, geo):
    """Rebuild the running sums, so rounding never piles up."""
    xy, deg, adj, S, cnt, hi = net
    S[:] = 0; cnt[:] = 0; hi[0] = 0
    for u in range(CAP):
        if deg[u] > 0:
            hi[0] = u + 1
        for z in range(deg[u]):
            v = adj[u, z]
            if u < v:
                cover(S, cnt, geo[0], geo[1], geo[2], geo[3], xy[u, 0], xy[u, 1], xy[v, 0], xy[v, 1], 1)


@njit
def polish(net, geo, k, goal, inv, odds, lone, rounds):
    """No more chance: try every removal, shortcut and small shift in turn, and keep what saves track within the
    targets. The network must already meet them."""
    xy, deg, adj, S, cnt, hi = net
    W, B, log, pos = desk()
    old, now = np.zeros(3), np.zeros(3); price = np.array([1e6, 0.0, 1e6, 0.0, 1e6])
    cur = cost(net, k, goal, price, np.inf, W, B, inv, odds, lone, log, old, now)
    old[:] = now; W[8][:] = W[0]
    for r in range(rounds):
        before = cur
        ends = np.empty((CAP * MD, 2), np.int64); size = np.empty(CAP * MD); m = 0
        for u in range(hi[0]):
            for z in range(deg[u]):
                v = adj[u, z]
                if u < v:
                    ends[m, 0] = u; ends[m, 1] = v; size[m] = -math.hypot(xy[u, 0] - xy[v, 0], xy[u, 1] - xy[v, 1]); m += 1
        turn = np.argsort(size[:m], kind="mergesort")
        for job in range(m + hi[0]):
            if job < m:                                             # remove a track, longest first
                u, v = ends[turn[job], 0], ends[turn[job], 1]
                found = False
                for z in range(deg[u]):
                    found |= adj[u, z] == v
                if not found:
                    continue
                tries = 1
            else:
                u = job - m; v = -1
                if u < k or deg[u] == 0:
                    continue
                tries = 1 + deg[u] + 2 + 32
            for t in range(tries):
                log[0, 0] = 0
                if job < m:
                    drop(net, geo, log, pos, k, u, v)
                elif t == 0:                                        # cut out a bend
                    if deg[u] != 2:
                        continue
                    a, b = adj[u, 0], adj[u, 1]
                    do_unlink(net, geo, log, pos, u, a); do_unlink(net, geo, log, pos, u, b)
                    do_link(net, geo, log, pos, a, b)
                elif t <= tries - 35:                               # merge into a neighbour
                    if t > deg[u]:
                        continue
                    fuse(net, geo, log, pos, u, adj[u, t - 1])
                elif t <= tries - 33:                               # pull towards the neighbours
                    x, y = middle(net, u); g = 1.0 if t == tries - 34 else .25
                    move(net, geo, log, pos, u, xy[u, 0] + g * (x - xy[u, 0]), xy[u, 1] + g * (y - xy[u, 1]))
                else:                                               # small shifts, 8 ways
                    j = t - (tries - 32); far = (.3, .08, .02, .005)[j // 8]; w = (j % 8) * math.pi / 4
                    move(net, geo, log, pos, u, xy[u, 0] + far * math.cos(w), xy[u, 1] + far * math.sin(w))
                thr = cur - 1e-7
                c = cost(net, k, goal, price, thr, W, B, inv, odds, lone, log, old, now)
                if c == np.inf or c > thr:
                    undo(net, geo, log, pos)
                else:
                    cur = c; old[:] = now; W[8][:] = W[0]
                    if deg[u] == 0:
                        break
        if before - cur < .02:
            break
    return cur


def start(X, F, near):
    """Peaks plus crowded spots, joined where no third point lies in the circle between two (Gabriel graph)."""
    P, w = X[:, :2], X[:, 2] / X[:, 2].sum()
    tree = cKDTree(P); disc = tree.query_ball_point(P, 1.0)
    left = w.copy(); pts = [tuple(p) for p in F]
    for q in tree.query_ball_point(F, 1.0):
        left[q] = 0
    while left.sum() > 1.6 * (1 - near) and len(pts) < 420:
        gain = np.array([left[d].sum() for d in disc])
        i = int(gain.argmax()); left[disc[i]] = 0
        if np.hypot(*(np.array(pts) - P[i]).T).min() > .3:
            pts.append(tuple(P[i]))
    N = np.array(pts, float)
    pairs = sorted({(int(min(a, b)), int(max(a, b))) for t in Delaunay(N).simplices
                    for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))})
    T, out = cKDTree(N), []
    for a, b in pairs:
        r = math.dist(N[a], N[b]) / 2
        if not [q for q in T.query_ball_point((N[a] + N[b]) / 2, r * (1 - 1e-9)) if q != a and q != b]:
            out.append((a, b))
    M = minimum_spanning_tree(cdist(N, N)).tocoo()                  # Delaunay may skip a point; the shortest tree won't
    return N, sorted(set(out) | {(int(min(a, b)), int(max(a, b))) for a, b in zip(M.row, M.col)})


def grow(args):
    people, peaks, s, goal, *tune = args
    opt = {"chunks": CHUNKS, "mix": MIX, "warm": T0, "from": 0.0, "init": None, "trace": False, **(tune[0] if tune else {})}
    X, F = np.array(people, float), np.array(peaks, float); k = len(F)
    N, E = opt["init"] or start(X, F, goal[0])                      # a finished network to improve, or a first sketch
    N = np.array(N, float)
    b = (X[:, 0] + 31).astype(np.int64) * G + (X[:, 1] + 31).astype(np.int64)
    geo = (X[:, :2].copy(), X[:, 2] / X[:, 2].sum(), np.searchsorted(np.sort(b), np.arange(G * G + 1)).astype(np.int64),
           np.argsort(b, kind="stable").astype(np.int64))
    odds = counted(people, peaks); lone = np.log(1 - odds)
    gap = np.hypot(F[:, None, 0] - F[None, :, 0], F[:, None, 1] - F[None, :, 1]); np.fill_diagonal(gap, 1.0); inv = 1 / gap
    xy = np.zeros((CAP, 2)); xy[:len(N)] = N
    net = (xy, np.zeros(CAP, np.int64), np.zeros((CAP, MD), np.int64), np.zeros(2), np.zeros(len(X), np.int64),
           np.zeros(1, np.int64))
    for a, c in sorted(E, key=lambda e: math.dist(N[e[0]], N[e[1]])):
        link(net, geo, a, c)
    best = (xy.copy(), net[1].copy(), net[2].copy(), np.array([np.inf, np.inf]))
    goal = np.array(goal, float); worth = np.array([1500.0, 300.0]); mix = opt["mix"] / opt["mix"].sum(); n = opt["chunks"]
    seed(s); f = opt["from"]                                        # a second round starts part-way down the cooling
    for c in range(n):
        weld(net, geo, k); recount(net, geo)
        took = anneal(net, geo, best, k, goal, worth, f + (1 - f) * c / n, f + (1 - f) * (c + 1) / n, CHUNK, inv, odds, lone, mix,
                      opt["warm"])
        if opt["trace"] and c % (n // 15) == 0:
            print(c, round(time.process_time(), 1), net[3].round(4), worth.round(0), took, best[3].round(3), int(net[5][0]), flush=True)
    for x, y in zip(net[:3], best[:3]):
        x[:] = y
    weld(net, geo, k); recount(net, geo)
    raw = float(net[3][0])
    if opt["trace"]:
        print("polish", round(time.process_time(), 1), flush=True)
    if best[3][0] <= 1e-9:
        polish(net, geo, k, goal, inv, odds, lone, 40)
    links = [(u, int(v)) for u in range(CAP) for v in net[2][u, :net[1][u]] if u < v]
    return float(best[3][0]), float(net[3][0]), xy.tolist(), links, raw


def main():
    t0 = time.time()
    city = json.load(open(sys.argv[1])); k = len(city["peaks"])
    goal = targets(city["people"])
    jobs = [(city["people"], city["peaks"], s, goal) for s in SEEDS]
    try:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as pool:
            runs = list(pool.map(grow, jobs))
    except (OSError, ImportError, RuntimeError) as e:               # no second process allowed here: one after the other
        print("single process:", repr(e), file=sys.stderr)
        runs = [grow(j) for j in jobs[:2]]                          # 2 seeds, to stay well inside the time limit
    miss, length, nodes, links, _ = min(runs, key=lambda r: r[:2])
    used = list(range(k)) + sorted({u for l in links for u in l if u >= k})
    new = {u: i for i, u in enumerate(used)}
    with open(sys.argv[2], "w") as out:
        json.dump({"nodes": [[float(q) for q in nodes[u]] for u in used], "links": [[new[a], new[b]] for a, b in links],
                   "peaks": list(range(k))}, out)
    print(f"{length:.1f} km, missed by {miss:.4f}, {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
