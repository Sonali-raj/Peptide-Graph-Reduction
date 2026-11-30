"""Original-node selection baselines; no merged atoms or added bonds."""
import hashlib
import heapq
import math
import random
from collections import deque
import numpy as np

METHODS = ('random', 'degree', 'pagerank', 'kcore', 'betweenness')

def scores(neighbors, method, seed):
    n = len(neighbors)
    degree = np.array([len(v) for v in neighbors], dtype=float)
    if method == 'degree':
        return degree
    if method == 'pagerank':
        p = np.full(n, 1/n)
        for _ in range(200):
            q = np.full(n, (1-.85)/n + .85*p[degree == 0].sum()/n)
            for u, adj in enumerate(neighbors):
                if adj:
                    q[adj] += .85*p[u]/len(adj)
            if np.abs(q-p).sum() < n*1e-6:
                return q
            p = q
        raise RuntimeError('PageRank failed to converge')
    if method == 'kcore':
        d = degree.astype(int)
        heap = [(int(d[u]), u) for u in range(n)]
        heapq.heapify(heap)
        alive = np.ones(n, dtype=bool)
        core = np.zeros(n)
        level = 0
        while heap:
            du, u = heapq.heappop(heap)
            if not alive[u] or du != d[u]:
                continue
            alive[u] = False
            level = max(level, du)
            core[u] = level
            for v in neighbors[u]:
                if alive[v]:
                    d[v] -= 1
                    heapq.heappush(heap, (int(d[v]), v))
        return core
    if method == 'betweenness':
        # Unweighted Brandes accumulation over up to 32 sampled source atoms.
        # The graph-wide normalization is omitted because it cannot change top-k.
        bc = np.zeros(n)
        sources = random.Random(seed).sample(range(n), min(n, 32))
        for s in sources:
            stack, queue = [], deque([s])
            pred = [[] for _ in range(n)]
            paths = np.zeros(n); paths[s] = 1
            dist = np.full(n, -1); dist[s] = 0
            while queue:
                v = queue.popleft(); stack.append(v)
                for w in neighbors[v]:
                    if dist[w] < 0:
                        dist[w] = dist[v]+1; queue.append(w)
                    if dist[w] == dist[v]+1:
                        paths[w] += paths[v]; pred[w].append(v)
            delta = np.zeros(n)
            for w in reversed(stack):
                for v in pred[w]:
                    delta[v] += paths[v]/paths[w]*(1+delta[w])
                if w != s:
                    bc[w] += delta[w]
        return bc
    raise ValueError(method)

def select_graph(graph, method, ratio=.5, seed=42):
    x = np.asarray(graph['node_feats'])
    edge = np.asarray(graph['edge_index'], dtype=np.int64)
    n = len(x)
    if n < 1 or edge.ndim != 2 or edge.shape[0] != 2:
        raise ValueError('Invalid nodes/edge_index')
    if edge.size and (edge.min() < 0 or edge.max() >= n):
        raise ValueError('Invalid edge endpoint')
    neighbors = [set() for _ in range(n)]
    for u, v in edge.T:
        if u != v:
            neighbors[u].add(int(v)); neighbors[v].add(int(u))
    neighbors = [sorted(v) for v in neighbors]
    k = max(1, min(n, math.ceil(n*ratio)))
    if method == 'random':
        key = int.from_bytes(hashlib.sha256(f"{seed}:{graph['hash']}".encode()).digest()[:8], 'big')
        keep = sorted(random.Random(key).sample(range(n), k))
    else:
        value = scores(neighbors, method, seed)
        keep = sorted(sorted(range(n), key=lambda u: (-value[u], -len(neighbors[u]), u))[:k])
    mapping = np.full(n, -1, dtype=np.int64); mapping[keep] = np.arange(k)
    mask = (mapping[edge[0]] >= 0) & (mapping[edge[1]] >= 0)
    out = dict(graph)
    out.update(node_feats=x[keep].copy(), edge_index=mapping[edge[:, mask]],
               edge_attr=np.asarray(graph['edge_attr'])[mask].copy(),
               selected_original_nodes=np.asarray(keep), selection_method=method,
               original_num_nodes=n, original_num_directed_edges=edge.shape[1])
    todo, components = set(keep), 0
    while todo:
        components += 1
        queue = [todo.pop()]
        while queue:
            u = queue.pop()
            for v in neighbors[u]:
                if v in todo:
                    todo.remove(v); queue.append(v)
    audit = dict(original_nodes=n, selected_nodes=k, original_edges=edge.shape[1],
                 selected_edges=out['edge_index'].shape[1], components=components)
    return out, audit
