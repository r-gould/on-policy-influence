"""Minimum spanning tree weight computation.

Given an undirected weighted graph, find the total weight of the MST.
"""

import random

from opci.envs.rlve.tasks.base import extract_answer, normalize_number

TASK_NAME = "minimum_spanning_tree"
CLUSTER = "graph"
DEFAULT_PARAMS = {"n_vertices": 4, "n_edges": 5, "max_weight": 10}


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        return True


def _kruskal(n: int, edges: list[tuple[int, int, int]]) -> int:
    uf = _UnionFind(n)
    sorted_edges = sorted(edges, key=lambda e: e[2])
    total = 0
    count = 0
    for u, v, w in sorted_edges:
        if uf.union(u, v):
            total += w
            count += 1
            if count == n - 1:
                break
    return total if count == n - 1 else -1


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)
    n = p["n_vertices"]
    n_edges = p["n_edges"]
    max_w = p["max_weight"]

    # Ensure graph is connected: create a random spanning tree first
    nodes = list(range(n))
    rng.shuffle(nodes)
    edges = set()
    for i in range(1, n):
        j = rng.randint(0, i - 1)
        w = rng.randint(1, max_w)
        u, v = min(nodes[i], nodes[j]), max(nodes[i], nodes[j])
        edges.add((u, v, w))

    # Add random edges
    attempts = 0
    while len(edges) < n_edges and attempts < 200:
        u = rng.randint(0, n - 1)
        v = rng.randint(0, n - 1)
        if u != v:
            a, b = min(u, v), max(u, v)
            w = rng.randint(1, max_w)
            edges.add((a, b, w))
        attempts += 1

    edges = list(edges)
    rng.shuffle(edges)
    answer = _kruskal(n, edges)

    edge_strs = [f"  Edge between {u} and {v} with weight {w}" for u, v, w in edges]
    prompt = (
        f"Find the total weight of the minimum spanning tree of an undirected graph "
        f"with {n} vertices (labeled 0 to {n - 1}) and the following edges:\n"
        + "\n".join(edge_strs) + "\n\n"
        "Provide your final answer (just the number) enclosed in <answer> and </answer> tags."
    )
    return {
        "prompt": prompt,
        "answer": str(answer),
        "config": {"n": n, "edges": edges, "answer": answer},
    }


def verify_answer(response: str, config: dict) -> dict:
    extracted = extract_answer(response)
    if extracted is None:
        return {"score": 0.0, "predicted": None, "expected": str(config["answer"])}

    correct = normalize_number(extracted) == normalize_number(str(config["answer"]))
    return {
        "score": 1.0 if correct else 0.0,
        "predicted": extracted,
        "expected": str(config["answer"]),
    }


TASK = {
    "name": TASK_NAME,
    "cluster": CLUSTER,
    "default_params": DEFAULT_PARAMS,
    "generate_problem": generate_problem,
    "verify_answer": verify_answer,
}
