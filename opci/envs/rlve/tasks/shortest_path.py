"""Shortest path in a weighted directed graph.

Given a directed graph with N vertices (0..N-1) and weighted edges,
find the shortest path distance from vertex 0 to vertex N-1.
"""

import heapq
import random

from opci.envs.rlve.tasks.base import extract_answer, normalize_number

TASK_NAME = "shortest_path"
CLUSTER = "graph"
DEFAULT_PARAMS = {"n_vertices": 4, "n_edges": 5, "max_weight": 10}


def _dijkstra(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int:
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [float("inf")] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist[dst] if dist[dst] != float("inf") else -1


def generate_problem(seed: int, params: dict | None = None) -> dict:
    p = {**DEFAULT_PARAMS, **(params or {})}
    rng = random.Random(seed)
    n = p["n_vertices"]
    n_edges = p["n_edges"]
    max_w = p["max_weight"]

    # Ensure path exists: create a random path 0 -> ... -> N-1
    path = list(range(n))
    rng.shuffle(path)
    # Ensure 0 is at start and N-1 is at end
    path.remove(0)
    path.remove(n - 1)
    rng.shuffle(path)
    path = [0] + path + [n - 1]

    edges = set()
    for i in range(len(path) - 1):
        w = rng.randint(1, max_w)
        edges.add((path[i], path[i + 1], w))

    # Add random edges to reach n_edges
    attempts = 0
    while len(edges) < n_edges and attempts < 200:
        u = rng.randint(0, n - 1)
        v = rng.randint(0, n - 1)
        if u != v:
            w = rng.randint(1, max_w)
            edges.add((u, v, w))
        attempts += 1

    edges = list(edges)
    rng.shuffle(edges)
    answer = _dijkstra(n, edges, 0, n - 1)

    edge_strs = [f"  Edge from {u} to {v} with weight {w}" for u, v, w in edges]
    prompt = (
        f"Find the shortest path distance from vertex 0 to vertex {n - 1} "
        f"in a directed graph with {n} vertices (labeled 0 to {n - 1}) "
        f"and the following edges:\n"
        + "\n".join(edge_strs) + "\n\n"
        "If no path exists, answer -1.\n\n"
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
