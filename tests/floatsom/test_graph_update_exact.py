"""The graph update must give the same edges, in the same order, for each distance matrix."""

import cupy as cp
import numpy as np
import pytest

from floatsom.topology.mst_topology import MSTTopology, calculate_mst_cpu
from floatsom.topology.rng_topology import calculate_rng_cpu, calculate_rng_gpu
from floatsom.topology.utils import DisjointSetUnion


def _reference_mst(distances):
    """Kruskal on a sorted list of (weight, u, v) tuples: the definition of the edge order."""
    n = len(distances)
    dsu = DisjointSetUnion(n)
    edges = sorted((distances[i, j], i, j) for i in range(n) for j in range(i + 1, n))
    return [(u, v) for _, u, v in edges if dsu.union(u, v)]


def _distances(kind, n=24, dtype=np.float32):
    rng = np.random.default_rng(n)
    points = rng.normal(size=(n, 3))
    distances = ((points[:, None] - points[None]) ** 2).sum(axis=2).astype(dtype)
    changed = rng.random((n, n)) < 0.2
    if kind == "ties":
        distances = np.round(distances)
    elif kind == "all_equal":
        distances = np.ones_like(distances)
    elif kind == "asymmetric":
        distances = distances * rng.uniform(0.7, 1.3, (n, n)).astype(dtype)
    elif kind == "infinite":
        distances[changed] = np.inf
    elif kind == "nan":
        distances[changed] = np.nan
    elif kind == "nan_and_ties":
        distances = np.round(distances)
        distances[changed] = np.nan
        distances[changed.T] = np.inf
    elif kind == "all_nan":
        distances[:] = np.nan
    np.fill_diagonal(distances, 0)
    return distances


KINDS = ["plain", "ties", "all_equal", "asymmetric", "infinite", "nan", "nan_and_ties", "all_nan"]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 2, 3, 24, 150])
@pytest.mark.parametrize("kind", KINDS)
def test_mst_edges_and_their_order(kind, n, dtype):
    distances = _distances(kind, n, dtype)
    edges = calculate_mst_cpu(distances)
    assert edges == _reference_mst(distances)
    assert all(type(node) is int for edge in edges for node in edge)


@pytest.mark.parametrize("block_chunk_size", [1, 7, None])
@pytest.mark.parametrize("kind", KINDS)
def test_rng_gpu_edges_and_their_order(kind, block_chunk_size):
    distances = _distances(kind)
    edges = calculate_rng_gpu(cp.asarray(distances), block_chunk_size=block_chunk_size)
    assert edges == calculate_rng_cpu(distances)


def test_rng_gpu_ignores_the_two_nodes_of_an_edge():
    """d(1, 0) is smaller than d(0, 1), thus node 0 or node 1 can block its own edge."""
    distances = np.asarray([[0, 5, 9], [1, 0, 9], [9, 9, 0]], dtype=np.float32)
    assert (0, 1) in calculate_rng_gpu(cp.asarray(distances), ensure_connected=False)


def test_rng_gpu_ignores_both_nodes_with_a_negative_tolerance():
    """Without the exclusion, each of the two nodes blocks the edge."""
    distances = cp.asarray([[0, 2], [2, 0]], dtype=cp.float32)
    assert calculate_rng_gpu(distances, ensure_connected=False, tolerance=-0.5) == [(0, 1)]


@pytest.mark.parametrize("edges", [[], [(0, 1)], [(3, 1), (1, 0), (2, 3), (1, 3)]])
def test_graph_distances_follow_the_edges_in_both_directions(edges):
    topology = MSTTopology(num_nodes=5, input_dim=2, seed=0)
    topology.mst_edges = edges
    topology._precompute_graph_distances()
    expected = np.full((5, 5), np.inf, dtype=np.float32)
    np.fill_diagonal(expected, 0)
    for u, v in edges:
        expected[u, v] = expected[v, u] = 1
    for k in range(5):
        expected = np.minimum(expected, expected[:, [k]] + expected[[k]])
    np.testing.assert_array_equal(cp.asnumpy(topology.graph_distances), expected)
