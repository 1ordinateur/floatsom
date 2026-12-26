"""The cosine search without the distance matrix gives the BMUs of the search with this matrix.

``find_bmus`` makes no matrix for the cosine metric with more nodes than ``node_chunk_size``, when the caller does not
need the distances. With ``return_distances=True`` it makes the matrix: this search is the reference.
The tests with ``search`` run the real code two times: on a GPU, and on the CPU with a model of ``cupyx.jit``.
"""

import importlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import floatsom.processing

from ..conftest import GPU_AVAILABLE, RAY_AVAILABLE

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")  # NumPy: overflow and NaN
requires_gpu = pytest.mark.skipif(not GPU_AVAILABLE, reason="Requires a GPU")


class _StreamModel:
    """A stream on the CPU: a kernel does not run at its launch. It runs before the next use of CuPy, or in a wait."""

    def __init__(self):
        self.kernels = []

    def __enter__(self):
        return self

    def __exit__(self, *error):
        """The end of the ``with`` statement does not wait, as in CuPy."""

    def synchronize(self):
        while self.kernels:
            self.kernels.pop(0)()


class _JitModel(ModuleType):
    """``cupyx.jit`` on the CPU: each GPU thread is one Python thread."""

    def __init__(self, pool, stream):
        super().__init__("cupyx.jit")
        self.pool, self.stream, self.block = pool, stream, threading.local()
        self.blockIdx, self.blockDim, self.threadIdx = threading.local(), threading.local(), threading.local()

    def rawkernel(self, *, device=False):
        return lambda function: function if device else _KernelModel(self, function)

    def shared_memory(self, dtype, size):
        """The threads of one block get the same array. Its first values are not zero, as on a GPU."""
        self.block.calls += 1
        return self.block.arrays.setdefault(self.block.calls, np.full(size, 77, dtype))

    def syncthreads(self):
        self.block.barrier.wait()


class _KernelModel:
    def __init__(self, jit, function):
        self.jit, self.function = jit, function

    def __getitem__(self, launch):
        grid, block = ((*size, 1)[:2] if isinstance(size, tuple) else (size, 1) for size in launch)

        def run(arguments):
            for block_index in np.ndindex(int(grid[0]), int(grid[1])):
                self._run_block(block_index, (int(block[0]), int(block[1])), arguments)
        return lambda *arguments: self.jit.stream.kernels.append(lambda: run(arguments))

    def _run_block(self, block_index, size, arguments):
        jit, arrays, barrier = self.jit, {}, threading.Barrier(size[0] * size[1])

        def thread(thread_index):
            jit.block.arrays, jit.block.barrier, jit.block.calls = arrays, barrier, 0
            for name, value in (("blockIdx", block_index), ("blockDim", size), ("threadIdx", thread_index)):
                getattr(jit, name).x, getattr(jit, name).y = value
            try:
                self.function(*arguments)
            except BaseException:
                barrier.abort()
                raise
        list(jit.pool.map(thread, np.ndindex(*size)))


@pytest.fixture(params=["cpu_model", pytest.param("gpu", marks=requires_gpu)])
def search(request, monkeypatch):
    """Give the module ``utils`` with CuPy, or with NumPy and the model of ``cupyx.jit``."""
    if request.param == "gpu":
        import cupy

        def busy_stream():
            stream = cupy.cuda.Stream(non_blocking=True)
            stream.launch_host_func(lambda _: time.sleep(0.5), None)
            return stream
        yield SimpleNamespace(utils=importlib.import_module("floatsom.processing.utils"), asarray=cupy.asarray,
                              busy_stream=busy_stream, overwrite=lambda array, values: array.set(values))
        return
    with ThreadPoolExecutor(256) as pool:
        cupy, cupyx, stream = ModuleType("cupy"), ModuleType("cupyx"), _StreamModel()

        def numpy_function(name):
            stream.synchronize()
            return getattr(np, name)
        cupy.__getattr__ = numpy_function
        cupy.fuse = lambda function: function
        cupy.cuda = SimpleNamespace(get_current_stream=lambda: stream)
        cupyx.jit = _JitModel(pool, stream)
        monkeypatch.setitem(sys.modules, "cupy", cupy)
        monkeypatch.setitem(sys.modules, "cupyx", cupyx)
        for name in ("jit_kernels", "utils"):  # monkeypatch puts the original modules back after the test.
            monkeypatch.setattr(floatsom.processing, name, None, raising=False)
            monkeypatch.setitem(sys.modules, f"floatsom.processing.{name}", None)
            del sys.modules[f"floatsom.processing.{name}"]
        yield SimpleNamespace(utils=importlib.import_module("floatsom.processing.utils"), asarray=np.array,
                              busy_stream=lambda: stream, overwrite=lambda array, values: np.copyto(array, values))


def _host(array):
    return array.get() if hasattr(array, "get") else np.asarray(array)


def _bmus(search, rows, weights, **options):
    """Return the BMUs of the search without the distances, and of the search with the distances."""
    options = {"metric": "cosine", "node_chunk_size": 20} | options
    rows, weights = search.asarray(rows), search.asarray(weights)
    bmus = search.utils.find_bmus(rows, weights, **options)
    reference, _ = search.utils.find_bmus(rows, weights, return_distances=True, **options)
    assert bmus.dtype == reference.dtype == np.int32
    return _host(bmus), _host(reference)


def _values(rows, features, seed=0):
    """Return pixel values: they are not negative, and many are zero."""
    return np.maximum(np.random.default_rng(seed).normal(size=(rows, features)), 0).astype(np.float32)


def _special_rows(weights):
    """Return ties with the nodes, and rows with zero, NaN, infinite, very large, very small and subnormal values."""
    special = (0.0, -0.0, np.nan, np.inf, -np.inf, 3e38, -3e38, 1e20, 5e-9, 1e-30, 1e-40, -1e-40, 1e-45)
    rows = [np.full(weights.shape[1], value) for value in special]
    for value in special:
        rows += [weights[0].copy(), weights[0].copy()]
        rows[-2][0] = rows[-1][-1] = value
    return np.concatenate([rows, weights, 2 * weights, -weights]).astype(np.float32)


def _weights(case, nodes, chunk, features):
    """Return SOM weights. Nodes 1 and ``chunk + 1`` are in the first and in the second node chunk."""
    weights = _values(nodes, features, seed=1)
    weights[[chunk - 1, chunk, chunk + 3]] = weights[3]  # ties in one chunk and between two chunks
    weights[chunk + 5] = 2 * weights[4]
    if case == "special":
        for node, value in enumerate((0.0, np.nan, 1e30, 1e-30, 1e-40, 1e-45)):
            weights[[6 + node, chunk + 6 + node]] = value
    elif case == "equal":
        weights[:] = weights[3]
    elif case != "ties":  # An infinite value gives NaN distances.
        weights[{"infinite_first": [1], "infinite_second": [chunk + 1], "infinite_both": [1, chunk + 1]}[case], 0] = np.inf
    return weights


def test_known_bmus(search):
    weights = np.array([[0, 1], [1, 0], [2, 0], [np.inf, 0], [1, 1], [-1, 0], [0, -1]], dtype=np.float32)
    expected = {
        (3, 0): 1,  # The distance to nodes 1 and 2 is 0: the first node wins.
        (0, 2): 0,
        (2, 0): 1,  # Node 3 gives NaN: the search ignores its chunk (nodes 2 and 3).
        (1, 1): 4,
        (-1, 0): 5,
        (0, -5): 6,  # The last chunk has one node.
        (0, 0): 0,  # The distance to each node is 1.
        (np.nan, 0): 0,
    }
    for bmus in _bmus(search, np.array(list(expected), dtype=np.float32), weights, node_chunk_size=2):
        assert bmus.tolist() == list(expected.values())


def test_known_distances_with_limits(search):
    """The norms of the caller give values below 0 and above 2, so that the limits of the distance have an effect."""
    rows = np.array([[3, 4], [np.nan, 0]], dtype=np.float32)
    weights = np.array([[3, 4], [4, -3], [-3, -4], [3, 4], [-3, -4], [3, 4]], dtype=np.float32)
    norms = np.array([5, 5, 5, 2.5, 2.5, 10], dtype=np.float32)  # Nodes 3 and 4 give -1 and 3 without the limits.
    distances = search.utils.calculate_distances(
        search.asarray(rows), search.asarray(weights), "cosine", weight_norms=search.asarray(norms))
    search.utils.cp.cuda.get_current_stream().synchronize()
    assert _host(distances).tolist() == [[0, 1, 2, 0, 2, 0.5], [1] * 6]

    # The first node wins between equal distances: (nodes, position of the BMU, options)
    for nodes, bmu, chunk in (([1, 0, 3], 1, 1), ([1, 0, 3], 1, 2), ([4, 2], 0, 1), ([4, 2, 4], 0, 2)):
        for bmus in _bmus(search, rows, weights[nodes], weight_norms=search.asarray(norms[nodes]), node_chunk_size=chunk):
            assert bmus.tolist() == [bmu, 0]


def test_the_rows_can_change_after_the_search(search):
    """The Ray workers use the memory of the rows again after ``find_bmus``, thus the search must not read them later."""
    rows, weights = _values(20, 3), _values(41, 3, seed=1)
    _, expected = _bmus(search, rows, weights)  # This call also compiles the kernels.
    batch, weights = search.asarray(rows), search.asarray(weights)
    stream = search.busy_stream()
    with stream:
        bmus = search.utils.find_bmus(batch, weights, metric="cosine", node_chunk_size=20)
    search.overwrite(batch, rows[::-1].copy())
    stream.synchronize()
    np.testing.assert_array_equal(_host(bmus), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # The Ray workers have float64 weights.
@pytest.mark.parametrize("case", ["ties", "special", "equal", "infinite_first", "infinite_second", "infinite_both"])
def test_equal_bmus_for_special_values(search, case, dtype):
    weights = _weights(case, nodes=41, chunk=20, features=3)  # The last chunk has one node.
    rows = np.concatenate([_values(20, 3), _special_rows(weights)[::3]])
    bmus, reference = _bmus(search, rows, weights.astype(dtype))
    np.testing.assert_array_equal(bmus, reference)
    assert (case == "equal") == (len(np.unique(reference)) == 1)


@requires_gpu
@pytest.mark.parametrize("nodes", [901, 1024, 2048])
@pytest.mark.parametrize("features", [1, 8, 40])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", ["ties", "special", "infinite_first", "infinite_both"])
def test_equal_bmus_for_large_maps(case, dtype, features, nodes):
    import cupy

    gpu = SimpleNamespace(utils=importlib.import_module("floatsom.processing.utils"), asarray=cupy.asarray)
    chunk = 880 if nodes == 901 else 900
    weights = _weights(case, nodes, chunk, features)
    rows = np.random.default_rng(0).permutation(np.concatenate([_values(20_000, features), _special_rows(weights)]))
    bmus, reference = _bmus(gpu, rows, weights.astype(dtype), node_chunk_size=chunk)
    np.testing.assert_array_equal(bmus, reference)


@pytest.mark.parametrize("rows", [0, 1, 16, 17])  # One block of the kernel has 16 rows.
def test_equal_bmus_for_few_rows(search, rows):
    bmus, reference = _bmus(search, _values(rows, 4), _values(45, 4, seed=1))
    np.testing.assert_array_equal(bmus, reference)


def test_the_options_of_the_cosine_metric_have_an_effect(search):
    rows, weights = _values(20, 3), _values(41, 3, seed=1)
    default, _ = _bmus(search, rows, weights)
    norms = search.asarray(np.linspace(1, 9, 41, dtype=np.float32))
    for options in ({"epsilon": 10.0}, {"weight_norms": norms}, {"epsilon": 5.0, "weight_norms": norms}):
        bmus, reference = _bmus(search, rows, weights, **options)
        np.testing.assert_array_equal(bmus, reference)
        assert (bmus != default).any()


@pytest.mark.parametrize("options, matrices", [
    ({}, []),
    ({"chunk_size": 7}, []),
    ({"return_distances": True}, [20, 20, 1]),
    ({"node_chunk_size": 41}, [41]),  # A NaN distance has a different effect when there is one chunk.
    ({"metric": "euclidean"}, [20, 20, 1]),
])
def test_only_the_cosine_search_of_large_maps_has_no_distance_matrix(search, monkeypatch, options, matrices):
    calculate_distances, nodes = search.utils.calculate_distances, []

    def record(batch, weights, *args, **kwargs):
        nodes.append(len(weights))
        return calculate_distances(batch, weights, *args, **kwargs)

    monkeypatch.setattr(search.utils, "calculate_distances", record)
    options = {"metric": "cosine", "node_chunk_size": 20} | options
    search.utils.find_bmus(search.asarray(_values(10, 3)), search.asarray(_values(41, 3, seed=1)), **options)
    assert nodes == matrices


@requires_gpu
def test_gpu_peak_does_not_include_the_distance_matrix():
    import cupy as cp

    from floatsom.processing.utils import find_bmus

    class Peak(cp.cuda.MemoryHook):
        name, used, peak = "Peak", 0, 0

        def malloc_postprocess(self, **kwargs):
            self.used += kwargs["mem_size"]
            self.peak = max(self.peak, self.used)

        def free_postprocess(self, **kwargs):
            self.used -= kwargs["mem_size"]

    rows, weights = cp.asarray(_values(50_000, 8)), cp.asarray(_values(1024, 8, seed=1))
    with Peak() as hook:
        find_bmus(rows, weights, metric="cosine")
    assert hook.peak < 10 * rows.nbytes  # The matrix has 50,000 x 900 values: 112 times the rows.


# --- The callers: 961 nodes, so that each search has two node chunks ---------

if GPU_AVAILABLE:
    import cupy as cp

    from floatsom import FloatSOMParams, create_floatsom
    from floatsom.floatsom_params import ProcessingConfig, SamplingConfig, TopologyConfig
    from floatsom.processing import batch_processor
    from floatsom.processing.utils import find_bmus

if GPU_AVAILABLE and RAY_AVAILABLE:
    from .test_ray_inference_metric import one_chunk_worker
    from .test_ray_selected_index_processing import _make_batch_worker


def _som():
    rows = _values(3000, 5)
    som = create_floatsom(FloatSOMParams(
        input_dim=5, total_iterations=6, seed=1, sampling_config=SamplingConfig(method="full"),
        processing_config=ProcessingConfig(
            chunk_size=700, method="batch", distance_metric="cosine",
            distance_metric_params={"epsilon": 1e-8}),
        topology_config=TopologyConfig(topology_type="hexagonal", grid_size=31)), data=rows)
    som.train(rows)
    return som, rows


@requires_gpu
def test_training_gives_bit_identical_weights(monkeypatch):
    weights, calls = _host(_som()[0].weights), []

    def with_distances(*args, **kwargs):
        calls.append(len(args[1]))
        return find_bmus(*args, **kwargs | {"return_distances": True})[0]

    monkeypatch.setattr(batch_processor, "find_bmus", with_distances)
    np.testing.assert_array_equal(weights, _host(_som()[0].weights))
    assert calls and set(calls) == {961}


@requires_gpu
def test_each_inference_gives_the_bmus_of_map_vectors():
    som, rows = _som()
    expected = _host(som.map_vectors(rows)[0])
    assert len(np.unique(expected)) > 100
    np.testing.assert_array_equal(som.predict(rows), expected)
    np.testing.assert_array_equal(som.infer(rows, chunk_size=1000), expected)
    np.testing.assert_array_equal(som.infer(rows, chunk_size=1000, use_cuda_streams=False), expected)
    np.testing.assert_array_equal(_host(som.infer(cp.asarray(rows), chunk_size=1000)), expected)


@pytest.mark.skipif(not (GPU_AVAILABLE and RAY_AVAILABLE), reason="Requires CUDA and Ray")
def test_the_ray_inference_worker_gives_the_same_bmus(tmp_path):
    rows, weights = _values(3000, 5), _values(961, 5, seed=1)
    path = tmp_path / "labels.npy"
    np.save(path, np.full(len(rows), -1, dtype=np.int32))
    worker = one_chunk_worker()
    worker.loader_chunk_size = worker.data_end_idx = worker.last_chunk_info["local_size"] = len(rows)
    worker.load_chunk = lambda index: cp.asarray(rows)
    worker.assign_bmus_to_output(weights=weights, output_path=str(path), metric="cosine")
    expected, _ = find_bmus(cp.asarray(rows), cp.asarray(weights), metric="cosine", return_distances=True)
    np.testing.assert_array_equal(np.load(path), _host(expected))


def _updates_with_the_async_loader(chunks, *, wait):
    """Return the sums of the Ray batch worker. Its compute stream is late, or each chunk waits for this stream."""
    worker = _make_batch_worker()
    worker.gpu_weights = cp.asarray(_values(961, 5, seed=1))
    worker.influence_matrix = cp.eye(961, dtype=cp.float32)
    worker.chunk_size = len(chunks[0])
    worker.multi_buffering_enabled, worker.multi_buffering_num_buffers, worker.async_mode = True, 3, True
    worker.compute_stream = cp.cuda.Stream(non_blocking=True)
    worker.get_num_chunks = lambda: len(chunks)

    def get_chunk(index):
        if wait:
            worker.compute_stream.synchronize()
        else:
            worker.compute_stream.launch_host_func(lambda _: time.sleep(0.1), None)
        return chunks[index]

    worker.async_loader = SimpleNamespace(
        request_priority_chunks=lambda indices: None, get_chunk_when_ready=get_chunk, mark_chunk_done=lambda index: None)
    params = SimpleNamespace(
        current_learning_rate=0.5,
        processing_config=ProcessingConfig(chunk_size=len(chunks[0]), distance_metric="cosine"))
    updates, influence, samples = worker._process_all_chunks(params, None)
    assert samples == sum(map(len, chunks))
    return _host(updates), _host(influence)


@pytest.mark.skipif(not (GPU_AVAILABLE and RAY_AVAILABLE), reason="Requires CUDA and Ray")
def test_the_ray_batch_worker_uses_the_rows_of_each_chunk():
    """The pool gives the memory of a chunk to a later chunk: the worker must not read the first chunk after that."""
    chunks = [_values(5000, 5, seed=seed) for seed in range(9)]
    expected = _updates_with_the_async_loader(chunks, wait=True)
    for result, value in zip(_updates_with_the_async_loader(chunks, wait=False), expected):
        np.testing.assert_array_equal(result, value)
