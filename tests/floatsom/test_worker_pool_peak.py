"""GPU memory of one worker iteration: one matrix with the influence values, and equal results."""

from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("ray")

from floatsom.processing.ray_ops.workers import ray_batch_worker as module
from floatsom.processing.utils import compute_weight_updates, find_bmus

from ..conftest import GPU_AVAILABLE

pytestmark = pytest.mark.skipif(not GPU_AVAILABLE, reason="Requires a GPU")

ROWS, FEATURES, CHUNKS = 16_384, 8, 9
PARAMS = SimpleNamespace(
    current_learning_rate=0.1, weight_update_frequency=10,
    processing_config=SimpleNamespace(
        distance_metric="cosine", distance_metric_params={}, use_sparse_influence=False, normalization=None))


def _worker(nodes, buffered, chunk_size=ROWS, rows=CHUNKS * ROWS):
    """Return a worker with its rows in host memory. The fake loader makes no other array on the GPU."""
    actor = module.RayBatchWorker
    worker = object.__new__(getattr(getattr(actor, "__ray_metadata__", None), "modified_class", actor))
    data = np.abs(np.random.default_rng(0).normal(size=(rows, FEATURES))).astype(np.float32) + 0.01
    buffer = cp.zeros((ROWS, FEATURES), dtype=cp.float32)

    def load(index):
        chunk = data[index * ROWS:(index + 1) * ROWS]
        buffer[:len(chunk)] = cp.asarray(chunk)
        cp.cuda.get_current_stream().synchronize()
        return buffer[:len(chunk)]

    def load_multi_buffered(index, prefetch_indices):
        # The production loader also waits for the kernels that read the last rows of the buffer.
        worker.compute_stream.synchronize()
        return load(index), {}

    worker.worker_id, worker.chunk_size, worker.data = 0, chunk_size, data
    worker.multi_buffering_enabled, worker.multi_buffering_num_buffers = buffered, 1
    worker.compute_stream = cp.cuda.Stream(non_blocking=True)
    worker.gpu_weights = cp.asarray(data[:nodes].copy())
    worker.influence_matrix = cp.asarray(np.random.default_rng(1).random((nodes, nodes), dtype=np.float32))
    worker.get_num_chunks = lambda: -(-rows // ROWS)
    worker.load_chunk = load
    worker.load_chunk_multi_buffered = load_multi_buffered
    worker._using_async_loader = lambda: False
    return worker


@pytest.mark.parametrize("buffered", [False, True], ids=["one-buffer", "multi-buffer"])
@pytest.mark.parametrize("nodes, live_rows", [(900, 0), (1200, 0), (1200, 4 * ROWS)])
def test_the_pool_has_one_influence_matrix(monkeypatch, nodes, live_rows, buffered):
    # Small live arrays can split a free matrix block. Then the next chunk of rows needs a second block.
    # Their number depends on the CuPy version, so one case adds a live array for each chunk.
    worker, pool, totals, live = _worker(nodes, buffered), cp.get_default_memory_pool(), [], []

    def recorded(**arguments):
        result = compute_weight_updates(**arguments)
        live.append(cp.zeros(live_rows, dtype=cp.int32))
        totals.append(pool.total_bytes())
        return result

    monkeypatch.setattr(module, "compute_weight_updates", recorded)
    pool.free_all_blocks()
    start = pool.total_bytes()

    worker._process_all_chunks(PARAMS, {})

    assert len(totals) == CHUNKS
    assert max(totals) - start <= ROWS * nodes * 4 + 4 * 1024**2


@pytest.mark.parametrize("buffered", [False, True], ids=["one-buffer", "multi-buffer"])
@pytest.mark.parametrize("nodes", [900, 1200])
@pytest.mark.parametrize("chunk_size, order", [
    pytest.param(ROWS, [0, 1, 2], id="short-chunk-last"),
    pytest.param(ROWS, [2, 0, 1], id="short-chunk-first"),
    pytest.param(5_000, [0, 1, 2], id="small-update-chunks"),
])
def test_the_updates_are_equal_to_separate_chunks(nodes, buffered, chunk_size, order):
    worker = _worker(nodes, buffered, chunk_size, rows=2 * ROWS + 700)
    updates, influence = cp.zeros_like(worker.gpu_weights), cp.zeros(nodes)
    for index in order:
        rows = cp.asarray(worker.data[index * ROWS:(index + 1) * ROWS])
        one_update, one_influence = compute_weight_updates(
            batch=rows, bmus=find_bmus(rows, worker.gpu_weights, metric="cosine"), weights=worker.gpu_weights,
            influence_matrix=worker.influence_matrix, learning_rate=0.1, chunk_size=chunk_size)
        updates += one_update
        influence += one_influence

    result = worker._process_all_chunks(PARAMS, {}, chunk_indices=np.array(order))

    np.testing.assert_array_equal(cp.asnumpy(result[0]), cp.asnumpy(updates))
    np.testing.assert_array_equal(cp.asnumpy(result[1]), cp.asnumpy(influence))
    assert result[2] == len(worker.data)
