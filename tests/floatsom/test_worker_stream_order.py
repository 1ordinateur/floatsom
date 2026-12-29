"""Order of the CUDA streams in the Ray batch worker: the worker waits for the default stream before other streams use its data.

The test needs no GPU. A NumPy stand-in for CuPy records each write that the default stream did not complete yet.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")
pytest.importorskip("ray")

from floatsom.processing.ray_ops.workers import ray_batch_worker as batch_module
from floatsom.processing.ray_ops.workers import ray_pipeline_base_worker as base_module

NODES, FEATURES, ROWS, CHUNKS = 3, 2, 4, 5


class _Cuda:
    """NumPy with the streams of CuPy. ``pending`` has the writes of the default stream that no wait completed."""

    float32, int64, linalg = np.float32, np.int64, np.linalg

    def __init__(self):
        cuda = self
        self.pending = []

        class Stream:
            def __init__(self, non_blocking=False):
                del non_blocking

            def __enter__(self):
                self.outer, cuda.stream = cuda.stream, self

            def __exit__(self, *_error):
                cuda.stream = self.outer

            def synchronize(self):
                if self is cuda.default:
                    cuda.pending.clear()

            def wait_event(self, _event):
                pass

        class Device:
            def __init__(self, _device_id=0):
                pass

            def use(self):
                pass

            def __enter__(self):
                pass

            def __exit__(self, *_error):
                pass

        self.default = self.stream = Stream()
        self.cuda = SimpleNamespace(
            Device=Device, Stream=Stream, get_current_stream=lambda: self.stream,
            runtime=SimpleNamespace(getDeviceProperties=lambda _device_id: {"name": b"stand-in"}),
            Event=lambda: SimpleNamespace(record=lambda _stream: None, synchronize=lambda: None))

    def _write(self, name, array):
        if self.stream is self.default:
            self.pending.append(name)
        return array

    def asarray(self, array, dtype=None):
        return self._write("upload", np.array(array, dtype=dtype))

    def zeros(self, shape, dtype=np.float64):
        return self._write("zeros", np.zeros(shape, dtype=dtype))

    def zeros_like(self, array):
        return self._write("zeros", np.zeros_like(array))

    def array(self, values, dtype=None):
        del dtype
        return [SimpleNamespace(get=lambda: values[0])]

    def get_default_memory_pool(self):
        return SimpleNamespace(free_all_blocks=lambda: None)


@pytest.mark.parametrize("buffers", [2, 3])
@pytest.mark.parametrize("timing_interval", [0, 1, 2, 3])
def test_no_stream_uses_data_before_the_default_stream_completes(monkeypatch, buffers, timing_interval):
    cuda, uses = _Cuda(), []
    monkeypatch.setattr(batch_module, "cp", cuda)
    monkeypatch.setattr(base_module, "cp", cuda)
    monkeypatch.setattr(base_module, "ray", SimpleNamespace())  # The worker asks Ray for its place. That starts a cluster.
    monkeypatch.setattr(batch_module, "collective", SimpleNamespace(allreduce=lambda *_args, **_options: None))

    def use(name):
        uses.append((iteration, name, list(cuda.pending)))

    def load(_index, _buffer, **_options):
        use("load")
        return {"local_size": ROWS}

    def find_bmus(batch, _weights, **_options):
        use("search")
        return np.zeros(len(batch), dtype=np.int32)

    def compute_weight_updates(*, weights, **_options):
        use("update")
        return np.ones_like(weights), np.ones(NODES)

    monkeypatch.setattr(batch_module, "find_bmus", find_bmus)
    monkeypatch.setattr(batch_module, "compute_weight_updates", compute_weight_updates)

    actor = batch_module.RayBatchWorker
    worker = getattr(getattr(actor, "__ray_metadata__", None), "modified_class", actor)(0, 1, {}, chunk_size=ROWS)
    worker.data_loader = SimpleNamespace(
        transfer_to_gpu_buffer=load, ensure_pinned_buffers=lambda _count: None, set_prefetch_buffer_size=lambda _size: None,
        prefetch_buffer_size=6, mark_chunk_consumed=lambda _index: None)
    worker.get_num_chunks = lambda: CHUNKS
    worker.collective_barriers_enabled = lambda: False
    worker._start_worker_profile = lambda *_args, **_options: None
    worker._apply_nccl_reduction = lambda *_args: None
    worker._finalize_weight_updates = lambda updates, *_args: updates
    topology = SimpleNamespace(get_precomputed_influence_matrix=lambda *_args: np.ones((NODES, NODES), dtype=np.float32))
    params = SimpleNamespace(
        current_radius=1.0, current_learning_rate=0.1, weight_update_frequency=2, delta_weights=None,
        processing_config=SimpleNamespace(enable_multi_buffering=buffers, distance_metric="euclidean", distance_metric_params={}))

    for iteration in range(4):
        worker.process_batch_iteration(
            np.ones((NODES, FEATURES), dtype=np.float32) if iteration == 0 else None, topology if iteration == 0 else None,
            params, "none", is_first_iteration=iteration == 0,
            collect_timing=timing_interval > 0 and iteration % timing_interval == 0)

    assert [sum(use[:2] == (iteration, name) for use in uses) for iteration in range(4) for name in ("load", "search", "update")] == [CHUNKS] * 12
    assert [use for use in uses if use[2]] == []
