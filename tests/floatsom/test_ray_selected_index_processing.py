"""Regression tests for selected-index handling in the Ray batch worker."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cupy")
pytest.importorskip("ray")

import cupy as cp

from floatsom.processing.ray_ops.workers import ray_batch_worker as batch_module
from floatsom.processing.ray_ops.workers import ray_pipeline_base_worker as worker_module


def _resolve_worker_impl_class(ray_worker_cls):
    """Return undecorated worker class when Ray wraps it as an actor class."""
    cls = ray_worker_cls
    ray_meta = getattr(cls, "__ray_metadata__", None)
    modified_class = getattr(ray_meta, "modified_class", None)
    if isinstance(modified_class, type):
        return modified_class

    for attr in ("__ray_actor_class__", "_modified_class", "_ray_actor_class"):
        candidate = getattr(cls, attr, None)
        if isinstance(candidate, type):
            return candidate

    if isinstance(cls, type):
        return cls

    raise TypeError("Unable to resolve underlying worker implementation class")


def _make_batch_worker(worker_id: int = 0):
    worker_cls = _resolve_worker_impl_class(batch_module.RayBatchWorker)
    worker = object.__new__(worker_cls)
    worker.worker_id = int(worker_id)
    worker.assigned_gpu = 0
    worker.device = nullcontext()
    worker.num_gpus = 2
    worker.loader_chunk_size = 4
    worker.chunk_size = 4
    worker.data_start_idx = 0
    worker.data_end_idx = 8
    worker.data_loader = None
    worker.n_samples = 8
    worker.gpu_weights = cp.zeros((3, 2), dtype=cp.float32)
    worker.influence_matrix = cp.ones((3,), dtype=cp.float32)
    worker.delta_weights = cp.zeros_like(worker.gpu_weights)
    worker.weights_shape = worker.gpu_weights.shape
    worker.multi_buffering_enabled = False
    worker.async_mode = False
    worker.async_loader = None
    worker._async_loader_context = None
    worker._current_async_order = None
    worker._async_loader_sampling_fraction_override = None
    worker._async_loader_target_rows_override = None
    worker.sampling_fraction = 0.5
    worker.iteration_count = 0
    worker._cached_topology_data = None
    worker._start_worker_profile = lambda *_args, **_kwargs: None
    worker.collective_barriers_enabled = lambda: False
    worker.reset_for_iteration = lambda: None
    return worker


def test_batch_selected_rows_only_feed_bmu_updates_and_count_matches(monkeypatch):
    worker = _make_batch_worker()

    chunk_payloads = {
        (0, 4): cp.asarray(np.arange(12, dtype=np.float32).reshape(4, 3)),
        (4, 8): cp.asarray(np.arange(12, 24, dtype=np.float32).reshape(4, 3)),
    }
    worker.load_selective = lambda start, end: chunk_payloads[(int(start), int(end))]

    seen_batch_rows = []

    def fake_find_bmus(batch, *_args, **_kwargs):
        seen_batch_rows.append(int(batch.shape[0]))
        return cp.zeros(int(batch.shape[0]), dtype=cp.int32)

    def fake_compute_weight_updates(
        *,
        batch,
        bmus,
        weights,
        influence_matrix,
        learning_rate,
        apply_lr_in_update,
        chunk_size,
        verbose,
    ):
        del influence_matrix, learning_rate, apply_lr_in_update, chunk_size, verbose
        assert int(batch.shape[0]) == int(bmus.shape[0])
        rows = float(batch.shape[0])
        return (
            cp.full_like(weights, rows),
            cp.full((weights.shape[0],), rows, dtype=weights.dtype),
        )

    monkeypatch.setattr(batch_module, "find_bmus", fake_find_bmus)
    monkeypatch.setattr(batch_module, "compute_weight_updates", fake_compute_weight_updates)

    params = SimpleNamespace(
        current_learning_rate=0.1,
        processing_config=SimpleNamespace(distance_metric="euclidean", distance_metric_params={}),
    )
    selected_indices = np.array([1, 3, 4, 7], dtype=np.int64)

    updates, influence, samples_processed = worker._process_selected_indices(
        selected_indices,
        params,
        topology_data=SimpleNamespace(),
    )

    assert seen_batch_rows == [2, 2]
    assert samples_processed == 4
    np.testing.assert_allclose(cp.asnumpy(updates), np.full((3, 2), 4.0, dtype=np.float32))
    np.testing.assert_allclose(cp.asnumpy(influence), np.full((3,), 4.0, dtype=np.float32))


def test_batch_selected_mode_uses_selected_denominator_and_async_overrides(monkeypatch):
    worker = _make_batch_worker()
    # One worker: the sample-count allreduce keeps the local selected count.
    monkeypatch.setattr(batch_module.collective, "allreduce", lambda tensor, **_kwargs: tensor)
    worker.async_mode = True
    worker._async_loader_context = {"num_chunks": 5}
    worker.async_loader = SimpleNamespace(sampling_fraction=0.25, target_rows=2)

    restart = {}

    def fake_ensure_async_loader_order(order, force_restart=False):
        restart["order"] = np.asarray(order, dtype=np.int32)
        restart["force_restart"] = bool(force_restart)
        worker.async_loader.sampling_fraction = 1.0
        worker.async_loader.target_rows = None

    worker._ensure_async_loader_order = fake_ensure_async_loader_order

    worker._process_selected_indices = lambda _sel, _params, _topo: (
        cp.zeros_like(worker.gpu_weights),
        cp.zeros((worker.gpu_weights.shape[0],), dtype=worker.gpu_weights.dtype),
        3,
    )
    worker._apply_nccl_reduction = lambda _updates, _influence: None

    captured = {}

    def fake_finalize(_updates, _influence, _params, total_samples):
        captured["total_samples"] = int(total_samples)
        return cp.zeros_like(worker.gpu_weights)

    worker._finalize_weight_updates = fake_finalize

    class _Topology:
        @staticmethod
        def get_precomputed_influence_matrix(_radius, _kernel):
            return np.ones((3, 3), dtype=np.float32)

    params = SimpleNamespace(
        current_radius=1.0,
        current_learning_rate=0.1,
        current_momentum=0.0,
        delta_weights=None,
        total_samples=100,
        processing_config=SimpleNamespace(
            normalization="none",
            norm_alpha=1.0,
            norm_clamp_factor=1.0,
            norm_percentile=95.0,
            norm_max_update_threshold=None,
            training_progress=0.0,
            current_epoch=0,
            total_epochs=1,
            virtual_ratio=0.5,
            enable_multi_buffering=0,
        ),
    )
    selected_indices = np.array([10, 11, 12], dtype=np.int64)

    result = worker.process_batch_iteration(
        som_weights=None,
        topology_data=_Topology(),
        params=params,
        collective_group="test-group",
        selected_indices=selected_indices,
        is_first_iteration=False,
    )

    assert result["samples_processed"] == 3
    assert captured["total_samples"] == 3
    assert worker._async_loader_sampling_fraction_override == 1.0
    assert worker._async_loader_target_rows_override == 0
    assert restart["force_restart"] is True
    np.testing.assert_array_equal(restart["order"], np.arange(5, dtype=np.int32))


def test_batch_worker_subsample_loaded_chunk_uses_local_random_fraction():
    worker = _make_batch_worker()
    worker.sampling_method = "random"
    worker.sampling_fraction = 0.5
    worker._current_chunk_iteration = 3

    chunk = cp.asarray(np.arange(24, dtype=np.float32).reshape(8, 3))
    sampled, info = worker._subsample_loaded_chunk(
        chunk,
        {"chunk_index": 2, "local_size": 8, "source": "mmap"},
    )

    assert int(sampled.shape[0]) == 4
    assert info["local_size_before_sampling"] == 8
    assert info["local_size"] == 4
    assert info["source"] == "mmap_shard_random"


def test_batch_worker_multi_buffered_path_applies_local_random_subsampling_after_ready_wait(monkeypatch):
    worker = _make_batch_worker()
    worker.sampling_method = "random"
    worker.sampling_fraction = 0.5
    worker.multi_buffering_enabled = True
    worker.multi_buffering_num_buffers = 2

    class _DummyStream:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def synchronize(self):
            return None

    worker.compute_stream = _DummyStream()
    worker.get_num_chunks = lambda: 1
    worker.load_chunk_multi_buffered = lambda _chunk_idx, prefetch_indices=None: (
        cp.asarray(np.arange(12, dtype=np.float32).reshape(4, 3)),
        {"buffer_id": 0, "local_size": 3, "source": "mmap", "padded": True},
    )
    wait_state = {"ready": False}
    worker._wait_for_buffer_ready = lambda _buffer_id: wait_state.__setitem__("ready", True)
    worker._mark_buffer_done = lambda _buffer_id: None

    def _fake_subsample(chunk_data, chunk_info):
        assert wait_state["ready"] is True
        assert int(chunk_data.shape[0]) == 3
        updated = dict(chunk_info)
        updated["local_size"] = 2
        updated["source"] = "mmap_shard_random"
        return chunk_data[:2], updated

    worker._subsample_loaded_chunk = _fake_subsample

    monkeypatch.setattr(
        batch_module,
        "find_bmus",
        lambda batch, *_args, **_kwargs: cp.zeros(int(batch.shape[0]), dtype=cp.int32),
    )
    monkeypatch.setattr(
        batch_module,
        "compute_weight_updates",
        lambda **kwargs: (
            cp.zeros_like(kwargs["weights"]),
            cp.zeros((kwargs["weights"].shape[0],), dtype=kwargs["weights"].dtype),
        ),
    )

    params = SimpleNamespace(
        weight_update_frequency=1,
        current_learning_rate=0.1,
        processing_config=SimpleNamespace(
            use_sparse_influence=False,
            distance_metric="euclidean",
            distance_metric_params={},
            normalization=None,
        ),
    )

    _, _, samples_processed = worker._process_all_chunks(params, topology_data={})

    assert samples_processed == 2
    assert wait_state["ready"] is True


def test_batch_worker_async_loader_uses_shard_local_random_fraction(monkeypatch):
    worker = _make_batch_worker()
    worker.async_mode = True
    worker.async_loader = None
    worker.sampling_method = "random"
    worker.sampling_fraction = 0.25
    worker._async_loader_sampling_fraction_override = None
    worker._async_loader_target_rows_override = None
    worker.async_loader_config = None
    worker._async_loader_context = {
        "config": SimpleNamespace(get_initial_chunks=lambda _num_chunks: 1),
        "data_ref": object(),
        "start_idx": 0,
        "end_idx": 64,
        "num_chunks": 2,
        "initial_chunks": 1,
    }
    worker.wait_for_initial_chunks = lambda _num_chunks: True

    captured = {}

    class _FakeAsyncLoader:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def start_loading(self, **kwargs):
            captured["start_loading"] = kwargs

    monkeypatch.setattr(worker_module, "AsyncChunkLoader", _FakeAsyncLoader, raising=True)

    worker._start_async_loader_with_order(np.asarray([0, 1], dtype=np.int32))

    assert captured["sampling_fraction"] == pytest.approx(0.25)
    assert captured["target_rows"] is None


def test_batch_worker_async_failure_raises_without_sync_fallback():
    worker = _make_batch_worker()
    worker.async_mode = True
    worker.sampling_method = "random"
    worker.sampling_fraction = 0.5
    worker.async_loader = SimpleNamespace(
        request_priority_chunks=lambda _chunks: None,
        get_chunk_when_ready=lambda _chunk_idx: None,
    )

    with pytest.raises(RuntimeError, match="Async loader failed to provide chunk 0"):
        worker._load_chunk_async_to_gpu(0)


# Two workers with this count together have more rows than an int32 can hold.
LARGE_LOCAL_COUNT = 1_100_000_000


@pytest.mark.parametrize("local_count", [3, LARGE_LOCAL_COUNT])
def test_batch_worker_process_iteration_normalizes_by_allreduced_sample_count(monkeypatch, local_count):
    worker = _make_batch_worker()
    worker.collective_group = "test_group"
    worker._configure_async_loader_for_selected_mode = lambda _selected_mode: None
    worker._ensure_async_loader_started = lambda: None
    worker._process_all_chunks = (
        lambda _params, _topology_data, timings=None: (
            cp.zeros_like(worker.gpu_weights),
            cp.zeros(worker.gpu_weights.shape[0], dtype=worker.gpu_weights.dtype),
            local_count,
        )
    )
    worker._apply_nccl_reduction = lambda _updates, _influence: None
    worker._start_worker_profile = lambda *_args, **_kwargs: None
    worker.reset_for_iteration = lambda: None
    worker.iteration_count = 1

    captured: dict[str, int] = {}

    def _fake_finalize(_updates, _influence, _params, total_samples):
        captured["total_samples"] = int(total_samples)
        return cp.zeros_like(worker.gpu_weights)

    monkeypatch.setattr(
        batch_module.collective,
        "allreduce",
        lambda tensor, **_kwargs: tensor.__setitem__(slice(None), tensor * 2),
    )
    worker._finalize_weight_updates = _fake_finalize

    topology = SimpleNamespace(
        get_precomputed_influence_matrix=lambda *_args, **_kwargs: np.ones((3,), dtype=np.float32)
    )
    params = SimpleNamespace(
        processing_config=SimpleNamespace(use_sparse_influence=False),
        current_radius=1.0,
        current_learning_rate=0.1,
        current_momentum=0.0,
        delta_weights=None,
        total_samples=100,
    )

    result = worker.process_batch_iteration(
        som_weights=None,
        topology_data=topology,
        params=params,
        collective_group="test_group",
        selected_indices=None,
        is_first_iteration=False,
    )

    assert captured["total_samples"] == 2 * local_count
    assert result["samples_processed"] == local_count


def test_batch_worker_whole_chunk_random_routes_to_sampled_chunk_order(monkeypatch):
    worker = _make_batch_worker()
    worker.whole_chunk_random = True
    worker.collective_group = "test_group"
    worker._configure_async_loader_for_selected_mode = lambda _selected_mode: None
    worker._ensure_async_loader_started = lambda: None
    worker._build_whole_chunk_order = lambda _params: np.asarray([3, 1], dtype=np.int32)
    worker._apply_nccl_reduction = lambda _updates, _influence: None
    worker._start_worker_profile = lambda *_args, **_kwargs: None
    worker.reset_for_iteration = lambda: None
    worker.iteration_count = 1

    captured: dict[str, np.ndarray] = {}

    def _fake_process_all_chunks(_params, _topology_data, *, chunk_indices=None, timings=None):
        del timings
        captured["chunk_indices"] = np.asarray(chunk_indices, dtype=np.int32)
        return (
            cp.zeros_like(worker.gpu_weights),
            cp.zeros(worker.gpu_weights.shape[0], dtype=worker.gpu_weights.dtype),
            8,
        )

    worker._process_all_chunks = _fake_process_all_chunks

    monkeypatch.setattr(
        batch_module.collective,
        "allreduce",
        lambda tensor, **_kwargs: tensor,
    )
    worker._finalize_weight_updates = lambda _updates, _influence, _params, _total: cp.zeros_like(worker.gpu_weights)

    topology = SimpleNamespace(
        get_precomputed_influence_matrix=lambda *_args, **_kwargs: np.ones((3,), dtype=np.float32)
    )
    params = SimpleNamespace(
        sampling_config=SimpleNamespace(method="random", whole_chunk_random=True),
        processing_config=SimpleNamespace(use_sparse_influence=False, enable_multi_buffering=0),
        current_radius=1.0,
        current_learning_rate=0.1,
        current_momentum=0.0,
        delta_weights=None,
        total_samples=100,
    )

    result = worker.process_batch_iteration(
        som_weights=None,
        topology_data=topology,
        params=params,
        collective_group="test_group",
        selected_indices=None,
        is_first_iteration=False,
    )

    np.testing.assert_array_equal(captured["chunk_indices"], np.asarray([3, 1], dtype=np.int32))
    assert result["samples_processed"] == 8


def test_batch_worker_build_whole_chunk_order_rounds_up_without_replacement():
    worker = _make_batch_worker()
    worker.whole_chunk_random = True
    worker.loader_chunk_size = 4
    worker.data_start_idx = 0
    worker.data_end_idx = 20
    worker.n_samples = 20
    worker.sampling_fraction = 0.3
    worker.iteration_count = 7
    worker.get_num_chunks = lambda: 5

    params = SimpleNamespace(
        sampling_config=SimpleNamespace(method="random", whole_chunk_random=True, random_seed=13),
    )

    order = worker._build_whole_chunk_order(params)

    expected_rng = np.random.default_rng((int(worker.worker_id) << 48) ^ (7 << 16) ^ 13)
    expected = expected_rng.choice(5, size=2, replace=False).astype(np.int32, copy=False)

    assert order.dtype == np.int32
    assert len(order) == 2
    assert len(np.unique(order)) == 2
    np.testing.assert_array_equal(order, expected)


def test_batch_worker_build_whole_chunk_order_changes_with_iteration_seed():
    worker = _make_batch_worker()
    worker.whole_chunk_random = True
    worker.loader_chunk_size = 4
    worker.data_start_idx = 0
    worker.data_end_idx = 20
    worker.n_samples = 20
    worker.sampling_fraction = 0.3
    worker.get_num_chunks = lambda: 5

    params = SimpleNamespace(
        sampling_config=SimpleNamespace(method="random", whole_chunk_random=True, random_seed=13),
    )

    worker.iteration_count = 7
    order_iter7 = worker._build_whole_chunk_order(params)
    worker.iteration_count = 8
    order_iter8 = worker._build_whole_chunk_order(params)
    expected_iter7 = np.random.default_rng((int(worker.worker_id) << 48) ^ (7 << 16) ^ 13).choice(
        5,
        size=2,
        replace=False,
    ).astype(np.int32, copy=False)
    expected_iter8 = np.random.default_rng((int(worker.worker_id) << 48) ^ (8 << 16) ^ 13).choice(
        5,
        size=2,
        replace=False,
    ).astype(np.int32, copy=False)

    assert len(order_iter7) == len(order_iter8) == 2
    np.testing.assert_array_equal(order_iter7, expected_iter7)
    np.testing.assert_array_equal(order_iter8, expected_iter8)
    assert not np.array_equal(expected_iter7, expected_iter8)
