"""The streamed inference and the loader wait for the copies that they need.

The CPU tests run the real code with a model of the CUDA streams: each operation runs at the latest time that the
waits of the code permit. Thus a missing wait always gives wrong labels. The GPU tests delay the real uploads.
"""

import contextlib
import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from ..conftest import GPU_AVAILABLE

ROWS, FEATURES, NODES, CHUNK = 450, 5, 40, 100  # 4 full chunks and a short chunk


class _Stream:
    """A queue of operations. An operation runs only when a wait needs it."""

    def __init__(self, non_blocking=False):
        self.queue, self.ptr = [], self

    def synchronize(self):
        while self.queue:
            self.queue.pop(0)()

    def record(self):
        event = _Event(self)
        self.queue.append(event.finish)
        return event

    def wait_event(self, event):
        self.queue.append(event.synchronize)

    def __enter__(self):
        _CURRENT.append(self)
        return self

    def __exit__(self, *_error):
        _CURRENT.pop()


class _Event:
    def __init__(self, stream):
        self.stream, self.done = stream, False

    def finish(self):
        self.done = True

    def synchronize(self):
        while not self.done:
            self.stream.queue.pop(0)()


_CURRENT = [_Stream()]


def _enqueue(target, source):
    """Copy ``source`` to ``target`` on the current stream. ``source`` is read when the copy runs."""
    values = source if callable(source) else (lambda: source)
    _CURRENT[-1].queue.append(lambda: np.copyto(target, values(), casting="unsafe"))


class _DeviceArray:
    def __init__(self, host):
        self.host, self.shape, self.dtype = host, host.shape, host.dtype
        self.data = SimpleNamespace(ptr=host)

    def __getitem__(self, key):
        return _DeviceArray(self.host[key])

    def __setitem__(self, key, value):
        _enqueue(self.host[key], value.host)

    def astype(self, dtype, copy=True):
        result = _empty(self.shape, dtype)
        _enqueue(result.host, self.host)
        return result


def _empty(shape, dtype):
    """Device memory has old values: they must not agree with a correct result."""
    return _DeviceArray(np.full(shape, -7, dtype))


def _asarray(source, dtype=None):
    """The copy of pinned memory is asynchronous: the GPU reads the host array later."""
    if isinstance(source, _DeviceArray):
        return source
    result = _empty(source.shape, dtype or source.dtype)
    _enqueue(result.host, source)
    return result


def _asnumpy(array):
    _CURRENT[-1].synchronize()
    return array.host.copy()


class _PinnedMemory(bytearray):
    ptr = property(lambda self: self)


def _memcpy_async(target, source, size, _kind, stream):
    with stream or _CURRENT[0]:
        _enqueue(np.frombuffer(target, np.int32)[:size // 4], source[:size // 4])


def _stream_model():
    cuda = SimpleNamespace(
        Stream=_Stream, Device=lambda _device: contextlib.nullcontext(), alloc_pinned_memory=_PinnedMemory,
        get_current_stream=lambda: _CURRENT[-1],
        runtime=SimpleNamespace(
            memGetInfo=lambda: (1 << 35, 1 << 35), memcpyAsync=_memcpy_async, memcpyDeviceToHost=2))
    cupy = ModuleType("cupy")
    cupy.__dict__.update(
        ndarray=_DeviceArray, float32=np.float32, int32=np.int32, empty=_empty, asarray=_asarray, asnumpy=_asnumpy,
        cuda=cuda)
    return cupy


@pytest.fixture
def model(monkeypatch):
    """Import the inference and the loader with the stream model in place of CuPy."""
    def floatsom_modules():
        return {name: module for name, module in sys.modules.items() if name.partition(".")[0] == "floatsom"}

    original = floatsom_modules()
    for name in original:
        del sys.modules[name]
    monkeypatch.setitem(sys.modules, "cupy", _stream_model())
    default_stream = _Stream()
    monkeypatch.setattr(sys.modules[__name__], "_CURRENT", [default_stream])
    monkeypatch.setattr(_Stream, "null", default_stream, raising=False)
    try:
        yield SimpleNamespace(
            inference=importlib.import_module("floatsom.base.inference"),
            loader=importlib.import_module("floatsom.data.cpugpu_fast_loader").CPUGPUFastLoader)
    finally:
        for name in floatsom_modules():
            del sys.modules[name]
        sys.modules.update(original)


def _nearest(rows, weights):
    return ((rows[:, None] - weights[None]) ** 2).sum(axis=-1).argmin(axis=1)


def _model_som(model):
    class Som(model.inference.InferenceMixin):
        is_trained, verbose = True, False
        data_source_factory = SimpleNamespace(create=lambda data, _config: model.inference.ArrayDataSource(data))
        host_weights = np.random.default_rng(1).random((NODES, FEATURES), dtype=np.float32)
        weights = _DeviceArray(host_weights)

        def check_feature_names(self, _data, _caller):
            pass

        def check_feature_count(self, _count, _caller):
            pass

        def predict(self, rows):
            labels = _empty(rows.shape[:1], np.int64)
            _enqueue(labels.host, lambda: _nearest(rows.host, self.host_weights))
            return labels

    return Som()


def _rows():
    return np.random.default_rng(0).random((ROWS, FEATURES), dtype=np.float32)


@pytest.mark.parametrize("streams", [True, False])
@pytest.mark.parametrize("output", ["memory", "zarr"])
def test_each_row_gets_the_label_of_its_own_values(model, tmp_path, output, streams):
    som, rows = _model_som(model), _rows()
    if output == "zarr":
        zarr = pytest.importorskip("zarr")
        path = som.infer(rows, output_path=tmp_path / "labels", chunk_size=CHUNK, use_cuda_streams=streams)
        labels = zarr.open_group(path, mode="r")["assignments"][:]
    else:
        labels = som.infer(rows, chunk_size=CHUNK, use_cuda_streams=streams)

    wrong = labels != _nearest(rows, som.host_weights)
    assert [int(wrong[start:start + CHUNK].sum()) for start in range(0, ROWS, CHUNK)] == [0] * 5


def test_a_chunk_keeps_its_rows_when_the_loader_reads_the_next_chunk(model):
    rows = _rows()
    loader = model.loader(ram_data=rows, ram_mode=True, chunk_size=CHUNK, randomize_chunks=False)
    chunks = [loader.get_chunk(index, advance_cursor=True)[0] for index in range(5)]
    _CURRENT[-1].synchronize()

    np.testing.assert_array_equal(np.concatenate([chunk.host for chunk in chunks]), rows)


def test_the_upload_of_the_next_chunk_overlaps_the_calculation(model):
    """The calculation of chunk k does not wait for the upload of chunk k + 1."""
    som, uploads, waiting = _model_som(model), [], []
    predict, get_chunk = som.predict, model.loader.get_chunk

    def recorded_get_chunk(loader, *args, **kwargs):
        uploads.append(_CURRENT[-1])
        return get_chunk(loader, *args, **kwargs)

    def recorded_predict(rows):
        _CURRENT[-1].queue.append(lambda: waiting.append(len(uploads[-1].queue) > 0))
        return predict(rows)

    model.loader.get_chunk, som.predict = recorded_get_chunk, recorded_predict
    som.infer(_rows(), chunk_size=CHUNK)
    assert waiting[:4] == [True] * 4  # The last chunk has no next chunk.


@pytest.mark.skipif(not GPU_AVAILABLE, reason="Requires a GPU")
class TestDelayedUploads:
    ROWS, CHUNK = 450_000, 100_000

    @pytest.fixture
    def delay(self):
        """Give the current stream approximately 0.1 s of work."""
        import cupy as cp

        left = cp.full((4096, 4096), 1 / 4096, dtype=cp.float32)
        result = cp.empty_like(left)

        def delay():
            for _ in range(10):
                cp.matmul(left, left, out=result)

        delay()  # The first call makes the plan and the workspace.
        cp.cuda.Device().synchronize()
        yield delay
        cp.cuda.Device().synchronize()

    def _rows(self):
        return np.random.default_rng(0).random((self.ROWS, FEATURES), dtype=np.float32)

    def test_the_loader_does_not_change_the_rows_of_the_last_chunk(self, delay):
        import cupy as cp
        from floatsom.data.cpugpu_fast_loader import CPUGPUFastLoader

        rows = self._rows()
        loader = CPUGPUFastLoader(ram_data=rows, ram_mode=True, chunk_size=self.CHUNK, randomize_chunks=False)
        with cp.cuda.Stream(non_blocking=True) as stream:
            delay()
            chunks = [loader.get_chunk(index, advance_cursor=True)[0] for index in range(5)]
            stream.synchronize()
        np.testing.assert_array_equal(np.concatenate([cp.asnumpy(chunk) for chunk in chunks]), rows)

    @pytest.mark.parametrize("place", ["before the copy", "after the copy"])
    def test_the_labels_are_equal_to_the_labels_without_streams(self, delay, place, monkeypatch):
        import floatsom
        from floatsom.data.cpugpu_fast_loader import CPUGPUFastLoader

        rows = self._rows()
        som = floatsom.train_som(rows[:5000], grid_size=4, iterations=2, seed=0)
        expected = som.infer(rows, chunk_size=self.CHUNK, use_cuda_streams=False)
        get_chunk = CPUGPUFastLoader.get_chunk

        def delayed_get_chunk(loader, *args, **kwargs):
            if place == "before the copy":
                delay()
            result = get_chunk(loader, *args, **kwargs)
            if place == "after the copy":
                delay()
            return result

        monkeypatch.setattr(CPUGPUFastLoader, "get_chunk", delayed_get_chunk)
        np.testing.assert_array_equal(som.infer(rows, chunk_size=self.CHUNK), expected)
