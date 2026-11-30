"""
Regression tests for worker-local Zarr shard staging.
"""

from __future__ import annotations

from collections import namedtuple
import errno
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from floatsom.data import shard_staging


def test_stage_zarr_slice_raises_when_disk_insufficient(tmp_path, monkeypatch):
    class _FakeZarrArray:
        shape = (10, 3)
        dtype = np.float32

    fake_zarr = SimpleNamespace(open_array=lambda _path, mode="r", zarr_format=3: _FakeZarrArray())
    monkeypatch.setitem(sys.modules, "zarr", fake_zarr)

    disk_usage = namedtuple("disk_usage", ["total", "used", "free"])
    monkeypatch.setattr(
        shard_staging.shutil,
        "disk_usage",
        lambda _path: disk_usage(total=1, used=1, free=0),
    )

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("Conversion should not run when disk space is insufficient")

    monkeypatch.setattr(shard_staging, "convert_zarr_slice_to_fast_shard_mp", _unexpected)

    with pytest.raises(RuntimeError, match="Insufficient disk space"):
        shard_staging.stage_zarr_slice(
            zarr_path="dummy.zarr",
            local_store_path=str(tmp_path / "local_store"),
            start_idx=0,
            end_idx=1,
            shard_id=0,
            loader_chunk_size=1,
            assigned_cpus=1,
            mem_limit_bytes=None,
            mem_used_bytes=None,
            workers_on_node=1,
            progress_cb=None,
        )


class _FailingExecutor:
    """An executor whose copy stops after the first block."""

    def __init__(self, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        return False

    def map(self, function, ranges):
        function(next(iter(ranges)))
        raise OSError(errno.ENOSPC, "No space left on device")


def _fast_slice(tmp_path, **options):
    from floatsom.data.fast_array_store import FastArrayStore
    from floatsom.data.shard_staging import stage_fast_array_slice

    data = np.arange(400, dtype=np.float32).reshape(200, 2)
    source, target = str(tmp_path / "source.fast"), str(tmp_path / "runs" / "shard_0")
    store = FastArrayStore(source, mode="w")
    store.create(shape=data.shape, dtype=np.float32, chunks=(10, 2))[:] = data
    store.close()
    stage = lambda: stage_fast_array_slice(
        source_path=source, local_store_path=target, start_idx=20, end_idx=120,
        loader_chunk_size=10, copy_workers=2, **options)
    return source, target, data, stage


def test_a_failed_fast_copy_removes_the_partial_shard(tmp_path):
    from floatsom.data.fast_array_store import FastArrayStore

    source, target, data, stage = _fast_slice(tmp_path, executor_cls=_FailingExecutor)
    with pytest.raises(OSError) as error:
        stage()
    assert error.value.errno == errno.ENOSPC
    assert not os.path.exists(target)
    store = FastArrayStore(source, mode="r")
    np.testing.assert_array_equal(store.mmap_array, data)
    store.close()


def test_a_complete_fast_copy_keeps_the_shard(tmp_path):
    from floatsom.data.fast_array_store import FastArrayStore

    _source, target, data, stage = _fast_slice(tmp_path)
    assert stage()["n_samples"] == 100
    store = FastArrayStore(target, mode="r")
    np.testing.assert_array_equal(store.mmap_array, data[20:120])
    store.close()


def test_a_failed_fast_copy_keeps_a_folder_that_existed(tmp_path):
    _source, target, _data, stage = _fast_slice(tmp_path, executor_cls=_FailingExecutor)
    os.makedirs(target)
    other = os.path.join(target, "user.txt")
    with open(other, "w") as handle:
        handle.write("keep")
    with pytest.raises(OSError):
        stage()
    assert os.listdir(target) == ["user.txt"]


_REAL_FULL_DISK = """
import errno, os, sys, numpy as np
from floatsom.data.fast_array_store import FastArrayStore
from floatsom.data.shard_staging import stage_fast_array_slice
disk, source, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
store = FastArrayStore(source, mode="w")
store.create(shape=(1_000_000, 2), dtype=np.float32, chunks=(1000, 2))[:] = 1
store.close()
try:
    stage_fast_array_slice(source_path=source, local_store_path=os.path.join(disk, "shard_0"),
        start_idx=0, end_idx=1_000_000, loader_chunk_size=1000, copy_workers=workers)
except OSError as error:
    assert error.errno == errno.ENOSPC, error
    assert os.listdir(disk) == [], os.listdir(disk)
    print("CLEAN")
"""


@pytest.mark.parametrize("workers", [1, 4])
def test_a_real_full_disk_gives_an_error_and_no_partial_shard(tmp_path, workers):
    """A write to a memory map on a full disk stops the process, so the space is reserved first."""
    disk = tmp_path / "disk"
    disk.mkdir()
    namespace = ["unshare", "-rm", "sh", "-c"]
    try:
        available = subprocess.run([*namespace, f"mount -t tmpfs -o size=4m tmpfs '{disk}'"], capture_output=True)
    except FileNotFoundError:
        pytest.skip("unshare is not available")
    if available.returncode:
        pytest.skip("this host does not let a user mount a small file system")
    script = tmp_path / "fill.py"
    script.write_text(_REAL_FULL_DISK)
    command = (f"mount -t tmpfs -o size=4m tmpfs '{disk}' && "
               f"'{sys.executable}' '{script}' '{disk}' '{tmp_path / 'source.fast'}' {workers}")
    result = subprocess.run([*namespace, command], capture_output=True, text=True,
                            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert (result.returncode, result.stdout.strip()) == (0, "CLEAN"), result.stderr


def test_a_failure_before_the_copy_keeps_an_older_store(tmp_path):
    from floatsom.data.fast_array_store import FastArrayStore
    from floatsom.data.shard_staging import stage_fast_array_slice

    source, target, data, stage = _fast_slice(tmp_path)
    stage()
    for local_store_path in (target, source):
        with pytest.raises(TypeError):
            stage_fast_array_slice(source_path=source, local_store_path=local_store_path, start_idx=0,
                                   end_idx=100, loader_chunk_size=None, copy_workers=1)
    for path, expected in ((target, data[20:120]), (source, data)):
        store = FastArrayStore(path, mode="r")
        np.testing.assert_array_equal(store.mmap_array, expected)
        store.close()
