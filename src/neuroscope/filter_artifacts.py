"""Project-owned, write-once artifacts for derived filtered signal windows."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from ._filesystem import windows_long_path

_REFERENCE = re.compile(r"artifact://filtered-signals/([0-9a-f-]{36})")


class FilterArtifactError(ValueError):
    """A filtered-signal artifact is invalid, unavailable, or cannot be written."""


class FilterArtifactStore:
    """Atomically persist filtered arrays outside execution-history JSON."""

    def __init__(self, root: str | Path, *, create_root: bool = True) -> None:
        path = Path(root).absolute() if os.name == "nt" else Path(root).resolve()
        self.root = windows_long_path(path)
        if create_root:
            self.root.mkdir(parents=True, exist_ok=True)

    def writer(
        self,
        *,
        channel_count: int,
        sample_count: int,
        manifest: dict[str, Any],
        dtype: npt.DTypeLike = np.float64,
    ) -> FilterArtifactWriter:
        return FilterArtifactWriter(
            self, channel_count, sample_count, manifest, dtype=dtype
        )

    def open(self, reference: str) -> FilteredSignalArtifact:
        artifact_id = self._parse_reference(reference)
        directory = self.root / artifact_id
        manifest_path = windows_long_path(directory / "manifest.json")
        if not manifest_path.is_file():
            raise FilterArtifactError(f"filtered-signal artifact {artifact_id} does not exist.")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                manifest.get("artifact_id") != artifact_id
                or manifest.get("signal_file") != "signal.npy"
                or manifest.get("schema_version") != "1.0.0"
            ):
                raise FilterArtifactError("filtered-signal artifact manifest is invalid.")
            signal_path = windows_long_path(directory / "signal.npy")
            signal = np.load(signal_path, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            if isinstance(exc, FilterArtifactError):
                raise
            raise FilterArtifactError(
                f"could not open filtered-signal artifact {artifact_id}: {exc}"
            ) from exc
        expected_shape = tuple(manifest.get("shape", ()))
        if signal.ndim != 2 or signal.shape != expected_shape or str(signal.dtype) != manifest.get("dtype"):
            mmap = getattr(signal, "_mmap", None)
            if mmap is not None:
                mmap.close()
            raise FilterArtifactError("filtered-signal array does not match its manifest.")
        return FilteredSignalArtifact(reference, signal, manifest)

    def delete(self, reference: str) -> None:
        artifact_id = self._parse_reference(reference)
        directory = self.root / artifact_id
        if not directory.is_dir():
            raise FilterArtifactError(f"filtered-signal artifact {artifact_id} does not exist.")
        shutil.rmtree(windows_long_path(directory))

    @staticmethod
    def _parse_reference(reference: str) -> str:
        if not isinstance(reference, str):
            raise TypeError("filtered-signal artifact reference must be a string.")
        match = _REFERENCE.fullmatch(reference)
        if match is None:
            raise FilterArtifactError("invalid filtered-signal artifact reference.")
        return match.group(1)


class FilterArtifactWriter:
    """Bounded channel-at-a-time writer committed by an atomic directory rename."""

    def __init__(
        self,
        store: FilterArtifactStore,
        channel_count: int,
        sample_count: int,
        manifest: dict[str, Any],
        *,
        dtype: npt.DTypeLike,
    ) -> None:
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in (channel_count, sample_count)
        ):
            raise FilterArtifactError("artifact channel and sample counts must be positive integers.")
        resolved_dtype = np.dtype(dtype)
        if not np.issubdtype(resolved_dtype, np.number) or resolved_dtype.hasobject:
            raise FilterArtifactError("filtered-signal artifact dtype must be numeric.")
        self.store = store
        self.artifact_id = str(uuid4())
        self.reference = f"artifact://filtered-signals/{self.artifact_id}"
        self._shape = (channel_count, sample_count)
        self._dtype = resolved_dtype
        self._manifest = dict(manifest)
        self._temporary_directory = Path(tempfile.mkdtemp(prefix=".p-", dir=store.root))
        self._destination = store.root / self.artifact_id
        try:
            self._array = np.lib.format.open_memmap(
                self._temporary_directory / "signal.npy",
                mode="w+",
                dtype=resolved_dtype,
                shape=self._shape,
            )
        except BaseException:
            # The writer has not entered its context yet, so clean up here if
            # mapping creation itself fails.
            shutil.rmtree(self._temporary_directory, ignore_errors=True)
            raise
        self._written: set[int] = set()
        self._closed = False
        self._committed = False

    def write_channel(self, channel_position: int, values: npt.ArrayLike) -> None:
        if self._closed or self._committed:
            raise FilterArtifactError("filtered-signal artifact writer is closed.")
        if (
            isinstance(channel_position, bool)
            or not isinstance(channel_position, int)
            or not 0 <= channel_position < self._shape[0]
        ):
            raise FilterArtifactError("artifact channel position is out of range.")
        if channel_position in self._written:
            raise FilterArtifactError("artifact channel was already written.")
        array = np.asarray(values)
        if array.ndim != 1 or array.size != self._shape[1]:
            raise FilterArtifactError("filtered channel length does not match artifact shape.")
        if not np.issubdtype(array.dtype, np.number) or not _is_finite(array):
            raise FilterArtifactError("filtered channel must contain finite numeric values.")
        self._array[channel_position] = array
        self._written.add(channel_position)

    def commit(self) -> str:
        if self._closed or self._committed:
            raise FilterArtifactError("filtered-signal artifact writer is closed.")
        if len(self._written) != self._shape[0]:
            raise FilterArtifactError("all selected channels must be written before commit.")
        self._array.flush()
        mmap = getattr(self._array, "_mmap", None)
        if mmap is not None:
            mmap.close()
        payload = {
            **self._manifest,
            "schema_version": "1.0.0",
            "artifact_id": self.artifact_id,
            "derived_dataset_id": f"filtered-{self.artifact_id}",
            "signal_file": "signal.npy",
            "shape": list(self._shape),
            "dtype": str(self._dtype),
        }
        try:
            encoded = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
            (self._temporary_directory / "manifest.json").write_text(encoded, encoding="utf-8")
            if self._destination.exists():
                raise FilterArtifactError("artifact identifier collision; refusing overwrite.")
            self._temporary_directory.rename(self._destination)
        except (OSError, TypeError, ValueError) as exc:
            self.close()
            if isinstance(exc, FilterArtifactError):
                raise
            raise FilterArtifactError(f"could not commit filtered-signal artifact: {exc}") from exc
        self._committed = True
        self._closed = True
        return self.reference

    def close(self) -> None:
        if self._closed:
            return
        mmap = getattr(self._array, "_mmap", None)
        if mmap is not None and not mmap.closed:
            mmap.close()
        if self._temporary_directory.exists():
            shutil.rmtree(self._temporary_directory, ignore_errors=True)
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, _exc, _traceback) -> None:
        if exc_type is not None or not self._committed:
            self.close()


class FilteredSignalArtifact:
    """Explicitly closeable read-only memory map and validated artifact manifest."""

    def __init__(self, reference: str, signal: npt.NDArray, manifest: dict[str, Any]) -> None:
        self.reference = reference
        self.signal = signal
        self.manifest = manifest
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        mmap = getattr(self.signal, "_mmap", None)
        if mmap is not None and not mmap.closed:
            mmap.close()
        self._closed = True

    def __enter__(self) -> Self:
        if self._closed:
            raise FilterArtifactError("filtered-signal artifact is closed.")
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()


def _is_finite(values: npt.NDArray, block_size: int = 1_048_576) -> bool:
    for start in range(0, values.size, block_size):
        if not np.isfinite(values[start : start + block_size]).all():
            return False
    return True
