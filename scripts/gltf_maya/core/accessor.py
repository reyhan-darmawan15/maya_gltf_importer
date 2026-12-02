"""glTF 2.0 BufferView and Accessor decoder with stride, padding, sparse, and normalization support."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from numpy.lib.stride_tricks import as_strided

from .types import GLTFDocument

# glTF 2.0 componentType -> (little-endian numpy dtype, byte size, normalization divisor)
_COMPONENT_TYPES: Dict[int, Tuple[np.dtype, int, float]] = {
    5120: (np.dtype("<i1"), 1, 127.0),    # BYTE
    5121: (np.dtype("<u1"), 1, 255.0),    # UNSIGNED_BYTE
    5122: (np.dtype("<i2"), 2, 32767.0),  # SHORT
    5123: (np.dtype("<u2"), 2, 65535.0),  # UNSIGNED_SHORT
    5125: (np.dtype("<u4"), 4, 1.0),      # UNSIGNED_INT
    5126: (np.dtype("<f4"), 4, 1.0),      # FLOAT
}

# glTF 2.0 accessor type -> (shape tuple, flat component count)
_ELEMENT_SHAPES: Dict[str, Tuple[Tuple[int, ...], int]] = {
    "SCALAR": ((), 1),
    "VEC2": ((2,), 2),
    "VEC3": ((3,), 3),
    "VEC4": ((4,), 4),
    "MAT2": ((2, 2), 4),
    "MAT3": ((3, 3), 9),
    "MAT4": ((4, 4), 16),
}


def read_accessor(
    doc: GLTFDocument,
    accessor_index: int,
    normalize_if_requested: bool = True,
) -> np.ndarray:
    """Decode a glTF 2.0 accessor into a contiguous NumPy array.

    Handles bufferView byteOffset, byteStride (interleaved buffers), MAT2/MAT3
    column padding (spec section 3.6.2.4), sparse accessors (spec section 5.1.2),
    and normalized integer conversion (spec section 3.11).
    """
    acc = doc.accessors[accessor_index]
    count = int(acc["count"])
    comp_type = int(acc["componentType"])
    acc_type = str(acc["type"])

    if comp_type not in _COMPONENT_TYPES:
        raise ValueError(f"Unsupported accessor componentType: {comp_type}")
    if acc_type not in _ELEMENT_SHAPES:
        raise ValueError(f"Unsupported accessor type: {acc_type}")

    dtype, comp_size, _ = _COMPONENT_TYPES[comp_type]
    elem_shape, num_comps = _ELEMENT_SHAPES[acc_type]
    out_shape = (count,) + elem_shape

    if count == 0:
        out_dtype = np.float32 if (normalize_if_requested and acc.get("normalized")) else dtype
        return np.zeros(out_shape, dtype=out_dtype)

    if "bufferView" in acc:
        arr = _read_from_buffer_view(
            doc=doc,
            bv_index=int(acc["bufferView"]),
            acc_byte_offset=int(acc.get("byteOffset", 0)),
            count=count,
            acc_type=acc_type,
            dtype=dtype,
            comp_size=comp_size,
            elem_shape=elem_shape,
            num_comps=num_comps,
        )
    else:
        # Per glTF 2.0 spec, omitted bufferView initializes elements to zeros.
        arr = np.zeros(out_shape, dtype=dtype)

    sparse = acc.get("sparse")
    if sparse is not None:
        arr = _apply_sparse(
            doc=doc,
            base_arr=arr,
            sparse=sparse,
            acc_type=acc_type,
            dtype=dtype,
            comp_size=comp_size,
            elem_shape=elem_shape,
            num_comps=num_comps,
        )

    if normalize_if_requested and acc.get("normalized", False):
        arr = _normalize_array(arr, comp_type)

    return arr


def _read_from_buffer_view(
    doc: GLTFDocument,
    bv_index: int,
    acc_byte_offset: int,
    count: int,
    acc_type: str,
    dtype: np.dtype,
    comp_size: int,
    elem_shape: Tuple[int, ...],
    num_comps: int,
) -> np.ndarray:
    bv = doc.buffer_views[bv_index]
    buf = doc.buffers[int(bv["buffer"])]
    bv_offset = int(bv.get("byteOffset", 0))
    total_offset = bv_offset + acc_byte_offset
    byte_stride = bv.get("byteStride")

    # Check MAT2 / MAT3 column alignment padding per glTF 2.0 spec §3.6.2.4:
    # Each matrix column must be aligned to a 4-byte boundary.
    col_padded_bytes = _matrix_col_padded_stride(acc_type, comp_size)
    if col_padded_bytes is not None:
        rows = elem_shape[0]
        cols = elem_shape[1]
        elem_byte_size = cols * col_padded_bytes
        stride = int(byte_stride) if byte_stride else elem_byte_size
        required_end = total_offset + (count - 1) * stride + elem_byte_size
        if required_end > len(buf):
            raise ValueError(
                f"Accessor read exceeds buffer bounds ({required_end} > {len(buf)})."
            )
        raw_typed = np.frombuffer(buf, dtype=dtype, offset=total_offset)
        col_padded_elems = col_padded_bytes // comp_size
        typed_strided = as_strided(
            raw_typed,
            shape=(count, cols, rows),
            strides=(stride, col_padded_elems * comp_size, comp_size),
        )
        return np.array(typed_strided, copy=True)

    packed_size = num_comps * comp_size
    stride = int(byte_stride) if byte_stride else packed_size
    required_end = total_offset + (count - 1) * stride + packed_size
    if required_end > len(buf):
        raise ValueError(
            f"Accessor read exceeds buffer bounds ({required_end} > {len(buf)})."
        )

    if stride == packed_size:
        flat = np.frombuffer(buf, dtype=dtype, count=count * num_comps, offset=total_offset)
        return np.array(flat.reshape((count,) + elem_shape), copy=True)

    raw_typed = np.frombuffer(buf, dtype=dtype, offset=total_offset)
    if len(elem_shape) == 0:
        strided = as_strided(raw_typed, shape=(count,), strides=(stride,))
    elif len(elem_shape) == 1:
        strided = as_strided(raw_typed, shape=(count, elem_shape[0]), strides=(stride, comp_size))
    else:
        rows, cols = elem_shape
        strided = as_strided(
            raw_typed,
            shape=(count, rows, cols),
            strides=(stride, cols * comp_size, comp_size),
        )
    return np.array(strided, copy=True)


def _matrix_col_padded_stride(acc_type: str, comp_size: int) -> int | None:
    """Return padded byte stride per column when glTF §3.6.2.4 requires 4-byte column alignment."""
    if acc_type == "MAT2" and comp_size == 1:
        return 4
    if acc_type == "MAT3" and comp_size in (1, 2):
        return 4 if comp_size == 1 else 8
    return None


def _apply_sparse(
    doc: GLTFDocument,
    base_arr: np.ndarray,
    sparse: Dict,
    acc_type: str,
    dtype: np.dtype,
    comp_size: int,
    elem_shape: Tuple[int, ...],
    num_comps: int,
) -> np.ndarray:
    sparse_count = int(sparse["count"])
    if sparse_count == 0:
        return base_arr

    idx_info = sparse["indices"]
    idx_comp_type = int(idx_info["componentType"])
    if idx_comp_type not in (5121, 5123, 5125):
        raise ValueError(f"Invalid sparse indices componentType: {idx_comp_type}")
    idx_dtype, idx_size, _ = _COMPONENT_TYPES[idx_comp_type]

    indices = _read_from_buffer_view(
        doc=doc,
        bv_index=int(idx_info["bufferView"]),
        acc_byte_offset=int(idx_info.get("byteOffset", 0)),
        count=sparse_count,
        acc_type="SCALAR",
        dtype=idx_dtype,
        comp_size=idx_size,
        elem_shape=(),
        num_comps=1,
    )

    val_info = sparse["values"]
    values = _read_from_buffer_view(
        doc=doc,
        bv_index=int(val_info["bufferView"]),
        acc_byte_offset=int(val_info.get("byteOffset", 0)),
        count=sparse_count,
        acc_type=acc_type,
        dtype=dtype,
        comp_size=comp_size,
        elem_shape=elem_shape,
        num_comps=num_comps,
    )

    out = base_arr.copy()
    out[indices] = values
    return out


def _normalize_array(arr: np.ndarray, comp_type: int) -> np.ndarray:
    """Apply glTF 2.0 spec §3.11 integer-to-float normalization."""
    if comp_type == 5120:  # BYTE
        return np.maximum(arr.astype(np.float64) / 127.0, -1.0).astype(np.float32)
    if comp_type == 5121:  # UNSIGNED_BYTE
        return (arr.astype(np.float32) / 255.0).astype(np.float32)
    if comp_type == 5122:  # SHORT
        return np.maximum(arr.astype(np.float64) / 32767.0, -1.0).astype(np.float32)
    if comp_type == 5123:  # UNSIGNED_SHORT
        return (arr.astype(np.float32) / 65535.0).astype(np.float32)
    return arr.astype(np.float32)
