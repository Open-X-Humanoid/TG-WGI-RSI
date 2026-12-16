"""MessagePack encoding for the NumPy arrays sent by RoboLab."""

import msgpack
import numpy as np


def _encode(value):
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    raise TypeError(f"Unsupported value for policy transport: {type(value).__name__}")


def _decode(value):
    if b"__ndarray__" in value:
        dtype = np.dtype(value[b"dtype"])
        if dtype.kind not in "biuf":
            raise ValueError(f"Unsupported array dtype: {dtype}")
        return np.frombuffer(value[b"data"], dtype=dtype).reshape(value[b"shape"])
    return value


def pack(message):
    return msgpack.packb(message, default=_encode)


def unpack(payload):
    return msgpack.unpackb(payload, object_hook=_decode)
