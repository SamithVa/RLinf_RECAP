# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Length-prefixed local IPC for the Python 3.11/3.10 Cosmos boundary."""

from __future__ import annotations

import pickle
import socket
import struct
from typing import Any

_HEADER = struct.Struct("!Q")
_MAX_MESSAGE_BYTES = 2 * 1024**3


def _recv_exact(connection: socket.socket, size: int) -> bytes:
    """Receive exactly ``size`` bytes or reject a truncated message."""

    chunks = bytearray()
    while len(chunks) < size:
        chunk = connection.recv(size - len(chunks))
        if not chunk:
            raise ConnectionError(
                f"IPC peer closed after {len(chunks)} of {size} bytes"
            )
        chunks.extend(chunk)
    return bytes(chunks)


def send_message(connection: socket.socket, payload: Any) -> None:
    """Serialize a trusted local payload with a portable pickle protocol."""

    body = pickle.dumps(payload, protocol=4)
    if len(body) > _MAX_MESSAGE_BYTES:
        raise ValueError(f"IPC message is too large: {len(body)} bytes")
    connection.sendall(_HEADER.pack(len(body)))
    connection.sendall(body)


def receive_message(connection: socket.socket) -> Any:
    """Receive one trusted, length-prefixed local payload."""

    (size,) = _HEADER.unpack(_recv_exact(connection, _HEADER.size))
    if size > _MAX_MESSAGE_BYTES:
        raise ValueError(f"IPC peer declared an oversized message: {size} bytes")
    return pickle.loads(_recv_exact(connection, size))  # noqa: S301


__all__ = ["receive_message", "send_message"]
