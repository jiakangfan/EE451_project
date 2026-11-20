"""In-process uvicorn servers for integration tests (plan 02 T13.2)."""
from __future__ import annotations

import asyncio
import contextlib
import json
import time

import uvicorn


class _Server(uvicorn.Server):
    @contextlib.contextmanager
    def capture_signals(self):  # do not touch the test process's signal handlers
        yield


async def serve(app):
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    server = _Server(config)
    task = asyncio.create_task(server.serve())
    t0 = time.monotonic()
    while not server.started:
        if task.done():
            task.result()
            raise RuntimeError("server exited during startup")
        if time.monotonic() - t0 > 10:
            raise TimeoutError("server did not start")
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    return server, task, port


async def stop(server, task):
    server.should_exit = True
    await asyncio.wait_for(task, 10)


async def wait_until(cond, timeout=2.0, interval=0.01):
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise TimeoutError("condition not met")
        await asyncio.sleep(interval)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def free_url():
    """A URL on a port nobody listens on."""
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{p}"
