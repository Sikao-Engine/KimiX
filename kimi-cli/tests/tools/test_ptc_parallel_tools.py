"""PTC bridge concurrency test with real write/edit tools."""

from __future__ import annotations

import asyncio

from kaos.path import KaosPath
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools.file.edit import EditFile
from kimi_cli.tools.file.write import WriteFile
from kimi_cli.tools.py.ptc_bridge import PTCBridgeServer


def _make_toolset(
    runtime: Runtime,
    approval: Approval,
    session: Session,
) -> KimiToolset:
    ts = KimiToolset()
    ts.add(WriteFile(runtime, approval, session), source="builtin")
    ts.add(EditFile(runtime, approval, session), source="builtin")
    return ts


def _batch_request(server: PTCBridgeServer, req_id: int, calls: list[dict]) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools.batch",
        "params": {"calls": calls},
        "auth": server.token,
    }


async def test_ptc_batch_parallel_writes_serialize(
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_work_dir: KaosPath,
) -> None:
    ts = _make_toolset(runtime, approval, session)
    server = PTCBridgeServer(ts, max_calls=64, max_concurrency=8, per_call_timeout=30)
    path = temp_work_dir / "ptc_race.txt"
    payload_a = "A" * 12000
    payload_b = "B" * 12000

    resp = await asyncio.wait_for(
        server._dispatch(
            _batch_request(
                server,
                1,
                [
                    {
                        "name": "write",
                        "arguments": {"file_path": str(path), "content": payload_a},
                    },
                    {
                        "name": "write",
                        "arguments": {"file_path": str(path), "content": payload_b},
                    },
                ],
            )
        ),
        timeout=30,
    )
    results = resp["result"]["results"]
    assert all(r["ok"] for r in results), results
    assert await path.read_text(encoding="utf-8") in (payload_a, payload_b)
    assert server.call_count == 2

    # Append batch: both chunks retained exactly once, sizes verified.
    await path.write_text("start\n", encoding="utf-8")
    resp2 = await asyncio.wait_for(
        server._dispatch(
            _batch_request(
                server,
                2,
                [
                    {
                        "name": "write",
                        "arguments": {
                            "file_path": str(path),
                            "content": "chunk-A\n",
                            "mode": "append",
                        },
                    },
                    {
                        "name": "write",
                        "arguments": {
                            "file_path": str(path),
                            "content": "chunk-B\n",
                            "mode": "append",
                        },
                    },
                ],
            )
        ),
        timeout=30,
    )
    results2 = resp2["result"]["results"]
    assert all(r["ok"] for r in results2), results2
    final = await path.read_text(encoding="utf-8")
    assert final in (
        "start\nchunk-A\nchunk-B\n",
        "start\nchunk-B\nchunk-A\n",
    )
    assert server.call_count == 4


async def test_ptc_concurrent_requests_serialize(
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_work_dir: KaosPath,
) -> None:
    ts = _make_toolset(runtime, approval, session)
    server = PTCBridgeServer(ts, max_calls=64, max_concurrency=8, per_call_timeout=30)
    path = temp_work_dir / "ptc_concurrent.txt"
    payloads = [f"payload-{i}-" * 1500 for i in range(4)]

    async def call_write(i: int) -> dict:
        req = {
            "jsonrpc": "2.0",
            "id": 100 + i,
            "method": "tools.call",
            "params": {
                "name": "write",
                "arguments": {"file_path": str(path), "content": payloads[i]},
            },
            "auth": server.token,
        }
        return await server._dispatch(req)

    responses = await asyncio.wait_for(
        asyncio.gather(*(call_write(i) for i in range(4))),
        timeout=30,
    )
    results = [r["result"] for r in responses]
    assert all(r["ok"] for r in results), results
    final = await path.read_text(encoding="utf-8")
    assert final in payloads
    assert server.call_count == 4
