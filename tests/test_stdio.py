"""Exercise an installed console command in a real MCP subprocess."""

import asyncio
import json
import os
import sysconfig
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")


async def _check():
    cmd = Path(sysconfig.get_path("scripts")) / (
        "torchtcad.exe" if os.name == "nt" else "torchtcad"
    )
    settings = mcp.StdioServerParameters(
        command=str(cmd), args=["mcp"], env={"NUMBA_NUM_THREADS": "2"}
    )
    async with mcp.stdio_client(settings) as (read, write):
        async with mcp.ClientSession(read, write) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            assert names == {
                "citation",
                "capabilities",
                "moscap",
                "check",
                "qualify",
                "example_device",
                "validate_device",
                "solve_device",
                "gaa_design",
                "stack_gradients",
                "stack_inverse_design",
            }

            async def get(tool, **kwargs):
                r = await session.call_tool(tool, kwargs)
                doc = getattr(r, "structured_content", None) or getattr(
                    r, "structuredContent", None
                )
                return doc or json.loads(r.content[0].text)

            assert "DC transistor I-V" in (await get("capabilities"))["supported"]
            device = await get("example_device", name="resistor")
            assert (await get("validate_device", device=device))["ok"]
            r = await get("solve_device", device=device, frequencies_Hz=[1e3])
            assert r["ok"] and len(r["points"]) == len(r["ac"]) == 5
            assert (await get("check"))["ok"]
            result = await get("moscap")
            assert len(result["points"]) == 33 and result["citation"] == await get("citation")


def test_roundtrip():
    asyncio.run(_check())
