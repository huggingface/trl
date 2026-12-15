# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
One public entry for the teams' boards when sandboxes run remotely (`sandbox: hf-sandbox`).

Each team's board is reached through its own Legion gateway, on a free local port of this machine (legion_world.py,
`public_url`). Remote sandboxes cannot reach those ports, so this router listens on one port that the job exposes
(`hf jobs run --expose-public PORT`) and forwards `/<gateway port>/board/...` to `http://127.0.0.1:<gateway port>/board/...`.
It forwards nothing else; the gateway checks each agent's token and the board's rules.

    python board_router.py --port 8790
"""

import argparse
import re

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route


ROUTE = re.compile(r"/(\d{2,5})(/board/.*)")
# Headers that describe one hop, not the request
HOP = {"host", "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "content-length"}
client = httpx.AsyncClient(timeout=httpx.Timeout(120, connect=10))


async def forward(request: Request):
    match = ROUTE.fullmatch(request.url.path)
    if match is None:
        return Response(status_code=404)
    port, path = match.groups()
    url = httpx.URL(f"http://127.0.0.1:{port}{path}", query=request.url.query.encode())
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    upstream = await client.send(
        client.build_request(request.method, url, headers=headers, content=await request.body()), stream=True
    )
    headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP}
    return StreamingResponse(
        upstream.aiter_raw(),
        status_code=upstream.status_code,
        headers=headers,
        background=BackgroundTask(upstream.aclose),
    )


app = Starlette(routes=[Route("/{path:path}", forward, methods=["GET", "POST", "PUT", "PATCH", "DELETE"])])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8790)
    uvicorn.run(app, host="0.0.0.0", port=parser.parse_args().port, log_level="warning")
