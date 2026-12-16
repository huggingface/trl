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
OpenEnv's `sandbox` world (`bash`, `read_file`, `write_file`) with Legion tools injected as Legion does
(`legion.harbor.tools`, `legion.harbor.resources`), in place of OpenEnv's `board` world:

- the selected tools are built into Legion's tool bundle once, installed in each member's sandbox before its first
  `bash` command (`/opt/legion-tools`, `legion-tool` on the PATH) and run there by the member as
  `legion-tool message_board.post --json ...`, which returns JSON;
- each team gets its own Legion resources, such as a `message_board`: a local board on the trainer's node with one
  identity per member, reached from each sandbox through the member's own rule-proxy socket, which checks the
  board's rules and adds the member's token;
- the user prompt is the task instruction and Legion's agent instructions (`build_agent_instructions`: the member's
  name, the run, its teammates and the tools' documentation).

The proxy sockets are in a directory of the trainer's node (`/tmp/legion-boards-$USER`) that every sandbox mounts
read-only at `/run/legion-boards`: pass `legion_boards_compose.yaml` to async_grpo_swarm.py as `sandbox_compose`. Legion
mounts only the member's own socket in its container; here a member could reach a teammate's socket in the shared mount.

A team uses it as its `sandbox` world, with OpenEnv's board tools left out of the roles' tools. The tools and
resources are its kwargs, or those of a Legion team.yaml (`team`, to which `tools` adds):

    worlds:
      sandbox:
        factory: legion_world:LegionWorld
        kwargs:
          tools: [message_board.post, message_board.read, message_board.wait]
          resources: {message_board: {rules: {max_len: 4000}}}

To add a tool, write a Legion tool module: a `.py` file with `TOOLS = {"name": function}` (typed functions with
docstrings: their schemas and the agents' instructions come from them), the pure-Python packages it imports in
`DEPENDENCIES` (copied into the bundle from the trainer's environment) and the resources it needs in `REQUIRES`. Pass
its path in `tool_modules` (added to Legion's own tools) and list the tool in `tools` (`module.name` or `module.*`).
A tool that needs a new resource also needs a resource provider in `resources_dir`.
"""

import asyncio
import base64
import os
import shutil
import tempfile
import time
from functools import cache
from pathlib import Path
from shlex import quote

import harbor.environments.hf_sandbox
import legion.harbor
import yaml
from legion.harbor.instructions import build_agent_instructions
from legion.harbor.resources import Resources, for_backend
from legion.harbor.tools.bundle import build_tool_bundle
from legion.harbor.tools.setup import TOOLS_ROOT
from openenv.harbor.swarm.world import ToolError
from openenv.harbor.swarm.worlds import SandboxWorld


BUILTIN = Path(legion.harbor.__file__).parent / "builtin"
# The boards' sockets: this node's directory, which legion_boards_compose.yaml mounts in every sandbox.
BOARDS = Path(f"/tmp/legion-boards-{os.environ.get('USER', 'legion')}")
BOARDS_TARGET = "/run/legion-boards"
WAIT_NOTE = "All your teammates have finished this round, so nobody will post until the next one. Finish your round."


def unpack_command(archive_path, target_dir):
    """
    Harbor's upload to an HF Sandbox, extracted into a new folder and then copied: the sandbox runs unprivileged, and tar
    fails setting the mode of a target it does not own (the image's `/tests`), as copying does not.
    """
    archive, target = quote(archive_path), quote(target_dir)
    return f'd=$(mktemp -d) && tar -xzf {archive} -C "$d" && mkdir -p {target} && cp -R "$d"/. {target} && chmod -R u+w "$d" && rm -rf "$d"'


harbor.environments.hf_sandbox.remote_unpack_command = unpack_command


@cache
def tool_bundle(directory, modules, tools):
    """Legion's tool bundle of the selected tools, built once per process; `modules` are added to `directory`."""
    if modules:  # Legion takes one folder of tool modules: a copy of `directory` with the extra modules
        folder = Path(tempfile.mkdtemp(prefix="legion-tool-modules-"))
        for module in [*Path(directory).glob("*.py"), *map(Path, modules)]:
            shutil.copyfile(module, folder / module.name)
        directory = folder
    destination = Path(tempfile.mkdtemp(prefix="legion-tools-")) / "tools.tar.gz"
    return build_tool_bundle(directory, list(tools), destination)


class LegionWorld(SandboxWorld):
    description = "Run commands and edit files in the task sandbox, with Legion's tools on the shell."

    def __init__(
        self,
        context=None,
        team=None,
        tools=(),
        tool_modules=(),
        resources=None,
        tools_dir=None,
        resources_dir=None,
        boards=BOARDS,
        public_url=None,
        packages=(),
        legion_names=False,
        timeout_s=120,
        bash_memory_gb=8,
        max_output=12000,
    ):
        super().__init__(context=context, timeout_s=timeout_s, max_output=max_output)
        self.bash_memory_kb = bash_memory_gb * 1024 * 1024
        if team is not None:  # a Legion team.yaml's tools (and `tools`) and resources, its folders relative to it
            team = Path(team)
            config = yaml.safe_load(team.read_text())
            tools = [*(config.get("tools") or ()), *tools]
            resources = config.get("resources") or {}
            tools_dir = team.parent / config["tools_dir"] if "tools_dir" in config else None
            resources_dir = team.parent / config["resources_dir"] if "resources_dir" in config else None
        tools_dir = Path(tools_dir or BUILTIN / "tools").resolve()
        modules = tuple(str(Path(module).resolve()) for module in tool_modules)
        self.bundle = tool_bundle(tools_dir, modules, tuple(tools))
        self.resource_options = resources or {}
        self.resources_dir = Path(resources_dir or BUILTIN / "resources").resolve()
        self.boards = Path(boards)
        self.boards.mkdir(mode=0o700, exist_ok=True)
        # Remote sandboxes (hf-sandbox) mount nothing: each team's board is reached through its own Legion gateway on a
        # local port, which board_router.py serves under `public_url` (or LEGION_PUBLIC_URL) as `/<port>/board`
        self.public_url = public_url or os.environ.get("LEGION_PUBLIC_URL")
        # Remote sandboxes run unprivileged: the tools go to a folder they can write, put on PATH
        self.tools_root = "/tmp/legion-tools" if self.public_url else TOOLS_ROOT
        # Python packages pip installs in each sandbox, for an image without them (an HF Sandbox runs a public image)
        self.packages = list(packages)
        if self.public_url:
            self.resource_options = for_backend(
                {
                    **self.resource_options,
                    "gateway": {"host": "127.0.0.1", "port": 0},
                    "message_board": {**self.resource_options.get("message_board", {}), "transport": "gateway"},
                },
                "hf-sandbox",
            )
        self.legion_names = legion_names
        self.resources = None
        self.bindings = {}  # member name -> environment of its commands
        self.installed = set()
        self.starting = asyncio.Lock()
        self.finishing = None

    def display(self, name):
        """A member's name on the board: its own, or with `legion_names` Legion's (`agent3` -> `agent-003`)."""
        if not self.legion_names:
            return name
        return f"agent-{self.context.member_names().index(name) + 1:03d}"

    def prompts(self, agent):
        names = [self.display(name) for name in self.context.member_names()]
        run_id = f"t{len(names)}r1-{self.context.team_id}"
        instructions = build_agent_instructions(
            self.display(agent.name), dict.fromkeys(names), self.bundle.manifest, "", run_id=run_id
        )
        return {"user": f"{self.context.instruction}\n\n{instructions}"}

    async def start(self):
        """Start the team's resources (its board) and bind each member, at the team's first command."""
        async with self.starting:
            if self.resources is not None:
                return
            names = {self.display(name): name for name in self.context.member_names()}
            directory = Path(tempfile.mkdtemp(dir=self.boards))  # short: a socket path has at most 107 characters
            resources = Resources(
                self.resources_dir,
                self.resource_options,
                run_dir=directory,
                agents=list(names),
                secrets=[],
                required=self.bundle.manifest["requires"],
            )
            gateway = resources.providers.get("gateway")
            if gateway is not None:
                gateway.board = resources.providers.get("message_board")
            await resources.start()
            self.resources = resources
            board = resources.providers.get("message_board")
            if (
                board is not None and gateway is None
            ):  # each member's rule-proxy socket, in the directory every sandbox mounts
                board.proxy_directory = tempfile.TemporaryDirectory(dir=directory, prefix="proxies-")
            for display, name in names.items():
                environment = {"LEGION_TOOLS_MANIFEST": f"{self.tools_root}/manifest.json"}
                if self.packages:
                    environment["PYTHONPATH"] = f"{self.tools_root}/python"
                if self.public_url:
                    environment["PATH"] = (
                        f"{self.tools_root}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
                    )
                for provider in resources.providers.values():
                    binding = provider.bind(display)
                    environment.update(binding["env"])
                    for mount in binding.get("mounts", []):  # the socket, at its path under the shared mount
                        target = Path(BOARDS_TARGET) / Path(mount["source"]).relative_to(self.boards)
                        environment.update(
                            {key: str(target) for key, value in binding["env"].items() if value == mount["target"]}
                        )
                if gateway is not None:  # the gateway's local URL, as the sandboxes reach it
                    port = gateway.url.rsplit(":", 1)[1]
                    environment = {
                        key: value.replace(gateway.url, f"{self.public_url.rstrip('/')}/{port}")
                        for key, value in environment.items()
                    }
                self.bindings[name] = environment

    async def install(self, env, agent):
        """As legion.harbor.tools.setup.attach_tool_setup, before the member's first command."""
        await self.start()
        # Through exec, not upload_file: rootless Docker's `docker cp` cannot chown the file it copies.
        data = base64.b64encode(Path(self.bundle.archive).read_bytes()).decode()
        root = self.tools_root
        await env.exec(f"rm -f {root}.tar.b64", timeout_sec=60)
        for start in range(0, len(data), 96_000):  # each under the kernel's 128 KiB limit on one argument
            await env.exec(f"printf %s {data[start : start + 96_000]} >> {root}.tar.b64", timeout_sec=60)
        link = "" if self.public_url else f"&& ln -sf {root}/bin/legion-tool /usr/local/bin/legion-tool "
        res = await env.exec(
            f"base64 -d {root}.tar.b64 > {root}.tar.gz && rm {root}.tar.b64 "
            f"&& mkdir -p {root} && python3 -m tarfile -e {root}.tar.gz {root} "
            f"&& chmod -R a+rX {root} {link}"
            "&& legion-tool --list",
            env=self.bindings[agent.name],
            timeout_sec=60,
        )
        if res.return_code:
            raise RuntimeError(f"legion-tool setup failed: {(res.stdout or '') + (res.stderr or '')}")
        if self.packages:  # once per sandbox: members sharing one wait on the lock, then find the stamp
            pip = f"python3 -m pip install -q --no-cache-dir --target {root}/python {' '.join(map(quote, self.packages))}"
            script = f"test -f {root}/python/.done || ({pip} && touch {root}/python/.done)"
            res = await env.exec(f"flock {root}.lock sh -c {quote(script)}", timeout_sec=600)
            if res.return_code:
                raise RuntimeError(f"package setup failed: {(res.stdout or '') + (res.stderr or '')}")
        self.installed.add(agent.name)

    async def call(self, tool_name, args, agent):
        # A model's malformed call (`bash` without a command, ...) is the model's tool error, never the team's.
        try:
            return await self.serve(tool_name, args, agent)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc

    async def serve(self, tool_name, args, agent):
        if tool_name != "bash":
            return await super().call(tool_name, args, agent)
        # SandboxWorld's bash, run with the member's Legion environment.
        env = self.context.environment_for(agent)
        if agent.name not in self.installed:
            await self.install(env, agent)
        self.log.append(
            {"agent": agent.name, "tool": tool_name, "target": str(args["command"])[:200], "t": time.time()}
        )
        # Between rounds, teammates wait for this member without running, so nobody can post until it finishes its round.
        if str(args["command"]).strip().startswith("legion-tool message_board.wait") and not any(
            self.context.member(name).running for name in self.context.member_names() if name != agent.name
        ):
            return f"exit 0\n{WAIT_NOTE}"
        # Kill the command inside the sandbox when it times out, and cap its memory: the exec timeout only stops waiting,
        # and rootless Docker does not enforce the task's memory limit, so a runaway script could take the whole node.
        seconds = min(int(args.get("timeout", self.timeout_s)), self.timeout_s)
        wrapped = f"ulimit -v {self.bash_memory_kb}; timeout -s KILL {seconds} bash -c {quote(args['command'])}"
        res = await env.exec(wrapped, env=self.bindings[agent.name], timeout_sec=seconds + 30)
        out = (res.stdout or "") + (("\n[stderr]\n" + res.stderr) if res.stderr else "")
        if res.return_code in (124, 137):
            out += f"\n\nCommand timed out after {seconds} seconds"
        out = out[-self.max_output :]
        return f"exit {res.return_code}\n{out}"

    def snapshot(self):
        """
        The commands; then, as at the end of a Legion run, the team's resources are exported (its board's messages in
        `resources/message_board/board.jsonl` of its directory under `boards`) and stopped. Every member's copy asks.
        """
        if self.resources is not None and self.finishing is None:
            self.finishing = asyncio.get_running_loop().create_task(self.resources.finish())
        return {"log": self.log}
