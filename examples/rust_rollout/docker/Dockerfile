# The sandbox image: Python 3.12 with math libraries, Legion's board tools (`legion-tool`) and rr-agent, the exec agent
# the engine starts as each sandbox's command. Build from this directory after `make agent` copies rr-agent here.

# Legion's tool bundle with the three board tools, built with Legion's own builder
FROM python:3.12 AS legion
RUN pip install --no-cache-dir "legion @ git+https://github.com/huggingface/legion@c842fc6cc908abd0b9aeb83d5e7528a89a4fcf39"
RUN python -c "from pathlib import Path; import legion.harbor; from legion.harbor.tools.bundle import build_tool_bundle; \
build_tool_bundle(Path(legion.harbor.__file__).parent / 'builtin' / 'tools', \
['message_board.post', 'message_board.read', 'message_board.wait'], Path('/legion-tools.tar.gz'))"

FROM python:3.12-slim
# Without these, agents write pure-Python loops that run into the bash timeout
RUN pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 sympy==1.14.0 mpmath==1.3.0
# Installed as Legion installs it before a member's first command: /opt/legion-tools, `legion-tool` on the PATH
COPY --from=legion /legion-tools.tar.gz /opt/legion-tools.tar.gz
RUN mkdir -p /opt/legion-tools && python3 -m tarfile -e /opt/legion-tools.tar.gz /opt/legion-tools \
 && rm /opt/legion-tools.tar.gz && chmod -R a+rX /opt/legion-tools \
 && ln -sf /opt/legion-tools/bin/legion-tool /usr/local/bin/legion-tool
COPY rr-agent /opt/rr/rr-agent
