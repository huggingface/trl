# The AoPS tasks' image (python:3.12-slim) with the math libraries agents reach for. Without them, agents write
# pure-Python loops that run into the bash timeout. Build once on the node: see README.md.
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.5.5 scipy==1.18.1 sympy==1.14.0 mpmath==1.3.0
