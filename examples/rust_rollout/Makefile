# Builds for the example. CARGO and PYTHON can point at a specific toolchain and venv.
CARGO  ?= cargo
PYTHON ?= python
MUSL   := x86_64-unknown-linux-musl

.PHONY: wheel agent image

wheel:  ## the `rollout_engine` Python module (abi3 wheel, Python >= 3.10), installed into PYTHON's environment
	uvx --from 'maturin>=1.8,<2' maturin build --release -m crates/py/Cargo.toml -i $(PYTHON) -o dist
	uv pip install --python $(PYTHON) --reinstall dist/rollout_engine-*.whl

agent:  ## rr-agent, the static exec agent baked into the sandbox image
	$(CARGO) build --release -p agent --target $(MUSL)
	cp target/$(MUSL)/release/rr-agent docker/rr-agent

image: agent  ## the sandbox image `rust-rollout-sandbox`
	docker build -t rust-rollout-sandbox docker
