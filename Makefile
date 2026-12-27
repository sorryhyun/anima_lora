# Thin dispatcher → tasks.py. tasks.py is the source of truth; this file just
# forwards `make <target> -- <flags>` to `python tasks.py <target> <flags>`.
#
# Make-line variables (PRESET=low_vram, REF_IMAGE=foo.png, ARTIST=sincos,
# METHOD=lora, MODEL_DIR=..., ADAPTER_DIR=..., MULTIPLIER=...,
# EC_SCALE=..., PROMPT="...", NEG="...",
# RUN=..., ALL=1, JSONL=1, GUI_PRESETS=..., PROFILE_STEPS=3-5,
# SPECTRUM=1) are exported as env vars so tasks.py picks them up.
#
# Extra training/inference flags go after a `--`: `make lora -- --network_dim 32`
# (scripts/make_passthrough.mk), or in ARGS="--network_dim 32".
# See `make help` (or `python tasks.py --help`) for the full command list.

.DEFAULT_GOAL := help
.SUFFIXES:
MAKEFLAGS += --no-builtin-rules

# Use the repo venv's interpreter when it exists, so `make` works without
# activating the venv; fall back to whatever `python` is on PATH. Override with
# `make PY=/path/to/python <target>`.
ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif
PY := $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)

# Export every make-line variable to subprocesses.
export

include scripts/make_passthrough.mk

.PHONY: help FORCE
help:
	@$(PY) tasks.py --help

# FORCE has no recipe, so it's always considered out-of-date — used as a
# dependency of the catch-all so make doesn't skip targets that share a name
# with an existing file/dir (e.g. `preprocess`, `gui`).
FORCE:

# Stop GNU Make's implicit "remake the Makefile" check from going through the
# catch-all (which would otherwise try `python tasks.py Makefile`).
Makefile: ;

# Catch-all: any other target is forwarded straight to tasks.py.
%: FORCE
	@$(if $(is_tail_word),:,$(PY) tasks.py $@ $(ARGS) $(TAIL))
