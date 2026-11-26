# FaultIQ: reproducible pipeline for Apple Silicon (MLX). No Docker; everything runs in ./.venv.
#
#   make              same as `make help`
#   make setup        create .venv and install the pinned requirements.txt
#   make data         rebuild + validate the datasets (verified against mlx_data/SHA256SUMS)
#   make train        retrain the winning config (run2_r8_lr2e4) under a NEW run name
#   make sweep        full 3-run hyperparameter sweep (refuses to overwrite unless FORCE=1)
#   make eval         benchmark base + deployed adapter, compare, verify the inference engine
#   make serve        start the FastAPI server on http://127.0.0.1:8000
#   make bench        serving latency / concurrency benchmark
#
# Safe by default: none of these overwrite the trained adapters in ./adapters/ or the published results
# in ./eval/. Training writes to a separate run name, eval writes to eval/repro/, and promotion is opt-in
# with PROMOTE=1.

SHELL := /bin/bash
.DEFAULT_GOAL := help
.NOTPARALLEL:

# ---- settings (override on the command line, e.g. `make eval LIMIT=10`) ---------------------------
PYTHON    ?= python3.11                 # interpreter used to create .venv
VENV      := .venv
PY        := $(VENV)/bin/python
PIP       := $(VENV)/bin/pip

RUN       ?= run2_r8_lr2e4              # winning configuration (configs/$(RUN).yaml)
RUN_NAME  ?= $(strip $(RUN))_repro      # run name for `make train` (never the original run's name)
ADAPTER   ?= adapters                   # deployed adapter evaluated by `make eval`
EVAL_DIR  ?= eval/repro                 # where `make eval` writes its results
LIMIT     ?=                            # e.g. LIMIT=10 for a quick eval on the first 10 rows per dataset
QUICK     ?= 0                          # QUICK=1: verify_inference.py --quick (10 rows instead of 124)
PROMOTE   ?= 0                          # PROMOTE=1: let the comparison promote a better adapter into adapters/
WANDB     ?= 0                          # WANDB=1: log the comparison to Weights & Biases
FORCE     ?= 0                          # FORCE=1: allow train/sweep to overwrite existing runs
HOST      ?= 127.0.0.1
PORT      ?= 8000
BENCH_ARGS?=                            # e.g. BENCH_ARGS="--levels 1 2 --requests 8"

RUN       := $(strip $(RUN))
RUN_NAME  := $(strip $(RUN_NAME))
ADAPTER   := $(strip $(ADAPTER))
EVAL_DIR  := $(strip $(EVAL_DIR))
LIMIT_ARG   := $(if $(strip $(LIMIT)),--limit $(strip $(LIMIT)))
QUICK_ARG   := $(if $(filter 1,$(strip $(QUICK))),--quick)
PROMOTE_ARG := $(if $(filter 1,$(strip $(PROMOTE))),,--no-promote)
WANDB_ARG   := $(if $(filter 1,$(strip $(WANDB))),,--no-wandb)
FORCED      := $(filter 1,$(strip $(FORCE)))

.PHONY: help setup freeze data data-verify train train-dry sweep sweep-dry \
        eval eval-base eval-finetuned eval-compare verify serve bench check-venv

help: ## Show this help
	@echo "FaultIQ pipeline (Apple Silicon / MLX). Usage: make <target> [VAR=value]"
	@echo
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo
	@echo "Variables: RUN=$(RUN)  RUN_NAME=$(RUN_NAME)  ADAPTER=$(ADAPTER)  EVAL_DIR=$(EVAL_DIR)"
	@echo "           LIMIT=<n>  QUICK=1  PROMOTE=1  WANDB=1  FORCE=1  HOST=$(HOST)  PORT=$(PORT)"
	@echo "Typical:   make setup && make data && make eval QUICK=1 && make serve"

# ---- environment ---------------------------------------------------------------------------------
setup: ## Create .venv (if missing) and install pinned requirements.txt
	@[ "$$(uname -m)" = arm64 ] || echo "warning: MLX needs Apple Silicon (arm64); this machine is $$(uname -m)"
	@if [ ! -x "$(PY)" ]; then echo "creating $(VENV) with $(strip $(PYTHON))"; $(strip $(PYTHON)) -m venv $(VENV); \
	 else echo "$(VENV) already exists ($$($(PY) --version))"; fi
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@$(PY) -c "import mlx.core as mx, mlx_lm; print('mlx', mx.__version__, '| mlx-lm', mlx_lm.__version__, '| device', mx.default_device())"

freeze: check-venv ## Re-export requirements.txt from the current .venv
	@{ echo "# FaultIQ pinned environment: exported from .venv with 'pip freeze' ($$($(PY) --version), macOS arm64 / Apple Silicon)."; \
	   echo "# mlx / mlx-metal need Apple Silicon. Regenerate with: make freeze"; \
	   $(PIP) freeze --exclude-editable | grep -vE '^-e |@ file://|^#'; } > requirements.txt
	@echo "wrote requirements.txt ($$(grep -vc '^#' requirements.txt) packages)"

check-venv:
	@[ -x "$(PY)" ] || { echo "no $(VENV) found; run 'make setup' first"; exit 1; }

# ---- data ----------------------------------------------------------------------------------------
data: check-venv ## Rebuild splits + gold benchmark from curated_bins/, validate configs, verify checksums
	@mkdir -p .cache && rm -rf .cache/mlx_data_backup && cp -Rp mlx_data .cache/mlx_data_backup
	@echo "backed up mlx_data/ -> .cache/mlx_data_backup/"
	$(PY) scripts/audit_curated_bins.py
	$(PY) scripts/build_mlx_splits.py
	$(PY) scripts/build_gold_benchmark.py
	$(PY) scripts/validate_configs.py
	@$(MAKE) --no-print-directory data-verify

data-verify: ## Check mlx_data/*.jsonl against the committed SHA256SUMS
	@cd mlx_data && if shasum -a 256 -c SHA256SUMS; then echo "data: byte-identical to the dataset used for training/eval"; \
	 else echo "data: CHECKSUM MISMATCH. The rebuilt data differs from the trained-on data."; \
	      echo "      restore with: rm -rf mlx_data && cp -Rp .cache/mlx_data_backup mlx_data"; exit 1; fi

# ---- training ------------------------------------------------------------------------------------
train: check-venv ## Retrain the winning config under RUN_NAME (default run2_r8_lr2e4_repro, ~45 min)
	@if [ -z "$(FORCED)" ] && { [ -e "experiments/$(RUN_NAME)/metrics.json" ] || [ -e "adapters/$(RUN_NAME)" ]; }; then \
	   echo "refusing: experiments/$(RUN_NAME) or adapters/$(RUN_NAME) already exists."; \
	   echo "use a new name (make train RUN_NAME=...) or overwrite it with FORCE=1"; exit 1; fi
	caffeinate -i $(PY) scripts/train_lora.py --config configs/$(RUN).yaml --run-name $(RUN_NAME)

train-dry: check-venv ## Validate the training command without training
	$(PY) scripts/train_lora.py --config configs/$(RUN).yaml --run-name $(RUN_NAME) --dry-run

sweep: check-venv ## Full 3-run sweep + promotion of the winner into adapters/ (~3 h; needs FORCE=1 if done)
	@if [ -z "$(FORCED)" ] && [ -e experiments/sweep_summary.csv ]; then \
	   echo "refusing: a completed sweep exists (experiments/sweep_summary.csv)."; \
	   echo "re-running retrains run1-3 in place and re-promotes into adapters/. Use FORCE=1 to proceed."; exit 1; fi
	caffeinate -i $(PY) scripts/run_sweep.py

sweep-dry: check-venv ## Validate all sweep configs and print the plan
	$(PY) scripts/run_sweep.py --dry-run

# ---- evaluation ----------------------------------------------------------------------------------
eval: eval-base eval-finetuned eval-compare verify ## Benchmark base + adapter, compare, verify (writes to EVAL_DIR, default eval/repro)
	@echo "eval: results in $(EVAL_DIR)/"

eval-base: check-venv ## Base-model benchmark -> EVAL_DIR/base_results.json
	$(PY) scripts/eval_benchmark.py --output $(EVAL_DIR)/base_results.json --label base $(LIMIT_ARG)

eval-finetuned: check-venv ## Deployed-adapter benchmark -> EVAL_DIR/<RUN>_results.json
	$(PY) scripts/eval_benchmark.py --adapter-path $(ADAPTER) --output $(EVAL_DIR)/$(RUN)_results.json \
	  --label $(RUN) $(LIMIT_ARG)

eval-compare: check-venv ## Base vs adapter comparison report (no promotion unless PROMOTE=1)
ifneq ($(LIMIT_ARG),)
	@echo "eval-compare: skipped (LIMIT=$(strip $(LIMIT)) results are a smoke test; the comparison needs full runs)"
else
	$(PY) scripts/eval_benchmark.py --compare --base $(EVAL_DIR)/base_results.json \
	  --candidates $(EVAL_DIR)/$(RUN)_results.json --out-dir $(EVAL_DIR) $(PROMOTE_ARG) $(WANDB_ARG)
endif

verify: check-venv ## Inference engine checks: parity with eval/, LoRA hot-swap, guardrails (QUICK=1 for fast)
	$(PY) scripts/verify_inference.py $(QUICK_ARG) --output $(EVAL_DIR)/inference_verification$(if $(QUICK_ARG),_quick).json

# ---- serving -------------------------------------------------------------------------------------
serve: check-venv ## Start the FastAPI server (docs at http://HOST:PORT/docs; Ctrl+C to stop)
	$(PY) scripts/serve.py --host $(HOST) --port $(PORT)

bench: check-venv ## Serving benchmark: P50/P95 at concurrency 1/2/4/8 + endpoint checks
	$(PY) scripts/benchmark_serving.py --port $(PORT) $(BENCH_ARGS)
