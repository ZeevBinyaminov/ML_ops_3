SHELL := /bin/bash
-include .env

CONFIG ?= baseline
CONCURRENCY ?= 4
REQUESTS ?= 30
WARMUP ?= 3
SPLIT ?= eval+custom
REPEATS ?= 2
CASES ?=
PROFILE ?= cpu
LLM ?= ollama
USER_ID ?= alice
MODEL ?= $(or $(LLM_MODEL),qwen2.5:7b-instruct)

COMPOSE_FILES := -f docker-compose.yml
ifeq ($(PROFILE),gpu)
COMPOSE_FILES += -f docker-compose.gpu.yml
endif
COMPOSE_PROFILES_ARG := $(if $(filter ollama,$(LLM)),--profile llm,)
COMPOSE := docker compose $(COMPOSE_FILES) $(COMPOSE_PROFILES_ARG)
TOOLS := $(COMPOSE) --profile tools run --rm tools
GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)$(shell git diff --quiet 2>/dev/null || echo -dirty)
export GIT_COMMIT

.PHONY: env up down clean health seed test eval load llm-pull switch reindex-memory reindex-kb release-check \
        release-check-live export-traces faults-demo demo-update chat summary logs ps validate judge-review

env:
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")

up: env
	$(COMPOSE) up -d --build --wait postgres qdrant phoenix domain app $(if $(filter ollama,$(LLM)),ollama,)
	@$(MAKE) --no-print-directory health || true

down:
	$(COMPOSE) down

clean:
	@echo "Removes containers and volumes of the nimbus-hw3 project only (Postgres, Qdrant, Phoenix data, Ollama models)."
	$(COMPOSE) --profile tools down -v --remove-orphans
	rm -rf results/traces/raw

ps:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f --tail=100 app domain

health: env
	@$(COMPOSE) exec -T app python -m nimbus.agent.admin health

validate:
	python3 tools/validate_data.py

seed: env
	$(COMPOSE) exec -T domain python -m nimbus.domain.seed
	$(COMPOSE) exec -T app python -m nimbus.agent.admin seed

llm-pull: env
	$(COMPOSE) exec -T ollama ollama pull $(MODEL)

test: env
	$(COMPOSE) build domain
	$(TOOLS) pytest -q

switch: env
	@sed -i.bak 's/^ACTIVE_CONFIG=.*/ACTIVE_CONFIG=$(CONFIG)/' .env && rm -f .env.bak
	$(COMPOSE) up -d --wait app
	@$(COMPOSE) exec -T app python -c "import urllib.request,json; print(json.load(urllib.request.urlopen('http://127.0.0.1:8000/health')))"

eval: switch
	$(TOOLS) python -m evalkit.runner --config $(CONFIG) --split $(SPLIT) --repeats $(REPEATS) $(if $(CASES),--cases $(CASES),)

load: switch
	$(TOOLS) python -m evalkit.load --config $(CONFIG) --concurrency $(CONCURRENCY) --requests $(REQUESTS) --warmup $(WARMUP)

faults-demo: env
	$(TOOLS) python -m evalkit.faults_demo

summary: env
	$(TOOLS) python -m evalkit.summarize --runs $(RUNS) $(if $(LOADS),--load $(LOADS),) --out results/summary.md

export-traces: env
	$(TOOLS) python -m evalkit.export_traces $(if $(RUN),--eval-run $(RUN),) $(if $(FAULTS),--faults $(FAULTS),)

reindex-memory: env
	$(COMPOSE) exec -T app python -m nimbus.agent.admin reindex-memory

reindex-kb: env
	$(COMPOSE) exec -T app python -m nimbus.agent.admin reindex-kb

demo-update: env
	$(COMPOSE) exec -T app python -m nimbus.agent.admin demo-update

release-check: env
	$(COMPOSE) build domain
	@mkdir -p results/release
	$(TOOLS) pytest -q --junitxml=results/release/offline-$(GIT_COMMIT).xml

release-check-live: env
	$(MAKE) --no-print-directory eval CONFIG=$(CONFIG) SPLIT=release REPEATS=1
	$(TOOLS) python -m evalkit.release --candidate $$(ls -d results/eval/$(CONFIG)/*-release | tail -1) \
		$(if $(BASELINE_RUN),--baseline $(BASELINE_RUN),) $(if $(LOADS),--load $(LOADS),)

chat: env
	$(COMPOSE) exec app python -m nimbus.cli --user $(USER_ID)

judge-review: env
	$(TOOLS) python -m evalkit.judge_review --runs $(RUNS)
