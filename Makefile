# AUX — one command per artefact. Everything is reproducible from `config.yaml`.
PY := PYTHONPATH=. python3

.PHONY: help install test build eval demo guardrails judge cost cv all real clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install:      ## install dependencies
	pip install -r requirements.txt

test:         ## run the test suite (no data download required)
	$(PY) -m pytest

build:        ## build the processed dataset from config.data.source
	$(PY) -m auxrec.cli build --force

eval:         ## the offline model ladder -> results/lift_table.md
	$(PY) -m auxrec.cli eval

demo:         ## five natural-language queries end to end
	$(PY) -m auxrec.cli demo

guardrails:   ## prompt-injection suite -> results/guardrail_report.md
	$(PY) -m auxrec.cli guardrails

judge:        ## grade the 25 eval prompts -> results/judge_calibration.md
	$(PY) -m auxrec.cli judge

cost:         ## per-query cost and p95 latency from the LLM trace
	$(PY) -m auxrec.cli cost

cv:           ## print the CV bullet with numbers read from results/summary.json
	$(PY) -m auxrec.cli cv-bullet

all: test eval demo guardrails judge cost cv   ## everything, on whatever source config names

real:         ## the run whose numbers are CV-eligible (needs MPD in data/raw/)
	@grep -q '^  source: mpd' config.yaml || \
	  (echo "!! set 'source: mpd' in config.yaml first — see docs/RUNBOOK.md"; exit 1)
	$(PY) -m auxrec.cli eval --force
	$(PY) -m auxrec.cli cv-bullet

clean:
	rm -rf data/processed results/*.npz results/*.json results/*.md results/llm_trace.jsonl
