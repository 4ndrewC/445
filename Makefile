# Project root. Cluster workflow: see ml/RUNBOOK.md (training happens only on the cluster).
include cluster.mk

PY := ml/.venv/bin/python

.PHONY: help test dry prep study search results-local demo
help: cluster-help
	@echo "project: make test | dry (laptop: tests + dry run, no fitting) | prep | study | demo (stm32-fft)"
test:  ; NO_FIT=1 $(PY) -m pytest -q ml/tests
dry:   ; NO_FIT=1 $(PY) ml/study.py dry-run
prep:  ; $(CLUSTER) submit $(JOBDIR)/prep.slurm
search: ; $(JOBDIR)/submit_search.sh
study: ; $(CLUSTER) submit $(JOBDIR)/study.slurm
results-local: ; $(PY) ml/aggregate.py && cat ml/results/RESULTS.md
demo:  ; $(MAKE) -C stm32-fft demo NOBOARD=1
