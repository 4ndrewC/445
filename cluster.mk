# Cluster shortcuts. Included by the root Makefile (`include cluster.mk`). Run from the project root.
# Only `connect` is interactive (password + Duo); everything else reuses that login.
# Variables: JOB=<slurm id>  RUN=<checkpoint run id>  CMD="<command>"  ARGS="<extra args>"  N=<lines>
CLUSTER := ml/tools/cluster.sh
JOBDIR  := ml/cluster/jobs
N ?= 80

.PHONY: cluster-help connect status disconnect push setup accounts smoke dryrun train queue logs follow \
        wait wait-pull cancel jobs-log remote pull pull-list pull-latest pull-run pull-dry pull-results \
        results pull-all need-job

cluster-help:
	@echo "login:   make connect | status | disconnect"
	@echo "setup:   make push | setup | accounts | smoke"
	@echo "run:     make dryrun | train  (train = dry run, then the study gated on it)"
	@echo "watch:   make queue | logs JOB=id [N=200] | follow JOB=id | wait JOB=id | wait-pull JOB=id | cancel JOB=id | jobs-log"
	@echo "         make remote CMD='ls -la'   (login node, quick checks only)"
	@echo "results: make pull-results | results | pull-list | pull | pull-latest | pull-run RUN=id | pull-dry | pull-all"

need-job:
	@test -n "$(JOB)" || { echo "give a job id: make $(MAKECMDGOALS) JOB=<id>"; exit 2; }

connect:    ; $(CLUSTER) connect
status:     ; $(CLUSTER) status
disconnect: ; $(CLUSTER) disconnect
push:       ; $(CLUSTER) push
setup:      ; $(CLUSTER) setup
accounts:   ; $(CLUSTER) accounts
smoke:      ; $(CLUSTER) submit $(JOBDIR)/smoke.slurm
dryrun:     ; $(CLUSTER) submit $(JOBDIR)/dryrun.slurm
train:      ; $(JOBDIR)/submit_all.sh $(ARGS)
queue:      ; $(CLUSTER) queue
logs: need-job      ; $(CLUSTER) logs $(JOB) -n $(N)
follow: need-job    ; $(CLUSTER) logs $(JOB) -f
wait: need-job      ; $(CLUSTER) wait $(JOB)
wait-pull: need-job ; $(CLUSTER) wait $(JOB) --pull
cancel: need-job    ; $(CLUSTER) cancel $(JOB)
jobs-log:
	@cat ml/cluster/jobs.log 2>/dev/null || echo "no jobs submitted from this laptop yet"
remote:
	@test -n "$(CMD)" || { echo "give a command: make remote CMD='ls -la'"; exit 2; }
	$(CLUSTER) run $(CMD)
pull:         ; ml/tools/pull_checkpoints.sh $(ARGS)
pull-list:    ; ml/tools/pull_checkpoints.sh --list
pull-latest:  ; ml/tools/pull_checkpoints.sh --latest
pull-dry:     ; ml/tools/pull_checkpoints.sh --dry-run
pull-run:
	@test -n "$(RUN)" || { echo "give a run id: make pull-run RUN=<id> (make pull-list)"; exit 2; }
	ml/tools/pull_checkpoints.sh --run $(RUN)
pull-results: ; ml/tools/pull_results.sh $(ARGS)
results:
	@cat ml/results/RESULTS.md 2>/dev/null || echo "no RESULTS.md yet (make pull-results)"
pull-all: pull-results pull
