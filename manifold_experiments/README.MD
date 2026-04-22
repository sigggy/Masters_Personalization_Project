# Experiments Overview

This package contains the experiment runners, shared utilities, and post-run analysis tooling for the personalization benchmark.

The package name on disk is `manifold_experiments`. Use that exact module path in commands and imports.

## Package Layout

- `main.py` - top-level CLI registry for experiment modes.
- `common/` - shared database context, logging, metrics, prompt helpers, and LLM clients.
- `rag/` - retrieval-augmented prompting baseline.
- `main_experiment/` - combined benchmark that compares baseline, RAG, LoRA, and agent methods.
- `agent_experiment/` - agent-only evaluation pipeline.
- `adapter_params/` - per-user adapter hyperparameter sweep runs.
- `persistent_training/` - durable per-user training, artifact validation, and repair utilities.
- `persistent_experiment/` - evaluation code for persisted adapters and related comparisons.
- `data/` - log summarization, graph generation, and static analysis scripts.

## Running Experiments

Run experiments through the module CLI:

```bash
python -m manifold_experiments --mode <rag|main_experiment|agent_experiment|adapter-params|persistent-training|persistent_experiment> --log-dir /path/to/run_dir
```

Background pattern:

```bash
nohup python -m manifold_experiments --mode <mode> --log-dir /path/to/run_dir > run.log 2>&1 &
```

## Common Commands

Run the main comparison benchmark:

```bash
python -m manifold_experiments --mode main_experiment --log-dir ./manifold_experiments/main_experiment/logs/
```

Run the agent-only benchmark:

```bash
python -m manifold_experiments --mode agent_experiment --log-dir ./manifold_experiments/agent_experiment/logs/
```

Run the adapter sweep:

```bash
python -m manifold_experiments --mode adapter-params --log-dir ./manifold_experiments/adapter_params/logs/
```

Run persistent training:

```bash
python -m manifold_experiments --mode persistent-training --log-dir ./manifold_experiments/persistent_training/logs/
```

Run the persistent-adapter evaluation:

```bash
python -m manifold_experiments --mode persistent_experiment --log-dir ./manifold_experiments/persistent_experiment/logs/
```

## Summarizing Experiment Runs

Summarize a main experiment run:

```bash
python -m manifold_experiments.data --experiment main_experiment --log-dir /path/to/log_dir
```

Summarize a RAG run:

```bash
python -m manifold_experiments.data --experiment rag --log-dir /path/to/log_dir
```

Run the graph-generation CLI:

```bash
python -m manifold_experiments.data \
  --experiment <rag|main_experiment|agent_experiment|persistent_experiment> \
  --mode <all|round|comments|methods|method_accuracy|method_improvement|persistent_option1|persistent_option2> \
  --log-dir /path/to/experiment_run_dir
```
