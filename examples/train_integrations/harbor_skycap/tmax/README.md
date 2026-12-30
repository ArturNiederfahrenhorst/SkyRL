# Tmax: training terminal agents

[Tmax](https://arxiv.org/abs/2606.23321) (Ivison et al.) is an open RL recipe for terminal agents: 13,565 generated
terminal tasks, each a Docker image with a verifier, and a small bash-tool harness, Vanillux2. This recipe reproduces
Tmax v1.1's 4B model through [skycap](../README.md): Qwen3.5-4B, full fine-tuning, 500 steps of fully async DPPO.

| Terminal-Bench 2.0, 89 tasks x 3 trials | Score |
| --- | --- |
| Qwen3.5-4B | 14.6% |
| This recipe, step 500 | **24.0%** |
| Tmax's released 4B model | 24.0% |

All three were measured with the same setup (one standard error is about 4 points). Paired over tasks, the recipe gains
8.6 points over the base model (95% CI 3.9 to 13.7), the gain Tmax reports. The run used vLLM 0.33 and Ray 2.57; its
training metrics are in W&B, in three parts because it was restarted twice:
[steps 1-144](https://wandb.ai/sky-posttraining-uc-berkeley/skycap-tmax/runs/jd6qhu9f),
[146-232](https://wandb.ai/sky-posttraining-uc-berkeley/skycap-tmax/runs/sc9yopr0),
[231-500](https://wandb.ai/sky-posttraining-uc-berkeley/skycap-tmax/runs/b7bs31cx).

## Run it

You need a Ray cluster with 4 nodes of 8 B200s, storage that all nodes share, and a [Daytona](https://www.daytona.io)
account that can run several hundred sandboxes at once.

1. Write an env file at a path every node can read. Ray repeats the `uv run` command on each worker, `--env-file`
   included, so this is also the place for your cluster's network settings:

   ```bash
   # /mnt/cluster_storage/tmax/tmax.env
   DAYTONA_API_KEY=...
   WANDB_API_KEY=...
   # Only if your nodes need them, e.g. for NCCL over InfiniBand:
   # NCCL_NET=IB
   # NCCL_IB_HCA=^mlx5_bond_0
   ```

   Variables already set in your shell win over the file. Don't name it `.env` inside the repository: that name is in
   `.gitignore`, so Ray would not ship it to the workers.

2. Download the tasks (once):

   ```bash
   uv run --isolated --no-project --with huggingface_hub --with pyyaml \
     examples/train_integrations/harbor_skycap/tmax/prepare_tmax.py --output-dir /mnt/cluster_storage/tmax/data
   ```

3. Train, from the cluster's head node:

   ```bash
   ENV_FILE=/mnt/cluster_storage/tmax/tmax.env bash examples/train_integrations/harbor_skycap/tmax/run_tmax.sh
   ```

   Checkpoints (every 5 steps), Hugging Face exports (every 50), trials and logs go to
   `/mnt/cluster_storage/tmax/runs/tmax-qwen3.5-4b`. The same command resumes from the latest checkpoint.
   `STORAGE_ROOT` moves everything, `RUN_NAME` starts another run.

4. Evaluate an export on Terminal-Bench 2.0, on one node with 8 GPUs:

   ```bash
   ENV_FILE=/mnt/cluster_storage/tmax/tmax.env bash examples/train_integrations/harbor_skycap/tmax/run_tb2_eval.sh \
     /mnt/cluster_storage/tmax/runs/tmax-qwen3.5-4b/exports/global_step_500/policy
   ```

   Harbor prints the mean reward; a trial that failed counts as 0. Run it on `Qwen/Qwen3.5-4B` too, for the baseline.

To try the recipe on one node with 8 GPUs first:

```bash
ENV_FILE=... RUN_NAME=tmax-smoke STEPS=2 NUM_GPUS_PER_TRAIN_NODE=4 NUM_INFERENCE_ENGINES=4 MAX_CONCURRENCY=64 \
  bash examples/train_integrations/harbor_skycap/tmax/run_tmax.sh generator.n_samples_per_prompt=8
```

The recipe is Megatron only: Qwen3.5's 248k-token vocabulary needs `trainer.fused_lm_head_logprob`, which the FSDP
backend rejects.

If GitHub starts refusing the lock's GitHub-hosted wheels (HTTP 403) when every Ray worker runs `uv run`, add `--frozen`
to the scripts' `uv run` lines, so uv uses `uv.lock` as it is.

## What sets the speed

The sandboxes do, not the GPUs. A step trains 8 groups whose 32 samples didn't all score the same and replaces the
others, so it uses 500 to 800 trials of 5 to 10 minutes each. In our run a step took about 7 minutes with 256
sandboxes and under 5 with 512; the last half ran with 768 on a third inference node. `MAX_CONCURRENCY` sets the number
of sandboxes; lower it if Daytona starts to reject them (`DaytonaTimeoutError`, `SandboxBuildFailedError`). If your key
may create snapshots, `harbor_trial_config.environment.kwargs.auto_snapshot=true` builds each task's image once instead
of once per sandbox.

## How it follows Tmax

| Setting | Value |
| --- | --- |
| Loss | DPPO with binary TV, δ 0.1, importance weights capped at 10, `token_mean`, mean-centered GRPO advantages |
| Optimizer | AdamW, LR 1e-6, no weight decay |
| Batch | 8 tasks x 32 samples, at most 4 steps old; groups with equal scores are replaced (`sample_full_batch`) |
| Limits | 67,584 tokens of context, 16,384 per reply, 64 model calls, each task's 600 s |
| Limit hits | reward 0 for a timeout or a run that never submits (`train_timeouts`, `require_submission`) |
| LM head | fp32 logits in the trainer and in vLLM, which removes the largest logprob gaps between them |

**The agent.** `TmaxTrainingAgent` (`tmax_agent.py`) is Tmax's Vanillux2 with the command limits of Tmax's training
environment: each command runs in its own session with 2 GiB of address space and a 120 s deadline that ends the run.
A command that starts a server in the background returns at once instead of blocking the sandbox until the trial times
out. It runs in the generator's process, so it needs no `skycap.exposure`, and it reads parsed tool calls, so the
recipe sets `skycap.use_raw_content=false`.

**The tasks.** `prepare_tmax.py` pins Tmax v1.1, OpenThoughts-TBLite and Terminal-Bench 2.0 to fixed revisions. It
deletes each Tmax task's `docker-compose.yaml`, which only repeats the Dockerfile's platform but would make Harbor run
Docker inside every Daytona sandbox.

**Known differences.** Training uses Qwen's chat template; Tmax's copy keeps the thinking of earlier turns after a new
user message. Sandboxes get 2 CPUs, where Tmax sets no limit.
