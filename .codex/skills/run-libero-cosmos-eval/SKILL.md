---
name: run-libero-cosmos-eval
description: Run or debug RLinf LIBERO evaluations that use an EGL Docker container and online Cosmos conditioning, including PI0.5 World Pilot or RECAP evaluations. Use for launch, resume, GPU planning, seed sweeps, and Cosmos startup failures in this repository; do not use for evaluations without LIBERO or online Cosmos.
---

# Run LIBERO Online-Cosmos Evaluations

Use the repository's existing evaluation configs and runners. Preserve the
requested checkpoint, GPU set, seeds, trial count, and output directory. Do not
silently fall back from EGL to OSMesa or disable Cosmos/RECAP to make a run
start.

## Before launch

1. Check the selected GPUs with `nvidia-smi`. Do not launch onto occupied GPUs
   or allow memory usage to approach 100%.
2. Run Docker processes as UID/GID 1022 (`wanshan`), not root. Root may be used
   only for the container-local linker-cache update below.
3. Confirm the checkpoint, normalization statistics, Cosmos policy/base model,
   and Cosmos Python interpreter all exist.
4. Compose the Hydra config with `--cfg job --resolve`; verify the requested
   GPU placement, task count, trials per task, action chunk, CFG scale, and
   online-Cosmos switches.
5. If comparing arms, match environment concurrency, horizon, fixed reset
   ordering, and seeds. Changing `runner.eval_seed` changes PI0.5 sampling;
   also set `rollout.online_world_pilot.seed` to the same value. LIBERO
   environment seed 0 and ordered reset IDs keep initial states fixed.

## Required EGL-container preflight

The minimal `egl-docker:550.163.01` image exposes the NVIDIA driver but its
dynamic-linker cache may omit CUDA libraries installed inside the Cosmos
virtual environment. This makes Transformer Engine fail before Cosmos starts:

```text
RuntimeError: Cosmos subprocess exited with code 1
CalledProcessError: ldconfig -p | grep 'libnvrtc'
```

After every creation of `egl_docker`, and before launching an online-Cosmos
evaluation, register the existing NVIDIA library directories inside that
temporary container:

```bash
docker exec -u root egl_docker bash -lc '
  find /home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/\
lib/python3.10/site-packages/nvidia \
    -mindepth 2 -maxdepth 2 -type d -name lib -print0 \
  | xargs -0 ldconfig
'
```

This is a container mutation and requires the normal execution approval. The
cache is ephemeral and must be rebuilt when the container is recreated.
`LD_LIBRARY_PATH` alone is not a sufficient workaround because Transformer
Engine explicitly queries `ldconfig -p`.

Verify the exact Cosmos interpreter before starting the expensive evaluation:

```bash
docker exec -u 1022:1022 egl_docker \
  /home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/bin/python \
  -c 'import transformer_engine; print("transformer_engine import OK")'
```

Do not launch until this succeeds. If the interpreter path differs, derive the
corresponding `site-packages/nvidia/*/lib` directories from that environment
instead of registering an unrelated CUDA installation.

PyOpenGL warnings that `libOpenGL.so.0` cannot be loaded are nonfatal in the
known EGL setup when workers continue through `libEGL`, GPU allocations appear,
and trial logs begin. Treat them as fatal only if followed by an EGL traceback
or stalled environment initialization. Do not confuse this warning with the
fatal missing-NVRTC error.

## Launch and monitor

- Prefer resumable runners that skip only result files validated as `passed`.
- Stop the sweep on the first invalid or missing result; never advance through
  all seeds after a broken initialization.
- Put a hard wall-clock timeout around each evaluation. In this setup, use one
  hour for the baseline and two hours for online-Cosmos RECAP unless measured
  runtimes justify another bound. A dead Ray worker can otherwise leave the
  remaining collective ranks waiting indefinitely with 0% GPU utilization.
- During startup, confirm rollout workers occupy only the requested GPUs.
- Four concurrent Cosmos workers may exceed the default 240-second startup
  timeout while loading checkpoints from shared storage. If logs show model
  loading followed by `Timed out waiting for Cosmos subprocess startup`, use a
  600-second startup timeout and retry in a clean container. This changes only
  initialization tolerance, not model behavior.
- For an online-Cosmos arm, confirm one Cosmos value-server subprocess per
  rollout rank and nonzero query counts in the final result.
- Preserve completed results when repairing an environment failure, then
  resume rather than rerunning validated jobs.

Accept a LIBERO-10 result only when it contains exactly 500 trajectories and
exactly 50 trajectories for each task 0--9. Keep each arm/seed in a separate
directory and report mean, standard deviation, paired per-seed deltas, and
per-task means.

For the verified CoEva self-rollout experiment, read
`reports/pi05_coeva_libero10_self_recap_exact_result.md`. Its matched runner is
`evaluations/run_pi05_coeva_libero10_self_recap_multiseed.sh`.
