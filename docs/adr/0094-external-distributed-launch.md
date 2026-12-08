# ADR 0094: Launch external trainers through the shared host policy

Status: accepted
- Implementation: planned; rebuild design gate precedes implementation.

## Context

External code needs explicit execution environments on every host. Copying the
PoC launcher would fork upstream's rendezvous fixes and NCCL transport policy,
and an unrestricted host check could expose the operator's environment.

## Decision

- WALDO launches every process from the verified read-only source checkout.
  Use an empty environment plus a recorded allowlist and the pinned
  `$ENV/bin/python -E -s -m <module> <command>` (or pinned script entrypoint).
  Stdout carries protocol frames only; diagnostics use stderr.
- Profiles are single-process Python and distributed torchrun. The latter
  reuses upstream hostfile/Fuzzball orchestration, stage acknowledgements,
  verified staging, cleanup and resume handoff, with node-local token streams.
  Hostnames and world shape are run evidence, never portable plan identity.
- Every environment-code invocation, including distributed host checks, uses
  the same environment allowlist and controlled cwd (M2). Checking readiness
  is not permission to inherit WALDO's credentials or Python search paths.
- One NCCL helper serves native and external launchers without changing native
  behavior. Explicit multi-host HCA policy enables DMA-BUF and defaults GDR
  level to SYS; model.nccl.gdr-level may select another level or delegate with
  auto. Without an HCA, RDMA remains disabled.
- The helper removes inherited minimum/maximum channel settings and requests
  at least eight channels for multi-node HCA runs, consistently on every host.
  Preserve upstream's native 128 MiB multi-node DDP bucket policy; external
  trainer bucket choices remain resolved trainer/runtime evidence.
- Requested transport is not observed transport. Reuse upstream NCCL diagnostic
  capture where supported and report unavailable observations honestly; do not
  infer GPUDirect from an HCA setting or promise external diagnostic support.
- Environment cache verification covers ownership, permissions, independently
  trusted installed bytes and bytecode (M1/F1); inherited .pyc is not trusted.
  Use golang.org/x/crypto >= v0.56.0. The Qwen3 reference is re-locked with
  torch >= 2.10 and transformers >= 5.3 (M4), separately for supported platforms.

## Consequences

- Shared native launch tests must retain their behavior. External qualification
  includes two GPUs and repeated hostfile startup/acknowledgement tests.
- Python fixtures share one interpreter helper requiring Python >= 3.11,
  pip and venv, recording the version, honoring WALDO_APPLICATION_PYTHON,
  and reporting a clean skip when unavailable. A skip is not a pass.
- Allowlisting limits accidental exposure; it does not sandbox malicious
  same-user code. Private checkpoints and launch evidence remain run-scoped.
- Builds on [0090](0090-torchtitan-gpudirect-default.md),
  [0091](0091-size-multinode-ddp-buckets.md) and
  [0072](0072-node-local-prepared-training-streams.md); external identity is
  specified in [0092](0092-external-trainer-contract-and-identity.md).
