# Experiment scheduling

Keep the GPU on useful experiment work whenever an authorized job is ready. Overlap CPU-only stages and data preparation with GPU work. Respect device locks, memory and disk headroom, held-out split gates and publication order. Check live processes and checkpoint progress before restarting a job.

For `12.12_v5`, use `bash run_v5_parallel.sh status` to inspect the queue and `bash run_v5_parallel.sh` to start or resume it. See [the handoff protocol](PROVENANCE_v5.md#handoff-and-restart).
