# Roadmap

| Priority | Deliverable | Decision |
| --- | --- | --- |
| 1. Compare session latency | Replay the eight public conversations on the 48 GB M4 Pro against servers that support each trace's protocol. | Publish paired turn latency, session duration, truncations and losing cases before choosing an optimization. |
| 2. Measure restart reuse | Record same-day and next-day restarts. Measure how many tokens still match and can be restored exactly. | Prototype disk caching if at least two clients typically recover 8K tokens and half the prompt. Require a 20× speedup over prefill on a 30K-token restore on both aliases. |

Shared prefill depends on traces showing overlapping work after lane scheduling. New model aliases need measured context capacity, numerical agreement and real-client task results. Two-Mac pools and smaller hardware need physical measurements.

[Benchmark method](https://hupe1980.github.io/mrun/docs/benchmarks/#method) · [Qualification and hardware reports](CONTRIBUTING.md)
