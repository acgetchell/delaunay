# Historical kernel comparisons

The [v0.8.3 benchmark guide](https://github.com/acgetchell/delaunay/blob/v0.8.3/benches/README.md)
records both investigations. Use the [benchmark guide](../../../benches/README.md)
for current workloads.

## Spherical distance

[Issue #610](https://github.com/acgetchell/delaunay/issues/610) compared the
corrected local distance calculation with the la-stack adapter in
[PR #642](https://github.com/acgetchell/delaunay/pull/642). In the original
procedure below, “current checkout” refers to the
[adapter revision](https://github.com/acgetchell/delaunay/tree/ca5d337ceda407bbf23829d787ccbbafe94a8f37) with its
original harness and lockfile. The local baseline uses only the earlier method.

To reproduce the #610 implementation comparison, prepare an isolated copy of
the current checkout, retaining its `benches/math_kernels.rs`, `Cargo.toml`,
and `Cargo.lock` for both runs. The corrected local revision predates this
benchmark group, so checking out that entire revision cannot produce the
required case IDs. Read its implementation with:

```bash
git --no-pager show \
  06284cfe4a699cc81bc1aa334524e5dcac438707:src/topology/spaces/spherical.rs
```

In the isolated copy, replace only `SphericalMetric::try_distance` with that
revision's complete method and remove the now-unused `VectorAngle` import.
Keep the current benchmark harness, canonical fixtures, dependency lockfile,
toolchain, and features unchanged. Run the command below from that copy to
save the corrected-local baseline; running it on the unchanged current adapter
would mislabel the baseline:

```bash
uv run --locked --group dev research-repo-tools toolchain run -- \
  cargo bench --locked --profile perf --features count-allocations \
  --bench math_kernels -- math/spherical_distance --sample-size 30 \
  --warm-up-time 0.5 --measurement-time 1 --noplot \
  --save-baseline spherical-local-610
```

Restore the current method and import in the same isolated copy, then repeat
the command with `--baseline spherical-local-610` instead of
`--save-baseline spherical-local-610`. Preserve the Criterion output directory
between runs. The baseline is the corrected local norm-weighted calculation;
the inaccurate `acos(dot)` path is excluded. The downstream benchmark measures
radius validation and arc-length conversion separately from the upstream API.

## Circumsphere containment

These timings predate the shared filtered-exact implementation of `insphere`
and `insphere_lifted`. They describe the implementations measured in May 2026.

Historical local perf-profile run on maintainer Apple M4 Max hardware
(2026-05-14, Rust 1.95.0):

| 3D random batch, 1000 queries | Mean |
|-------------------------------|------|
| `insphere` | 8.389 ms |
| `insphere_distance` | 39.6 µs |
| `insphere_lifted` | 23.2 µs |

| Fixed simplex | `insphere` | `insphere_distance` | `insphere_lifted` | Winner |
|---------------|------------|----------------------|-------------------|--------|
| 2D | 17.7 ns | 23.6 ns | 8.3 ns | `insphere_lifted` |
| 3D | 2.93 µs | 26.8 ns | 18.4 ns | `insphere_lifted` |
| 4D | 6.84 µs | 58.3 ns | 3.98 µs | `insphere_distance` |
| 5D | 10.6 µs | 97.8 ns | 6.18 µs | `insphere_distance` |

| Edge-case family | 2D winner | 3D winner | 4D winner | 5D winner |
|------------------|-----------|-----------|-----------|-----------|
| Boundary vertex | `insphere` (~1.3 ns) | `insphere` (~1.5 ns) | `insphere` (~1.6 ns) | `insphere` (~2.4 ns) |
| Far vertex | `insphere_lifted` (~8.3 ns) | `insphere_lifted` (~18.4 ns) | `insphere_distance` (~57.3 ns) | `insphere_distance` (~83.6 ns) |
| Near boundary | `insphere_lifted` (~8.3 ns) | `insphere_lifted` (~18.4 ns) | `insphere_distance` (~57.0 ns) | `insphere_distance` (~83.3 ns) |

The same run reported 1000/1000 agreement for each pairwise method comparison
and 1000/1000 agreement across all three methods on the random consistency
checks.

Interpretation of that historical run:

- `insphere_lifted` was fastest for 2D/3D fixed non-boundary cases and
  for the 3D random batch.
- `insphere_distance` was fastest for 4D/5D fixed non-boundary cases.
- `insphere` had fast boundary-vertex short-circuit behavior, while its
  robust determinant path was slower on non-boundary 3D-5D cases.
