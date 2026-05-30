# grand-pattern-simd

SIMD + parallel CPU implementations for the Grand Pattern. Maximum single-thread performance on modern CPUs.

**Pure Rust, zero dependencies.**

## Features

- **SIMD diffusion** — 4-lane unrolled edge processing, auto-vectorizable
- **Cache-friendly SoA layout** — Structure of Arrays for sequential access patterns
- **Parallel implementations** — `std::thread::scope` for lock-free multi-threaded diffusion, surprise, fleet reduce
- **Ring-buffer JEPA** — Constant memory (2 × window × 8 bytes per room), no timestamps
- **Benchmark harness** — Compare scalar/SIMD/parallel/SoA at 1K–1M rooms

## Usage

```bash
# Run tests (27 tests)
cargo test

# Run benchmarks
cargo run --bin bench

# Run with optimizations
cargo run --bin bench --release
```

## API

```rust
use grand_pattern_simd::*;

// Scalar
diffuse_scalar(&mut rooms, &edges, 0.1);

// SIMD (4-lane unrolled)
diffuse_simd(&mut rooms, &edges, 0.1);

// Parallel (N threads)
diffuse_parallel(&mut rooms, &edges, 0.1, 8);

// Parallel SIMD (N threads × 4 lanes)
diffuse_parallel_simd(&mut rooms, &edges, 0.1, 8);

// SoA layout
let mut graph = CellGraphSoA::from_edges(n, &edges);
graph.diffuse(0.1);

// Compact JEPA
let mut jepa = CompactJepa::new(100);
jepa.push(reading, weight);
let prediction = jepa.predict();
```

## Memory

| Component | Per Room |
|-----------|----------|
| SoA vibes/surprises/weights/readings | 32 bytes (4 × f64) |
| Compact JEPA (window=100) | 1600 bytes (2 × 100 × 8) |
| Edges (CSR) | Variable (src + dst + weight per edge) |

## Tests

27 tests covering:
- Correctness across all implementations
- Conservation of energy
- SoA vs AoS equivalence
- Parallel equivalence with serial
- Ring buffer wrapping
- Edge cases (empty, single room, max threads)
- Various topologies (linear, star, ring, fully connected)
- Determinism
