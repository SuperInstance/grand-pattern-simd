use grand_pattern_simd::*;
use std::time::Instant;

fn bench<F: FnMut()>(label: &str, mut f: F, iterations: usize) -> (f64, f64) {
    // Warmup
    f();
    f();

    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    let elapsed = start.elapsed().as_secs_f64();
    let per_iter = elapsed / iterations as f64;
    println!("  {:<35} {:>8.3} ms/iter  ({:.3}s total)", label, per_iter * 1000.0, elapsed);
    (elapsed, per_iter)
}

fn main() {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let iterations = 10;

    println!("╔══════════════════════════════════════════════════════════════════╗");
    println!("║          Grand Pattern SIMD — Benchmark Harness                 ║");
    println!("╚══════════════════════════════════════════════════════════════════╝");
    println!();
    println!("Threads: {}  |  Iterations: {}", num_threads, iterations);
    println!();

    for &size in &[1_000, 10_000, 100_000, 1_000_000] {
        let edges_per = 3;
        println!("┌─ {} rooms, {} edges/room ({} edges) ─{}", 
            size, edges_per, size * edges_per, "─".repeat(50).chars().take((50 - format!("{} rooms", size).len())).collect::<String>());

        let (base_rooms, edges) = generate_graph(size, edges_per, 42);
        let iters = if size <= 10_000 { iterations } else { iterations / (size / 10_000) }.max(1);

        // Scalar serial
        let mut rooms = base_rooms.clone();
        bench("Scalar serial", || {
            diffuse_scalar(&mut rooms, &edges, 0.1);
        }, iters);

        // SIMD serial
        let mut rooms = base_rooms.clone();
        bench("SIMD serial (4-lane unrolled)", || {
            diffuse_simd(&mut rooms, &edges, 0.1);
        }, iters);

        // Parallel scalar
        let mut rooms = base_rooms.clone();
        bench(&format!("Parallel scalar ({} threads)", num_threads), || {
            diffuse_parallel(&mut rooms, &edges, 0.1, num_threads);
        }, iters);

        // Parallel SIMD
        let mut rooms = base_rooms.clone();
        bench(&format!("Parallel SIMD ({} threads)", num_threads), || {
            diffuse_parallel_simd(&mut rooms, &edges, 0.1, num_threads);
        }, iters);

        // SoA layout
        let mut graph = CellGraphSoA::from_edges(size, &edges);
        graph.vibes = base_rooms.clone();
        bench("SoA layout diffuse", || {
            graph.diffuse(0.1);
        }, iters);

        // Surprise
        let rooms = base_rooms.clone();
        let predicted = vec![0.5; size];
        let mut output = vec![0.0; size];
        bench("Surprise scalar", || {
            surprise_scalar(&rooms, &predicted, &mut output);
        }, iters);

        let mut output = vec![0.0; size];
        bench(&format!("Surprise parallel ({} threads)", num_threads), || {
            surprise_parallel(&rooms, &predicted, &mut output, num_threads);
        }, iters);

        // Fleet reduce
        let rooms = base_rooms.clone();
        bench("Fleet reduce scalar", || {
            fleet_reduce_scalar(&rooms);
        }, iters);

        let rooms = base_rooms.clone();
        bench(&format!("Fleet reduce parallel ({} threads)", num_threads), || {
            fleet_reduce_parallel(&rooms, num_threads);
        }, iters);

        // Compact JEPA
        let mut jepa = CompactJepa::new(100);
        bench("Compact JEPA (100 window)", || {
            for i in 0..200 {
                jepa.push(i as f64, 1.0);
            }
            jepa.predict();
        }, iters);

        // Memory report
        let soa_bytes = size * std::mem::size_of::<f64>() * 4 // vibes, surprises, weights, readings
            + edges.len() * (std::mem::size_of::<usize>() * 2 + std::mem::size_of::<f64>());
        let aos_edges_bytes = edges.len() * std::mem::size_of::<(usize, usize, f64)>();
        println!("  {:<35} {:.1} KB (SoA edges)", "Memory: edge data", soa_bytes as f64 / 1024.0);
        println!("  {:<35} {:.1} KB (AoS edges)", "Memory: edge data", aos_edges_bytes as f64 / 1024.0);
        println!("  {:<35} {:.1} KB per room", "Memory: JEPA (w=100)", CompactJepa::new(100).memory_bytes() as f64 / 1024.0);

        println!("└{}", "─".repeat(70));
        println!();
    }

    println!("Done.");
}
