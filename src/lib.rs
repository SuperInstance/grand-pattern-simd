//! Grand Pattern SIMD — Cache-friendly SoA layout, ring-buffer JEPA, multi-threaded diffusion
//!
//! Zero dependencies. Pure Rust.

// ── Scalar diffusion ──────────────────────────────────────────────────────

/// Reference scalar diffusion: double-buffered for deterministic results.
pub fn diffuse_scalar(rooms: &mut [f64], edges: &[(usize, usize, f64)], rate: f64) {
    let n = rooms.len();
    let mut next = rooms.to_vec();
    for &(src, dst, w) in edges {
        if src < n && dst < n {
            let flow = rate * w * (rooms[src] - rooms[dst]);
            next[src] -= flow;
            next[dst] += flow;
        }
    }
    rooms.copy_from_slice(&next);
}

/// Scalar surprise: output[i] = (rooms[i] - predicted[i]).abs()
pub fn surprise_scalar(rooms: &[f64], predicted: &[f64], output: &mut [f64]) {
    let len = output.len().min(rooms.len()).min(predicted.len());
    for i in 0..len {
        output[i] = (rooms[i] - predicted[i]).abs();
    }
}

/// Scalar fleet reduce: (sum, mean)
pub fn fleet_reduce_scalar(rooms: &[f64]) -> (f64, f64) {
    let sum: f64 = rooms.iter().sum();
    let mean = if rooms.is_empty() { 0.0 } else { sum / rooms.len() as f64 };
    (sum, mean)
}

// ── SIMD diffusion (4-lane unrolled, auto-vectorizable) ──────────────────

/// SIMD-friendly batch diffusion: processes edges in chunks of 4.
pub fn diffuse_simd(rooms: &mut [f64], edges: &[(usize, usize, f64)], rate: f64) {
    let n = rooms.len();
    let mut next = rooms.to_vec();
    let chunks = edges.chunks_exact(4);
    let remainder = chunks.remainder();
    for chunk in chunks {
        let srcs = [chunk[0].0, chunk[1].0, chunk[2].0, chunk[3].0];
        let dsts = [chunk[0].1, chunk[1].1, chunk[2].1, chunk[3].1];
        let ws = [chunk[0].2, chunk[1].2, chunk[2].2, chunk[3].2];
        let vs: [f64; 4] = std::array::from_fn(|i| if srcs[i] < n { rooms[srcs[i]] } else { 0.0 });
        let vd: [f64; 4] = std::array::from_fn(|i| if dsts[i] < n { rooms[dsts[i]] } else { 0.0 });
        let diffs: [f64; 4] = std::array::from_fn(|i| rate * ws[i] * (vs[i] - vd[i]));
        for i in 0..4 {
            if srcs[i] < n { next[srcs[i]] -= diffs[i]; }
            if dsts[i] < n { next[dsts[i]] += diffs[i]; }
        }
    }
    for &(src, dst, w) in remainder {
        if src < n && dst < n {
            let flow = rate * w * (rooms[src] - rooms[dst]);
            next[src] -= flow; next[dst] += flow;
        }
    }
    rooms.copy_from_slice(&next);
}

// ── Cache-friendly SoA graph ──────────────────────────────────────────────

/// Structure of Arrays layout for cache-friendly access patterns.
pub struct CellGraphSoA {
    pub vibes: Vec<f64>,
    pub surprises: Vec<f64>,
    pub weights: Vec<f64>,
    pub readings: Vec<f64>,
    pub edge_src: Vec<usize>,
    pub edge_dst: Vec<usize>,
    pub edge_weight: Vec<f64>,
}

impl CellGraphSoA {
    pub fn new(num_rooms: usize) -> Self {
        Self {
            vibes: vec![0.0; num_rooms], surprises: vec![0.0; num_rooms],
            weights: vec![0.0; num_rooms], readings: vec![0.0; num_rooms],
            edge_src: Vec::new(), edge_dst: Vec::new(), edge_weight: Vec::new(),
        }
    }

    pub fn from_edges(num_rooms: usize, edges: &[(usize, usize, f64)]) -> Self {
        let mut g = Self::new(num_rooms);
        for &(src, dst, w) in edges {
            g.edge_src.push(src); g.edge_dst.push(dst); g.edge_weight.push(w);
        }
        g
    }

    pub fn num_rooms(&self) -> usize { self.vibes.len() }

    pub fn diffuse(&mut self, rate: f64) {
        let n = self.num_rooms();
        let mut next = self.vibes.clone();
        for i in 0..self.edge_src.len() {
            let (src, dst, w) = (self.edge_src[i], self.edge_dst[i], self.edge_weight[i]);
            if src < n && dst < n {
                let flow = rate * w * (self.vibes[src] - self.vibes[dst]);
                next[src] -= flow; next[dst] += flow;
            }
        }
        self.vibes.copy_from_slice(&next);
    }

    pub fn compute_surprise(&mut self, predicted: &[f64]) {
        let len = self.surprises.len().min(predicted.len()).min(self.vibes.len());
        for i in 0..len { self.surprises[i] = (self.vibes[i] - predicted[i]).abs(); }
    }

    pub fn fleet_reduce(&self) -> (f64, f64) {
        let sum: f64 = self.vibes.iter().sum();
        let mean = if self.vibes.is_empty() { 0.0 } else { sum / self.vibes.len() as f64 };
        (sum, mean)
    }
}

// ── Parallel implementations ──────────────────────────────────────────────

/// Parallel diffusion: snapshot rooms, split edges across threads, merge deltas.
pub fn diffuse_parallel(rooms: &mut [f64], edges: &[(usize, usize, f64)], rate: f64, threads: usize) {
    if threads <= 1 || rooms.len() < threads {
        diffuse_scalar(rooms, edges, rate);
        return;
    }
    let n = rooms.len();
    let snapshot = std::sync::Arc::new(rooms.to_vec());
    let chunk_size = (edges.len() + threads - 1) / threads;

    let deltas: Vec<Vec<f64>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let start = t * chunk_size;
            let end = ((t + 1) * chunk_size).min(edges.len());
            if start >= end { break; }
            let snap = std::sync::Arc::clone(&snapshot);
            handles.push(s.spawn(move || {
                let mut local = vec![0.0f64; n];
                for i in start..end {
                    let (src, dst, w) = edges[i];
                    if src < n && dst < n {
                        let flow = rate * w * (snap[src] - snap[dst]);
                        local[src] -= flow;
                        local[dst] += flow;
                    }
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut next = (*snapshot).clone();
    drop(snapshot);
    for delta in &deltas {
        for i in 0..n { next[i] += delta[i]; }
    }
    rooms.copy_from_slice(&next);
}

/// Parallel surprise: split output into non-overlapping chunks.
pub fn surprise_parallel(rooms: &[f64], predicted: &[f64], output: &mut [f64], threads: usize) {
    let len = output.len().min(rooms.len()).min(predicted.len());
    if threads <= 1 || len < threads * 4 {
        surprise_scalar(rooms, predicted, output);
        return;
    }
    // Collect results per thread, then copy into output
    let chunk_size = (len + threads - 1) / threads;
    let ranges: Vec<(usize, usize)> = (0..threads)
        .map(|t| (t * chunk_size, ((t + 1) * chunk_size).min(len)))
        .filter(|&(s, e)| s < e)
        .collect();

    let results: Vec<(usize, Vec<f64>)> = std::thread::scope(|s| {
        let handles: Vec<_> = ranges.into_iter().map(|(start, end)| {
            let chunk_rooms = rooms[start..end].to_vec();
            let chunk_pred = predicted[start..end].to_vec();
            s.spawn(move || -> (usize, Vec<f64>) {
                let mut result = vec![0.0; chunk_rooms.len()];
                for i in 0..result.len() {
                    result[i] = (chunk_rooms[i] - chunk_pred[i]).abs();
                }
                (start, result)
            })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (start, chunk) in results {
        output[start..start + chunk.len()].copy_from_slice(&chunk);
    }
}

/// Parallel fleet reduce: (sum, mean)
pub fn fleet_reduce_parallel(rooms: &[f64], threads: usize) -> (f64, f64) {
    if rooms.is_empty() { return (0.0, 0.0); }
    if threads <= 1 || rooms.len() < threads * 4 {
        return fleet_reduce_scalar(rooms);
    }
    let chunk_size = (rooms.len() + threads - 1) / threads;
    let ranges: Vec<(usize, usize)> = (0..threads)
        .map(|t| (t * chunk_size, ((t + 1) * chunk_size).min(rooms.len())))
        .filter(|&(s, e)| s < e)
        .collect();

    let partials: Vec<f64> = std::thread::scope(|s| {
        let handles: Vec<_> = ranges.iter().map(|&(start, end)| {
            s.spawn(move || -> f64 { rooms[start..end].iter().sum() })
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let sum: f64 = partials.iter().sum();
    (sum, sum / rooms.len() as f64)
}

/// Parallel SIMD diffusion: combines chunked edges with 4-lane unrolled flows.
pub fn diffuse_parallel_simd(rooms: &mut [f64], edges: &[(usize, usize, f64)], rate: f64, threads: usize) {
    if threads <= 1 || rooms.len() < threads {
        diffuse_simd(rooms, edges, rate);
        return;
    }
    let n = rooms.len();
    let snapshot = std::sync::Arc::new(rooms.to_vec());
    let chunk_size = (edges.len() + threads - 1) / threads;

    let deltas: Vec<Vec<f64>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..threads {
            let start = t * chunk_size;
            let end = ((t + 1) * chunk_size).min(edges.len());
            if start >= end { break; }
            let snap = std::sync::Arc::clone(&snapshot);
            handles.push(s.spawn(move || {
                let mut local = vec![0.0f64; n];
                let chunk = &edges[start..end];
                for sub in chunk.chunks_exact(4) {
                    let srcs = [sub[0].0, sub[1].0, sub[2].0, sub[3].0];
                    let dsts = [sub[0].1, sub[1].1, sub[2].1, sub[3].1];
                    let ws = [sub[0].2, sub[1].2, sub[2].2, sub[3].2];
                    let vs: [f64; 4] = std::array::from_fn(|i| if srcs[i] < n { snap[srcs[i]] } else { 0.0 });
                    let vd: [f64; 4] = std::array::from_fn(|i| if dsts[i] < n { snap[dsts[i]] } else { 0.0 });
                    let diffs: [f64; 4] = std::array::from_fn(|i| rate * ws[i] * (vs[i] - vd[i]));
                    for i in 0..4 {
                        if srcs[i] < n { local[srcs[i]] -= diffs[i]; }
                        if dsts[i] < n { local[dsts[i]] += diffs[i]; }
                    }
                }
                for &(src, dst, w) in chunk.chunks_exact(4).remainder() {
                    if src < n && dst < n {
                        let flow = rate * w * (snap[src] - snap[dst]);
                        local[src] -= flow; local[dst] += flow;
                    }
                }
                local
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut next = (*snapshot).clone();
    drop(snapshot);
    for delta in &deltas {
        for i in 0..n { next[i] += delta[i]; }
    }
    rooms.copy_from_slice(&next);
}

// ── Compact JEPA (ring buffer) ────────────────────────────────────────────

/// Memory-efficient JEPA: 2 × window × 8 bytes = constant memory per room.
pub struct CompactJepa {
    readings: Vec<f64>,
    weights: Vec<f64>,
    cursor: usize,
    window: usize,
    count: usize,
}

impl CompactJepa {
    pub fn new(window: usize) -> Self {
        assert!(window > 0);
        Self { readings: vec![0.0; window], weights: vec![0.0; window], cursor: 0, window, count: 0 }
    }

    pub fn push(&mut self, reading: f64, weight: f64) {
        self.readings[self.cursor] = reading;
        self.weights[self.cursor] = weight;
        self.cursor = (self.cursor + 1) % self.window;
        if self.count < self.window { self.count += 1; }
    }

    pub fn predict(&self) -> f64 {
        if self.count == 0 { return 0.0; }
        let (mut ws, mut wt) = (0.0, 0.0);
        for i in 0..self.count {
            let idx = if self.count < self.window { i } else { (self.cursor + i) % self.window };
            ws += self.weights[idx] * self.readings[idx];
            wt += self.weights[idx];
        }
        if wt == 0.0 { 0.0 } else { ws / wt }
    }

    pub fn len(&self) -> usize { self.count }
    pub fn is_empty(&self) -> bool { self.count == 0 }
    pub fn memory_bytes(&self) -> usize { self.window * 2 * std::mem::size_of::<f64>() }

    pub fn readings_ordered(&self) -> Vec<f64> {
        (0..self.count).map(|i| {
            let idx = if self.count < self.window { i } else { (self.cursor + i) % self.window };
            self.readings[idx]
        }).collect()
    }
}

// ── Utilities ─────────────────────────────────────────────────────────────

/// Generate a pseudo-random graph for testing
pub fn generate_graph(num_rooms: usize, edges_per_room: usize, seed: u64) -> (Vec<f64>, Vec<(usize, usize, f64)>) {
    let mut rooms = vec![1.0; num_rooms];
    rooms[0] = 100.0;
    let mut edges = Vec::with_capacity(num_rooms * edges_per_room);
    let mut state = seed;
    for src in 0..num_rooms {
        for _ in 0..edges_per_room {
            let mut x = state; x ^= x << 13; x ^= x >> 7; x ^= x << 17; state = x;
            let dst = (x as usize) % num_rooms;
            let w = ((x >> 32) as f64) / (u32::MAX as f64) * 0.5 + 0.1;
            if src != dst { edges.push((src, dst, w)); }
        }
    }
    (rooms, edges)
}

pub fn check_conservation(rooms: &[f64], expected_sum: f64, tolerance: f64) -> bool {
    (rooms.iter().sum::<f64>() - expected_sum).abs() < tolerance
}

pub const CACHE_LINE: usize = 64;

pub fn is_cache_aligned<T>(slice: &[T]) -> bool {
    (slice.as_ptr() as usize) % CACHE_LINE == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_graph() -> (Vec<f64>, Vec<(usize, usize, f64)>) {
        (vec![10.0, 0.0, 0.0, 5.0], vec![(0, 1, 1.0), (1, 2, 0.5), (2, 3, 0.3), (3, 0, 0.8)])
    }

    #[test] fn test_scalar_diffuse_matches_reference() {
        let (mut rooms, edges) = simple_graph();
        let exp: f64 = rooms.iter().sum();
        diffuse_scalar(&mut rooms, &edges, 0.1);
        assert!((rooms.iter().sum::<f64>() - exp).abs() < 1e-10);
        assert!(rooms[0] < 10.0);
    }

    #[test] fn test_soa_diffuse_matches_aos() {
        let (mut ra, edges) = simple_graph();
        let mut g = CellGraphSoA::from_edges(ra.len(), &edges); g.vibes = ra.clone();
        diffuse_scalar(&mut ra, &edges, 0.1); g.diffuse(0.1);
        for i in 0..ra.len() { assert!((ra[i] - g.vibes[i]).abs() < 1e-10); }
    }

    #[test] fn test_parallel_diffuse_matches_serial() {
        let (mut rs, edges) = simple_graph(); let mut rp = rs.clone();
        diffuse_scalar(&mut rs, &edges, 0.1);
        diffuse_parallel(&mut rp, &edges, 0.1, 4);
        for i in 0..rs.len() { assert!((rs[i] - rp[i]).abs() < 1e-10); }
    }

    #[test] fn test_parallel_surprise_matches_serial() {
        let rooms = vec![1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0];
        let pred = vec![1.5,2.5,3.5,4.5,5.5,6.5,7.5,8.5];
        let mut os = vec![0.0;8]; let mut op = vec![0.0;8];
        surprise_scalar(&rooms, &pred, &mut os);
        surprise_parallel(&rooms, &pred, &mut op, 2);
        assert_eq!(os, op);
    }

    #[test] fn test_compact_jepa() {
        let mut j = CompactJepa::new(4);
        assert!(j.is_empty());
        j.push(1.0,1.0); j.push(2.0,1.0); j.push(3.0,1.0);
        assert!((j.predict() - 2.0).abs() < 1e-10);
        j.push(4.0,1.0); assert_eq!(j.len(), 4);
        assert!((j.predict() - 2.5).abs() < 1e-10);
        j.push(10.0,2.0);
        assert_eq!(j.readings_ordered(), vec![2.0,3.0,4.0,10.0]);
    }

    #[test] fn test_conservation_all() {
        let rate = 0.1; let tol = 1e-6;
        for impl_name in &["scalar", "simd"] {
            let (mut rooms, edges) = generate_graph(100, 3, 42);
            let exp: f64 = rooms.iter().sum();
            match *impl_name {
                "scalar" => diffuse_scalar(&mut rooms, &edges, rate),
                _ => diffuse_simd(&mut rooms, &edges, rate),
            }
            assert!(check_conservation(&rooms, exp, tol), "{}", impl_name);
        }
        for impl_name in &["parallel", "par_simd"] {
            let (mut rooms, edges) = generate_graph(100, 3, 42);
            let exp: f64 = rooms.iter().sum();
            match *impl_name {
                "parallel" => diffuse_parallel(&mut rooms, &edges, rate, 4),
                _ => diffuse_parallel_simd(&mut rooms, &edges, rate, 4),
            }
            assert!(check_conservation(&rooms, exp, tol), "{}", impl_name);
        }
        let (rooms, edges) = generate_graph(100, 3, 42);
        let exp: f64 = rooms.iter().sum();
        let mut g = CellGraphSoA::from_edges(rooms.len(), &edges); g.vibes = rooms;
        g.diffuse(rate);
        assert!(check_conservation(&g.vibes, exp, tol));
    }

    #[test] fn test_soa_layout() {
        let g = CellGraphSoA::new(5);
        assert_eq!(g.vibes.len(), 5); assert!(g.edge_src.is_empty()); assert_eq!(g.num_rooms(), 5);
    }

    #[test] fn test_ring_buffer_wraps() {
        let mut j = CompactJepa::new(3);
        j.push(1.0,1.0); j.push(2.0,1.0); j.push(3.0,1.0); assert_eq!(j.len(), 3);
        j.push(4.0,1.0); assert_eq!(j.len(), 3);
        assert_eq!(j.readings_ordered(), vec![2.0,3.0,4.0]);
    }

    #[test] fn test_parallel_completes() {
        let (mut rooms, edges) = generate_graph(10_000, 3, 123);
        diffuse_parallel(&mut rooms, &edges, 0.1, 4);
        assert!(rooms.iter().sum::<f64>() > 0.0);
    }

    #[test] fn test_soa_large() {
        let (rooms, edges) = generate_graph(10_000, 2, 77);
        let mut g = CellGraphSoA::from_edges(rooms.len(), &edges); g.vibes = rooms;
        let exp: f64 = g.vibes.iter().sum(); g.diffuse(0.1);
        assert!(check_conservation(&g.vibes, exp, 1e-6));
    }

    #[test] fn test_benchmark_run() {
        let (mut rooms, edges) = generate_graph(1000, 2, 42);
        diffuse_scalar(&mut rooms, &edges, 0.1);
        diffuse_simd(&mut rooms, &edges, 0.1);
        diffuse_parallel(&mut rooms, &edges, 0.1, 2);
        diffuse_parallel_simd(&mut rooms, &edges, 0.1, 2);
    }

    #[test] fn test_large_graph() {
        let (mut rooms, edges) = generate_graph(100_000, 1, 999);
        diffuse_scalar(&mut rooms, &edges, 0.05);
        assert!(rooms.iter().sum::<f64>() > 0.0);
    }

    #[test] fn test_empty_graph() {
        let mut rooms: Vec<f64> = vec![]; let edges: Vec<(usize,usize,f64)> = vec![];
        diffuse_scalar(&mut rooms, &edges, 0.1);
        diffuse_simd(&mut rooms, &edges, 0.1);
        diffuse_parallel(&mut rooms, &edges, 0.1, 4);
        assert!(rooms.is_empty());
        assert_eq!(fleet_reduce_scalar(&rooms), (0.0, 0.0));
    }

    #[test] fn test_single_room() {
        let mut rooms = vec![42.0]; let edges: Vec<(usize,usize,f64)> = vec![];
        diffuse_scalar(&mut rooms, &edges, 0.1);
        assert!((rooms[0] - 42.0).abs() < 1e-10);
    }

    #[test] fn test_one_thread() {
        let (mut rs, edges) = simple_graph(); let (mut rp, _) = simple_graph();
        diffuse_scalar(&mut rs, &edges, 0.1);
        diffuse_parallel(&mut rp, &edges, 0.1, 1);
        assert_eq!(rs, rp);
    }

    #[test] fn test_deterministic() {
        let edges = vec![(0,1,0.5),(1,2,0.3),(2,3,0.2)];
        let mut r1 = vec![10.0,5.0,3.0,1.0]; let mut r2 = r1.clone();
        diffuse_scalar(&mut r1, &edges, 0.1);
        diffuse_scalar(&mut r2, &edges, 0.1);
        assert_eq!(r1, r2);
    }

    #[test] fn test_memory_usage() { assert_eq!(CompactJepa::new(100).memory_bytes(), 1600); }

    #[test] fn test_cache_alignment() { let v: Vec<f64> = vec![0.0;100]; let _ = is_cache_aligned(&v); }

    #[test] fn test_max_threads() {
        let (mut rooms, edges) = generate_graph(10, 2, 42);
        let exp: f64 = rooms.iter().sum();
        diffuse_parallel(&mut rooms, &edges, 0.1, 128);
        assert!(check_conservation(&rooms, exp, 1e-6));
    }

    #[test] fn test_all_implementations_identical() {
        let (base, edges) = generate_graph(50, 3, 42);
        let mut rs = base.clone(); let mut ri = base.clone();
        let mut rp = base.clone(); let mut rps = base.clone();
        diffuse_scalar(&mut rs, &edges, 0.1);
        diffuse_simd(&mut ri, &edges, 0.1);
        diffuse_parallel(&mut rp, &edges, 0.1, 4);
        diffuse_parallel_simd(&mut rps, &edges, 0.1, 4);
        let tol = 1e-10;
        for i in 0..base.len() {
            assert!((rs[i]-ri[i]).abs() < tol, "simd@{}", i);
            assert!((rs[i]-rp[i]).abs() < tol, "par@{}", i);
            assert!((rs[i]-rps[i]).abs() < tol, "psim@{}", i);
        }
    }

    #[test] fn test_linear_topology() {
        let mut rooms = vec![100.0,0.0,0.0,0.0,0.0];
        let edges: Vec<_> = (0..4).map(|i|(i,i+1,1.0)).collect();
        for _ in 0..10 { diffuse_scalar(&mut rooms, &edges, 0.2); }
        assert!((rooms.iter().sum::<f64>()-100.0).abs() < 1e-10);
        assert!(rooms[0]<100.0);
        assert!(rooms[4]>0.0);
    }

    #[test] fn test_star_topology() {
        let mut rooms = vec![50.0,0.0,0.0,0.0,0.0];
        let edges: Vec<_> = (1..5).map(|i|(0,i,1.0)).collect();
        diffuse_scalar(&mut rooms, &edges, 0.1);
        assert!((rooms.iter().sum::<f64>()-50.0).abs() < 1e-10);
        for i in 1..5 { assert!(rooms[i]>0.0); }
    }

    #[test] fn test_fully_connected() {
        let mut rooms = vec![100.0,0.0,0.0,0.0,0.0];
        let mut edges = Vec::new();
        for i in 0..5 { for j in 0..5 { if i!=j { edges.push((i,j,1.0)); } } }
        let exp: f64 = rooms.iter().sum();
        diffuse_scalar(&mut rooms, &edges, 0.05);
        assert!(check_conservation(&rooms, exp, 1e-6));
    }

    #[test] fn test_ring_topology() {
        let mut rooms = vec![0.0;6]; rooms[0] = 60.0;
        let edges: Vec<_> = (0..6).map(|i|(i,(i+1)%6,1.0)).collect();
        let exp: f64 = rooms.iter().sum();
        diffuse_scalar(&mut rooms, &edges, 0.1);
        assert!(check_conservation(&rooms, exp, 1e-10));
    }

    #[test] fn test_multiple_steps() {
        let mut rooms = vec![100.0,0.0,0.0,0.0];
        let edges = vec![(0,1,1.0),(1,2,1.0),(2,3,1.0),(3,0,1.0)];
        let exp: f64 = rooms.iter().sum();
        for _ in 0..100 { diffuse_scalar(&mut rooms, &edges, 0.05); }
        assert!(check_conservation(&rooms, exp, 1e-6));
        let spread = rooms.iter().cloned().fold(f64::NEG_INFINITY,f64::max)
            - rooms.iter().cloned().fold(f64::INFINITY,f64::min);
        assert!(spread < 50.0);
    }

    #[test] fn test_parallel_fleet_reduce() {
        let rooms: Vec<f64> = (1..=100).map(|x|x as f64).collect();
        let (sum, mean) = fleet_reduce_parallel(&rooms, 4);
        let es: f64 = rooms.iter().sum();
        assert!((sum-es).abs() < 1e-10);
        assert!((mean-es/100.0).abs() < 1e-10);
    }

    #[test] fn test_soa_surprise() {
        let mut g = CellGraphSoA::new(4); g.vibes = vec![1.0,2.0,3.0,4.0];
        g.compute_surprise(&[1.1,2.2,3.3,4.4]);
        for i in 0..4 { assert!((g.surprises[i]-0.1*(i as f64+1.0)).abs() < 1e-10); }
    }
}
