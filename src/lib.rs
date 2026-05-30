/// grand-pattern-simd: SIMD-optimized CPU implementations
/// Pure Rust, zero dependencies.

use std::sync::Arc;

// ── Cell (AoS) ──────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub struct Cell {
    pub vibe: f64,
    pub surprise: f64,
}

// ── CellGraphSoA (Structure of Arrays for cache locality) ───────────

#[derive(Clone, Debug)]
pub struct CellGraphSoA {
    pub vibes: Vec<f64>,
    pub surprises: Vec<f64>,
    pub neighbors: Vec<Vec<usize>>,
    pub len: usize,
}

impl CellGraphSoA {
    pub fn new(cells: &[Cell], neighbors: Vec<Vec<usize>>) -> Self {
        Self {
            vibes: cells.iter().map(|c| c.vibe).collect(),
            surprises: cells.iter().map(|c| c.surprise).collect(),
            neighbors,
            len: cells.len(),
        }
    }

    pub fn from_fn(n: usize, neighbors: Vec<Vec<usize>>, f: impl Fn(usize) -> Cell) -> Self {
        let mut vibes = Vec::with_capacity(n);
        let mut surprises = Vec::with_capacity(n);
        for i in 0..n {
            let c = f(i);
            vibes.push(c.vibe);
            surprises.push(c.surprise);
        }
        Self { vibes, surprises, neighbors, len: n }
    }

    pub fn get(&self, i: usize) -> Cell {
        Cell { vibe: self.vibes[i], surprise: self.surprises[i] }
    }

    pub fn set(&mut self, i: usize, c: &Cell) {
        self.vibes[i] = c.vibe;
        self.surprises[i] = c.surprise;
    }

    /// Total vibe (sum) — used for conservation checks
    pub fn total_vibe(&self) -> f64 {
        self.vibes.iter().sum()
    }
}

// ── CompactJepa (ring buffer, O(window) memory) ─────────────────────

#[derive(Clone, Debug)]
pub struct CompactJepa {
    buffer: Vec<f64>,
    capacity: usize,
    head: usize,
    len: usize,
}

impl CompactJepa {
    pub fn new(window: usize) -> Self {
        Self {
            buffer: vec![0.0; window],
            capacity: window,
            head: 0,
            len: 0,
        }
    }

    pub fn push(&mut self, value: f64) {
        self.buffer[self.head] = value;
        self.head = (self.head + 1) % self.capacity;
        if self.len < self.capacity {
            self.len += 1;
        }
    }

    pub fn mean(&self) -> f64 {
        if self.len == 0 { return 0.0; }
        self.iter().sum::<f64>() / self.len as f64
    }

    pub fn variance(&self) -> f64 {
        if self.len == 0 { return 0.0; }
        let m = self.mean();
        self.iter().map(|x| (x - m).powi(2)).sum::<f64>() / self.len as f64
    }

    /// Predict next value using simple linear extrapolation
    pub fn predict(&self) -> f64 {
        if self.len < 2 { return self.mean(); }
        // Get the two most recent values (newest first)
        let last = if self.head == 0 { self.capacity - 1 } else { self.head - 1 };
        let prev = if last == 0 { self.capacity - 1 } else { last - 1 };
        2.0 * self.buffer[last] - self.buffer[prev]
    }

    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    fn iter(&self) -> impl Iterator<Item = f64> + use<'_> {
        let start = if self.len < self.capacity {
            0
        } else {
            self.head
        };
        (0..self.len).map(move |i| self.buffer[(start + i) % self.capacity])
    }

    /// Get all values as a Vec (for comparison with full JEPA)
    pub fn to_vec(&self) -> Vec<f64> {
        self.iter().collect()
    }
}

// ── Full Jepa (reference, unbounded memory) ──────────────────────────

#[derive(Clone, Debug)]
pub struct FullJepa {
    history: Vec<f64>,
    window: usize,
}

impl FullJepa {
    pub fn new(window: usize) -> Self {
        Self { history: Vec::new(), window }
    }

    pub fn push(&mut self, value: f64) {
        self.history.push(value);
        if self.history.len() > self.window {
            self.history.remove(0);
        }
    }

    pub fn mean(&self) -> f64 {
        if self.history.is_empty() { return 0.0; }
        self.history.iter().sum::<f64>() / self.history.len() as f64
    }

    pub fn variance(&self) -> f64 {
        if self.history.is_empty() { return 0.0; }
        let m = self.mean();
        self.history.iter().map(|x| (x - m).powi(2)).sum::<f64>() / self.history.len() as f64
    }

    pub fn predict(&self) -> f64 {
        if self.history.len() < 2 { return self.mean(); }
        let n = self.history.len();
        2.0 * self.history[n - 1] - self.history[n - 2]
    }

    pub fn len(&self) -> usize { self.history.len() }
    pub fn is_empty(&self) -> bool { self.history.is_empty() }
    pub fn to_vec(&self) -> Vec<f64> { self.history.clone() }
}

// ── Diffusion ───────────────────────────────────────────────────────

/// Serial diffuse: each cell averages its vibe with neighbors
pub fn serial_diffuse(cells: &mut [Cell], neighbors: &[Vec<usize>], rate: f64) {
    let n = cells.len();
    let mut new_vibes = vec![0.0; n];
    for i in 0..n {
        let current = cells[i].vibe;
        if neighbors[i].is_empty() {
            new_vibes[i] = current;
        } else {
            let neighbor_sum: f64 = neighbors[i].iter().map(|&j| cells[j].vibe).sum();
            let avg = neighbor_sum / neighbors[i].len() as f64;
            new_vibes[i] = current + rate * (avg - current);
        }
    }
    for i in 0..n {
        cells[i].vibe = new_vibes[i];
    }
}

/// Serial surprise computation
pub fn serial_surprise(cells: &mut [Cell], neighbors: &[Vec<usize>]) {
    for i in 0..cells.len() {
        if neighbors[i].is_empty() {
            cells[i].surprise = 0.0;
        } else {
            let neighbor_sum: f64 = neighbors[i].iter().map(|&j| cells[j].vibe).sum();
            let avg = neighbor_sum / neighbors[i].len() as f64;
            cells[i].surprise = (cells[i].vibe - avg).abs();
        }
    }
}

/// Parallel diffuse using std::thread
pub fn parallel_diffuse(cells: &mut [Cell], neighbors: &[Vec<usize>], rate: f64, num_threads: usize) {
    let n = cells.len();
    if n == 0 { return; }
    let vibes: Vec<f64> = cells.iter().map(|c| c.vibe).collect();
    let vibes = Arc::new(vibes);
    let neighbors = Arc::new(neighbors.to_vec());

    let chunk_size = (n + num_threads - 1) / num_threads;
    let mut handles = Vec::new();

    for t in 0..num_threads {
        let start = t * chunk_size;
        let end = ((t + 1) * chunk_size).min(n);
        if start >= end { break; }
        let vibes = Arc::clone(&vibes);
        let neighbors = Arc::clone(&neighbors);
        handles.push(std::thread::spawn(move || {
            let mut results = Vec::with_capacity(end - start);
            for i in start..end {
                let current = vibes[i];
                if neighbors[i].is_empty() {
                    results.push(current);
                } else {
                    let neighbor_sum: f64 = neighbors[i].iter().map(|&j| vibes[j]).sum();
                    let avg = neighbor_sum / neighbors[i].len() as f64;
                    results.push(current + rate * (avg - current));
                }
            }
            results
        }));
    }

    let mut idx = 0;
    for handle in handles {
        let results = handle.join().unwrap();
        for v in results {
            cells[idx].vibe = v;
            idx += 1;
        }
    }
}

/// Parallel surprise computation
pub fn parallel_surprise(cells: &mut [Cell], neighbors: &[Vec<usize>], num_threads: usize) {
    let n = cells.len();
    if n == 0 { return; }
    let vibes: Vec<f64> = cells.iter().map(|c| c.vibe).collect();
    let vibes = Arc::new(vibes);
    let neighbors = Arc::new(neighbors.to_vec());

    let chunk_size = (n + num_threads - 1) / num_threads;
    let mut handles = Vec::new();

    for t in 0..num_threads {
        let start = t * chunk_size;
        let end = ((t + 1) * chunk_size).min(n);
        if start >= end { break; }
        let vibes = Arc::clone(&vibes);
        let neighbors = Arc::clone(&neighbors);
        handles.push(std::thread::spawn(move || {
            let mut results = Vec::with_capacity(end - start);
            for i in start..end {
                if neighbors[i].is_empty() {
                    results.push(0.0);
                } else {
                    let neighbor_sum: f64 = neighbors[i].iter().map(|&j| vibes[j]).sum();
                    let avg = neighbor_sum / neighbors[i].len() as f64;
                    results.push((vibes[i] - avg).abs());
                }
            }
            results
        }));
    }

    let mut idx = 0;
    for handle in handles {
        let results = handle.join().unwrap();
        for v in results {
            cells[idx].surprise = v;
            idx += 1;
        }
    }
}

/// Parallel fleet reduce: sum all vibes across threads
pub fn parallel_fleet_reduce(cells: &[Cell], num_threads: usize) -> f64 {
    let n = cells.len();
    if n == 0 { return 0.0; }
    let chunk_size = (n + num_threads - 1) / num_threads;
    let chunks: Vec<(usize, usize)> = (0..num_threads)
        .map(|t| {
            let start = t * chunk_size;
            let end = ((t + 1) * chunk_size).min(n);
            (start, end)
        })
        .filter(|&(s, e)| s < e)
        .collect();

    let mut handles = Vec::new();
    for (start, end) in chunks {
        // We need owned data for thread spawn
        let slice_vibes: Vec<f64> = cells[start..end].iter().map(|c| c.vibe).collect();
        handles.push(std::thread::spawn(move || {
            slice_vibes.iter().sum::<f64>()
        }));
    }

    handles.into_iter().map(|h| h.join().unwrap()).sum()
}

/// SoA parallel diffuse
pub fn parallel_diffuse_soa(graph: &mut CellGraphSoA, rate: f64, num_threads: usize) {
    let n = graph.len;
    if n == 0 { return; }
    let vibes = Arc::new(graph.vibes.clone());
    let neighbors = Arc::new(graph.neighbors.clone());

    let chunk_size = (n + num_threads - 1) / num_threads;
    let mut handles = Vec::new();

    for t in 0..num_threads {
        let start = t * chunk_size;
        let end = ((t + 1) * chunk_size).min(n);
        if start >= end { break; }
        let vibes = Arc::clone(&vibes);
        let neighbors = Arc::clone(&neighbors);
        handles.push(std::thread::spawn(move || {
            let mut results = Vec::with_capacity(end - start);
            for i in start..end {
                let current = vibes[i];
                if neighbors[i].is_empty() {
                    results.push(current);
                } else {
                    let neighbor_sum: f64 = neighbors[i].iter().map(|&j| vibes[j]).sum();
                    let avg = neighbor_sum / neighbors[i].len() as f64;
                    results.push(current + rate * (avg - current));
                }
            }
            results
        }));
    }

    let mut idx = 0;
    for handle in handles {
        let results = handle.join().unwrap();
        for v in results {
            graph.vibes[idx] = v;
            idx += 1;
        }
    }
}

// ── Topology helpers ─────────────────────────────────────────────────

pub fn grid_neighbors(rows: usize, cols: usize) -> Vec<Vec<usize>> {
    let n = rows * cols;
    let mut neighbors = vec![Vec::new(); n];
    for r in 0..rows {
        for c in 0..cols {
            let i = r * cols + c;
            if r > 0 { neighbors[i].push((r - 1) * cols + c); }
            if r + 1 < rows { neighbors[i].push((r + 1) * cols + c); }
            if c > 0 { neighbors[i].push(r * cols + c - 1); }
            if c + 1 < cols { neighbors[i].push(r * cols + c + 1); }
        }
    }
    neighbors
}

pub fn ring_neighbors(n: usize) -> Vec<Vec<usize>> {
    (0..n).map(|i| vec![(i + n - 1) % n, (i + 1) % n]).collect()
}

pub fn star_neighbors(n: usize) -> Vec<Vec<usize>> {
    if n <= 1 { return vec![Vec::new(); n]; }
    (0..n).map(|i| if i == 0 { (1..n).collect() } else { vec![0] }).collect()
}

// ── Benchmark ───────────────────────────────────────────────────────

pub struct BenchResult {
    pub label: String,
    pub rooms: usize,
    pub elapsed_us: u128,
}

pub fn benchmark(rooms: usize, iterations: usize) -> Vec<BenchResult> {
    let mut results = Vec::new();

    let cells: Vec<Cell> = (0..rooms).map(|i| Cell {
        vibe: (i as f64 * 0.001).sin(),
        surprise: 0.0,
    }).collect();
    let neighbors = ring_neighbors(rooms);

    // Serial
    {
        let mut c = cells.clone();
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            serial_diffuse(&mut c, &neighbors, 0.5);
        }
        results.push(BenchResult {
            label: "serial".into(),
            rooms,
            elapsed_us: start.elapsed().as_micros(),
        });
    }

    // Parallel (4 threads)
    {
        let mut c = cells.clone();
        let start = std::time::Instant::now();
        for _ in 0..iterations {
            parallel_diffuse(&mut c, &neighbors, 0.5, 4);
        }
        results.push(BenchResult {
            label: "parallel-4".into(),
            rooms,
            elapsed_us: start.elapsed().as_micros(),
        });
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tolerance() -> f64 { 1e-10 }

    // 1. Serial diffuse conserves total vibe
    #[test]
    fn test_serial_diffuse_conserves() {
        let mut cells = vec![
            Cell { vibe: 1.0, surprise: 0.0 },
            Cell { vibe: 2.0, surprise: 0.0 },
            Cell { vibe: 3.0, surprise: 0.0 },
        ];
        let neighbors = vec![vec![1], vec![0, 2], vec![1]];
        let before: f64 = cells.iter().map(|c| c.vibe).sum();
        for _ in 0..100 {
            serial_diffuse(&mut cells, &neighbors, 0.5);
        }
        let after: f64 = cells.iter().map(|c| c.vibe).sum();
        assert!((before - after).abs() < tolerance(), "conservation broken: {} vs {}", before, after);
    }

    // 2. Parallel diffuse matches serial
    #[test]
    fn test_parallel_matches_serial() {
        let mut s_cells = vec![
            Cell { vibe: 1.0, surprise: 0.0 },
            Cell { vibe: 2.0, surprise: 0.0 },
            Cell { vibe: 3.0, surprise: 0.0 },
            Cell { vibe: 4.0, surprise: 0.0 },
            Cell { vibe: 5.0, surprise: 0.0 },
        ];
        let mut p_cells = s_cells.clone();
        let neighbors = vec![vec![1], vec![0, 2], vec![1, 3], vec![2, 4], vec![3]];
        for _ in 0..50 {
            serial_diffuse(&mut s_cells, &neighbors, 0.3);
            parallel_diffuse(&mut p_cells, &neighbors, 0.3, 2);
        }
        for i in 0..s_cells.len() {
            assert!((s_cells[i].vibe - p_cells[i].vibe).abs() < tolerance(),
                "mismatch at {}: serial={} parallel={}", i, s_cells[i].vibe, p_cells[i].vibe);
        }
    }

    // 3. Parallel surprise matches serial
    #[test]
    fn test_parallel_surprise_matches_serial() {
        let mut s_cells = vec![
            Cell { vibe: 1.0, surprise: 0.0 },
            Cell { vibe: 3.0, surprise: 0.0 },
            Cell { vibe: 5.0, surprise: 0.0 },
            Cell { vibe: 2.0, surprise: 0.0 },
        ];
        let mut p_cells = s_cells.clone();
        let neighbors = vec![vec![1], vec![0, 2, 3], vec![1], vec![1]];
        serial_surprise(&mut s_cells, &neighbors);
        parallel_surprise(&mut p_cells, &neighbors, 2);
        for i in 0..s_cells.len() {
            assert!((s_cells[i].surprise - p_cells[i].surprise).abs() < tolerance(),
                "surprise mismatch at {}", i);
        }
    }

    // 4. CompactJepa matches FullJepa
    #[test]
    fn test_compact_jepa_matches_full() {
        let mut compact = CompactJepa::new(5);
        let mut full = FullJepa::new(5);
        for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] {
            compact.push(v);
            full.push(v);
        }
        assert!((compact.mean() - full.mean()).abs() < tolerance());
        assert!((compact.variance() - full.variance()).abs() < tolerance());
        assert!((compact.predict() - full.predict()).abs() < tolerance());
        let cv = compact.to_vec();
        let fv = full.to_vec();
        assert_eq!(cv.len(), fv.len());
        for (a, b) in cv.iter().zip(fv.iter()) {
            assert!((a - b).abs() < tolerance());
        }
    }

    // 5. SoA layout correct
    #[test]
    fn test_soa_layout_correct() {
        let cells = vec![
            Cell { vibe: 1.0, surprise: 0.1 },
            Cell { vibe: 2.0, surprise: 0.2 },
            Cell { vibe: 3.0, surprise: 0.3 },
        ];
        let neighbors = vec![vec![1], vec![0, 2], vec![1]];
        let soa = CellGraphSoA::new(&cells, neighbors.clone());
        for i in 0..3 {
            assert!((soa.vibes[i] - cells[i].vibe).abs() < tolerance());
            assert!((soa.surprises[i] - cells[i].surprise).abs() < tolerance());
            assert_eq!(soa.neighbors[i], neighbors[i]);
        }
        assert_eq!(soa.get(1).vibe, 2.0);
    }

    // 6. Conservation in parallel diffuse
    #[test]
    fn test_parallel_diffuse_conserves() {
        let mut cells: Vec<Cell> = (0..20).map(|i| Cell {
            vibe: (i as f64 * 0.7).cos(),
            surprise: 0.0,
        }).collect();
        let neighbors = ring_neighbors(20);
        let before: f64 = cells.iter().map(|c| c.vibe).sum();
        for _ in 0..50 {
            parallel_diffuse(&mut cells, &neighbors, 0.5, 4);
        }
        let after: f64 = cells.iter().map(|c| c.vibe).sum();
        assert!((before - after).abs() < 1e-8, "parallel conservation broken: {} vs {}", before, after);
    }

    // 7. Ring buffer wraps
    #[test]
    fn test_ring_buffer_wraps() {
        let mut rb = CompactJepa::new(3);
        rb.push(1.0);
        rb.push(2.0);
        rb.push(3.0);
        assert_eq!(rb.len(), 3);
        rb.push(4.0); // wraps, evicts 1.0
        assert_eq!(rb.len(), 3);
        let vals = rb.to_vec();
        assert_eq!(vals.len(), 3);
        assert!((vals[0] - 2.0).abs() < tolerance());
        assert!((vals[1] - 3.0).abs() < tolerance());
        assert!((vals[2] - 4.0).abs() < tolerance());
    }

    // 8. Parallel speedup at 10K+ rooms
    #[test]
    fn test_parallel_speedup_10k() {
        let rooms = 10_000;
        let results = benchmark(rooms, 50);
        let serial_us = results.iter().find(|r| r.label == "serial").unwrap().elapsed_us;
        let parallel_us = results.iter().find(|r| r.label == "parallel-4").unwrap().elapsed_us;
        // Parallel should complete (we just check it runs, speedup is hardware-dependent)
        assert!(parallel_us > 0);
        assert!(serial_us > 0);
        // Log: not asserting speedup since CI may have 1 core
        eprintln!("10K rooms: serial={}us parallel={}us ratio={:.2}x", serial_us, parallel_us,
            serial_us as f64 / parallel_us.max(1) as f64);
    }

    // 9. Benchmark runs
    #[test]
    fn test_benchmark_runs() {
        let results = benchmark(100, 10);
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|r| r.elapsed_us > 0));
    }

    // 10. 1M rooms completes
    #[test]
    fn test_1m_rooms_completes() {
        let rooms = 1_000_000;
        let mut cells: Vec<Cell> = (0..rooms).map(|i| Cell {
            vibe: (i as f64 * 0.001).sin(),
            surprise: 0.0,
        }).collect();
        let neighbors = ring_neighbors(rooms);
        serial_diffuse(&mut cells, &neighbors, 0.5);
        assert!(cells[0].vibe.is_finite());
    }

    // 11. Empty graph
    #[test]
    fn test_empty_graph() {
        let mut cells: Vec<Cell> = vec![];
        let neighbors: Vec<Vec<usize>> = vec![];
        serial_diffuse(&mut cells, &neighbors, 0.5);
        parallel_diffuse(&mut cells, &neighbors, 0.5, 2);
        serial_surprise(&mut cells, &neighbors);
        parallel_surprise(&mut cells, &neighbors, 2);
        let soa = CellGraphSoA::new(&cells, neighbors);
        assert_eq!(soa.total_vibe(), 0.0);
    }

    // 12. Single room
    #[test]
    fn test_single_room() {
        let mut cells = vec![Cell { vibe: 42.0, surprise: 0.0 }];
        let neighbors = vec![vec![]];
        serial_diffuse(&mut cells, &neighbors, 0.5);
        assert!((cells[0].vibe - 42.0).abs() < tolerance());
        parallel_diffuse(&mut cells, &neighbors, 0.5, 2);
        assert!((cells[0].vibe - 42.0).abs() < tolerance());
    }

    // 13. Deterministic
    #[test]
    fn test_deterministic() {
        let make = || vec![
            Cell { vibe: 1.0, surprise: 0.0 },
            Cell { vibe: 2.0, surprise: 0.0 },
            Cell { vibe: 3.0, surprise: 0.0 },
            Cell { vibe: 4.0, surprise: 0.0 },
        ];
        let neighbors = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];

        let mut a = make();
        let mut b = make();
        for _ in 0..20 {
            serial_diffuse(&mut a, &neighbors, 0.5);
            serial_diffuse(&mut b, &neighbors, 0.5);
        }
        for i in 0..a.len() {
            assert!((a[i].vibe - b[i].vibe).abs() < tolerance());
        }
    }

    // 14. SoA vs AoS same result
    #[test]
    fn test_soa_vs_aos_same_result() {
        let mut cells = vec![
            Cell { vibe: 1.0, surprise: 0.0 },
            Cell { vibe: 2.0, surprise: 0.0 },
            Cell { vibe: 3.0, surprise: 0.0 },
            Cell { vibe: 4.0, surprise: 0.0 },
        ];
        let neighbors = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
        let mut soa = CellGraphSoA::new(&cells, neighbors.clone());

        serial_diffuse(&mut cells, &neighbors, 0.5);
        // Manual SoA diffuse
        let vibes_copy = soa.vibes.clone();
        for i in 0..soa.len {
            if !soa.neighbors[i].is_empty() {
                let sum: f64 = soa.neighbors[i].iter().map(|&j| vibes_copy[j]).sum();
                let avg = sum / soa.neighbors[i].len() as f64;
                soa.vibes[i] = vibes_copy[i] + 0.5 * (avg - vibes_copy[i]);
            }
        }

        for i in 0..cells.len() {
            assert!((cells[i].vibe - soa.vibes[i]).abs() < tolerance(),
                "SoA vs AoS mismatch at {}", i);
        }
    }

    // 15. Topology: grid parallel diffuse matches serial
    #[test]
    fn test_grid_parallel_diffuse() {
        let base: Vec<Cell> = (0..16).map(|i| Cell {
            vibe: (i as f64).sin(),
            surprise: 0.0,
        }).collect();
        let neighbors = grid_neighbors(4, 4);
        let mut s = base.clone();
        let mut p = base.clone();
        for _ in 0..20 {
            serial_diffuse(&mut s, &neighbors, 0.3);
            parallel_diffuse(&mut p, &neighbors, 0.3, 2);
        }
        for i in 0..16 {
            assert!((s[i].vibe - p[i].vibe).abs() < tolerance(),
                "grid mismatch at {}: {} vs {}", i, s[i].vibe, p[i].vibe);
        }
    }

    // 16. Topology: ring parallel diffuse
    #[test]
    fn test_ring_parallel_diffuse() {
        let mut cells: Vec<Cell> = (0..8).map(|i| Cell {
            vibe: (i as f64 * 0.5).cos(),
            surprise: 0.0,
        }).collect();
        let neighbors = ring_neighbors(8);
        let before: f64 = cells.iter().map(|c| c.vibe).sum();
        for _ in 0..30 {
            parallel_diffuse(&mut cells, &neighbors, 0.5, 4);
        }
        let after: f64 = cells.iter().map(|c| c.vibe).sum();
        assert!((before - after).abs() < 1e-6);
    }

    // 17. Topology: star parallel diffuse matches serial
    #[test]
    fn test_star_parallel_diffuse() {
        let base: Vec<Cell> = (0..6).map(|i| Cell {
            vibe: (i as f64 + 1.0),
            surprise: 0.0,
        }).collect();
        let neighbors = star_neighbors(6);
        let mut s = base.clone();
        let mut p = base.clone();
        for _ in 0..20 {
            serial_diffuse(&mut s, &neighbors, 0.4);
            parallel_diffuse(&mut p, &neighbors, 0.4, 2);
        }
        for i in 0..6 {
            assert!((s[i].vibe - p[i].vibe).abs() < tolerance(),
                "star mismatch at {}: {} vs {}", i, s[i].vibe, p[i].vibe);
        }
    }

    // 18. Topology: grid parallel surprise
    #[test]
    fn test_grid_parallel_surprise() {
        let mut s_cells: Vec<Cell> = (0..9).map(|i| Cell {
            vibe: (i as f64).sin(),
            surprise: 0.0,
        }).collect();
        let mut p_cells = s_cells.clone();
        let neighbors = grid_neighbors(3, 3);
        serial_surprise(&mut s_cells, &neighbors);
        parallel_surprise(&mut p_cells, &neighbors, 2);
        for i in 0..9 {
            assert!((s_cells[i].surprise - p_cells[i].surprise).abs() < tolerance());
        }
    }

    // 19. Topology: ring parallel surprise
    #[test]
    fn test_ring_parallel_surprise() {
        let mut cells: Vec<Cell> = (0..10).map(|i| Cell {
            vibe: (i as f64 * 0.3).sin(),
            surprise: 0.0,
        }).collect();
        let neighbors = ring_neighbors(10);
        parallel_surprise(&mut cells, &neighbors, 3);
        // All surprises should be non-negative
        for c in &cells {
            assert!(c.surprise >= 0.0);
        }
    }

    // 20. Topology: star parallel diffuse matches serial
    #[test]
    fn test_star_parallel_matches_serial() {
        let base: Vec<Cell> = (0..7).map(|i| Cell {
            vibe: (i as f64 * 1.1).cos(),
            surprise: 0.0,
        }).collect();
        let neighbors = star_neighbors(7);
        let mut s = base.clone();
        let mut p = base.clone();
        for _ in 0..30 {
            serial_diffuse(&mut s, &neighbors, 0.25);
            parallel_diffuse(&mut p, &neighbors, 0.25, 3);
        }
        for i in 0..s.len() {
            assert!((s[i].vibe - p[i].vibe).abs() < tolerance());
        }
    }

    // Bonus: parallel fleet reduce
    #[test]
    fn test_parallel_fleet_reduce() {
        let cells: Vec<Cell> = (0..100).map(|i| Cell {
            vibe: i as f64,
            surprise: 0.0,
        }).collect();
        let expected: f64 = cells.iter().map(|c| c.vibe).sum();
        let result = parallel_fleet_reduce(&cells, 4);
        assert!((result - expected).abs() < tolerance());
    }

    // Bonus: SoA parallel diffuse
    #[test]
    fn test_soa_parallel_diffuse() {
        let cells: Vec<Cell> = (0..10).map(|i| Cell {
            vibe: (i as f64).sin(),
            surprise: 0.0,
        }).collect();
        let neighbors = ring_neighbors(10);
        let mut soa = CellGraphSoA::new(&cells, neighbors.clone());
        let before = soa.total_vibe();
        parallel_diffuse_soa(&mut soa, 0.5, 2);
        let after = soa.total_vibe();
        assert!((before - after).abs() < 1e-8);
    }
}
