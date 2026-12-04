use rand::RngExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};

pub fn generalized_rosenbrock(x: &[f64]) -> f64 {
    let mut sum = 1.0;
    for i in 1..x.len() {
        sum += 100.0 * (x[i] - x[i - 1].powi(2)).powi(2) + (1.0 - x[i - 1]).powi(2);
    }
    sum
}

pub fn penalty(x: &[f64]) -> f64 {
    let mut coeff1 = 0.0;
    let mut coeff2 = 0.0;

    for i in 0..x.len() {
        coeff1 += (x[i] - 1.0).powi(2) / 1e5;
        coeff2 += x[i].powi(2);
    }

    coeff1 + (coeff2 - 0.25).powi(2)
}


pub fn generalized_rosenbrock_grad_norm(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return 0.0;
    }
    let mut grad = vec![0.0; x.len()];
    for i in 1..x.len() {
        let diff = x[i] - x[i - 1].powi(2);
        grad[i - 1] += -400.0 * x[i - 1] * diff - 2.0 * (1.0 - x[i - 1]);
        grad[i] += 200.0 * diff;
    }
    grad.iter().map(|&g| g.powi(2)).sum::<f64>().sqrt()
}

pub fn generalized_rosenbrock_error_norm(x: &[f64]) -> f64 {
    x.iter().map(|&xi| (xi - 1.0).powi(2)).sum::<f64>().sqrt()
}

pub fn penalty_grad_norm(x: &[f64]) -> f64 {
    let sum_sq: f64 = x.iter().map(|&xi| xi.powi(2)).sum();
    let s = sum_sq - 0.25;
    x.iter()
        .map(|&xi| {
            let g = 2e-5 * (xi - 1.0) + 4.0 * s * xi;
            g.powi(2)
        })
        .sum::<f64>()
        .sqrt()
}

pub fn penalty_error_norm(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    // Dokładna współrzędna minimum z 2*d*t^3 + (1e-5 - 0.5)*t - 1e-5 = 0 (metoda Newtona)
    let d = x.len() as f64;
    let mut t_star = 0.5 / d.sqrt();
    for _ in 0..10 {
        let f = 2.0 * d * t_star.powi(3) + (1e-5 - 0.5) * t_star - 1e-5;
        let df = 6.0 * d * t_star.powi(2) + (1e-5 - 0.5);
        t_star -= f / df;
    }
    x.iter()
        .map(|&xi| (xi - t_star).powi(2))
        .sum::<f64>()
        .sqrt()
}

#[derive(Debug, Clone)]
pub struct PsoConfig {
    pub w: f64,
    pub c1: f64,
    pub c2: f64,
    pub epsilon: f64,
    pub max_iter: usize,
    pub init_bounds: (f64, f64),
}

impl Default for PsoConfig {
    fn default() -> Self {
        Self {
            // Parameters from the implementation from the article
            w: 0.5,
            c1: 2.0,
            c2: 2.0,
            epsilon: 1e-6,
            max_iter: 10_000,
            init_bounds: (-5.0, 5.0),
        }
    }
}

#[derive(Debug, Clone)]
pub struct PsoResult {
    pub best_pos: Vec<f64>,
    pub best_score: f64,
    pub iterations: usize,
    pub total_time: Duration,
    pub seq_time: Duration,
    pub parallel_time: Duration,
}

fn update_particle<F>(
    pos: &mut [f64],
    vel: &mut [f64],
    p_best_pos: &mut [f64],
    p_best_score: &mut f64,
    g_best_pos: &[f64],
    config: &PsoConfig,
    heuristic_fn: &F,
    rng: &mut impl rand::Rng,
) where
    F: Fn(&[f64]) -> f64,
{
    let r1: f64 = rng.random();
    let r2: f64 = rng.random();

    for d in 0..pos.len() {
        vel[d] = config.w * vel[d]
            + config.c1 * r1 * (p_best_pos[d] - pos[d])
            + config.c2 * r2 * (g_best_pos[d] - pos[d]);
        pos[d] += vel[d];
    }

    let score = heuristic_fn(pos);
    if score < *p_best_score {
        *p_best_score = score;
        p_best_pos.copy_from_slice(pos);
    }
}

struct Swarm {
    positions: Vec<f64>,
    velocities: Vec<f64>,
    p_best_positions: Vec<f64>,
    p_best_scores: Vec<f64>,
    dimensions: usize,
}

fn init_swarm<F>(
    num_particles: usize,
    dimensions: usize,
    config: &PsoConfig,
    heuristic_fn: &F,
    rng: &mut impl rand::Rng,
) -> Swarm
where
    F: Fn(&[f64]) -> f64,
{
    let (low, high) = config.init_bounds;
    let n = num_particles * dimensions;
    let positions: Vec<f64> = (0..n).map(|_| rng.random_range(low..high)).collect();
    let velocities = vec![0.0; n];
    let p_best_positions = positions.clone();
    let p_best_scores: Vec<f64> = positions
        .chunks_exact(dimensions)
        .map(heuristic_fn)
        .collect();

    Swarm {
        positions,
        velocities,
        p_best_positions,
        p_best_scores,
        dimensions,
    }
}

fn update_swarm<F>(
    swarm: &mut Swarm,
    g_best_pos: &[f64],
    config: &PsoConfig,
    heuristic_fn: &F,
    rng: &mut impl rand::Rng,
) where
    F: Fn(&[f64]) -> f64,
{
    let d = swarm.dimensions;
    for i in 0..swarm.p_best_scores.len() {
        let start = i * d;
        let end = start + d;
        update_particle(
            &mut swarm.positions[start..end],
            &mut swarm.velocities[start..end],
            &mut swarm.p_best_positions[start..end],
            &mut swarm.p_best_scores[i],
            g_best_pos,
            config,
            heuristic_fn,
            rng,
        );
    }
}

fn update_best(swarm: &Swarm, best_pos: &mut [f64], best_score: &mut f64) {
    let mut best_idx = None;
    for (i, &score) in swarm.p_best_scores.iter().enumerate() {
        if score < *best_score {
            *best_score = score;
            best_idx = Some(i);
        }
    }
    if let Some(i) = best_idx {
        let start = i * swarm.dimensions;
        best_pos.copy_from_slice(&swarm.p_best_positions[start..start + swarm.dimensions]);
    }
}

fn is_converged(swarm: &Swarm, epsilon: f64) -> bool {
    swarm.velocities.iter().all(|&v| v.abs() < epsilon)
}

pub fn run_pso_seq<F>(
    num_particles: usize,
    dimensions: usize,
    config: &PsoConfig,
    heuristic_fn: F,
) -> PsoResult
where
    F: Fn(&[f64]) -> f64,
{
    let total_start = Instant::now();

    // =========================================================================
    // CZĘŚĆ SEKWENCYJNA: cały algorytm wykonywany jednowątkowo — T(n, 1)
    // =========================================================================
    if num_particles == 0 || dimensions == 0 {
        let elapsed = total_start.elapsed();
        return PsoResult {
            best_pos: vec![0.0; dimensions],
            best_score: f64::INFINITY,
            iterations: 0,
            total_time: elapsed,
            seq_time: elapsed,
            parallel_time: Duration::ZERO,
        };
    }

    let mut rng = rand::rng();
    let mut swarm = init_swarm(num_particles, dimensions, config, &heuristic_fn, &mut rng);

    let mut g_best_score = f64::INFINITY;
    let mut g_best_pos = vec![0.0; dimensions];
    update_best(&swarm, &mut g_best_pos, &mut g_best_score);

    let mut iterations = 0;
    for iter in 0..config.max_iter {
        update_swarm(&mut swarm, &g_best_pos, config, &heuristic_fn, &mut rng);
        update_best(&swarm, &mut g_best_pos, &mut g_best_score);
        iterations = iter + 1;

        if is_converged(&swarm, config.epsilon) {
            break;
        }
    }

    let elapsed = total_start.elapsed();
    PsoResult {
        best_pos: g_best_pos,
        best_score: g_best_score,
        iterations,
        total_time: elapsed,
        seq_time: elapsed,
        parallel_time: Duration::ZERO,
    }
}

#[repr(align(64))]
struct CacheAligned<T>(T);

struct SpinBarrier {
    num_threads: usize,
    count: AtomicUsize,
    generation: AtomicUsize,
}

fn new_spin_barrier(num_threads: usize) -> CacheAligned<SpinBarrier> {
    CacheAligned(SpinBarrier {
        num_threads,
        count: AtomicUsize::new(0),
        generation: AtomicUsize::new(0),
    })
}

fn spin_barrier_wait(barrier: &SpinBarrier) {
    // Uwaga: `gen` jest słowem kluczowym od Rust 2024 — stąd nazwa `current_gen`
    let current_gen = barrier.generation.load(Ordering::Acquire);
    if barrier.count.fetch_add(1, Ordering::AcqRel) + 1 == barrier.num_threads {
        barrier.count.store(0, Ordering::Relaxed);
        barrier
            .generation
            .store(current_gen.wrapping_add(1), Ordering::Release);
    } else {
        let mut spins = 0u32;
        while barrier.generation.load(Ordering::Acquire) == current_gen {
            if spins < 1024 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
    }
}

struct WorkerResult {
    best_pos: Vec<f64>,
    best_score: f64,
    converged: bool,
}

fn make_result_buffer(
    num_threads: usize,
    dimensions: usize,
) -> Vec<CacheAligned<Mutex<WorkerResult>>> {
    (0..num_threads)
        .map(|_| {
            CacheAligned(Mutex::new(WorkerResult {
                best_pos: vec![0.0; dimensions],
                best_score: f64::INFINITY,
                converged: false,
            }))
        })
        .collect()
}

pub fn run_pso_par<F>(
    num_particles: usize,
    dimensions: usize,
    num_threads: usize,
    config: &PsoConfig,
    heuristic_fn: F,
) -> PsoResult
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    let total_start = Instant::now();

    // =========================================================================
    // CZĘŚĆ SEKWENCYJNA (NIESKALOWALNA): walidacja i alokacja struktur wspólnych
    // =========================================================================
    if num_particles == 0 || dimensions == 0 {
        let elapsed = total_start.elapsed();
        return PsoResult {
            best_pos: vec![0.0; dimensions],
            best_score: f64::INFINITY,
            iterations: 0,
            total_time: elapsed,
            seq_time: elapsed,
            parallel_time: Duration::ZERO,
        };
    }

    let num_threads = num_threads.clamp(1, num_particles);
    let barrier = new_spin_barrier(num_threads);
    // Dwa bufory (ping-pong) — eliminują drugą barierę oraz RwLock<GlobalState>
    let results = [
        make_result_buffer(num_threads, dimensions),
        make_result_buffer(num_threads, dimensions),
    ];
    let executed_iters = AtomicUsize::new(0);
    let worker0_compute = Mutex::new(Duration::ZERO);

    thread::scope(|s| {
        let base = num_particles / num_threads;
        let remainder = num_particles % num_threads;

        for thread_id in 0..num_threads {
            let local_particles = if thread_id < remainder { base + 1 } else { base };
            let barrier = &barrier.0;
            let results = &results;
            let heuristic_fn = &heuristic_fn;
            let executed_iters = &executed_iters;
            let worker0_compute = &worker0_compute;

            s.spawn(move || {
                let mut compute_time = Duration::ZERO;
                let mut rng = rand::rng();

                // =============================================================
                // CZĘŚĆ RÓWNOLEGŁA (SKALOWALNA): inicjalizacja pod-roju
                // =============================================================
                let t_init = if thread_id == 0 {
                    Some(Instant::now())
                } else {
                    None
                };
                let mut swarm =
                    init_swarm(local_particles, dimensions, config, heuristic_fn, &mut rng);

                // Lokalne kopie w cache L1 tego rdzenia (zero współdzielonego RwLock)
                let mut local_best_pos = vec![0.0; dimensions];
                let mut local_best_score = f64::INFINITY;
                let mut g_best_pos = vec![0.0; dimensions];
                let mut g_best_score = f64::INFINITY;

                update_best(&swarm, &mut local_best_pos, &mut local_best_score);
                if let Some(t) = t_init {
                    compute_time += t.elapsed();
                }

                // =============================================================
                // NARZUT SYNCHRONIZACJI: publikacja początkowego wyniku i bariera
                // =============================================================
                {
                    let mut slot = results[0][thread_id].0.lock().unwrap();
                    slot.best_score = local_best_score;
                    slot.best_pos.copy_from_slice(&local_best_pos);
                    slot.converged = false;
                }
                spin_barrier_wait(barrier);

                let mut iters_done = 0usize;
                for iter in 0..config.max_iter {
                    let read_buf = iter % 2;
                    let write_buf = 1 - read_buf;

                    // =========================================================
                    // CZĘŚĆ NIESKALOWALNA (REDUKCJA g_best): odczyt slotów
                    // =========================================================
                    let mut all_converged = true;
                    for k in 0..num_threads {
                        let idx = (thread_id + k) % num_threads;
                        let slot = results[read_buf][idx].0.lock().unwrap();
                        all_converged &= slot.converged;
                        if slot.best_score < g_best_score {
                            g_best_score = slot.best_score;
                            g_best_pos.copy_from_slice(&slot.best_pos);
                        }
                    }

                    if all_converged {
                        break;
                    }

                    // =========================================================
                    // CZĘŚĆ RÓWNOLEGŁA (SKALOWALNA): obliczenia na pod-roju
                    // =========================================================
                    let t_comp = if thread_id == 0 {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    update_swarm(&mut swarm, &g_best_pos, config, heuristic_fn, &mut rng);
                    update_best(&swarm, &mut local_best_pos, &mut local_best_score);
                    let converged = is_converged(&swarm, config.epsilon);
                    if let Some(t) = t_comp {
                        compute_time += t.elapsed();
                    }

                    // =========================================================
                    // NARZUT SYNCHRONIZACJI: zapis wyniku i jedyna bariera
                    // =========================================================
                    {
                        let mut slot = results[write_buf][thread_id].0.lock().unwrap();
                        slot.converged = converged;
                        if local_best_score < slot.best_score {
                            slot.best_score = local_best_score;
                            slot.best_pos.copy_from_slice(&local_best_pos);
                        }
                    }

                    iters_done = iter + 1;
                    spin_barrier_wait(barrier);
                }

                if thread_id == 0 {
                    *worker0_compute.lock().unwrap() = compute_time;
                    executed_iters.store(iters_done, Ordering::Relaxed);
                }
            });
        }
    });

    // =========================================================================
    // CZĘŚĆ SEKWENCYJNA (NIESKALOWALNA): zebranie końcowego wyniku
    // =========================================================================
    let mut g_best_score = f64::INFINITY;
    let mut g_best_pos = vec![0.0; dimensions];
    for buf in results {
        for slot in buf {
            let res = slot.0.into_inner().unwrap();
            if res.best_score < g_best_score {
                g_best_score = res.best_score;
                g_best_pos = res.best_pos;
            }
        }
    }

    let total_time = total_start.elapsed();
    let parallel_time = worker0_compute.into_inner().unwrap();
    let seq_time = total_time.saturating_sub(parallel_time);

    PsoResult {
        best_pos: g_best_pos,
        best_score: g_best_score,
        iterations: executed_iters.into_inner(),
        total_time,
        seq_time,
        parallel_time,
    }
}

enum WorkerCmd {
    Step(Option<Vec<f64>>),
    Stop,
}

struct WorkerMsg {
    new_best: Option<(Vec<f64>, f64)>,
    converged: bool,
}

pub fn run_pso_channels<F>(
    num_particles: usize,
    dimensions: usize,
    num_threads: usize,
    config: &PsoConfig,
    heuristic_fn: F,
) -> PsoResult
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    let total_start = Instant::now();

    // =========================================================================
    // CZĘŚĆ SEKWENCYJNA (NIESKALOWALNA): walidacja i inicjalizacja stanu
    // =========================================================================
    if num_particles == 0 || dimensions == 0 {
        let elapsed = total_start.elapsed();
        return PsoResult {
            best_pos: vec![0.0; dimensions],
            best_score: f64::INFINITY,
            iterations: 0,
            total_time: elapsed,
            seq_time: elapsed,
            parallel_time: Duration::ZERO,
        };
    }

    let num_threads = num_threads.clamp(1, num_particles);
    let mut g_best_pos = vec![0.0; dimensions];
    let mut g_best_score = f64::INFINITY;
    let mut iterations = 0usize;
    let worker0_compute = Mutex::new(Duration::ZERO);

    thread::scope(|s| {
        let (tx_res, rx_res) = mpsc::channel::<WorkerMsg>();
        let mut tx_cmds = Vec::with_capacity(num_threads);

        let base = num_particles / num_threads;
        let remainder = num_particles % num_threads;

        for thread_id in 0..num_threads {
            let local_particles = if thread_id < remainder { base + 1 } else { base };
            let (tx_cmd, rx_cmd) = mpsc::channel::<WorkerCmd>();
            tx_cmds.push(tx_cmd);

            let tx_res = tx_res.clone();
            let heuristic_fn = &heuristic_fn;
            let worker0_compute = &worker0_compute;

            s.spawn(move || {
                let mut compute_time = Duration::ZERO;
                let mut rng = rand::rng();

                // =============================================================
                // CZĘŚĆ RÓWNOLEGŁA (SKALOWALNA): inicjalizacja pod-roju
                // =============================================================
                let t_init = if thread_id == 0 {
                    Some(Instant::now())
                } else {
                    None
                };
                let mut swarm =
                    init_swarm(local_particles, dimensions, config, heuristic_fn, &mut rng);

                let mut local_best_pos = vec![0.0; dimensions];
                let mut local_best_score = f64::INFINITY;
                let mut g_best_local = vec![0.0; dimensions];

                update_best(&swarm, &mut local_best_pos, &mut local_best_score);
                if let Some(t) = t_init {
                    compute_time += t.elapsed();
                }

                let _ = tx_res.send(WorkerMsg {
                    new_best: Some((local_best_pos.clone(), local_best_score)),
                    converged: false,
                });

                while let Ok(WorkerCmd::Step(maybe_g_best)) = rx_cmd.recv() {
                    if let Some(new_g_best) = maybe_g_best {
                        g_best_local = new_g_best;
                    }

                    // =========================================================
                    // CZĘŚĆ RÓWNOLEGŁA (SKALOWALNA): obliczenia na pod-roju
                    // =========================================================
                    let t_comp = if thread_id == 0 {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    update_swarm(&mut swarm, &g_best_local, config, heuristic_fn, &mut rng);
                    let prev_score = local_best_score;
                    update_best(&swarm, &mut local_best_pos, &mut local_best_score);
                    let converged = is_converged(&swarm, config.epsilon);
                    if let Some(t) = t_comp {
                        compute_time += t.elapsed();
                    }

                    // =========================================================
                    // NARZUT KOMUNIKACJI: wysłanie komunikatu do koordynatora
                    // =========================================================
                    let new_best = if local_best_score < prev_score {
                        Some((local_best_pos.clone(), local_best_score))
                    } else {
                        None
                    };
                    let _ = tx_res.send(WorkerMsg {
                        new_best,
                        converged,
                    });
                }

                if thread_id == 0 {
                    *worker0_compute.lock().unwrap() = compute_time;
                }
            });
        }
        drop(tx_res);

        // =====================================================================
        // CZĘŚĆ SEKWENCYJNA KOORDYNATORA: redukcja g_best i sterowanie kanałami
        // =====================================================================
        for _ in 0..num_threads {
            let msg = rx_res.recv().unwrap();
            if let Some((pos, score)) = msg.new_best {
                if score < g_best_score {
                    g_best_score = score;
                    g_best_pos = pos;
                }
            }
        }

        let mut g_best_changed = true;
        for iter in 0..config.max_iter {
            for tx in &tx_cmds {
                let payload = if g_best_changed {
                    Some(g_best_pos.clone())
                } else {
                    None
                };
                tx.send(WorkerCmd::Step(payload)).unwrap();
            }

            g_best_changed = false;
            let mut all_converged = true;

            for _ in 0..num_threads {
                let msg = rx_res.recv().unwrap();
                all_converged &= msg.converged;
                if let Some((pos, score)) = msg.new_best {
                    if score < g_best_score {
                        g_best_score = score;
                        g_best_pos = pos;
                        g_best_changed = true;
                    }
                }
            }

            iterations = iter + 1;
            if all_converged {
                break;
            }
        }

        for tx in &tx_cmds {
            let _ = tx.send(WorkerCmd::Stop);
        }
    });

    let total_time = total_start.elapsed();
    let parallel_time = worker0_compute.into_inner().unwrap();
    let seq_time = total_time.saturating_sub(parallel_time);

    PsoResult {
        best_pos: g_best_pos,
        best_score: g_best_score,
        iterations,
        total_time,
        seq_time,
        parallel_time,
    }
}

#[derive(Debug, Clone, Copy)]
pub enum HeuristicId {
    GeneralizedRosenbrock = 0,
    Penalty = 1,
}

// =============================================================================
// WSPÓLNY PROTOKÓŁ BINARNY (IPC dla procesów oraz RPC po TCP)
// =============================================================================

fn write_u8<W: Write>(w: &mut W, val: u8) -> io::Result<()> {
    w.write_all(&[val])
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut buf = [0u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

fn write_u64<W: Write>(w: &mut W, val: u64) -> io::Result<()> {
    w.write_all(&val.to_le_bytes())
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn write_f64<W: Write>(w: &mut W, val: f64) -> io::Result<()> {
    w.write_all(&val.to_le_bytes())
}

fn read_f64<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut buf = [0u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}

fn write_f64_slice<W: Write>(w: &mut W, data: &[f64]) -> io::Result<()> {
    for &val in data {
        write_f64(w, val)?;
    }
    Ok(())
}

fn read_f64_slice<R: Read>(r: &mut R, dst: &mut [f64]) -> io::Result<()> {
    for val in dst.iter_mut() {
        *val = read_f64(r)?;
    }
    Ok(())
}

/// Pętla robocza wykonywana w procesie potomnym lub zdalnym serwerze RPC.
/// Obsługuje procedury: 1 = Init, 2 = Step, 0 = Stop.
fn run_worker_loop<R: Read, W: Write>(reader: &mut R, writer: &mut W) {
    let Ok(cmd) = read_u8(reader) else {
        return;
    };
    if cmd != 1 {
        return;
    }

    let heuristic_id = read_u8(reader).unwrap();
    let local_particles = read_u64(reader).unwrap() as usize;
    let dimensions = read_u64(reader).unwrap() as usize;
    let w = read_f64(reader).unwrap();
    let c1 = read_f64(reader).unwrap();
    let c2 = read_f64(reader).unwrap();
    let epsilon = read_f64(reader).unwrap();
    let min_bound = read_f64(reader).unwrap();
    let max_bound = read_f64(reader).unwrap();

    let config = PsoConfig {
        w,
        c1,
        c2,
        epsilon,
        max_iter: 0,
        init_bounds: (min_bound, max_bound),
    };

    let heuristic_fn: fn(&[f64]) -> f64 = match heuristic_id {
        0 => generalized_rosenbrock,
        1 => penalty,
        _ => panic!("Nieznany identyfikator heurystyki: {heuristic_id}"),
    };

    // =========================================================================
    // CZĘŚĆ RÓWNOLEGŁA (SKALOWALNA): inicjalizacja pod-roju w workerze
    // =========================================================================
    let mut rng = rand::rng();
    let t_init = Instant::now();
    let mut swarm = init_swarm(local_particles, dimensions, &config, &heuristic_fn, &mut rng);

    let mut local_best_pos = vec![0.0; dimensions];
    let mut local_best_score = f64::INFINITY;
    let mut g_best_local = vec![0.0; dimensions];
    update_best(&swarm, &mut local_best_pos, &mut local_best_score);
    let init_ns = t_init.elapsed().as_nanos() as u64;

    write_f64(writer, local_best_score).unwrap();
    write_f64_slice(writer, &local_best_pos).unwrap();
    write_u64(writer, init_ns).unwrap();
    writer.flush().unwrap();

    while let Ok(tag) = read_u8(reader) {
        if tag != 2 {
            break;
        }
        let has_g_best = read_u8(reader).unwrap();
        if has_g_best == 1 {
            read_f64_slice(reader, &mut g_best_local).unwrap();
        }

        // =====================================================================
        // CZĘŚĆ RÓWNOLEGŁA (SKALOWALNA): krok PSO na lokalnym pod-roju
        // =====================================================================
        let t_step = Instant::now();
        update_swarm(&mut swarm, &g_best_local, &config, &heuristic_fn, &mut rng);
        let prev_score = local_best_score;
        update_best(&swarm, &mut local_best_pos, &mut local_best_score);
        let converged = is_converged(&swarm, config.epsilon);
        let step_ns = t_step.elapsed().as_nanos() as u64;

        write_u8(writer, u8::from(converged)).unwrap();
        if local_best_score < prev_score {
            write_u8(writer, 1).unwrap();
            write_f64(writer, local_best_score).unwrap();
            write_f64_slice(writer, &local_best_pos).unwrap();
        } else {
            write_u8(writer, 0).unwrap();
        }
        write_u64(writer, step_ns).unwrap();
        writer.flush().unwrap();
    }
}

/// Wspólny koordynator rozsyłający wywołania Init/Step/Stop do procesów lub serwerów RPC.
fn run_pso_coordinator<R: Read, W: Write>(
    readers: &mut [R],
    writers: &mut [W],
    num_particles: usize,
    dimensions: usize,
    config: &PsoConfig,
    heuristic: HeuristicId,
) -> (Vec<f64>, f64, usize, Duration) {
    let num_workers = readers.len();
    let base = num_particles / num_workers;
    let remainder = num_particles % num_workers;

    // 1. Rozesłanie polecenia Init do wszystkich workerów
    for (worker_id, writer) in writers.iter_mut().enumerate() {
        let local_particles = if worker_id < remainder { base + 1 } else { base };
        write_u8(writer, 1).unwrap();
        write_u8(writer, heuristic as u8).unwrap();
        write_u64(writer, local_particles as u64).unwrap();
        write_u64(writer, dimensions as u64).unwrap();
        write_f64(writer, config.w).unwrap();
        write_f64(writer, config.c1).unwrap();
        write_f64(writer, config.c2).unwrap();
        write_f64(writer, config.epsilon).unwrap();
        write_f64(writer, config.init_bounds.0).unwrap();
        write_f64(writer, config.init_bounds.1).unwrap();
        writer.flush().unwrap();
    }

    // 2. Sekwencyjne zebranie początkowego g_best
    let mut g_best_pos = vec![0.0; dimensions];
    let mut g_best_score = f64::INFINITY;
    let mut tmp_pos = vec![0.0; dimensions];
    let mut worker0_compute_ns = 0u64;

    for (worker_id, reader) in readers.iter_mut().enumerate() {
        let score = read_f64(reader).unwrap();
        read_f64_slice(reader, &mut tmp_pos).unwrap();
        let init_ns = read_u64(reader).unwrap();
        if worker_id == 0 {
            worker0_compute_ns += init_ns;
        }
        if score < g_best_score {
            g_best_score = score;
            g_best_pos.copy_from_slice(&tmp_pos);
        }
    }

    // 3. Główna pętla iteracji koordynatora
    let mut iterations = 0usize;
    let mut g_best_changed = true;

    for iter in 0..config.max_iter {
        for writer in writers.iter_mut() {
            write_u8(writer, 2).unwrap();
            if g_best_changed {
                write_u8(writer, 1).unwrap();
                write_f64_slice(writer, &g_best_pos).unwrap();
            } else {
                write_u8(writer, 0).unwrap();
            }
            writer.flush().unwrap();
        }

        g_best_changed = false;
        let mut all_converged = true;

        for (worker_id, reader) in readers.iter_mut().enumerate() {
            let converged = read_u8(reader).unwrap() != 0;
            all_converged &= converged;

            let has_new_best = read_u8(reader).unwrap();
            if has_new_best == 1 {
                let score = read_f64(reader).unwrap();
                read_f64_slice(reader, &mut tmp_pos).unwrap();
                if score < g_best_score {
                    g_best_score = score;
                    g_best_pos.copy_from_slice(&tmp_pos);
                    g_best_changed = true;
                }
            }

            let step_ns = read_u64(reader).unwrap();
            if worker_id == 0 {
                worker0_compute_ns += step_ns;
            }
        }

        iterations = iter + 1;
        if all_converged {
            break;
        }
    }

    // 4. Zakończenie sesji we wszystkich workerach
    for writer in writers.iter_mut() {
        let _ = write_u8(writer, 0);
        let _ = writer.flush();
    }

    (
        g_best_pos,
        g_best_score,
        iterations,
        Duration::from_nanos(worker0_compute_ns),
    )
}

/// Punkt wejścia dla procesu potomnego uruchamianego z flagą `--worker-proc`.
pub fn run_process_worker() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());
    run_worker_loop(&mut reader, &mut writer);
}

pub fn run_pso_processes(
    num_particles: usize,
    dimensions: usize,
    num_processes: usize,
    config: &PsoConfig,
    heuristic: HeuristicId,
) -> PsoResult {
    let total_start = Instant::now();

    // =========================================================================
    // CZĘŚĆ SEKWENCYJNA (NIESKALOWALNA): walidacja i uruchomienie procesów OS
    // =========================================================================
    if num_particles == 0 || dimensions == 0 {
        let elapsed = total_start.elapsed();
        return PsoResult {
            best_pos: vec![0.0; dimensions],
            best_score: f64::INFINITY,
            iterations: 0,
            total_time: elapsed,
            seq_time: elapsed,
            parallel_time: Duration::ZERO,
        };
    }

    let num_processes = num_processes.clamp(1, num_particles);
    let exe = std::env::current_exe().expect("Nie udało się odczytać ścieżki pliku wykonywalnego");

    let mut children = Vec::with_capacity(num_processes);
    let mut readers = Vec::with_capacity(num_processes);
    let mut writers = Vec::with_capacity(num_processes);

    for _ in 0..num_processes {
        let mut child = Command::new(&exe)
            .arg("--worker-proc")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("Nie udało się uruchomić procesu potomnego");

        let child_in = child.stdin.take().unwrap();
        let child_out = child.stdout.take().unwrap();
        writers.push(BufWriter::new(child_in));
        readers.push(BufReader::new(child_out));
        children.push(child);
    }

    let (best_pos, best_score, iterations, parallel_time) = run_pso_coordinator(
        &mut readers,
        &mut writers,
        num_particles,
        dimensions,
        config,
        heuristic,
    );

    // Zamknięcie potoków i poczekanie na zakończenie wszystkich procesów potomnych
    drop(writers);
    drop(readers);
    for mut child in children {
        let _ = child.wait();
    }

    let total_time = total_start.elapsed();
    let seq_time = total_time.saturating_sub(parallel_time);

    PsoResult {
        best_pos,
        best_score,
        iterations,
        total_time,
        seq_time,
        parallel_time,
    }
}

/// Serwer RPC nasłuchujący na wskazanym adresie (np. `0.0.0.0:9001`).
/// Po obsłużeniu jednego uruchomienia wraca do nasłuchiwania kolejnego klienta.
pub fn run_rpc_server(addr: &str) {
    let listener = TcpListener::bind(addr).expect("Nie udało się uruchomić serwera RPC");
    println!("RPC worker nasłuchuje na {addr}");

    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            continue;
        };
        let _ = stream.set_nodelay(true);
        let reader_stream = stream.try_clone().expect("Nie udało się sklonować gniazda TCP");
        let mut reader = BufReader::new(reader_stream);
        let mut writer = BufWriter::new(stream);
        run_worker_loop(&mut reader, &mut writer);
    }
}

pub fn run_pso_rpc(
    num_particles: usize,
    dimensions: usize,
    worker_addrs: &[String],
    config: &PsoConfig,
    heuristic: HeuristicId,
) -> PsoResult {
    let total_start = Instant::now();

    // =========================================================================
    // CZĘŚĆ SEKWENCYJNA (NIESKALOWALNA): walidacja i nawiązanie połączeń TCP
    // =========================================================================
    if num_particles == 0 || dimensions == 0 {
        let elapsed = total_start.elapsed();
        return PsoResult {
            best_pos: vec![0.0; dimensions],
            best_score: f64::INFINITY,
            iterations: 0,
            total_time: elapsed,
            seq_time: elapsed,
            parallel_time: Duration::ZERO,
        };
    }

    assert!(
        !worker_addrs.is_empty(),
        "Tryb RPC wymaga podania co najmniej jednego adresu w --workers"
    );

    let num_workers = worker_addrs.len().clamp(1, num_particles);
    let mut readers = Vec::with_capacity(num_workers);
    let mut writers = Vec::with_capacity(num_workers);

    for addr in &worker_addrs[..num_workers] {
        let stream = TcpStream::connect(addr)
            .unwrap_or_else(|e| panic!("Nie udało się połączyć z workerem RPC {addr}: {e}"));
        let _ = stream.set_nodelay(true);
        let reader_stream = stream.try_clone().unwrap();
        readers.push(BufReader::new(reader_stream));
        writers.push(BufWriter::new(stream));
    }

    let (best_pos, best_score, iterations, parallel_time) = run_pso_coordinator(
        &mut readers,
        &mut writers,
        num_particles,
        dimensions,
        config,
        heuristic,
    );

    drop(writers);
    drop(readers);

    let total_time = total_start.elapsed();
    let seq_time = total_time.saturating_sub(parallel_time);

    PsoResult {
        best_pos,
        best_score,
        iterations,
        total_time,
        seq_time,
        parallel_time,
    }
}