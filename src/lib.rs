use rand::RngExt;
use std::sync::{Barrier, Mutex, RwLock};
use std::thread;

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
) -> (Vec<f64>, f64)
where
    F: Fn(&[f64]) -> f64,
{
    let mut rng = rand::rng();
    let mut swarm = init_swarm(num_particles, dimensions, config, &heuristic_fn, &mut rng);

    let mut g_best_score = f64::INFINITY;
    let mut g_best_pos = vec![0.0; dimensions];
    update_best(&swarm, &mut g_best_pos, &mut g_best_score);

    for _ in 0..config.max_iter {
        update_swarm(&mut swarm, &g_best_pos, config, &heuristic_fn, &mut rng);
        update_best(&swarm, &mut g_best_pos, &mut g_best_score);

        if is_converged(&swarm, config.epsilon) {
            break;
        }
    }

    (g_best_pos, g_best_score)
}

struct WorkerResult {
    best_pos: Vec<f64>,
    best_score: f64,
    converged: bool,
}

struct GlobalState {
    g_best_pos: Vec<f64>,
    g_best_score: f64,
    should_stop: bool,
}

fn save_best(slot: &Mutex<WorkerResult>, swarm: &Swarm, converged: bool) {
    let res = &mut *slot.lock().unwrap();
    res.converged = converged;
    update_best(swarm, &mut res.best_pos, &mut res.best_score);
}

fn update_global(global: &RwLock<GlobalState>, results: &[Mutex<WorkerResult>]) {
    let mut state = global.write().unwrap();
    let mut all_converged = true;

    for slot in results {
        let res = slot.lock().unwrap();
        all_converged &= res.converged;
        if res.best_score < state.g_best_score {
            state.g_best_score = res.best_score;
            state.g_best_pos.copy_from_slice(&res.best_pos);
        }
    }

    state.should_stop = all_converged;
}

fn sync_global(
    barrier: &Barrier,
    global: &RwLock<GlobalState>,
    results: &[Mutex<WorkerResult>],
) {
    if barrier.wait().is_leader() {
        update_global(global, results);
    }
    barrier.wait();
}

pub fn run_pso_par<F>(
    num_particles: usize,
    dimensions: usize,
    num_threads: usize,
    config: &PsoConfig,
    heuristic_fn: F,
) -> (Vec<f64>, f64)
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    if num_particles == 0 {
        return (vec![0.0; dimensions], f64::INFINITY);
    }

    let num_threads = num_threads.clamp(1, num_particles);
    let barrier = Barrier::new(num_threads);
    let global = RwLock::new(GlobalState {
        g_best_pos: vec![0.0; dimensions],
        g_best_score: f64::INFINITY,
        should_stop: false,
    });
    let results: Vec<Mutex<WorkerResult>> = (0..num_threads)
        .map(|_| {
            Mutex::new(WorkerResult {
                best_pos: vec![0.0; dimensions],
                best_score: f64::INFINITY,
                converged: false,
            })
        })
        .collect();

    thread::scope(|s| {
        for thread_id in 0..num_threads {
            let local_particles =
                num_particles / num_threads + usize::from(thread_id < num_particles % num_threads);

            let barrier = &barrier;
            let global = &global;
            let results = &results;
            let heuristic_fn = &heuristic_fn;

            s.spawn(move || {
                let mut rng = rand::rng();
                let mut swarm =
                    init_swarm(local_particles, dimensions, config, heuristic_fn, &mut rng);

                save_best(&results[thread_id], &swarm, false);
                sync_global(barrier, global, results);

                for _ in 0..config.max_iter {
                    {
                        let state = global.read().unwrap();
                        if state.should_stop {
                            break;
                        }
                        update_swarm(&mut swarm, &state.g_best_pos, config, heuristic_fn, &mut rng);
                    }

                    let converged = is_converged(&swarm, config.epsilon);
                    save_best(&results[thread_id], &swarm, converged);
                    sync_global(barrier, global, results);
                }
            });
        }
    });

    let state = global.into_inner().unwrap();
    (state.g_best_pos, state.g_best_score)
}
