use rand::RngExt;

pub const W: f64 = 0.7;
pub const C1: f64 = 1.5;
pub const C2: f64 = 1.5;
pub const EPSILON: f64 = 1e-6;
pub const MAX_ITER: i32 = 10_000;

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

pub fn run_pso_seq<F>(
    num_particles: usize,
    dimensions: usize,
    config: &PsoConfig,
    heuristic_fn: F,
) -> (Vec<f64>, f64)
where
    F: Fn(&[f64]) -> f64,
{
    let (low, high) = config.init_bounds;
    let n = num_particles * dimensions;
    let mut rng = rand::rng();

    let mut positions: Vec<f64> = (0..n).map(|_| rng.random_range(low..high)).collect();
    let mut velocities = vec![0.0; n];

    let mut p_best_positions = positions.clone();
    let mut p_best_scores: Vec<f64> = positions
        .chunks_exact(dimensions)
        .map(&heuristic_fn)
        .collect();

    let mut g_best_score = f64::INFINITY;
    let mut g_best_pos = vec![0.0; dimensions];
    for (i, &score) in p_best_scores.iter().enumerate() {
        if score < g_best_score {
            g_best_score = score;
            g_best_pos.copy_from_slice(&p_best_positions[i * dimensions..(i + 1) * dimensions]);
        }
    }

    for _ in 0..config.max_iter {

        for i in 0..num_particles {
            let start = i * dimensions;
            let end = start + dimensions;
            update_particle(
                &mut positions[start..end],
                &mut velocities[start..end],
                &mut p_best_positions[start..end],
                &mut p_best_scores[i],
                &g_best_pos,
                config,
                &heuristic_fn,
                &mut rng,
            );
        }

        let mut best_idx = None;
        for (i, &score) in p_best_scores.iter().enumerate() {
            if score < g_best_score {
                g_best_score = score;
                best_idx = Some(i);
            }
        }
        if let Some(i) = best_idx {
            g_best_pos.copy_from_slice(&p_best_positions[i * dimensions..(i + 1) * dimensions]);
        }

        if velocities.iter().all(|&v| v.abs() < config.epsilon) {
            break;
        }

    }

    (g_best_pos, g_best_score)
}
