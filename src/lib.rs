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

fn max_abs(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max)
}



fn update_particle(
    pos: &mut [f64],
    vel: &mut [f64],
    p_best_pos: &mut [f64],
    p_best_score: &mut f64,
    g_best_pos: &[f64],
    heuristic_fn: fn(&[f64]) -> f64,
    rng: &mut impl rand::Rng,
) {
    for d in 0..pos.len() {
        let r1: f64 = rng.random();
        let r2: f64 = rng.random();
        vel[d] =
            W * vel[d] + C1 * r1 * (p_best_pos[d] - pos[d]) + C2 * r2 * (g_best_pos[d] - pos[d]);
        pos[d] = pos[d] + vel[d];
    }

    let score = heuristic_fn(pos);
    if score < *p_best_score {
        *p_best_score = score;
        p_best_pos.copy_from_slice(pos);
    }
}

pub fn run_pso_seq(
    num_particles: usize,
    dimensions: usize,
    heuristic_fn: fn(&[f64]) -> f64,
) -> (Vec<f64>, f64) {
    let n = num_particles * dimensions;
    let mut rng = rand::rng();

    let mut positions: Vec<f64> = (0..n).map(|_| rng.random_range(-5.0..5.0)).collect();
    let mut velocities = vec![0.0; n];

    let mut p_best_positions = positions.clone();
    let mut p_best_scores: Vec<f64> = positions
        .chunks(dimensions)
        .map(|pos| heuristic_fn(pos))
        .collect();

    let mut g_best_score = f64::INFINITY;
    let mut g_best_pos = vec![0.0; dimensions];
    for i in 0..num_particles {
        if p_best_scores[i] < g_best_score {
            g_best_score = p_best_scores[i];
            g_best_pos.copy_from_slice(&p_best_positions[i * dimensions..(i + 1) * dimensions]);
        }
    }

    let mut iter = 0;
    loop {
        for i in 0..num_particles {
            let start = i * dimensions;
            let end = start + dimensions;
            update_particle(
                &mut positions[start..end],
                &mut velocities[start..end],
                &mut p_best_positions[start..end],
                &mut p_best_scores[i],
                &g_best_pos,
                heuristic_fn,
                &mut rng,
            );

            if p_best_scores[i] < g_best_score {
                g_best_score = p_best_scores[i];
                g_best_pos.copy_from_slice(&p_best_positions[start..end]);
            }
        }
        if max_abs(&velocities) < EPSILON {
            break;
        }
        if iter > MAX_ITER {
            break;
        }
        iter += 1;
    }
    (g_best_pos, g_best_score)
}
