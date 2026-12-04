use clap::{Parser, ValueEnum};
use porr::{PsoConfig, generalized_rosenbrock, penalty, run_pso_par, run_pso_seq};
use std::time::Instant;

#[derive(Parser)]
pub struct Args {
    /// Liczba cząstek w roju
    #[arg(short, long)]
    particles: usize,

    /// Wymiar przestrzeni
    #[arg(short, long)]
    dimensions: usize,

    /// Funkcja heurystyczna
    #[arg(short = 'f', long)]
    heuristic: Heuristic,

    /// Współczynnik bezwładności (w)
    #[arg(short, long, default_value_t = PsoConfig::default().w)]
    w: f64,

    /// Współczynnik kognitywny (c1)
    #[arg(long, default_value_t = PsoConfig::default().c1)]
    c1: f64,

    /// Współczynnik społeczny (c2)
    #[arg(long, default_value_t = PsoConfig::default().c2)]
    c2: f64,

    /// Próg zatrzymania dla maksymalnej prędkości
    #[arg(short, long, default_value_t = PsoConfig::default().epsilon)]
    epsilon: f64,

    /// Maksymalna liczba iteracji
    #[arg(short, long, default_value_t = PsoConfig::default().max_iter)]
    max_iter: usize,

    /// Dolna granica losowania pozycji początkowych
    #[arg(long, default_value_t = PsoConfig::default().init_bounds.0, allow_hyphen_values = true)]
    min_bound: f64,

    /// Górna granica losowania pozycji początkowych
    #[arg(long, default_value_t = PsoConfig::default().init_bounds.1, allow_hyphen_values = true)]
    max_bound: f64,

    /// Liczba wątków
    #[arg(short, long, default_value_t = 1)]
    threads: usize,
}

#[derive(ValueEnum, Clone, Debug)]
pub enum Heuristic {
    GeneralizedRosenbrock,
    Penalty,
}

fn main() {
    let args = Args::parse();

    let config = PsoConfig {
        w: args.w,
        c1: args.c1,
        c2: args.c2,
        epsilon: args.epsilon,
        max_iter: args.max_iter,
        init_bounds: (args.min_bound, args.max_bound),
    };

    let start = Instant::now();

    let (best_pos, best_score) = match (args.heuristic, args.threads <= 1) {
        (Heuristic::GeneralizedRosenbrock, true) => {
            run_pso_seq(args.particles, args.dimensions, &config, generalized_rosenbrock)
        }
        (Heuristic::GeneralizedRosenbrock, false) => run_pso_par(
            args.particles,
            args.dimensions,
            args.threads,
            &config,
            generalized_rosenbrock,
        ),
        (Heuristic::Penalty, true) => {
            run_pso_seq(args.particles, args.dimensions, &config, penalty)
        }
        (Heuristic::Penalty, false) => {
            run_pso_par(args.particles, args.dimensions, args.threads, &config, penalty)
        }
    };

    let elapsed = start.elapsed();

    println!("Best score: {:.6e}", best_score);
    if best_pos.len() <= 10 {
        println!("Best pos:   {:.4?}", best_pos);
    }
    println!("Elapsed:    {:?}", elapsed);
}