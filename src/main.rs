use clap::{Parser, ValueEnum};
use porr::{penalty, generalized_rosenbrock, run_pso_seq};
use std::time::Instant;

#[derive(Parser)]
pub struct Args {
    /// Liczba cząstek w roju
    #[arg(short, long)]
    particles: usize,

    /// Wymiar
    #[arg(short, long)]
    dimensions: usize,

    /// funkcja heurystyczna
    #[arg(short, long)]
    heuristic: Heuristic,
}

#[derive(ValueEnum, Clone, Debug)]
pub enum Heuristic {
    GeneralizedRosenbrock,
    Penalty,
}

fn main() {
    let Args {
        particles,
        dimensions,
        heuristic,
    } = Args::parse();

    let heuristic_fn: fn(x: &[f64]) -> f64 = match heuristic {
        Heuristic::GeneralizedRosenbrock => generalized_rosenbrock,
        Heuristic::Penalty => penalty,
    };

    let start = Instant::now();

    run_pso_seq(particles, dimensions, heuristic_fn);

    println!("{:?}", start.elapsed());
}
