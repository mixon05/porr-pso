use clap::{Parser, ValueEnum};
use porr::{
    PsoConfig, PsoResult,
    generalized_rosenbrock, penalty,
    generalized_rosenbrock_grad_norm,
    generalized_rosenbrock_error_norm,
    penalty_grad_norm,
    penalty_error_norm,
    run_pso_channels,
    run_pso_par,
    run_pso_seq,
};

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

    /// Tryb wykonania (sekwencyjny lub wybrane narzędzie równoległe)
    #[arg(long, value_enum, default_value_t = Mode::Seq)]
    mode: Mode,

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

    /// Liczba wątków (ignorowana dla --mode seq)
    #[arg(short, long, default_value_t = 1)]
    threads: usize,
}

#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum Heuristic {
    GeneralizedRosenbrock,
    Penalty,
}

#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum Mode {
    Seq,
    Threads,
    Channels,
}

fn run_with_mode<F>(args: &Args, config: &PsoConfig, heuristic_fn: F) -> PsoResult
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    match args.mode {
        Mode::Seq => run_pso_seq(args.particles, args.dimensions, config, heuristic_fn),
        Mode::Threads => {
            run_pso_par(args.particles, args.dimensions, args.threads, config, heuristic_fn)
        }
        Mode::Channels => {
            run_pso_channels(args.particles, args.dimensions, args.threads, config, heuristic_fn)
        }
    }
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

    let res = match args.heuristic {
        Heuristic::GeneralizedRosenbrock => run_with_mode(&args, &config, generalized_rosenbrock),
        Heuristic::Penalty => run_with_mode(&args, &config, penalty),
    };

    let (grad_norm, error_norm) = match args.heuristic {
        Heuristic::GeneralizedRosenbrock => (
            generalized_rosenbrock_grad_norm(&res.best_pos),
            generalized_rosenbrock_error_norm(&res.best_pos),
        ),
        Heuristic::Penalty => (
            penalty_grad_norm(&res.best_pos),
            penalty_error_norm(&res.best_pos),
        ),
    };

    println!("Mode:          {:?} (threads: {})", args.mode, args.threads);
    println!("Iterations:    {}", res.iterations);
    println!("Best score:    {:.6e}", res.best_score);
    if res.best_pos.len() <= 10 {
        println!("Best pos:      {:.4?}", res.best_pos);
    }
    println!("Grad norm:     {:.6e}", grad_norm);
    println!("Error norm:    {:.6e}", error_norm);
    println!("Total time:    {:?}", res.total_time);
    println!("Seq time:      {:?}", res.seq_time);
    println!("Parallel time: {:?}", res.parallel_time);
}