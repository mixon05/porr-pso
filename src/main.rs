use clap::{Parser, ValueEnum};
use porr::{
    HeuristicId, PsoConfig, PsoResult, generalized_rosenbrock, generalized_rosenbrock_error_norm,
    generalized_rosenbrock_grad_norm, penalty, penalty_error_norm, penalty_grad_norm,
    run_process_worker, run_pso_channels, run_pso_par, run_pso_processes, run_pso_rpc, run_pso_seq,
    run_rpc_server,
};

#[derive(Parser)]
pub struct Args {
    /// Wewnętrzny tryb procesu potomnego (używany automatycznie przez --mode processes)
    #[arg(long, hide = true)]
    worker_proc: bool,

    /// Uruchom jako zdalny serwer RPC pod wskazanym adresem (np. 127.0.0.1:9001 lub 0.0.0.0:9001)
    #[arg(long, value_name = "ADDR")]
    rpc_server: Option<String>,

    /// Liczba cząstek w roju
    #[arg(short, long, required_unless_present_any = ["worker_proc", "rpc_server"])]
    particles: Option<usize>,

    /// Wymiar przestrzeni
    #[arg(short, long, required_unless_present_any = ["worker_proc", "rpc_server"])]
    dimensions: Option<usize>,

    /// Funkcja heurystyczna
    #[arg(short = 'f', long, required_unless_present_any = ["worker_proc", "rpc_server"])]
    heuristic: Option<Heuristic>,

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

    /// Liczba wątków lub procesów (ignorowana dla --mode seq i --mode rpc)
    #[arg(short, long, default_value_t = 1)]
    threads: usize,

    /// Lista adresów serwerów RPC rozdzielonych przecinkiem (np. 127.0.0.1:9001,127.0.0.1:9002)
    #[arg(long, value_delimiter = ',')]
    workers: Vec<String>,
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
    Processes,
    Channels,
    Rpc,
}

fn run_with_mode<F>(
    args: &Args,
    particles: usize,
    dimensions: usize,
    config: &PsoConfig,
    heuristic_id: HeuristicId,
    heuristic_fn: F,
) -> PsoResult
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    match args.mode {
        Mode::Seq => run_pso_seq(particles, dimensions, config, heuristic_fn),
        Mode::Threads => run_pso_par(particles, dimensions, args.threads, config, heuristic_fn),
        Mode::Processes => {
            run_pso_processes(particles, dimensions, args.threads, config, heuristic_id)
        }
        Mode::Channels => {
            run_pso_channels(particles, dimensions, args.threads, config, heuristic_fn)
        }
        Mode::Rpc => run_pso_rpc(particles, dimensions, &args.workers, config, heuristic_id),
    }
}

fn main() {
    let args = Args::parse();

    if args.worker_proc {
        run_process_worker();
        return;
    }

    if let Some(addr) = &args.rpc_server {
        run_rpc_server(addr);
        return;
    }

    if matches!(args.mode, Mode::Rpc) && args.workers.is_empty() {
        eprintln!("Błąd: dla --mode rpc musisz podać adresy workerów przez --workers host:port,...");
        std::process::exit(1);
    }

    let particles = args.particles.unwrap();
    let dimensions = args.dimensions.unwrap();
    let heuristic = args.heuristic.unwrap();

    let config = PsoConfig {
        w: args.w,
        c1: args.c1,
        c2: args.c2,
        epsilon: args.epsilon,
        max_iter: args.max_iter,
        init_bounds: (args.min_bound, args.max_bound),
    };

    let res = match heuristic {
        Heuristic::GeneralizedRosenbrock => run_with_mode(
            &args,
            particles,
            dimensions,
            &config,
            HeuristicId::GeneralizedRosenbrock,
            generalized_rosenbrock,
        ),
        Heuristic::Penalty => run_with_mode(
            &args,
            particles,
            dimensions,
            &config,
            HeuristicId::Penalty,
            penalty,
        ),
    };

    let (grad_norm, error_norm) = match heuristic {
        Heuristic::GeneralizedRosenbrock => (
            generalized_rosenbrock_grad_norm(&res.best_pos),
            generalized_rosenbrock_error_norm(&res.best_pos),
        ),
        Heuristic::Penalty => (
            penalty_grad_norm(&res.best_pos),
            penalty_error_norm(&res.best_pos),
        ),
    };

    let worker_count = match args.mode {
        Mode::Seq => 1,
        Mode::Rpc => args.workers.len(),
        Mode::Threads | Mode::Processes | Mode::Channels => args.threads,
    };

    println!("Mode:          {:?} (workers: {})", args.mode, worker_count);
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