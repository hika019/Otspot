// Copied into tests/ in a temporary source tree. Each nextest case has its own process.
use otspot_core::options::{SolverOptions, Tolerance};
use otspot_core::problem::{SolveRoute, SolveStatus};
use otspot_core::qp::{qcqp_route::profile_route, solve_qp_with};
use otspot_io::qplib::{parse_qplib, QplibProblem};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::Instant;

struct Meter;
#[global_allocator]
static METER: Meter = Meter;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static HIGH: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);

fn grow(n: usize) {
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(n, Relaxed);
    HIGH.fetch_max(LIVE.fetch_add(n, Relaxed) + n, Relaxed);
}

unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = System.alloc(l);
        if !p.is_null() {
            grow(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(l);
        if !p.is_null() {
            grow(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        System.dealloc(p, l);
        LIVE.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        let q = System.realloc(p, l, n);
        if !q.is_null() {
            LIVE.fetch_sub(l.size(), Relaxed);
            grow(n);
        }
        q
    }
}

static START: Mutex<Option<(Instant, usize)>> = Mutex::new(None);

fn stage(name: &str) {
    let mut start = START.lock().unwrap();
    if !name.is_empty() {
        print!("QCQP phase={name} ");
        std::fs::write("/proc/self/clear_refs", "5").unwrap();
        let live = LIVE.load(Relaxed);
        HIGH.store(live, Relaxed);
        BYTES.store(0, Relaxed);
        CALLS.store(0, Relaxed);
        *start = Some((Instant::now(), live));
    } else {
        let (instant, base) = start.take().unwrap();
        let ns = instant.elapsed().as_nanos();
        let calls = CALLS.load(Relaxed);
        let bytes = BYTES.load(Relaxed);
        let peak = HIGH.load(Relaxed) - base;
        let end = LIVE.load(Relaxed) as isize - base as isize;
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let rss = status
            .lines()
            .find_map(|s| s.strip_prefix("VmHWM:"))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap();
        println!("ns={ns} calls={calls} bytes={bytes} peak={peak} retained={end} rss_kib={rss}");
    }
}

fn run(case: &str, n: usize, m: usize, public: bool, storage_only: bool) {
    let mut opts = SolverOptions::default();
    opts.tolerance = Some(Tolerance::Custom(1e-6));
    opts.ipm.kkt_memory_budget_bytes = Some(4 << 30);
    opts.timeout_secs = Some(1000.0);
    opts.threads = 1;
    assert_eq!(
        otspot_num::linalg::kkt_solver::memory_budget_bytes(),
        4 << 30
    );
    let file = std::path::PathBuf::from(std::env::var_os("QCQP_INPUT").unwrap()).join(case);
    println!("QCQP case={case} public={public}");
    stage(if public { "parse_and_solve" } else { "parse" });
    let QplibProblem::Qp(src) = parse_qplib(&file).unwrap() else {
        panic!()
    };
    let res = if public {
        let res = solve_qp_with(&src, &opts);
        stage("");
        res
    } else {
        stage("");
        assert_eq!((src.num_vars, src.num_constraints), (n, m));
        assert_eq!(src.quadratic_constraints.len(), m);
        assert!(src
            .constraint_types
            .iter()
            .all(|s| *s == otspot_core::problem::ConstraintType::Le));
        assert!(src.bounds.iter().all(|b| *b == (0.0, 1.0)));
        assert_eq!(src.a.nnz(), if case == "mixed" { m / 2 } else { m });
        let nnz: usize = src.quadratic_constraints.iter().map(|q| q.nnz()).sum();
        assert_eq!(
            nnz,
            if case == "dense" {
                n * (n - 1) * m
            } else {
                2 * m
            }
        );
        println!(
            "QCQP input n={} m={} a={} quad={nnz}",
            src.num_vars,
            src.num_constraints,
            src.a.nnz()
        );
        let Some(res) = profile_route(&src, &opts, storage_only, stage) else {
            return;
        };
        res
    };
    assert_eq!(res.status, SolveStatus::Optimal);
    assert_eq!(res.stats.route, SolveRoute::ConicQcqpNonconvex);
    let x = &res.solution;
    assert_eq!(x.len(), src.num_vars);
    let err = x.iter().map(|v| (v - 1.0).abs()).fold(0.0, f64::max);
    let mut activity = vec![0.0; src.num_constraints];
    for (j, &v) in x.iter().enumerate() {
        assert!(v.is_finite());
        let (rows, vals) = src.a.column(j);
        for (&i, &a) in rows.iter().zip(vals) {
            activity[i] += a * v;
        }
    }
    let mut viol = 0.0_f64;
    for (k, row) in src.quadratic_constraints.iter().enumerate() {
        let q: f64 = row
            .triplets
            .iter()
            .map(|&(i, j, v)| 0.5 * v * x[i] * x[j])
            .sum();
        let residual = activity[k] + q - src.b[k];
        assert!(residual.is_finite());
        viol = viol.max(residual);
    }
    println!(
        "QCQP result obj={} nodes={} max_err={err} viol={viol}",
        res.objective, res.iterations
    );
    assert!(err <= 1e-6 && viol <= 1e-6);
    assert!((res.objective - (3.0 - src.num_vars as f64)).abs() <= 1e-6);
    assert!((res.objective - (3.0 - x.iter().sum::<f64>())).abs() <= 1e-6);
}
