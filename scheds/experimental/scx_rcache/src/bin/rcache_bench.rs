// SPDX-License-Identifier: GPL-2.0-only

//! rcache_bench: workloads with different cache-reuse behavior, for
//! comparing schedulers.
//!
//! `run` starts a mix of threads on a set of CPUs and reports, per kind of
//! thread, the work done, the CPU time each thread got and the cache lines
//! loaded into L2 while it ran:
//!
//! - heavy: follows a random chain of pointers through a working set that
//!   fits in an L2 cache. Each step waits for the one before it, so a line
//!   that is not in L2 costs its full latency. This is the thread that has
//!   something to lose when it moves or when others evict its data.
//! - light: arithmetic in registers. It keeps almost nothing in the cache
//!   and evicts almost nothing.
//! - stream: writes through a buffer larger than an L2 cache, over and
//!   over. It reuses nothing and evicts everything.
//! - sleeper: sleeps, then passes once over its working set, and repeats.
//!   It reports how late it woke and how long the pass took.
//!
//! `decay` measures, on one CPU and with one thread, what a pass over a
//! warm working set costs after a given amount of other data was loaded
//! into the same L2. It is the experiment the scheduler's model rests on.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use scx_utils::perf::{bindings, perf_event_open};

const LINE_BYTES: usize = 64;
const WARMUP: u32 = 0;
const MEASURE: u32 = 1;
const STOP: u32 = 2;

#[derive(Parser)]
#[command(about = "Workloads with different cache-reuse behavior")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run a mix of threads and report what each kind got done.
    Run(RunArgs),
    /// Measure how a warm working set decays as other data is loaded.
    Decay(DecayArgs),
}

#[derive(clap::Args)]
struct RunArgs {
    /// The CPUs the threads may run on, such as 0,2,4 or 0-7.
    #[arg(long, default_value = "0,2,4,6,8,10,12,14")]
    cpus: String,
    /// Seconds to run before measuring, and seconds to measure.
    #[arg(long, default_value = "2")]
    warmup: u64,
    #[arg(long, default_value = "10")]
    secs: u64,
    /// Threads that chase pointers through a working set of --heavy-kb.
    #[arg(long, default_value = "0")]
    heavy: usize,
    #[arg(long, default_value = "512")]
    heavy_kb: usize,
    /// Threads that compute in registers.
    #[arg(long, default_value = "0")]
    light: usize,
    /// Threads that compute in registers at nice 5, a lower priority.
    #[arg(long, default_value = "0")]
    light_nice: usize,
    /// Threads that write through a buffer of --stream-kb.
    #[arg(long, default_value = "0")]
    stream: usize,
    #[arg(long, default_value = "8192")]
    stream_kb: usize,
    /// Threads that sleep --sleep-us and then pass once over --sleeper-kb.
    #[arg(long, default_value = "0")]
    sleeper: usize,
    #[arg(long, default_value = "512")]
    sleeper_kb: usize,
    #[arg(long, default_value = "2000")]
    sleep_us: u64,
    /// A label to print with every line of the result.
    #[arg(long, default_value = "")]
    label: String,
}

#[derive(clap::Args)]
struct DecayArgs {
    /// The CPU to measure on.
    #[arg(long, default_value = "0")]
    cpu: usize,
    /// A CPU with another L2 cache, to measure a pass after a migration.
    #[arg(long, default_value = "2")]
    other_cpu: usize,
    /// The working set in KB.
    #[arg(long, default_value = "512")]
    kb: usize,
    /// Repetitions per point. The median is reported.
    #[arg(long, default_value = "200")]
    reps: usize,
}

/// One cache line. The first word is the chain's next line.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u64; 8]);

/// A small random number generator, so that runs repeat.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// A working set of `kb` KB whose lines form one random cycle: following
/// the chain from any line visits every line once before it returns.
fn chain(kb: usize, seed: u64) -> Vec<Line> {
    let count = (kb * 1024 / LINE_BYTES).max(2);
    let mut order: Vec<usize> = (0..count).collect();
    let mut rng = Rng(seed | 1);
    // Sattolo's algorithm: a random permutation that is a single cycle.
    for index in (1..count).rev() {
        let other = (rng.next() % index as u64) as usize;
        order.swap(index, other);
    }
    let mut lines = vec![Line([0; 8]); count];
    for index in 0..count {
        lines[index].0[0] = order[index] as u64;
    }
    lines
}

/// Follow the chain for one pass, from line `start`. Returns where it
/// ended, which is `start` again.
#[inline(never)]
fn pass(lines: &[Line], start: usize) -> usize {
    let mut index = start;
    for _ in 0..lines.len() {
        index = lines[index].0[0] as usize;
    }
    std::hint::black_box(index)
}

/// The CPUs a list such as "0,2,4" or "0-7" names.
fn cpu_list(text: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in text.trim().split(',') {
        let mut ends = part.split('-');
        let Some(Ok(first)) = ends.next().map(str::parse::<usize>) else {
            continue;
        };
        let last = ends
            .next()
            .and_then(|end| end.parse().ok())
            .unwrap_or(first);
        cpus.extend(first..=last);
    }
    cpus
}

/// Restrict the calling thread to `cpus`.
fn pin(cpus: &[usize]) {
    // SAFETY: the set is initialized before use, and 0 names this thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for cpu in cpus {
            libc::CPU_SET(*cpu, &mut set);
        }
        libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
    }
}

/// A hardware counter of the calling thread: the cache lines loaded into
/// L2 while it runs in user space. The event is Intel's L2_LINES_IN.ALL,
/// which the performance cores have.
struct Fills(i32);

impl Fills {
    fn open() -> Option<Fills> {
        let mut attr = bindings::perf_event_attr {
            type_: bindings::PERF_TYPE_RAW,
            config: 0x1f25,
            size: size_of::<bindings::perf_event_attr>() as u32,
            ..Default::default()
        };
        attr.set_exclude_kernel(1);
        attr.set_exclude_hv(1);
        // SAFETY: the attributes are initialized, and ask for a count only.
        let fd = unsafe { perf_event_open(&mut attr, 0, -1, -1, 0) };
        if fd < 0 { None } else { Some(Fills(fd)) }
    }

    fn read(&self) -> u64 {
        let mut count = 0_u64;
        // SAFETY: the buffer is the eight bytes the counter is read into.
        unsafe { libc::read(self.0, (&raw mut count).cast(), 8) };
        count
    }
}

impl Drop for Fills {
    fn drop(&mut self) {
        // SAFETY: the descriptor is this counter's own.
        unsafe { libc::close(self.0) };
    }
}

/// The CPU time of the calling thread, in nanoseconds.
fn cpu_ns() -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the clock exists and the structure is ours.
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
    time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64
}

/// How often the calling thread lost the CPU without asking to.
fn preemptions() -> u64 {
    // SAFETY: the structure is ours, and zeroed is a valid rusage.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_THREAD, &mut usage);
        usage.ru_nivcsw as u64
    }
}

/// What a thread measures of itself at one moment.
#[derive(Clone, Copy, Default)]
struct Snapshot {
    ops: u64,
    cpu_ns: u64,
    fills: u64,
    preemptions: u64,
    cpu_changes: u64,
}

/// What a thread did between the start and the end of the measurement.
#[derive(Default)]
struct Outcome {
    ops: u64,
    cpu_ns: u64,
    fills: Option<u64>,
    preemptions: u64,
    cpu_changes: u64,
    /// For a sleeper: how late each wakeup was and how long each pass
    /// took, in nanoseconds.
    late_ns: Vec<u64>,
    pass_ns: Vec<u64>,
}

/// The bookkeeping every kind of thread shares: it counts operations and
/// CPU changes, and takes a snapshot when the measurement starts and ends.
struct Meter {
    phase: Arc<AtomicU32>,
    fills: Option<Fills>,
    ops: u64,
    cpu_changes: u64,
    last_cpu: i32,
    start: Option<Snapshot>,
}

impl Meter {
    fn new(phase: Arc<AtomicU32>, cpus: &[usize]) -> Meter {
        pin(cpus);
        Meter {
            phase,
            fills: Fills::open(),
            ops: 0,
            cpu_changes: 0,
            // SAFETY: sched_getcpu() has no preconditions.
            last_cpu: unsafe { libc::sched_getcpu() },
            start: None,
        }
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            ops: self.ops,
            cpu_ns: cpu_ns(),
            fills: self.fills.as_ref().map_or(0, Fills::read),
            preemptions: preemptions(),
            cpu_changes: self.cpu_changes,
        }
    }

    /// Account `ops` operations. False once the run is over.
    fn tick(&mut self, ops: u64) -> bool {
        self.ops += ops;
        // SAFETY: sched_getcpu() has no preconditions.
        let cpu = unsafe { libc::sched_getcpu() };
        if cpu != self.last_cpu {
            self.cpu_changes += 1;
            self.last_cpu = cpu;
        }
        match self.phase.load(Ordering::Relaxed) {
            WARMUP => true,
            MEASURE => {
                if self.start.is_none() {
                    self.start = Some(self.snapshot());
                }
                true
            }
            _ => false,
        }
    }

    fn measuring(&self) -> bool {
        self.start.is_some()
    }

    fn finish(self) -> Outcome {
        let end = self.snapshot();
        let start = self.start.unwrap_or(end);
        Outcome {
            ops: end.ops - start.ops,
            cpu_ns: end.cpu_ns - start.cpu_ns,
            fills: self.fills.as_ref().map(|_| end.fills - start.fills),
            preemptions: end.preemptions - start.preemptions,
            cpu_changes: end.cpu_changes - start.cpu_changes,
            ..Default::default()
        }
    }
}

fn heavy(phase: Arc<AtomicU32>, cpus: Vec<usize>, kb: usize, seed: u64) -> Outcome {
    let lines = chain(kb, seed);
    let mut meter = Meter::new(phase, &cpus);
    let mut at = 0;
    loop {
        at = pass(&lines, at);
        if !meter.tick(lines.len() as u64) {
            break;
        }
    }
    meter.finish()
}

fn light(phase: Arc<AtomicU32>, cpus: Vec<usize>, seed: u64, nice: i32) -> Outcome {
    const BATCH: u64 = 100_000;
    if nice != 0 {
        // SAFETY: on Linux, 0 names the calling thread, and only its
        // priority changes.
        unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) };
    }
    let mut meter = Meter::new(phase, &cpus);
    let mut rng = Rng(seed | 1);
    loop {
        for _ in 0..BATCH {
            std::hint::black_box(rng.next());
        }
        if !meter.tick(BATCH) {
            break;
        }
    }
    meter.finish()
}

fn stream(phase: Arc<AtomicU32>, cpus: Vec<usize>, kb: usize) -> Outcome {
    // Checked every 64 KB, so that the thread notices the end of the run.
    const CHUNK: usize = 1024;
    let mut lines = vec![Line([0; 8]); (kb * 1024 / LINE_BYTES).max(CHUNK)];
    let mut meter = Meter::new(phase, &cpus);
    'run: loop {
        for chunk in lines.chunks_mut(CHUNK) {
            for line in chunk.iter_mut() {
                line.0[0] = line.0[0].wrapping_add(1);
            }
            if !meter.tick(chunk.len() as u64) {
                break 'run;
            }
        }
    }
    std::hint::black_box(&lines);
    meter.finish()
}

fn sleeper(
    phase: Arc<AtomicU32>,
    cpus: Vec<usize>,
    kb: usize,
    period: Duration,
    seed: u64,
) -> Outcome {
    let lines = chain(kb, seed);
    let mut meter = Meter::new(phase, &cpus);
    let mut late_ns = Vec::new();
    let mut pass_ns = Vec::new();
    let mut at = 0;
    loop {
        let due = Instant::now() + period;
        std::thread::sleep(period);
        let woke = Instant::now();
        at = pass(&lines, at);
        let done = Instant::now();
        if !meter.tick(lines.len() as u64) {
            break;
        }
        if meter.measuring() {
            late_ns.push(woke.saturating_duration_since(due).as_nanos() as u64);
            pass_ns.push(done.duration_since(woke).as_nanos() as u64);
        }
    }
    let mut outcome = meter.finish();
    outcome.late_ns = late_ns;
    outcome.pass_ns = pass_ns;
    outcome
}

/// The value at `fraction` of the way through the sorted `values`.
fn quantile(values: &mut [u64], fraction: f64) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.sort_unstable();
    let index = ((values.len() - 1) as f64 * fraction).round() as usize;
    values[index]
}

/// Print one line of `key=value` pairs for the threads of one kind.
fn report(label: &str, kind: &str, secs: f64, outcomes: &mut [Outcome]) {
    if outcomes.is_empty() {
        return;
    }
    let ops: u64 = outcomes.iter().map(|outcome| outcome.ops).sum();
    let cpu_ns: u64 = outcomes.iter().map(|outcome| outcome.cpu_ns).sum();
    let preemptions: u64 = outcomes.iter().map(|outcome| outcome.preemptions).sum();
    let cpu_changes: u64 = outcomes.iter().map(|outcome| outcome.cpu_changes).sum();
    let cpu_min = outcomes
        .iter()
        .map(|outcome| outcome.cpu_ns)
        .min()
        .unwrap_or(0);
    let cpu_max = outcomes
        .iter()
        .map(|outcome| outcome.cpu_ns)
        .max()
        .unwrap_or(0);
    let ops_min = outcomes
        .iter()
        .map(|outcome| outcome.ops)
        .min()
        .unwrap_or(0);
    let ops_max = outcomes
        .iter()
        .map(|outcome| outcome.ops)
        .max()
        .unwrap_or(0);
    let measured = outcomes.iter().all(|outcome| outcome.fills.is_some());
    let fills: u64 = outcomes.iter().filter_map(|outcome| outcome.fills).sum();
    let mut line = format!(
        "result label={label} kind={kind} threads={} secs={secs:.2} mops_per_s={:.3} \
         ns_per_op={:.3} cpu_s={:.3} cpu_s_min={:.3} cpu_s_max={:.3} mops_min={:.1} mops_max={:.1} \
         preempt_per_s={:.0} cpu_changes_per_s={:.0}",
        outcomes.len(),
        ops as f64 / 1e6 / secs,
        cpu_ns as f64 / ops.max(1) as f64,
        cpu_ns as f64 / 1e9,
        cpu_min as f64 / 1e9,
        cpu_max as f64 / 1e9,
        ops_min as f64 / 1e6,
        ops_max as f64 / 1e6,
        preemptions as f64 / secs,
        cpu_changes as f64 / secs,
    );
    if measured {
        line += &format!(
            " fills_per_s={:.0} fills_per_kop={:.2}",
            fills as f64 / secs,
            fills as f64 * 1000.0 / ops.max(1) as f64,
        );
    }
    let mut late: Vec<u64> = outcomes.iter().flat_map(|o| o.late_ns.clone()).collect();
    let mut passes: Vec<u64> = outcomes.iter().flat_map(|o| o.pass_ns.clone()).collect();
    if !late.is_empty() {
        line += &format!(
            " wakeups={} late_us_p50={:.1} late_us_p99={:.1} pass_us_p50={:.1} pass_us_p99={:.1}",
            late.len(),
            quantile(&mut late, 0.5) as f64 / 1e3,
            quantile(&mut late, 0.99) as f64 / 1e3,
            quantile(&mut passes, 0.5) as f64 / 1e3,
            quantile(&mut passes, 0.99) as f64 / 1e3,
        );
    }
    println!("{line}");
}

fn run(args: &RunArgs) {
    let cpus = cpu_list(&args.cpus);
    let phase = Arc::new(AtomicU32::new(WARMUP));
    let mut threads = Vec::new();
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut spawn = |kind: &'static str, body: Box<dyn FnOnce() -> Outcome + Send>| {
        threads.push((kind, std::thread::spawn(body)));
    };
    for _ in 0..args.heavy {
        let (phase, cpus, kb) = (phase.clone(), cpus.clone(), args.heavy_kb);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let seed = seed;
        spawn("heavy", Box::new(move || heavy(phase, cpus, kb, seed)));
    }
    for _ in 0..args.light {
        let (phase, cpus) = (phase.clone(), cpus.clone());
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let seed = seed;
        spawn("light", Box::new(move || light(phase, cpus, seed, 0)));
    }
    for _ in 0..args.light_nice {
        let (phase, cpus) = (phase.clone(), cpus.clone());
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let seed = seed;
        spawn("light-nice5", Box::new(move || light(phase, cpus, seed, 5)));
    }
    for _ in 0..args.stream {
        let (phase, cpus, kb) = (phase.clone(), cpus.clone(), args.stream_kb);
        spawn("stream", Box::new(move || stream(phase, cpus, kb)));
    }
    for _ in 0..args.sleeper {
        let (phase, cpus, kb) = (phase.clone(), cpus.clone(), args.sleeper_kb);
        let period = Duration::from_micros(args.sleep_us);
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let seed = seed;
        spawn(
            "sleeper",
            Box::new(move || sleeper(phase, cpus, kb, period, seed)),
        );
    }

    std::thread::sleep(Duration::from_secs(args.warmup));
    phase.store(MEASURE, Ordering::Relaxed);
    let started = Instant::now();
    std::thread::sleep(Duration::from_secs(args.secs));
    phase.store(STOP, Ordering::Relaxed);
    let secs = started.elapsed().as_secs_f64();

    let mut outcomes: Vec<(&str, Outcome)> = Vec::new();
    for (kind, thread) in threads {
        if let Ok(outcome) = thread.join() {
            outcomes.push((kind, outcome));
        }
    }
    for kind in ["heavy", "light", "light-nice5", "stream", "sleeper"] {
        let mut of_kind: Vec<Outcome> = Vec::new();
        let mut rest = Vec::new();
        for (name, outcome) in outcomes {
            if name == kind {
                of_kind.push(outcome);
            } else {
                rest.push((name, outcome));
            }
        }
        outcomes = rest;
        report(&args.label, kind, secs, &mut of_kind);
    }
}

/// Load `kb` KB of the buffer `other` into the cache, starting at line
/// `from`, and return the line after the last one touched.
#[inline(never)]
fn interfere(other: &mut [Line], from: usize, kb: usize) -> usize {
    let count = kb * 1024 / LINE_BYTES;
    let mut index = from;
    for _ in 0..count {
        other[index].0[1] = other[index].0[1].wrapping_add(1);
        index += 1;
        if index == other.len() {
            index = 0;
        }
    }
    index
}

fn decay(args: &DecayArgs) {
    pin(&[args.cpu]);
    let lines = chain(args.kb, 0x1234_5678_9abc_def1);
    // Large enough that what one repetition loads is not in L2 any more
    // when the buffer wraps around to it.
    let mut other = vec![Line([0; 8]); 64 * 1024 * 1024 / LINE_BYTES];
    let fills = Fills::open();
    let read = |fills: &Option<Fills>| fills.as_ref().map_or(0, Fills::read);
    let mut at = 0;
    let mut from = 0;
    let footprint = lines.len();
    println!(
        "decay cpu={} kb={} lines={footprint} reps={}",
        args.cpu, args.kb, args.reps
    );
    println!(
        "{:>12} {:>14} {:>12} {:>12} {:>10}",
        "other_kb", "other_fills", "pass_us", "pass_fills", "lost"
    );
    let sizes = [
        0, 64, 128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 2048, 3072, 4096,
    ];
    for kb in sizes {
        let mut pass_ns = Vec::new();
        let mut pass_fills = Vec::new();
        let mut other_fills = Vec::new();
        for _ in 0..args.reps {
            // Three passes bring the whole working set into L2.
            for _ in 0..3 {
                at = pass(&lines, at);
            }
            let before = read(&fills);
            from = interfere(&mut other, from, kb);
            let between = read(&fills);
            let started = Instant::now();
            at = pass(&lines, at);
            let elapsed = started.elapsed();
            let after = read(&fills);
            pass_ns.push(elapsed.as_nanos() as u64);
            other_fills.push(between - before);
            pass_fills.push(after - between);
        }
        let lost = quantile(&mut pass_fills, 0.5);
        println!(
            "{:>12} {:>14} {:>12.1} {:>12} {:>9.0}%",
            kb,
            quantile(&mut other_fills, 0.5),
            quantile(&mut pass_ns, 0.5) as f64 / 1e3,
            lost,
            100.0 * lost as f64 / footprint as f64,
        );
    }

    // A pass right after the thread moved to a CPU with another L2.
    let mut pass_ns = Vec::new();
    let mut pass_fills = Vec::new();
    for _ in 0..args.reps {
        pin(&[args.other_cpu]);
        // The pass of the repetition before left the working set in this
        // L2 too, and nothing ran here since. Replace it first, so that
        // the pass measured finds the L2 of a CPU the thread never ran on.
        from = interfere(&mut other, from, 4096);
        pin(&[args.cpu]);
        for _ in 0..3 {
            at = pass(&lines, at);
        }
        pin(&[args.other_cpu]);
        let before = read(&fills);
        let started = Instant::now();
        at = pass(&lines, at);
        let elapsed = started.elapsed();
        pass_ns.push(elapsed.as_nanos() as u64);
        pass_fills.push(read(&fills) - before);
    }
    let lost = quantile(&mut pass_fills, 0.5);
    println!(
        "{:>12} {:>14} {:>12.1} {:>12} {:>9.0}%",
        "migrated",
        "-",
        quantile(&mut pass_ns, 0.5) as f64 / 1e3,
        lost,
        100.0 * lost as f64 / footprint as f64,
    );
    std::hint::black_box(at);
}

fn main() {
    match Cli::parse().command {
        Command::Run(args) => run(&args),
        Command::Decay(args) => decay(&args),
    }
}
