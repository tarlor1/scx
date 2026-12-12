// SPDX-License-Identifier: GPL-2.0-only

//! scx_rcache: loads the scheduler in bpf/ and runs it until Ctrl-C.

mod stats;

use std::ffi::OsStr;

use anyhow::{Context as _, bail};
use libbpf_rs::MapCore as _;
use log::{info, warn};
use scx_rustsched_loader::{Attached, Params, Result};
use scx_utils::perf::{PerfEventSpec, setup_perf_events};

/// The scheduler's tunables: `scx::opts!()` in bpf/src/main.rs declares
/// one for each numeric or boolean option, named as the option in upper
/// case. A time in microseconds or milliseconds is a tunable in
/// nanoseconds: `slice_us` is `SLICE_NS`.
#[derive(clap::Args, scx_rustsched_loader::Opts)]
struct Opts {
    /// Scheduling slice duration in microseconds, for a task at nice 0. A
    /// task's slice is in proportion to its weight.
    #[clap(short = 's', long, default_value = "5000")]
    slice_us: u64,

    /// How a task's cache warmth is judged. "none": never warm, the
    /// queue's first task runs next. "affinity": always warm where it last
    /// ran. "recency": the footprint model, with a run's cache fills
    /// estimated from its duration. "interference": the footprint model,
    /// with a run's cache fills measured by the hardware counter.
    /// "segregate": interference, and tasks that stream through memory are
    /// gathered in L2 domains of their own, away from tasks that reuse
    /// their data.
    #[clap(short = 'm', long, default_value = "interference")]
    mode: String,

    /// How many tasks from the head of the queue a CPU compares.
    #[clap(short = 'w', long, default_value = "8")]
    window: u64,

    /// Deferral limit in microseconds: a task that has waited this long is
    /// taken by the first CPU that sees it, whatever the cache says.
    #[clap(short = 'd', long, default_value = "20000")]
    defer_us: u64,

    /// Size of one L2 cache in KB. 0 reads it from sysfs, for CPU 0.
    #[opts(no_bpf)]
    #[clap(long, default_value = "0")]
    l2_kb: u64,

    /// How much other tasks must load into an L2 cache before a footprint
    /// there is taken to be gone, in percent of what the L2 holds. The
    /// decay measurement of rcache_bench gives it: about 33000 lines on a
    /// 1.25 MB L2, which holds 20480.
    #[opts(no_bpf)]
    #[clap(long, default_value = "160")]
    decay_pct: u64,

    /// A task is warm while at least this many of its lines are estimated
    /// to be in its home L2, and cache-hungry if its runs load this many.
    #[clap(long, default_value = "2560")]
    warm_lines: u64,

    /// A task's appetite is the average of the fills of about this many of
    /// its latest runs: each run's weight in the average is one over this.
    #[clap(long, default_value = "4", value_parser = clap::value_parser!(u64).range(1..))]
    appetite_runs: u64,

    /// For the recency mode, and for runs the counter did not measure: the
    /// run time in microseconds that is taken to replace a whole L2.
    #[clap(long, default_value = "2000")]
    recency_us: u64,

    /// A footprint is taken to be gone this many milliseconds after its
    /// task stopped, whatever the fill count says.
    #[clap(long, default_value = "1000")]
    expire_ms: u64,

    /// Do not put a waking task on the CPU of the task that woke it when
    /// that one said it is about to sleep. It then goes to the queue, as
    /// any other task that finds no idle CPU.
    #[clap(long)]
    no_sync_wake: bool,

    /// Do not let a waking task take a CPU from a running one. It then
    /// waits on the queue until a CPU looks.
    #[clap(long)]
    no_preempt: bool,

    /// A waking task may take a CPU only from a task that has run at
    /// least this long since it last woke up, in microseconds. Tasks that
    /// run in shorter bursts are left to finish.
    #[clap(long, default_value = "1250")]
    preempt_run_us: u64,

    /// Let a waking task that is cold take a CPU outside its home: the
    /// one under the least cache pressure. By default a waking task takes
    /// a CPU only in its home.
    #[clap(long)]
    cold_roam: bool,

    /// With --cold-roam: judge a waking task's footprint against the runs
    /// still in progress in its home too, by their expected fills. By
    /// default only the runs that have ended count when a task wakes.
    #[clap(long)]
    wake_pending: bool,

    /// Do not read the hardware counter. The interference mode then
    /// estimates as the recency mode does.
    #[clap(long)]
    no_counter: bool,
}

/// The perf event that counts cache lines loaded into L2 on `cpu`.
fn fill_event(cpu: usize, atom: &[usize], atom_type: Option<u32>) -> PerfEventSpec {
    match atom_type {
        // MEM_LOAD_UOPS_RETIRED.L2_MISS on an efficiency core.
        Some(type_) if atom.contains(&cpu) => PerfEventSpec {
            event_id: 0x10d1,
            type_,
            config: 0x10d1,
            display_name: "cpu_atom/MEM_LOAD_UOPS_RETIRED.L2_MISS/".to_string(),
        },
        // L2_LINES_IN.ALL. 4 is PERF_TYPE_RAW.
        _ => PerfEventSpec {
            event_id: 0x1f25,
            type_: 4,
            config: 0x1f25,
            display_name: "L2_LINES_IN.ALL".to_string(),
        },
    }
}

/// The CPUs a sysfs list such as "16-23" or "0,2-5" names.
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

/// The size of CPU 0's L2 cache in KB, which sysfs gives as "1280K".
fn l2_kb() -> Result<u64> {
    let text = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index2/size")
        .context("read the size of the L2 cache")?;
    text.trim()
        .trim_end_matches('K')
        .parse()
        .with_context(|| format!("L2 size {text:?}: pass --l2-kb"))
}

/// For each CPU, the first CPU of those that share its L2 cache, plus one.
/// 0 where sysfs does not say. The scheduler's `L2_FIRST` takes it.
fn l2_first() -> Vec<u64> {
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .map(|text| cpu_list(&text))
        .unwrap_or_default();
    let mut first = vec![0_u64; 256];
    for cpu in online {
        if cpu >= first.len() {
            continue;
        }
        // index2 is the L2 cache.
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index2/shared_cpu_list");
        let shared = std::fs::read_to_string(path)
            .map(|text| cpu_list(&text))
            .unwrap_or_default();
        if let Some(lowest) = shared.iter().min() {
            first[cpu] = *lowest as u64 + 1;
        }
    }
    first
}

/// Open the fill counter on every CPU and store it in the scheduler's map.
/// Returns how many CPUs got one.
fn open_counters(object: &scx_rustsched_loader::Object) -> Result<usize> {
    let map = object
        .maps()
        .find(|map| map.name() == OsStr::new("fill_counters"))
        .context("find the fill_counters map")?;
    let atom = std::fs::read_to_string("/sys/devices/cpu_atom/cpus")
        .map(|text| cpu_list(&text))
        .unwrap_or_default();
    let atom_type = std::fs::read_to_string("/sys/devices/cpu_atom/type")
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok());
    let online = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .map(|text| cpu_list(&text))
        .context("read the online CPUs")?;
    let mut opened = 0;
    for cpu in online {
        let spec = fill_event(cpu, &atom, atom_type);
        match setup_perf_events(&map, cpu as i32, &spec, 0) {
            Ok(()) => opened += 1,
            Err(error) => warn!("CPU {cpu}: no fill counter: {error:#}"),
        }
    }
    Ok(opened)
}

impl scx_rustsched_loader::Scheduler for Opts {
    fn settings(&self, params: &mut Params) -> Result<()> {
        let policy: u64 = match self.mode.as_str() {
            "none" => 0,
            "affinity" => 1,
            "recency" => 2,
            "interference" => 3,
            "segregate" => 4,
            other => {
                bail!("--mode {other}: use none, affinity, recency, interference or segregate")
            }
        };
        params.set("policy", &[policy])?;
        params.set("l2_first", &l2_first())?;
        let l2_kb = if self.l2_kb == 0 {
            l2_kb()?
        } else {
            self.l2_kb
        };
        let lines = l2_kb * 1024 / 64;
        params.set("l2_lines", &[lines])?;
        params.set("decay_lines", &[lines * self.decay_pct / 100])
    }

    fn attached(&self, attached: &Attached<'_>) {
        if self.no_counter {
            info!(
                "{} attached, mode {}, no fill counters",
                attached.name(),
                self.mode
            );
            return;
        }
        match open_counters(attached.object()) {
            Ok(opened) => info!(
                "{} attached, mode {}, fill counters on {opened} CPUs",
                attached.name(),
                self.mode
            ),
            Err(error) => warn!(
                "{} attached without fill counters: {error:#}",
                attached.name()
            ),
        }
    }

    fn stats(&self) -> Option<scx_rustsched_loader::Stats> {
        Some(stats::stats())
    }
}

scx_rustsched_loader::main!(
    "A cache-aware sched_ext scheduler written in Rust BPF",
    Opts
);
