// SPDX-License-Identifier: GPL-2.0-only

//! The statistics of --stats and --monitor: the scheduler's own counters
//! and what each callback costs. The layout follows scx_rburst's stats.rs.
//!
//! The counters are one set per CPU that only that CPU writes, summed
//! here. The callbacks' calls and times are the kernel's accounting of
//! each BPF program, which runs only while a client asks.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::rc::Rc;
use std::time::{Duration, Instant};

use anyhow::{Context as _, ensure};
use libbpf_rs::{MapCore as _, MapFlags};
use scx_rustsched_loader::{ArenaView, CidTableReader, Loaded, Object, OpsProfiler, Result};
use scx_stats::prelude::*;
use scx_stats_derive::{Stats, stat_doc};
use serde::{Deserialize, Serialize};

/// The words of a CPU's entry, as `CidCtx` in ../bpf/src/main.rs lays
/// them out. The first words are the policy's state, the rest counters.
const CID_WORDS: usize = 37;
const MEASURED: usize = 21;
/// Where a domain's first CPU says whether the domain is given to
/// streaming tasks.
const STREAM_ROLE: usize = 9;

#[stat_doc]
#[derive(Clone, Debug, Default, Serialize, Deserialize, Stats)]
#[stat(_om_prefix = "op_", _om_label = "callback")]
pub struct OpStats {
    #[stat(desc = "Times the callback ran")]
    pub calls: u64,
    #[stat(desc = "Nanoseconds spent in the callback")]
    pub ns: u64,
}

#[stat_doc]
#[derive(Clone, Debug, Default, Serialize, Deserialize, Stats)]
#[stat(top)]
pub struct Metrics {
    #[stat(desc = "Nanoseconds covered by this sample")]
    pub elapsed_ns: u64,
    #[stat(desc = "Cache lines loaded into L2, as the hardware counter measured")]
    pub fills: u64,
    #[stat(desc = "Counter reads that failed")]
    pub counter_errors: u64,
    #[stat(desc = "Wakeups placed straight on an idle CPU")]
    pub direct: u64,
    #[stat(desc = "Picks of a task whose footprint is warm in this L2 domain")]
    pub reuse: u64,
    #[stat(desc = "Picks of a cold task that evicts nothing valuable here")]
    pub harmless: u64,
    #[stat(desc = "Picks of a cold, cache-hungry task into a domain that holds a warm footprint")]
    pub pollute: u64,
    #[stat(
        desc = "Picks of a task whose footprint is warm in another L2 domain, which has more tasks waiting than it serves next"
    )]
    pub foreign: u64,
    #[stat(desc = "Picks forced by the deferral limit")]
    pub expired: u64,
    #[stat(desc = "Picks of the queue's first task without a choice")]
    pub head: u64,
    #[stat(
        desc = "Times the running task went on because every waiting task had a home that takes it next"
    )]
    pub kept: u64,
    #[stat(desc = "Scans given up because another CPU held the queue")]
    pub busy: u64,
    #[stat(desc = "Times a task started outside its home L2 domain")]
    pub migrations: u64,
    #[stat(desc = "Times a task stopped running")]
    pub switches: u64,
    #[stat(desc = "Wakeups that took a CPU from a running task")]
    pub preempts: u64,
    #[stat(desc = "Picks of a cold, cache-hungry task by its own home")]
    pub returned: u64,
    #[stat(desc = "Wakeups placed on the CPU of a waker that was about to sleep")]
    pub handoffs: u64,
    #[stat(desc = "L2 domains given to streaming tasks right now (segregate mode)")]
    pub stream_domains: u64,
    #[stat(desc = "The kernel accounts the callbacks' run time (1) or cannot (0)")]
    pub ops_profiled: u64,
    #[stat(desc = "Calls and time of each callback")]
    pub ops: BTreeMap<String, OpStats>,
}

impl Metrics {
    /// What happened between `earlier` and this sample.
    fn delta(&self, earlier: &Self) -> Self {
        Self {
            elapsed_ns: self.elapsed_ns.saturating_sub(earlier.elapsed_ns),
            fills: self.fills.wrapping_sub(earlier.fills),
            counter_errors: self.counter_errors.wrapping_sub(earlier.counter_errors),
            direct: self.direct.wrapping_sub(earlier.direct),
            reuse: self.reuse.wrapping_sub(earlier.reuse),
            harmless: self.harmless.wrapping_sub(earlier.harmless),
            pollute: self.pollute.wrapping_sub(earlier.pollute),
            foreign: self.foreign.wrapping_sub(earlier.foreign),
            expired: self.expired.wrapping_sub(earlier.expired),
            head: self.head.wrapping_sub(earlier.head),
            kept: self.kept.wrapping_sub(earlier.kept),
            busy: self.busy.wrapping_sub(earlier.busy),
            migrations: self.migrations.wrapping_sub(earlier.migrations),
            switches: self.switches.wrapping_sub(earlier.switches),
            preempts: self.preempts.wrapping_sub(earlier.preempts),
            returned: self.returned.wrapping_sub(earlier.returned),
            handoffs: self.handoffs.wrapping_sub(earlier.handoffs),
            stream_domains: self.stream_domains,
            ops_profiled: self.ops_profiled,
            ops: self
                .ops
                .iter()
                .map(|(name, op)| {
                    let before = earlier.ops.get(name).cloned().unwrap_or_default();
                    let op = OpStats {
                        calls: op.calls.saturating_sub(before.calls),
                        ns: op.ns.saturating_sub(before.ns),
                    };
                    (name.clone(), op)
                })
                .collect(),
        }
    }
}

/// What the metrics are read with, set up at the first sample, once the
/// scheduler runs.
struct Sampler {
    profiler: OpsProfiler,
    counters: Option<CidTableReader>,
    started: Instant,
}

/// The number of L2 domains the scheduler found: the distinct values of
/// each CPU's first word.
fn domains(object: &Loaded) -> Result<usize> {
    let header = object
        .maps()
        .find(|map| map.name() == OsStr::new(".data.cid_slots"))
        .context("find the per-CPU table")?;
    let mut data = [0_u8; 16];
    ensure!(
        header.lookup_into(&0_u32.to_ne_bytes(), &mut data, MapFlags::ANY)?,
        "read the header of the per-CPU table"
    );
    let table = u64::from_ne_bytes(data[..8].try_into()?);
    let count = u64::from_ne_bytes(data[8..].try_into()?);
    let view = ArenaView::new(object)?;
    let ids: BTreeSet<u64> = (0..count)
        .map(|cid| view.read(table + cid * CID_WORDS as u64 * 8))
        .collect();
    Ok(ids.len())
}

impl Sampler {
    fn new(object: &Loaded) -> Self {
        match domains(object) {
            Ok(count) => println!("rcache: {count} L2 domains"),
            Err(error) => eprintln!("L2 domains unavailable: {error:#}"),
        }
        Self {
            profiler: OpsProfiler::new(),
            counters: CidTableReader::new(object, ".data.cid_slots", CID_WORDS)
                .inspect_err(|error| eprintln!("counters unavailable: {error:#}"))
                .ok(),
            started: Instant::now(),
        }
    }

    /// One sample, cumulative since the first.
    fn metrics(&mut self, object: &Object) -> Metrics {
        let mut metrics = Metrics {
            elapsed_ns: self.started.elapsed().as_nanos() as u64,
            ..Default::default()
        };
        if let Some(counters) = &self.counters {
            let sums = counters.sum();
            metrics.fills = sums[MEASURED];
            metrics.counter_errors = sums[MEASURED + 1];
            metrics.direct = sums[MEASURED + 2];
            metrics.reuse = sums[MEASURED + 3];
            metrics.harmless = sums[MEASURED + 4];
            metrics.pollute = sums[MEASURED + 5];
            metrics.foreign = sums[MEASURED + 6];
            metrics.expired = sums[MEASURED + 7];
            metrics.head = sums[MEASURED + 8];
            metrics.kept = sums[MEASURED + 9];
            metrics.busy = sums[MEASURED + 10];
            metrics.migrations = sums[MEASURED + 11];
            metrics.switches = sums[MEASURED + 12];
            metrics.preempts = sums[MEASURED + 13];
            metrics.returned = sums[MEASURED + 14];
            metrics.handoffs = sums[MEASURED + 15];
            metrics.stream_domains = sums[STREAM_ROLE];
        }
        metrics.ops = self
            .profiler
            .sample(object)
            .into_iter()
            .map(|(name, op)| {
                let op = OpStats {
                    calls: op.calls,
                    ns: op.ns,
                };
                (name, op)
            })
            .collect();
        metrics.ops_profiled = u64::from(self.profiler.enabled.is_some());
        metrics
    }
}

/// What a client of the stats server gets: the change since it last asked.
fn server_data() -> StatsServerData<(), Metrics> {
    let open: Box<dyn StatsOpener<(), Metrics>> = Box::new(move |(requests, responses)| {
        requests.send(())?;
        let mut earlier = responses.recv()?;
        let read: Box<dyn StatsReader<(), Metrics>> =
            Box::new(move |_args, (requests, responses)| {
                requests.send(())?;
                let now = responses.recv()?;
                let delta = now.delta(&earlier);
                earlier = now;
                delta.to_json()
            });
        Ok(read)
    });
    StatsServerData::new()
        .add_meta(OpStats::meta())
        .add_meta(Metrics::meta())
        .add_ops("top", StatsOps { open, close: None })
}

/// Print one block for a sample. The first line is `key=value` pairs, the
/// counts of the interval, for a script to add up.
fn show(metrics: Metrics, _interval: Duration) -> Result<()> {
    println!(
        "rcache ms={} fills={} switches={} migrations={} direct={} reuse={} harmless={} \
         returned={} pollute={} foreign={} expired={} head={} kept={} busy={} preempts={} handoffs={} stream_domains={} counter_errors={}",
        metrics.elapsed_ns / 1_000_000,
        metrics.fills,
        metrics.switches,
        metrics.migrations,
        metrics.direct,
        metrics.reuse,
        metrics.harmless,
        metrics.returned,
        metrics.pollute,
        metrics.foreign,
        metrics.expired,
        metrics.head,
        metrics.kept,
        metrics.busy,
        metrics.preempts,
        metrics.handoffs,
        metrics.stream_domains,
        metrics.counter_errors,
    );
    if metrics.ops_profiled == 0 {
        println!("callbacks: the kernel's run-time accounting is unavailable");
    } else {
        let seconds = (metrics.elapsed_ns as f64 / 1e9).max(1e-9);
        println!(
            "{:<16} {:>10} {:>8} {:>7}",
            "callback", "calls/s", "avg ns", "cpu%"
        );
        for (name, op) in &metrics.ops {
            if op.calls == 0 {
                continue;
            }
            println!(
                "{:<16} {:>10.0} {:>8.0} {:>7.2}",
                name,
                op.calls as f64 / seconds,
                op.ns as f64 / op.calls as f64,
                100.0 * op.ns as f64 / metrics.elapsed_ns.max(1) as f64,
            );
        }
    }
    println!();
    Ok(())
}

/// The scheduler's statistics, for the loader.
pub fn stats() -> scx_rustsched_loader::Stats {
    let sampler = Rc::new(RefCell::new(None::<Sampler>));
    let idle = sampler.clone();
    scx_rustsched_loader::Stats::new(
        server_data,
        move |object| {
            sampler
                .borrow_mut()
                .get_or_insert_with(|| Sampler::new(object))
                .metrics(object)
        },
        show,
    )
    .idle(move |_| {
        // The kernel's accounting goes once nobody has asked for a while.
        if let Some(sampler) = idle.borrow_mut().as_mut() {
            sampler.profiler.expire();
        }
    })
}
