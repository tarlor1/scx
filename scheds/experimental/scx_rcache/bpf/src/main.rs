// SPDX-License-Identifier: GPL-2.0-only

//! scx_rcache: a cache-aware scheduler. It estimates how much of each
//! task's data is still in the L2 cache where the task last ran, and lets
//! that estimate decide which waiting task a CPU takes next.
//!
//! Terms:
//!
//! - An L2 domain is the set of CPUs that share one L2 cache. The first
//!   CID of a domain names it and holds its state.
//! - A fill is one cache line loaded into an L2 cache. Since the cache is
//!   full in steady state, each fill also evicts one line.
//! - A task's home is the L2 domain it last ran in. Its footprint is the
//!   estimated number of its lines in the home's L2.
//!
//! The model. Each domain counts the fills of every task that ran in it.
//! When a task stops, it records the domain's count as its mark. Later,
//! the count minus the mark is how many lines others loaded into that L2
//! since the task left. The footprint is taken to shrink linearly with
//! that number and to be gone once it reaches DECAY_LINES, which a
//! measurement sets: on the machine this was written on, 1.6 times what
//! the L2 holds. A task is warm while what is left is at least WARM_LINES,
//! and cold otherwise.
//!
//! The fills of a run come from a hardware counter, which is read when a
//! task starts and when it stops running, and nowhere else. A run's fills
//! are therefore known only when it ends. Until then the task's appetite,
//! a running average of the fills of its earlier runs, stands in for them.
//!
//! The policy. All runnable tasks wait in one queue ordered by weighted
//! virtual time. A CPU that needs a task looks at the first WINDOW tasks
//! and takes the one that costs the least, see the costs below and
//! `cost_of()`. The cost weighs what the task would reuse, what it would
//! give up elsewhere, and what it would evict of other tasks. A task that
//! has waited DEFER_NS is taken by the first CPU that sees it, so that
//! cache preferences postpone a task by a bounded time.
//!
//! A task that wakes up with no CPU idle may take a CPU of its home from a
//! task that has had more service and has run for a while since it last
//! slept, see `victim()`.
//!
//! The skeleton, one queue ordered by virtual time, is scx_rvtime's.

#![no_std]
#![no_main]

use scx::dsq::{Cursor, Moved, Next};
use scx::loops;
use scx::pmu;
use scx::prelude::*;
use scx_rustsched as scx;

// The tunables: one for each option of the loader, ../src/main.rs, named
// as the option in upper case, a time in microseconds or milliseconds as
// _NS.
scx::opts!();

scx::params! {
    /// How a task's warmth is judged, which the loader sets from --mode.
    POLICY: u64 = 3;
    /// How many lines an L2 cache holds, from --l2-kb.
    L2_LINES: u64 = 20480;
    /// How many lines other tasks must load into an L2 before a footprint
    /// there is gone, from --l2-kb and --decay-pct.
    DECAY_LINES: u64 = 32768;
    /// For each CPU, by the kernel's number: the first CPU of those that
    /// share its L2 cache, plus one, and 0 if the loader does not know.
    /// The loader reads it from sysfs, because the kernel does not tell a
    /// scheduler which CPUs share an L2.
    L2_FIRST: [u64; 256] = [0; 256];
}

/// Never warm: the queue's first task runs next, as in scx_rvtime.
const NONE: u64 = 0;
/// Always warm at home, whatever ran there since.
const AFFINITY: u64 = 1;
/// The model, with the fills of a run estimated from how long it ran.
const RECENCY: u64 = 2;
/// The model, with the fills of a run measured by the hardware counter.
const INTERFERENCE: u64 = 3;
/// The model with measured fills, and tasks told apart by what they do to
/// a cache. A task that streams, loading more in one run than an L2 holds,
/// keeps nothing there and evicts everything. Some L2 domains are given to
/// such tasks, as many as their share of the CPU time calls for, and the
/// tasks that reuse their data run in the others.
const SEGREGATE: u64 = 4;

/// How often the domains given to streaming tasks are reviewed.
const ROLE_NS: u64 = 100_000_000;

/// A task's stream score goes up by this for a run that loaded more than an
/// L2 holds, and down by one for a run that shows it does not stream, up
/// to STREAM_MAX. The task counts as streaming from STREAM_SCORE on.
const STREAM_UP: u64 = 2;
const STREAM_MAX: u64 = 8;
const STREAM_SCORE: u64 = 4;

/// What taking a task costs, from the best to the worst.
///
/// The task has waited for the deferral limit and runs now.
const EXPIRED: u64 = 0;
/// The task is warm here: it reuses what it left in this L2.
const REUSE: u64 = 1;
/// The task is cold, running it here evicts nothing valuable, and this
/// is its home. It has nothing to gain here, but a task that stays where
/// it is leaves every other domain as it was.
const SETTLED: u64 = 2;
/// The task is cold, and running it here evicts nothing valuable.
const HARMLESS: u64 = 3;
/// The task is cold and loads many lines, and this L2, which holds the
/// warm footprint of another task, is its home. It evicts here what it
/// evicted here before, and no other domain pays for it.
const RETURN: u64 = 4;
/// The task is cold and loads many lines, and this L2, which holds the
/// warm footprint of another task, is not its home. It would evict the
/// footprint of a task it has not disturbed so far.
const POLLUTE: u64 = 5;
/// The task is warm in another L2, which it would give up, but it has
/// waited a slice and more tasks wait for that home than it can serve
/// next. Taking one balances the load.
const SURPLUS: u64 = 6;
/// The task is warm in another L2, and it is the only one waiting for it:
/// its home takes it next, and taking it here would leave that home short.
const FOREIGN: u64 = 7;
/// No task was looked at.
const NO_COST: u64 = 8;

/// What `choose()` did.
///
/// A task is on the CPU's local DSQ.
const TOOK: u64 = 0;
/// No task in the queue may run on the CPU.
const EMPTY: u64 = 1;
/// Another CPU held the queue, and the CPU should look again.
const RETRY: u64 = 2;
/// Every task is one that its own home takes next, and the task running
/// here can go on.
const KEEP: u64 = 3;

/// How many tasks a CPU looks at before it gives up. Past the first
/// WINDOW it only looks for a task it may run.
const SCAN_MAX: u32 = 32;

/// The slice of a task that runs on only until its CPU looks at the queue
/// again.
const RETRY_NS: u64 = 250_000;

/// What is left of the slice of a waker that has handed its CPU over. If
/// it does not sleep after all, the task it woke waits no longer than
/// this, and one tick. It is also for how long a CPU can be handed from
/// one task to the next before it looks at the shared queue again.
const HANDOFF_NS: u64 = 250_000;

/// The weight of a task at nice 0.
const NICE_0: u64 = 1024;

/// A run whose fills were not measured.
const NO_COUNT: u64 = u64::MAX;

const SHARED: Edq = Edq::User(0);

/// The virtual time of the task that ran last: where the queue is.
static VTIME_NOW: Var<u64> = Var::new(0);

/// When the domains given to streaming tasks were last reviewed.
static ROLES_AT: Var<u64> = Var::new(0);

// One hardware counter per CPU, which the loader opens. It counts fills.
scx::counter_map!(pub fill_counters: FillCounters);

scx::arena_struct! {
    /// What the scheduler keeps per task, in the arena.
    struct TaskCtx {
        vtime: u64,
        /// When the task last got a CPU, and when it last lost it.
        started_at: u64,
        stopped_at: u64,
        /// When the task was last put on the queue.
        queued_at: u64,
        /// The L2 domain the task last ran in, 0 for none.
        home: u64,
        /// The task's lines in its home's L2 when it last stopped. While
        /// the task runs, what it had left there when it started.
        footprint: u64,
        /// The home's fill count when the task last stopped.
        mark: u64,
        /// A running average of the fills of the task's runs: how much it
        /// evicts wherever it runs.
        appetite: u64,
        /// How long the task has run since it last woke up.
        burst: u64,
        /// The hardware counter when the task started running, and
        /// whether it was read then.
        count_start: u64,
        count_valid: bool,
        /// The home whose count of waiting tasks includes this task, 0
        /// for none.
        counted: u64,
        /// What the task added to its domain's pending fills when it
        /// started running.
        pending: u64,
        /// The domain whose count of residents includes this task, 0 for
        /// none.
        resides: u64,
        /// The stream score: evidence that the task loads more in a run
        /// than an L2 holds.
        streams: u64,
        /// How the task is counted among the runnable tasks: 0 not at
        /// all, 1 as a task, 2 as a streaming task too. And the domain it
        /// is counted in.
        counted_load: u64,
        load_home: u64,
    }
}

impl scx::slots::TaskSlot for TaskCtx {}

scx::arena_struct! {
    /// What the scheduler keeps per CID. The words from `fills` to
    /// `guard_at` are the state of an L2 domain, kept in its first CID.
    /// The rest are this CPU's counters, which ../src/stats.rs reads by
    /// their position.
    struct CidCtx {
        /// The CID's L2 domain: its first CID plus one.
        domain: u64,
        /// The fills of every run in the domain that has ended.
        fills: u64,
        /// The fills expected of the runs in the domain that have not
        /// ended yet: the appetite of each task running there. A run's
        /// fills are known only when it ends, but they evict from its
        /// start, so a footprint is judged against both.
        pending: u64,
        /// The last task that left a warm footprint in the domain: its
        /// id, the footprint, the domain's fill count and the time then.
        guard_tid: u64,
        guard_footprint: u64,
        guard_mark: u64,
        guard_at: u64,
        /// How many tasks wait on the queue with this domain as their home.
        waiting: u64,
        /// How many tasks that are not running left a warm footprint in
        /// the domain when they last stopped.
        residents: u64,
        /// Whether the domain is given to streaming tasks.
        stream_role: u64,
        /// The time that tasks, and streaming tasks, have run in the domain,
        /// and what both were at the last review.
        busy_ns: u64,
        stream_ns: u64,
        seen_busy: u64,
        seen_stream: u64,
        /// How many tasks whose home this domain is are runnable, and how
        /// many of them stream.
        runnable: u64,
        runnable_stream: u64,
        /// The task running on the CPU: its virtual time and the time when
        /// it started, its appetite, and how long it had run since it last
        /// woke up when it started.
        occ_vtime: u64,
        occ_started: u64,
        occ_appetite: u64,
        occ_burst: u64,
        /// When the CPU last looked at the shared queue.
        scanned_at: u64,
        measured: u64,
        counter_errors: u64,
        direct: u64,
        reuse: u64,
        harmless: u64,
        pollute: u64,
        foreign: u64,
        expired: u64,
        head: u64,
        kept: u64,
        busy: u64,
        migrations: u64,
        switches: u64,
        preempts: u64,
        returned: u64,
        handoffs: u64,
    }
}

/// The L2 domain of `cid`, 0 for none.
#[inline(always)]
fn domain_id(cid: Cid) -> u64 {
    match cid.slot::<CidCtx>() {
        Some(ctx) => ctx.domain().get(),
        None => 0,
    }
}

/// The domain's fill count now: the runs that ended, and what the runs
/// that have not ended are expected to add.
#[inline(always)]
fn fills_now(domain: CidCtx) -> u64 {
    domain.fills().get().wrapping_add(domain.pending().get())
}

/// The state of the L2 domain `id`.
#[inline(always)]
fn domain_ctx(id: u64) -> Option<CidCtx> {
    if id == 0 {
        return None;
    }
    Cid((id - 1) as i32).slot::<CidCtx>()
}

/// What is left of `footprint` lines after `intervening` other lines were
/// loaded into the same L2. Since each loaded line evicts one line, the
/// footprint loses its share of them, and all of it after DECAY_LINES.
#[inline(always)]
fn decayed(footprint: u64, intervening: u64) -> u64 {
    let capacity = DECAY_LINES.get();
    if intervening >= capacity {
        return 0;
    }
    (footprint * (capacity - intervening))
        .checked_div(capacity)
        .unwrap_or(0)
}

/// The lines of the task's footprint that are still in its home's L2,
/// `fills` being the home's fill count now.
#[inline(always)]
fn surviving(ctx: TaskCtx, fills: u64, now: u64) -> u64 {
    let policy = POLICY.get();
    if policy == NONE || ctx.home().get() == 0 {
        return 0;
    }
    if policy == AFFINITY {
        return L2_LINES.get();
    }
    if now.wrapping_sub(ctx.stopped_at().get()) > EXPIRE_NS.get() {
        return 0;
    }
    decayed(ctx.footprint().get(), fills.wrapping_sub(ctx.mark().get()))
}

/// The fills of a run of `ran` nanoseconds, for the model. With the
/// interference and segregate policies it is the count the hardware
/// measured. Otherwise,
/// or if the run was not measured, it is estimated from the run time, at
/// the rate that replaces a whole L2 in RECENCY_NS.
#[inline(always)]
fn model_fills(ran: u64, measured: u64) -> u64 {
    if POLICY.get() >= INTERFERENCE && measured != NO_COUNT {
        return measured;
    }
    let period = RECENCY_NS.get();
    (ran.min(period) * L2_LINES.get())
        .checked_div(period)
        .unwrap_or(0)
}

/// The lines of other tasks' warm footprints that the domain is taken to
/// hold, `fills` being its fill count now. The scheduler keeps the
/// footprint of only the last task that left one, and a count of the tasks
/// that left one. Every such task is taken to have left as much as the
/// last, up to what the L2 holds.
#[inline(always)]
fn resident(domain: CidCtx, fills: u64, now: u64) -> u64 {
    if domain.guard_tid().get() == 0 {
        return 0;
    }
    if now.wrapping_sub(domain.guard_at().get()) > EXPIRE_NS.get() {
        return 0;
    }
    let intervening = fills.wrapping_sub(domain.guard_mark().get());
    let last = decayed(domain.guard_footprint().get(), intervening);
    let count = domain.residents().get().max(1).min(4);
    (last * count).min(L2_LINES.get())
}

/// The task stopped and left a warm footprint: count it as a resident.
#[inline(always)]
fn count_resident(ctx: TaskCtx, id: u64, domain: CidCtx) {
    domain.residents().add(1);
    ctx.resides().set(id);
}

/// The task runs again, or is gone: it is no longer a resident.
#[inline(always)]
fn uncount_resident(ctx: TaskCtx) {
    let id = ctx.resides().get();
    if id == 0 {
        return;
    }
    ctx.resides().set(0);
    if let Some(domain) = domain_ctx(id) {
        // Adding the largest number subtracts one.
        domain.residents().add(u64::MAX);
    }
}

/// Does the task stream, as far as its runs have shown?
#[inline(always)]
fn streaming(ctx: TaskCtx) -> bool {
    ctx.streams().get() >= STREAM_SCORE
}

/// Update the task's stream score from a run of `ran` nanoseconds that
/// loaded `fills` lines.
///
/// A run that loaded more than an L2 holds, and at a rate of more than an
/// L2 per slice, cannot have been reusing what it loaded. The rate is
/// needed because a run can last several slices, when the task is kept
/// on, and a task that reuses its data still misses now and then.
///
/// A run that loaded next to nothing, or loaded at a low rate for half a
/// slice or more, was not streaming. Any other run could be either, a
/// streaming task cut short or a task filling a cold cache, and changes
/// nothing.
#[inline(always)]
fn score_stream(ctx: TaskCtx, ran: u64, fills: u64) {
    let score = ctx.streams().get();
    let capacity = L2_LINES.get();
    let slice = SLICE_NS.get();
    // The lines the run would have loaded in one slice at its rate.
    let per_slice = (fills * slice).checked_div(ran).unwrap_or(0);
    if fills >= capacity && per_slice >= capacity {
        ctx.streams().set((score + STREAM_UP).min(STREAM_MAX));
    } else if fills < WARM_LINES.get() || (ran >= slice / 2 && per_slice < capacity) {
        ctx.streams().set(score.saturating_sub(1));
    }
}

/// What it costs to run a queued task in the L2 domain `here` under the
/// segregate policy, where that policy decides. NO_COST where it does not,
/// and the task costs what it does under the interference policy.
///
/// `stream_role` says whether the domain is given to streaming tasks. A
/// task that streams reuses nothing, so all it asks of a domain is that it
/// is one of those: its home first, so that it does not wander among them.
/// Anywhere else it evicts what other tasks keep. A task that reuses its
/// data, the other way round, loses in a streaming domain whatever it
/// loads there before it runs again. A task that loads next to nothing is
/// indifferent, and is left to the interference policy.
#[inline(always)]
fn segregated_cost(ctx: TaskCtx, here: u64, stream_role: bool) -> u64 {
    let home = ctx.home().get() == here;
    if streaming(ctx) {
        if !stream_role {
            return POLLUTE;
        }
        return if home { SETTLED } else { HARMLESS };
    }
    if stream_role && ctx.appetite().get() >= WARM_LINES.get() {
        return if home { RETURN } else { POLLUTE };
    }
    NO_COST
}

/// Running averages of the two, in sixteenths of a task, which the review
/// of the domains updates.
static LOAD: Var<u64> = Var::new(0);
static LOAD_STREAM: Var<u64> = Var::new(0);

/// What one review of the domains has found so far. Only the CPU that
/// does the review writes these, and one CPU reviews at a time.
static REVIEW_IN_USE: Var<u64> = Var::new(0);
static REVIEW_GIVEN: Var<u64> = Var::new(0);
/// The runnable tasks of the domains in use, and the streaming ones.
static REVIEW_RUNNABLE: Var<u64> = Var::new(0);
static REVIEW_RUNNABLE_STREAM: Var<u64> = Var::new(0);
/// The domain not given to streaming tasks where they ran most, and the
/// domain given to them where they ran least, each with the time.
static REVIEW_MOST: Var<u64> = Var::new(0);
static REVIEW_MOST_ID: Var<u64> = Var::new(0);
static REVIEW_LEAST: Var<u64> = Var::new(0);
static REVIEW_LEAST_ID: Var<u64> = Var::new(0);

/// The part of a review that looks at one CID, which does something only
/// for the first CID of a domain. It is a function of its own so that the
/// verifier checks it once. As part of the loop over the CIDs, its
/// branches multiplied from one CID to the next, and the verifier gave up
/// on the number of paths.
///
/// A domain is in use if tasks ran in it for half of the time since the
/// last review. That leaves out the CPUs the workload may not use, where
/// only the odd task of the rest of the system runs: counting them would
/// give the streaming tasks a share of CPUs they cannot have.
#[scx::global]
fn review_domain(cid: Cid) -> u64 {
    let Some(domain) = cid.slot::<CidCtx>() else {
        return 0;
    };
    let id = u64::from(cid.index()) + 1;
    if domain.domain().get() != id {
        return 0;
    }
    let busy_now = domain.busy_ns().get();
    let stream_now = domain.stream_ns().get();
    let busy = busy_now.wrapping_sub(domain.seen_busy().get());
    let stream = stream_now.wrapping_sub(domain.seen_stream().get());
    domain.seen_busy().set(busy_now);
    domain.seen_stream().set(stream_now);
    let role = domain.stream_role().get() != 0;
    if busy < ROLE_NS / 2 {
        // Little runs here: nothing to keep apart.
        if role {
            domain.stream_role().set(0);
        }
        return 0;
    }
    REVIEW_IN_USE.update(|count| count + 1);
    REVIEW_RUNNABLE.update(|count| count + domain.runnable().get());
    REVIEW_RUNNABLE_STREAM.update(|count| count + domain.runnable_stream().get());
    if role {
        REVIEW_GIVEN.update(|count| count + 1);
        if stream < REVIEW_LEAST.get() {
            REVIEW_LEAST.set(stream);
            REVIEW_LEAST_ID.set(id);
        }
    } else if stream > REVIEW_MOST.get() {
        REVIEW_MOST.set(stream);
        REVIEW_MOST_ID.set(id);
    }
    1
}

/// Review which L2 domains are given to streaming tasks. The number wanted
/// is the streaming tasks' share of the runnable tasks, times the number
/// of domains in use, so that each kind of task has the CPUs its load
/// calls for. The share is of the tasks that want to run, not of the time
/// they got: a kind that is short of domains gets little time, and would
/// be given fewer still. Only the tasks of the domains in use count, so
/// that what runs on the rest of the machine does not shrink the share.
///
/// Each review changes one domain at most, and only when the number wanted
/// is five eighths of a domain away from the number given, so that a
/// number wanted that sits between two whole numbers does not make a
/// domain change hands at every review. It gives away
/// the domain where streaming tasks ran most, or takes back the one where
/// they ran least. Domains therefore change hands slowly, and a task's
/// home stays worth something.
#[scx::global]
fn assign_roles() -> u64 {
    REVIEW_IN_USE.set(0);
    REVIEW_GIVEN.set(0);
    REVIEW_RUNNABLE.set(0);
    REVIEW_RUNNABLE_STREAM.set(0);
    REVIEW_MOST.set(0);
    REVIEW_MOST_ID.set(0);
    REVIEW_LEAST.set(u64::MAX);
    REVIEW_LEAST_ID.set(0);
    for cid in Cid::all() {
        review_domain(cid);
    }
    // The counts are of this instant, and tasks that sleep and wake make
    // them jump, so they are averaged over about sixteen reviews.
    let load = LOAD.update(|average| (average * 15 + REVIEW_RUNNABLE.get() * 16) / 16);
    let stream =
        LOAD_STREAM.update(|average| (average * 15 + REVIEW_RUNNABLE_STREAM.get() * 16) / 16);

    // In sixteenths of a domain.
    let mut wanted = (stream * REVIEW_IN_USE.get() * 16)
        .checked_div(load)
        .unwrap_or(0);
    // Half a streaming task or more is worth one domain.
    if stream >= 8 {
        wanted = wanted.max(16);
    }
    let given = REVIEW_GIVEN.get() * 16;
    if wanted >= given + 10 {
        if let Some(domain) = domain_ctx(REVIEW_MOST_ID.get()) {
            domain.stream_role().set(1);
        }
    } else if wanted + 10 <= given {
        if let Some(domain) = domain_ctx(REVIEW_LEAST_ID.get()) {
            domain.stream_role().set(0);
        }
    }
    wanted
}

/// Count a task that became runnable in its home, as a streaming task too
/// if it is one. A task that has never run has no home and is not counted.
#[inline(always)]
fn count_load(ctx: TaskCtx) {
    if ctx.counted_load().get() != 0 {
        return;
    }
    let home = ctx.home().get();
    let Some(domain) = domain_ctx(home) else {
        return;
    };
    domain.runnable().add(1);
    ctx.load_home().set(home);
    if streaming(ctx) {
        domain.runnable_stream().add(1);
        ctx.counted_load().set(2);
    } else {
        ctx.counted_load().set(1);
    }
}

/// The task is no longer runnable, is gone, or is to be counted afresh.
#[inline(always)]
fn uncount_load(ctx: TaskCtx) {
    let counted = ctx.counted_load().get();
    if counted == 0 {
        return;
    }
    ctx.counted_load().set(0);
    let Some(domain) = domain_ctx(ctx.load_home().get()) else {
        return;
    };
    // Adding the largest number subtracts one.
    domain.runnable().add(u64::MAX);
    if counted == 2 {
        domain.runnable_stream().add(u64::MAX);
    }
}

/// What it costs to run the queued task of `ctx` in the L2 domain `here`,
/// whose fill count is `fills`. `resident` is the lines of the warmest
/// footprint of another task that the domain is known to hold.
///
/// A cold task evicts a resident footprint only as far as the two do not
/// fit in the L2 together: the lines it is expected to load are its
/// appetite.
#[inline(always)]
fn cost_of(ctx: TaskCtx, here: u64, fills: u64, resident: u64, stream_role: bool, now: u64) -> u64 {
    if now.wrapping_sub(ctx.queued_at().get()) >= DEFER_NS.get() {
        return EXPIRED;
    }
    let home = ctx.home().get();
    let mut left = 0;
    if home == here {
        left = surviving(ctx, fills, now);
    } else if let Some(other) = domain_ctx(home) {
        left = surviving(ctx, fills_now(other), now);
    }
    if POLICY.get() == SEGREGATE {
        let cost = segregated_cost(ctx, here, stream_role);
        if cost != NO_COST {
            return cost;
        }
    }
    if left >= WARM_LINES.get() {
        if home == here {
            return REUSE;
        }
        // The task itself is one of those waiting for its home. A task
        // that has waited less than a slice is not short of service yet:
        // tasks that run briefly, one after another, also wait in twos
        // for their home, and it takes them within the slice.
        let waiting = match domain_ctx(home) {
            Some(other) => other.waiting().get(),
            None => 0,
        };
        let waited = now.wrapping_sub(ctx.queued_at().get());
        return if waiting >= 2 && waited >= SLICE_NS.get() {
            SURPLUS
        } else {
            FOREIGN
        };
    }
    let evicts = resident >= WARM_LINES.get() && resident + ctx.appetite().get() > L2_LINES.get();
    if !evicts {
        if home == here { SETTLED } else { HARMLESS }
    } else if home == here {
        RETURN
    } else {
        POLLUTE
    }
}

/// Count a pick of cost `cost` in this CPU's counters.
#[inline(always)]
fn count_pick(stats: CidCtx, cost: u64) {
    if cost == EXPIRED {
        stats.expired().update(|count| count + 1);
    } else if cost == REUSE {
        stats.reuse().update(|count| count + 1);
    } else if cost == SETTLED || cost == HARMLESS {
        stats.harmless().update(|count| count + 1);
    } else if cost == RETURN {
        stats.returned().update(|count| count + 1);
    } else if cost == POLLUTE {
        stats.pollute().update(|count| count + 1);
    } else {
        stats.foreign().update(|count| count + 1);
    }
}

/// The task waits on the queue: count it for its home.
#[inline(always)]
fn count_waiting(ctx: TaskCtx) {
    let home = ctx.home().get();
    if let Some(domain) = domain_ctx(home) {
        domain.waiting().add(1);
        ctx.counted().set(home);
    }
}

/// The task left the queue, to run or because the kernel took it back.
#[inline(always)]
fn uncount_waiting(ctx: TaskCtx) {
    let home = ctx.counted().get();
    if home == 0 {
        return;
    }
    ctx.counted().set(0);
    if let Some(domain) = domain_ctx(home) {
        // Adding the largest number subtracts one.
        domain.waiting().add(u64::MAX);
    }
}

/// Take the task for `cid` that costs the least among the first WINDOW
/// tasks of the queue that it may run. `prev_lines` is the footprint the
/// task still running on `cid` is expected to leave, and `keep` whether
/// it can keep running. Returns TOOK, EMPTY, RETRY or KEEP.
///
/// The CPU takes a task if it may run one, with one exception. If every
/// task costs FOREIGN, each has a home that takes it next, and taking one
/// here would only move the shortage to that home. The running task then
/// goes on, if it can. A task passed over like this is taken anywhere once
/// it has waited DEFER_NS.
///
/// A task that costs EXPIRED or REUSE is taken as soon as it is seen, so
/// that among such tasks the order of the queue decides. Otherwise the
/// place of the cheapest is remembered and it is taken after the scan.
/// With the policy NONE every task costs the same, and the first one the
/// CPU may run is taken.
///
/// A task the CPU may not run stays where it is. The framework's own
/// move_to_local() would send it to the CPU it last ran on, which pins
/// every task whose affinity excludes a CPU that happens to look first.
#[scx::global]
fn choose(cid: Cid, prev_lines: u64, keep: bool) -> u64 {
    let Some(stats) = cid.slot::<CidCtx>() else {
        return EMPTY;
    };
    let here = stats.domain().get();
    let Some(domain) = domain_ctx(here) else {
        return EMPTY;
    };
    let policy = POLICY.get();
    let now = time::now();
    let fills = fills_now(domain);
    // Affinity has no notion of how much a task evicts.
    let resident = if policy == AFFINITY {
        0
    } else {
        (resident(domain, fills, now) + prev_lines).min(L2_LINES.get())
    };
    let stream_role = domain.stream_role().get() != 0;
    let window = WINDOW.get();

    let mut cursor = Cursor::start();
    let mut best = NO_COST;
    let mut best_deadline = 0;
    let mut best_seq = 0;
    let mut best_valid = 0;
    // Whether the scan ended on a queue another CPU held.
    let mut busy = false;
    for index in loops::range(0, SCAN_MAX) {
        let first_allowed = policy == NONE || u64::from(index) >= window;
        if first_allowed && best != NO_COST {
            break;
        }
        // The cursor before the peek leads back to the task the peek finds.
        let deadline = cursor.deadline;
        let seq = cursor.seq;
        let valid = cursor.valid;
        let held = match dsq::peek_next::<TaskCtx>(SHARED, &mut cursor) {
            Next::Task(held) => held,
            Next::Busy => {
                // The cursor did not move: the next round looks again.
                busy = true;
                continue;
            }
            Next::End => {
                busy = false;
                break;
            }
        };
        busy = false;
        let Some(task) = held.task() else {
            continue;
        };
        if !task.allowed_on(cid) {
            continue;
        }
        let cost = if first_allowed {
            NO_COST
        } else {
            cost_of(held.slot(), here, fills, resident, stream_role, now)
        };
        if first_allowed || cost <= REUSE {
            match held.move_to_local(cid) {
                Moved::Done => {
                    if first_allowed {
                        stats.head().update(|count| count + 1);
                    } else {
                        count_pick(stats, cost);
                    }
                    return TOOK;
                }
                Moved::Busy => {
                    busy = true;
                    break;
                }
                Moved::Lost => continue,
            }
        }
        if cost < best {
            best = cost;
            best_deadline = deadline;
            best_seq = seq;
            best_valid = valid;
        }
    }
    if busy {
        stats.busy().update(|count| count + 1);
    }
    if best == NO_COST {
        return if busy { RETRY } else { EMPTY };
    }
    // Under the segregate policy the running task also goes on rather
    // than let a task into a domain of the other kind. Each kind has the
    // domains its load calls for, so the task passed over is served there.
    let limit = if policy == SEGREGATE {
        POLLUTE
    } else {
        FOREIGN
    };
    if keep && best >= limit {
        return KEEP;
    }
    let mut cursor = Cursor {
        deadline: best_deadline,
        seq: best_seq,
        valid: best_valid,
    };
    let Next::Task(held) = dsq::peek_next::<TaskCtx>(SHARED, &mut cursor) else {
        return RETRY;
    };
    let Some(task) = held.task() else {
        return RETRY;
    };
    if !task.allowed_on(cid) {
        return RETRY;
    }
    if held.move_to_local(cid) == Moved::Done {
        count_pick(stats, best);
        return TOOK;
    }
    RETRY
}

/// The CPU a waking task takes when none is idle, or none. `vtime` is the
/// task's virtual time, `home` its home, and `at_home` whether only a CPU
/// of its home will do.
///
/// Only a CPU whose running task has run PREEMPT_RUN_NS since it last
/// woke up, and has had more service than the waking one, is taken, with
/// one slice of credit for the waking one. That keeps a task that wakes
/// often from running more than a slice ahead of its share. The credit is
/// needed because a task that slept and the task it would preempt often
/// both start from the same floor of virtual time, and the waking one is
/// then never strictly behind.
///
/// A task that has a home takes a CPU of its home, warm or cold. A cold
/// task has nothing to lose elsewhere, but when cold tasks were sent to
/// whichever CPU looked best, they kept moving and did worse than tasks
/// that stayed: see experiments/LOG.md. COLD_ROAM brings that back. Then,
/// and for a task that has never run, the CPU taken is the one where what
/// the task brings into the cache lasts longest and displaces least: the
/// one with the least pressure, which is the lines its running task loads
/// per run plus the lines of the footprints its L2 already holds. With the
/// policy NONE it is the CPU whose running task has had the most service.
///
/// This looks at every CPU, which the scan of the queue does not. It runs
/// only for a wakeup that found no idle CPU.
#[scx::global]
fn victim(task: &Task, home: u64, at_home: bool, vtime: u64, stream: bool) -> OptCid {
    let cached = POLICY.get() != NONE;
    let now = time::now();
    let credited = vtime.wrapping_sub(SLICE_NS.get());
    let mut best = -1;
    let mut best_ahead = 0;
    let mut best_pressure = 0;
    for cid in Cid::all() {
        let Some(ctx) = cid.slot::<CidCtx>() else {
            continue;
        };
        if cached && at_home && ctx.domain().get() != home {
            continue;
        }
        if !task.allowed_on(cid) {
            continue;
        }
        // A task that has run only briefly since it woke up is left to
        // finish. Many tasks run in short bursts and sleep again, and
        // interrupting one costs it a context switch in the middle of its
        // work, and the tasks that wait for what it holds their time.
        let ran = now.wrapping_sub(ctx.occ_started().get());
        if ctx.occ_burst().get() + ran < PREEMPT_RUN_NS.get() {
            continue;
        }
        // The running task's virtual time now, as if at the default weight.
        let occupant = ctx.occ_vtime().get().wrapping_add(ran);
        if !time::before(credited, occupant) {
            continue;
        }
        let ahead = occupant.wrapping_sub(credited);
        let mut pressure = ctx.occ_appetite().get();
        if cached && !at_home {
            if let Some(domain) = domain_ctx(ctx.domain().get()) {
                pressure += resident(domain, fills_now(domain), now);
                // Under the segregate policy, a domain of the other kind
                // is the last place to go.
                if POLICY.get() == SEGREGATE && (domain.stream_role().get() != 0) != stream {
                    pressure += 4 * L2_LINES.get();
                }
            }
        }
        let better = if cached && !at_home {
            pressure < best_pressure || (pressure == best_pressure && ahead > best_ahead)
        } else {
            ahead > best_ahead
        };
        if best < 0 || better {
            best = cid.raw();
            best_ahead = ahead;
            best_pressure = pressure;
        }
    }
    OptCid::from_raw(best)
}

/// The slice of `task`: SLICE_NS at nice 0, and otherwise in proportion to
/// its weight, between an eighth of SLICE_NS and four times it.
///
/// Virtual time alone does not give a task its share here. A CPU prefers
/// the tasks whose home it is, so two tasks that share a home take turns
/// whatever their virtual times say, and with equal slices they would get
/// equal shares. With slices in proportion to their weights, taking turns
/// gives each its share.
#[inline(always)]
fn slice_of(task: &Task) -> u64 {
    let slice = SLICE_NS.get();
    // Not clamp(): it can panic, and a panic cannot be compiled to BPF.
    (slice * task.weight() / NICE_0)
        .max(slice / 8)
        .min(slice * 4)
}

/// Claim an idle CID of `kind` for a waking task, the nearest to where it
/// last ran: `prev` itself, then the rest of its core, then the rest of
/// its LLC. With the policy NONE where the task last ran does not count,
/// and the search starts after `prev`.
#[inline(always)]
fn pick_near(task: &Task, prev: Cid, kind: Kind) -> Option<Cid> {
    if POLICY.get() != NONE {
        if let Some(cid) = idle::pick(task, prev, Scope::Core, kind) {
            return Some(cid);
        }
    }
    idle::pick(task, prev, Scope::Llc, kind)
}

/// Claim an idle CID for a waking task. A core whose CPUs are all idle
/// comes first: a task there shares its L1 and L2 caches with nobody. Only
/// with no such core left does the task take an idle CPU beside a busy
/// one.
#[inline(always)]
fn pick_idle(task: &Task, prev: Cid) -> Option<Cid> {
    if idle::smt() {
        if let Some(cid) = pick_near(task, prev, Kind::FullCore) {
            return Some(cid);
        }
    }
    pick_near(task, prev, Kind::AnyCpu)
}

#[scx::scheduler(name = "rcache", task_slot = TaskCtx, cid_slot = CidCtx)]
impl Cache {
    fn init() -> Result<(), Error> {
        dsq::create(SHARED)?;
        for cid in Cid::all() {
            let Some(ctx) = cid.slot::<CidCtx>() else {
                continue;
            };
            // Without the loader's word on it, the CPUs of a core are
            // taken to share an L2, and no others.
            let shared = match L2_FIRST.at(cid.cpu() as usize) {
                Some(first) if first != 0 => Cid::from_cpu((first - 1) as i32),
                _ => Cid::NONE,
            };
            let first = if shared.is_some() {
                shared
            } else {
                match cid.scope(Scope::Core).next() {
                    Some(first) => first,
                    None => cid,
                }
            };
            ctx.domain().set(u64::from(first.index()) + 1);
        }
        Ok(())
    }

    fn select_cid(task: &Task, prev: Cid, flags: WakeFlags) -> Cid {
        if let Some(ctx) = task.slot::<TaskCtx>() {
            ctx.burst().set(0);
        }
        if let Some(cid) = pick_idle(task, prev) {
            dsq::insert(task, Dsq::Local, slice_of(task), EnqFlags::NONE);
            if let Some(stats) = cid.slot::<CidCtx>() {
                stats.direct().update(|count| count + 1);
            }
            return cid;
        }
        // No CPU is idle. A waker that says it is about to sleep, as one
        // that has just sent a request and waits for the answer, hands its
        // own CPU over: the task it wakes runs there next, without going
        // through the shared queue. The kernel's own scheduler does the
        // same for a waker that is alone on its CPU, in wake_affine_idle().
        // Since the waker may go on running after all, its slice is cut,
        // so that the task it woke does not wait for a whole slice.
        if !NO_SYNC_WAKE.get() && flags.contains(WakeFlags::SYNC) {
            let here = Cid::current();
            // Not for longer than HANDOFF_NS in a row. A CPU looks at the
            // shared queue only when it has nothing of its own to run, and
            // a CPU that keeps being handed over never gets there, so the
            // tasks on the queue would wait for as long as that goes on.
            // Once the time is up the woken task goes to the queue, the
            // waker sleeps, and the CPU takes whoever has waited longest.
            let recently = match here.slot::<CidCtx>() {
                Some(ctx) => time::now().wrapping_sub(ctx.scanned_at().get()) < HANDOFF_NS,
                None => false,
            };
            if recently && task.allowed_on(here) && dsq::nr_queued(Dsq::Local) == 0 {
                dsq::insert(task, Dsq::Local, slice_of(task), EnqFlags::NONE);
                if let Some(waker) = Task::current() {
                    if waker.slice() > HANDOFF_NS {
                        waker.set_slice(HANDOFF_NS);
                    }
                }
                if let Some(stats) = here.slot::<CidCtx>() {
                    stats.handoffs().update(|count| count + 1);
                }
                return here;
            }
        }
        prev
    }

    fn enqueue(task: &Task, flags: EnqFlags) {
        let slice = slice_of(task);
        let Some(ctx) = task.slot::<TaskCtx>() else {
            return dsq::insert(task, Dsq::Global, slice, flags);
        };
        let now = time::now();
        ctx.queued_at().set(now);
        let floor = VTIME_NOW.get().wrapping_sub(SLICE_NS.get());
        let vtime = ctx.vtime().update(|vtime| {
            if time::before(vtime, floor) {
                floor
            } else {
                vtime
            }
        });

        // A task bound to one CPU waits on that CPU's own queue. On the
        // shared queue it could sit behind WINDOW tasks while its CPU,
        // which alone may run it, is idle and does not look.
        if task.pinned() {
            let cid = task.cid();
            dsq::insert(task, Dsq::LocalOn(cid), slice, flags);
            cid.kick(KickFlags::IDLE);
            return;
        }

        // A wakeup that found no idle CPU.
        if flags.contains(EnqFlags::WAKEUP) {
            ctx.burst().set(0);
        }
        if flags.contains(EnqFlags::WAKEUP) && !NO_PREEMPT.get() {
            let home = ctx.home().get();
            let mut at_home = home != 0;
            let stream = streaming(ctx);
            if POLICY.get() == SEGREGATE {
                // A task whose home is a domain of the other kind leaves it.
                if let Some(domain) = domain_ctx(home) {
                    let stream_role = domain.stream_role().get() != 0;
                    let cares = stream || ctx.appetite().get() >= WARM_LINES.get();
                    if cares && stream_role != stream {
                        at_home = false;
                    }
                }
            }
            if COLD_ROAM.get() {
                // Only a warm task is held to its home. By default only
                // the runs that have ended count in judging it. The task
                // then finds out that a run in progress evicted it when it
                // runs, not before. With WAKE_PENDING it knows at once.
                at_home = false;
                if let Some(domain) = domain_ctx(home) {
                    let fills = if WAKE_PENDING.get() {
                        fills_now(domain)
                    } else {
                        domain.fills().get()
                    };
                    at_home = surviving(ctx, fills, now) >= WARM_LINES.get();
                }
            }
            if let Some(cid) = victim(task, home, at_home, vtime, stream).get() {
                dsq::insert(task, Dsq::LocalOn(cid), slice, flags | EnqFlags::PREEMPT);
                if let Some(stats) = cid.slot::<CidCtx>() {
                    stats.preempts().update(|count| count + 1);
                }
                return;
            }
        }
        count_waiting(ctx);
        dsq::insert_vtime(task, SHARED, slice, vtime, flags);
    }

    fn runnable(task: &Task, _flags: EnqFlags) {
        if let Some(ctx) = task.slot::<TaskCtx>() {
            count_load(ctx);
        }
    }

    fn quiescent(task: &Task, _flags: DeqFlags) {
        if let Some(ctx) = task.slot::<TaskCtx>() {
            uncount_load(ctx);
        }
    }

    fn dequeue(task: &Task, _flags: DeqFlags) {
        if let Some(ctx) = task.slot::<TaskCtx>() {
            uncount_waiting(ctx);
        }
    }

    fn dispatch(cid: Cid, prev: Option<&Task>) {
        let now = time::now();
        if let Some(stats) = cid.slot::<CidCtx>() {
            stats.scanned_at().set(now);
        }
        if POLICY.get() == SEGREGATE {
            // One CPU at a time reviews the domains: the one that moves
            // the time of the last review forward.
            let last = ROLES_AT.get();
            if now.wrapping_sub(last) >= ROLE_NS && ROLES_AT.compare_exchange(last, now) == last {
                assign_roles();
            }
        }
        // The task that ran here last has not stopped yet. The footprint
        // it leaves is what it found plus what its run is expected to load.
        let mut prev_lines = 0;
        let mut runnable = false;
        if let Some(prev) = prev {
            if let Some(ctx) = prev.slot::<TaskCtx>() {
                if prev.cid() == cid {
                    let expected = ctx.footprint().get() + ctx.appetite().get();
                    prev_lines = expected.min(L2_LINES.get());
                    runnable = prev.queued();
                }
            }
        }
        let chose = choose(cid, prev_lines, runnable);
        if chose == TOOK || chose == EMPTY {
            return;
        }
        // With nothing on the local DSQ, the kernel lets a task that is
        // still runnable go on, for the slice set here. After KEEP that is
        // a whole slice. After RETRY, where another CPU held the queue, it
        // is a short one, after which the CPU looks again.
        if runnable {
            if let Some(prev) = prev {
                if chose == KEEP {
                    prev.set_slice(slice_of(prev));
                    if let Some(stats) = cid.slot::<CidCtx>() {
                        stats.kept().update(|count| count + 1);
                    }
                } else {
                    prev.set_slice(RETRY_NS);
                }
                return;
            }
        }
        // Since the CPU would go idle with tasks waiting, it is told to
        // look at the queue again.
        cid.kick(KickFlags::NONE);
    }

    fn running(task: &Task) {
        let Some(ctx) = task.slot::<TaskCtx>() else {
            return;
        };
        uncount_waiting(ctx);
        uncount_resident(ctx);
        let now = time::now();
        ctx.started_at().set(now);
        if time::before(VTIME_NOW.get(), ctx.vtime().get()) {
            VTIME_NOW.set(ctx.vtime().get());
        }

        // What the task finds of itself in this L2: the rest of its
        // footprint if it is back home, and nothing if it moved.
        let cid = task.cid();
        let here = domain_id(cid);
        let home = ctx.home().get();
        let mut left = 0;
        if home == here {
            if let Some(domain) = domain_ctx(here) {
                left = surviving(ctx, domain.fills().get(), now);
            }
        } else if home != 0 {
            // Since the task left, its old home guards nothing for it.
            if let Some(old) = domain_ctx(home) {
                if old.guard_tid().get() == task.tid() {
                    old.guard_tid().set(0);
                }
            }
            if let Some(stats) = cid.slot::<CidCtx>() {
                stats.migrations().update(|count| count + 1);
            }
        }
        ctx.footprint().set(left);
        ctx.home().set(here);
        if let Some(domain) = domain_ctx(here) {
            let appetite = ctx.appetite().get();
            domain.pending().add(appetite);
            ctx.pending().set(appetite);
        }
        if let Some(stats) = cid.slot::<CidCtx>() {
            stats.occ_vtime().set(ctx.vtime().get());
            stats.occ_started().set(now);
            stats.occ_appetite().set(ctx.appetite().get());
            stats.occ_burst().set(ctx.burst().get());
        }

        // The counter is this CPU's. The callback can run on another CPU
        // than the task's, when the kernel changes a property of a running
        // task, and the run is then not measured.
        ctx.count_valid().set(false);
        if NO_COUNTER.get() || cid != Cid::current() {
            return;
        }
        match pmu::read::<FillCounters>() {
            Some(count) => {
                ctx.count_start().set(count);
                ctx.count_valid().set(true);
            }
            None => {
                if let Some(stats) = cid.slot::<CidCtx>() {
                    stats.counter_errors().update(|count| count + 1);
                }
            }
        }
    }

    fn stopping(task: &Task, _runnable: bool) {
        let Some(ctx) = task.slot::<TaskCtx>() else {
            return;
        };
        let now = time::now();
        let ran = now.wrapping_sub(ctx.started_at().get());
        ctx.vtime()
            .update(|vtime| vtime.wrapping_add(task.scale_inverse(ran)));

        let cid = task.cid();
        let Some(stats) = cid.slot::<CidCtx>() else {
            return;
        };
        stats.switches().update(|count| count + 1);
        let mut measured = NO_COUNT;
        if ctx.count_valid().get() && cid == Cid::current() {
            match pmu::read::<FillCounters>() {
                Some(count) => {
                    measured = count.wrapping_sub(ctx.count_start().get());
                    stats.measured().update(|total| total + measured);
                }
                None => {
                    stats.counter_errors().update(|count| count + 1);
                }
            }
        }
        ctx.count_valid().set(false);

        // The run's fills go into the domain's count, which ages every
        // footprint in the domain, and into the task's own footprint.
        let Some(domain) = domain_ctx(stats.domain().get()) else {
            return;
        };
        let fills = model_fills(ran, measured);
        let total = domain.fills().fetch_add(fills).wrapping_add(fills);
        // The run has ended: its fills are counted, and no longer pending.
        // Adding the two's complement subtracts.
        domain
            .pending()
            .add(0_u64.wrapping_sub(ctx.pending().get()));
        ctx.pending().set(0);
        let footprint = (ctx.footprint().get() + fills).min(L2_LINES.get());
        ctx.footprint().set(footprint);
        ctx.mark().set(total);
        ctx.stopped_at().set(now);
        let runs = APPETITE_RUNS.get();
        ctx.appetite().update(|appetite| {
            (appetite * runs.saturating_sub(1) + fills)
                .checked_div(runs)
                .unwrap_or(fills)
        });
        if measured != NO_COUNT {
            score_stream(ctx, ran, measured);
            // A task that changed kind or home while runnable is counted
            // afresh.
            let counted = ctx.counted_load().get();
            let moved = ctx.load_home().get() != ctx.home().get();
            if counted != 0 && ((counted == 2) != streaming(ctx) || moved) {
                uncount_load(ctx);
                count_load(ctx);
            }
        }
        domain.busy_ns().add(ran);
        if streaming(ctx) {
            domain.stream_ns().add(ran);
        }
        ctx.burst().update(|burst| burst + ran);
        // Under the segregate policy a task that streams leaves nothing
        // worth keeping, however much it loaded.
        let keeps = !(POLICY.get() == SEGREGATE && streaming(ctx));
        if keeps && footprint >= WARM_LINES.get() {
            count_resident(ctx, stats.domain().get(), domain);
            domain.guard_tid().set(task.tid());
            domain.guard_footprint().set(footprint);
            domain.guard_mark().set(total);
            domain.guard_at().set(now);
        }
    }

    fn enable(task: &Task) {
        if let Some(ctx) = task.slot::<TaskCtx>() {
            ctx.vtime().set(VTIME_NOW.get());
        }
    }

    fn exit_task(task: &Task) {
        // A task that is gone leaves nothing worth guarding.
        let Some(ctx) = task.slot::<TaskCtx>() else {
            return;
        };
        uncount_waiting(ctx);
        uncount_resident(ctx);
        uncount_load(ctx);
        if let Some(home) = domain_ctx(ctx.home().get()) {
            if home.guard_tid().get() == task.tid() {
                home.guard_tid().set(0);
            }
        }
    }

    fn dump(_dump: &DumpCtx) {
        scx::dump!("rcache policy=%llu now=%llu", POLICY.get(), VTIME_NOW.get());
    }

    fn dump_task(_dump: &DumpCtx, task: &Task) {
        if let Some(ctx) = task.slot::<TaskCtx>() {
            scx::dump!(
                "rcache vtime=%llu home=%llu footprint=%llu appetite=%llu",
                ctx.vtime().get(),
                ctx.home().get(),
                ctx.footprint().get(),
                ctx.appetite().get()
            );
        }
    }
}
