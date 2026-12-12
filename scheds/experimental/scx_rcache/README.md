# scx_rcache

A cache-aware scheduler on `scx_rustsched`, the runtime for schedulers whose
BPF program is written in Rust. It counts the cache lines that each run of
a task loads into the L2 cache, estimates from the counts how much of each
waiting task's data is still in the L2 cache where the task last ran, and
uses the estimate to choose the task a CPU runs next.

It is also the example of a scheduler that reads a hardware performance
counter from its BPF program, through the `pmu` module of the runtime.

## Overview

The loader opens one counter per CPU for the event `L2_LINES_IN.ALL`, which
counts the lines loaded into the L2 cache. The scheduler reads the counter
when a task starts running and when it stops. The difference is the number
of lines that the run loaded, its fills.

An L2 domain is the set of CPUs that share one L2 cache. Each domain adds up
the fills of every run in it, and a task that stops records that sum. The
sum minus the record is later the number of lines that other runs loaded
into that cache since the task left. The task's footprint, the estimate of
its lines still in that cache, shrinks linearly with this number and is
gone at `--decay-pct` percent of what the cache holds. A task is warm while
at least `--warm-lines` of its footprint are left, and cold otherwise.

Every task waits in one queue ordered by weighted virtual time. A CPU that
needs a task compares the first `--window` tasks it may run and takes the
one that comes first in this order.

- A task that has waited longer than `--defer-us`.
- A task that is warm in the domain of this CPU.
- A cold task that would evict no warm footprint here. One that last ran
  here comes before one that did not.
- A cold task that would evict one, in the same order.
- A task that is warm in another domain.

If every task it compared is warm in another domain, the task that is
running goes on when it can, and the others are left to their domains.

A waking task takes an idle CPU, the one it last ran on if that is idle.
With none idle it takes the CPU of the task that woke it, when that task is
about to sleep. Failing that it preempts a task in the domain where it last
ran, if that task has had more service and has run for `--preempt-run-us`
since it last woke. Otherwise it waits on the queue.

A task's slice is `--slice-us` at nice 0 and in proportion to its weight
otherwise. A CPU prefers the tasks that last ran in its domain, so tasks
that share a domain take turns, and the slice is what gives each its share.

`--mode` selects how a task is judged warm, so that the parts of the policy
can be compared.

- `none` never judges a task warm, so the first task of the queue runs
  next.
- `affinity` always judges a task warm where it last ran.
- `recency` uses the estimate, with the fills of a run guessed from how
  long it ran.
- `interference` uses the estimate with measured fills. It is the default.
- `segregate` also classifies tasks. A task whose runs load more lines
  than the cache holds streams through memory and keeps nothing there.
  Some L2 domains are marked for such tasks, as many as their share of the
  runnable tasks calls for, and the other tasks run in the rest.

It does not balance load by weight across CPUs, and its single queue does
not scale to large machines. The counter is an Intel event of the
performance cores. On another processor, change the event in `src/main.rs`
or run with `--no-counter`, which guesses the fills of every run from how
long it ran.

The scheduler is `bpf/src/main.rs`. Its comments describe each rule where
it is implemented.

## Build and run

Building needs Rust with `rust-src`, a `bpf-linker` built against the same
LLVM as the Rust compiler, `llvm-objcopy` and `llvm-nm`. Without them the
build warns and the binary refuses to start. Running needs a kernel with
`sched_ext_ops_cid` and BPF arenas.

```sh
cargo build --release -p scx_rcache
sudo target/release/scx_rcache
```

`--help` lists the options, which are the mode, the slice, and the
parameters of the estimate and of the policy.

`--stats <interval>` prints what the scheduler does at each interval. It
shows the fills it measured, how each task it dispatched was judged, the
wakeups that preempted, and the cost of each callback.

## Benchmark

`rcache_bench` is built with the scheduler. It runs threads that reuse a
working set, threads that stream through a buffer, threads that only
compute, and threads that sleep and wake, and reports what each kind got
done and how many L2 fills it took.

```sh
# 16 threads that reuse their data
target/release/rcache_bench run --heavy 16
# 8 that reuse their data and 8 that stream
target/release/rcache_bench run --heavy 8 --stream 8
# 8 that reuse their data and 8 that only compute
target/release/rcache_bench run --heavy 8 --light 8
# 8 that sleep and wake, beside 4 that stream and 4 that compute
target/release/rcache_bench run --sleeper 8 --stream 4 --light 4
# how a working set is evicted as other data is loaded
target/release/rcache_bench decay --kb 512
```

Run a workload with and without the scheduler loaded to compare the two.
`--mode` on the scheduler selects what is compared.
