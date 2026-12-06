# Trials

Tempest is built by putting its own code on trial against the best known
answer to each problem, measured on its own terms. This file is the docket.
It says what is on trial and how it will be judged; it never says how
Tempest works, which the code and the tests say, and it never plans past the
next measurement. An entry is written when a trial opens and closed with the
number that decided it. Nothing here has tenure, including the challengers.

Each entry: the problem; what stands trial, by file; the challenger, where it
is read; how it is judged. A trial closes one of three ways: the challenger
wins and replaces the code, the code wins and the entry records the number,
or the challenger does not fit a stated constraint, named.

## Open

**Time to first execution, cold and warm.** From `using Tempest` to a
program's first result: cold, in a new process with an empty kernel cache
and no record; warm, in a new process whose cache holds every kernel and
whose record holds every time. What stands trial: the precompile workloads
(`src/precompile.jl`, `ext/cuTileExt/precompile.jl`), the kernel cache
(`src/Compiler/runtime/cache.jl`), the cover's measuring of close calls and
its calibration (`src/Compiler/cover/choose.jl`, `calibrate.jl`), the
decisions a cover keeps (`reached.jl`), and one function compiled per kernel
(`generated`). Challengers, by what each solved: tinygrad's cache, every
compiled kernel and every search result in one database keyed by source
(`tinygrad/helpers.py`, `diskcache`), for the warm case needing nothing but
loads; JAX's persistent compilation cache and torch.compile's FX graph
cache, which key a whole program rather than a kernel; and for the cold
case, what a precompile workload can hold without a device, where cuTile's
own compile is the floor. Judged by the seconds to the first result, by the
corpus's runner, each scenario in a new process, with the compiled step's
time, which must not lose beyond the noise; the corpus's gate is a cold
preparation under 60 s.

Standing, on the GB10 at fbbd619 on tileiras 13.5.37, 12 November
(`~/dev/jool/challengers/scoreboard-2026-11-11/table-fbbd619-fresh.txt`),
seconds to the first result for heat, the neural ODE, the LSTM at batch 64,
test/bench/gpt.jl's step, and Qwen3.5-4B at 1, 16 and 64 tokens. Cold,
measuring close calls: 27.4 to 27.6, 36.9 to 38.8, 89.0 to 89.7, 70.8 to
71.2, and 67 to 72, 137 to 139 and 143 to 147. Cold, measuring nothing, the
default since 59c12f3: 17.6 to 17.9, 21.3 to 21.5, 22.5 to 22.6, 22.7 to
22.8, and 47 to 48, 69 to 72 and 70. Warm: 12, 14 to 16, 13 to 15, 14 to 15,
and 36, 43 to 44 and 42 to 46. The baseline was the GPT step cold in 126 s
and warm in 44. What was taken, and what was measured and left, is decided
below, each entry named "First execution"; their long form, with its tables
of phases, is this file at 776a4dc. What 11 and 12 November took, a
comparison timed only until it has lost, claims asked on threads and a
preparation that measures nothing unless asked, is recorded in A model
written once.

Open, named:

- The gate. Measuring close calls, the LSTM, the GPT step and the 4B prepare
  cold past 60 s; measuring nothing, every program is within it but the 4B
  at 16 and 64 tokens. Which of the two the gate means is not said.
- A warm preparation is Julia compiling, 14.2 of the GPT step's 15.5 s with
  its decisions replayed (9 November). By whose code, of the 8,431 instances
  the GPT compiles after the LSTM: the user's own under tracing, about 2,900
  and 1.5 to 2 s, which only an interpreter for the traced call would spare;
  the compiler's on program-sized tuples, 2,385, which one type in IR for a
  sequence the program sizes would take, specified and not built, about 2 s
  of the GPT's first preparation; the device paths, 4.6 to 6.8 s a warm
  session, which a stand-in device under the CUDA target would let a
  workload run, specified and not built; the build's instances on device
  types, 3 s, which no workload can run. The 4B step's Julia compilation was
  20 to 30 s on 10 November, not measured since claims are asked on threads.
- A trial that cannot win, a projection recomputed at every element its
  readers read, is planned whole before it is priced, 3.6 s of the 4B's
  trials' wall.
- What is timed and in what order it may be built is decided in five places
  (`measured_ranks`, `expand!`, `compare`, `search!` and the cover's
  searches ahead). Searching a comparison's groups together took the LSTM's
  cold preparation from 77.0 s to 57.0 in a build not taken; it waits for
  one function that owns the question.
- One close-call factor of 1.5 for every kind sits inside the products'
  noise and at the pointwise kernels' 90th percentile; the record suggests a
  factor by kind.
- The decisions kept are never removed. The store of compiled kernels beside
  them is bounded (`JULIA_OBJCACHE_CAPACITY`, 512 MiB); the `decisions`
  directory is not, and a key holds Tempest's own identity, so every edit of
  its source keeps a program's decisions again beside the old: 18 files in
  2.2 MB after two days. What removes them is the kernel store's bound
  applied to them, by when each was last read.
- A refit of the rates' applied lines across zero, noise to the plans,
  changes the evidence of the decisions kept and sends them back to the
  cover.
- Exclusive proposals. Where two proposals are about one value, as a ride
  and the candidate of its product, the cover prices each against the
  starting plan and takes them in the order of what they save there; the
  second plans nothing and is dropped, never compared with the first in the
  plan the first made, and `explain` does not show it. Pricing both costs a
  trial for each such pair (eight on the LSTM, against 215 plans its cover
  forms) and a measurement where they are close.
- A preparation verifying by default. Verifying costs under 1% of a cold
  preparation; what stands in the way is that a trial plan the verifier
  rejects throws from inside the cover's task. It would be refused where
  every trial is planned (`plan_taking`), counted and shown by `explain`
  with the invariant it broke, only the plan built verifying or throwing.
- Julia keeps ten compiled images of a package, and each environment,
  checkout and set of flags needs its own: past ten, the one evicted pays a
  precompile, a minute or more. `using` is 2.7 to 3.5 s; Tempest precompiles
  in 49 to 101 s with its workload and 2.9 s without.

**How preparation grows with the program.** `test/bench/scaling.jl`
prepares fourteen families of programs dry on the CUDA target, each scaled
by one parameter: the GPT step by layers, length and heads; the neural
ODE's RK4 rolled, and unrolled with steps of lengths of their own; the LSTM
and a stencil, each as a plain loop and as `accumulate`; independent
branches; chains of maps and of normalizations; a step over many leaves;
and a transformer's decoding step. Each size is prepared twice in one
process and the second timed whole, with each phase's seconds and bytes,
the planner's counts (`tallied`), and the exponent of each over the last
doubling, which a phase linear in the program keeps near 1. Seven passes
grew with the program squared or faster, each a pass over everything for
each thing, and each is now an index built once (6ce4025 to 4cff5f4):
ordering a plan's kernels, which looked at 35,713,676 kernels at 32 GPT
layers and looks at 184,856 (exponent 1.97 to 0.99); storage, which ordered
every kernel again for each argument a result could take and scanned every
slot for each value stored; the rewrites, which scanned the graph for each
frame, sum and map; rolling a loop, which walked each run of alike nodes
from each of its nodes; the planner's dependency walks, which allocated
three masks the size of the graph for each value tried; and the cover's
proposals and its bytes of a kernel, which passed over every proposal, or
every term, for each one. No plan changed: the explanations of the fuzzer's
300 seeds (forward and gradient, both targets), the corpus and the families
at two sizes, and of twelve family instances at their largest, are
identical before and after each change, as are the storage pass's slots on
614 plans under three choices of the kernels that write in place.

On grizzle, idle, 12 threads, dry on the CPU target, one run each, main at
1c3627d against 4cff5f4, in seconds (exponent from 16 to 32):

| | 4 | 8 | 16 | 32 | |
|---|---|---|---|---|---|
| GPT layers, 1c3627d | 2.89 | 5.89 | 13.8 | 37.1 | 1.42 |
| GPT layers, 4cff5f4 | 2.72 | 5.17 | 10.2 | 24.6 | 1.27 |
| RK4 unrolled steps, 1c3627d | | 1.97 | 7.05 | 29.7 | 2.08 |
| RK4 unrolled steps, 4cff5f4 | | 1.76 | 6.16 | 25.4 | 2.05 |

At 32 layers the rewrites take 1.97 s where they took 8.84, storage 0.28
where it took 2.92, and the whole allocates 41.6 GB where it allocated
60.6. The worst exponents left at 4cff5f4, from 16 to 32 layers: the
rewrites 2.15, the trace 1.90 (0.62 s), storage 1.64, the cover's loop 1.39
(8.8 s) and its trials 1.22 (2.9 s), the decisions 1.13 (7.8 s); from 16 to
32 unrolled RK4 steps, the cover's trials 2.49 and its loop 2.32 (5.4 and
15.1 s of 25.4), its edits 2.20, the trace 1.77 and lowering 1.76.

Taken since, on prep-scaling-2: relative sums rebuilt the whole graph
after each frame's sums, 64 rebuilds of 9,812 values at 32 layers, and
sought each frame's sums through every map that read it; a pass now
rebuilds once, and seeks them through a difference from the frame, then
the law's function, products, quotients and casts, all a relative sum
reads its frame through. Storage's section found the results that are an
input as it was by comparing every result with every pair that replaces
an input, 343 MB at 32 layers, 0.6 MB now. The rewritten graphs are equal
on 4,038 graphs (the fuzzer's first 1,000 seeds, the corpus and fifteen
family instances, each rounded and not) and the explanations unchanged.

What stands. The cover plans each trial whole, so trials that grow with
the program cost its size squared: the unrolled RK4's plans grow with its
steps, 76 at 8 steps and 248 at 32, and its values tried in groups with
exponent 1.70. A trial changes a few kernels, and a prototype that formed
again only those its change reaches, taking the rest from the plan it
changes where what they read was unchanged and checking each against the
whole plan under `TEMPEST_VERIFY`, tried 50,000 values in groups instead
of 414,273 at 32 GPT layers on four threads, every plan as it was. It is
not taken as built, the change reaching the planner as keywords and every
trial's record kept in a table no one emptied; its form waits for proposals
that state their change to the planner's inputs: a planned plan carrying
what formed it, `replanned(planned, change)`, and formation reading the
plan's state through a context, the plain one costing nothing. A step over
many leaves allocates 9.5 GB at 128 leaves where it allocated 76.7, its
pricing's exponent 2.0 where it was 3.1: one reduction reads every leaf,
each leaf's trial changes it, and no two edits are alike, so each is
decided. It needs a kernel's canonical form invariant to the order of its
members, so that every leaf's trial is one class, priced once. The
decisions grow with the program, about 5.5 ms for each of 1,408 options at
32 layers, most of their bytes in the target's estimate of each option
(normalizing affine indices a quarter, its views a tenth); deciding once
for every kernel alike stands open.

Standing since a trial is planned near the plan it changes (decided below;
the long form is this file at b850990). What grows now is what each trial
does whole: it takes every kernel it does not form again (503,570 kernels
taken at 32 RK4 steps, exponent 1.72) and orders every kernel of its plan.
Of the replanned trials' 18.3 CPU seconds at 32 RK4 steps, deciding what is
stored takes 6.9, building the plan from its kernels 5.4, the passes'
forming and taking 4.1, and the maps recomputed where read 1.2; a kept plan
of the GPT step at 32 layers holds 26 MB, 7.4 of them how it formed.
Deciding storage and building the plan only where a trial changes them is
what stands, and so does deciding, now the largest phase: 7.6 of the 13.6 s
at 32 GPT layers and 2.15 of 7.16 at 32 RK4 steps, 99% of it each kernel
finding its options though kernels alike already share one decision. Finding
them once for each kernel alike, its view numbered by first appearance so
that no implementation can tell two alike kernels apart, is specified and
not built. Open besides: a test that a read made outside the context is
caught, which needs a context a test can break.

**The jury is transformer-shaped.** Every number that has decided a trial
came from products, reductions, softmax in its spellings, norms and
attention (`test/bench/guard_rails.jl`, `test/fixtures/compositions.jl`,
`test/bench/gpt.jl`): what a transformer step spends its time on, and what
every compiler benchmarks, but a narrow jury for an algebra. Challengers:
programs outside the transformer, each a test of one part of the algebra.
A cumulative sum or a linear recurrence, which is a scan; a segment sum or
a message pass over an index array, which is indirection in formulas; and a
convolution written as array code, where im2col must become a formula and
not a copy. Judged by whether each runs with no package loaded, by its
kernels against the floor and against a hand-written kernel, and by the
entries it opens. Standing: the scan and the recurrence run on the CPU and
on cuTile, and a segment sum is a sum by key, on cuTile where its key moves
only by gathers (both decided below); a convolution through NNlib traces,
agrees with eager and differentiates on the CPU (`test/extensions/nnlib.jl`),
its kernels not judged on a device, and none written as array code has been
judged. The corpus (Whole programs against their challengers, below) has
since seated a neural ODE, an LSTM and a heat equation beside the GPT. The
eager slice (`test/bench/eager_slice.jl`), 14 November at c6b68b6: 135 of
its 149 cases trace and agree, NNlib's 62 of 70 and Base's 73 of 79.

**A loop's steps: what still unrolls, what a step still costs.** A plain
loop rolls from the tape and a recurrence no one kernel holds runs a step at
a time (Loops are unrolled, decided below, with what followed it, each entry
named "Loops"; the long form is this file at b850990). What stands trial is
what that left (`src/Compiler/program/roll.jl`,
`src/Compiler/runtime/stepped.jl`, `src/Compiler/plan/recurrences.jl`).
Challengers: cuDNN's `nn.LSTM` and the cell as a loop under `torch.compile`,
a step's work in fewer launches; StructuredReactant, which rolls structured
loops from Julia's IR. Judged by the LSTM's step against them (the corpus's
gate, 1.1 times the best) and by what a checker of loops drawn at random
still finds refused.

Open, named:

- A step's own launches are not fewer than an unrolled step's: the LSTM runs
  a step as about ten launches, a split product forward and seven kernels
  back, 5.53 ms at batch 64 against cuDNN's 2.05 and torch.compile's 3.42,
  and 33.0 at 1024 against 24.8 and 20.4 (7 November, TF32, 100 steps).
- A step reading a value along the steps other than by its last axis, or the
  step's position other than as itself, runs on the floor.
- Unrolled still: a selection stepping by more than one, and a loop whose
  step slices an input it does not read.
- Refused by name: a scan in a recurrence's cycle, 7% of the loops drawn at
  random, and states of two shapes in one recurrence, 2%.
- The estimate does not know the reach of a gather, which would need the
  index's extent: a kernel reading `%29[%2[i1] - 1, i2]` is priced at 10.27
  μs against 4.11 timed.
- As of 7 November the fuzzer's seeds 347, 399 and 494 did not plan on CUDA,
  cuTile's emitter asked for a view's spec where it has none; not checked
  since.

**The delta rule, written by hand for the generator's own compiler.** A
linear attention's state is a recurrence: each token decays a matrix,
corrects it toward a value along a key and reads it along a query. Tempest
runs it as written, one kernel stepping a token at a time with the state on
chip (`src/Compiler/plan/recurrences.jl`, the recurrence kernel of
`ext/cuTileExt/build.jl`; the delta rule's tests in
`test/runtime/recurrences.jl`), and it is a layer of Qwen3.5-4B
(`~/dev/jool/Vallmo/src/model.jl`), where Vallmo's kernel has been its
challenger (A model written once, below). Challenger: cudnn-frontend's
cuTile engines for the gated delta rule and for Kimi's delta attention,
kernels NVIDIA wrote by hand in cuTile
(`python/cudnn/linear_attention/cutile/kernels/gdn.py`, 3,193 lines, and
`kda.py`, 3,499, read at ad312b2, 6 December), forward and backward, whose
engine names the GB10's architecture among those it serves
(`gdn_engine.py`). They compile through tileiras as Tempest's kernels do,
so a difference is the algorithm's and the schedule's and none of it the
compiler's. Theirs is not a step a token:
tokens go in chunks of 64, a chunk's corrections solved at once as a
triangular system (`chunk_gated_delta_rule_fwd_kkt_solve_kernel`), the state
carried from one chunk to the next
(`chunk_gated_delta_rule_fwd_kernel_h_blockdim64`) and each chunk's outputs
read after (`chunk_fwd_kernel_o`). Judged by the layer's forward and its
gradient at the 4B's geometry and at prefill lengths, on the GB10 and an
Ada, both at a Float32 state, theirs called through `cudnn.pygraph` by its
own script. Two readings, kept apart. The loop as written against their
kernels: a gap there is the chunking, an identity over the steps that
Tempest would know as a law or leave to the program. And the chunked form
written as array code against the same kernels, where a gap is the
schedule's: `test/program/recurrences.jl` holds the state's part of it
(`chunks`), the solve within a chunk is not written. The second closes at
the corpus's gate, 1.1 times the best, or names what the hand does that no
schedule can ask of the generator. Not run: the first thing to learn is
whether their engine builds under Tempest's toolchain on the GB10 and takes
the 4B's head sizes there, where it declines keys wider than 128.

**Sizes are constants.** Every extent is fixed at trace (`IR.Domain`,
`src/Compiler/IR/expressions.jl`), a kernel's grid and tiles are chosen for
it, and a program for a new size is a new preparation. Decode escapes it, its
cache of a fixed extent and its length held on the device, which bounds the
sweep (decided below), so Qwen3.5-4B's step prepares once for every token; a
prefill, whose extent is the prompt's length, prepares for each length.
A chunk padded to a fixed extent, its length data and its pad tokens steps
that leave the state as it was, serves every length up to it from one
preparation today (A model written once, below), the model carrying what the
extent would.
Challenger: tinygrad's
symbolic shapes (`Variable` in `tinygrad/shape/shapetracker.py`), a bound
dimension as a runtime argument of one kernel; Futhark's incremental
flattening, several kernel versions chosen by size when the program runs.
Tempest's formulas are quasi-affine in integer variables already; a variable
standing for an extent rather than an index is the smallest step. Judged by
one preparation serving every length in a bound, its time per step against
the kernels prepared for each length, within the noise.

**Every value lives on one device.** A program is prepared for the device
its task is on: the target is chosen from the arguments' type and nothing
reads which device an argument is on (`default_target`,
`src/Compiler/runtime/target.jl`; `task_state` and `device_name`,
`ext/CUDAExt.jl`), a stored value's slot has no device
(`src/Compiler/plan/storage.jl`, `storing.jl`), and a step is one captured
graph. So a model too large for one device does not run, a batch is not
split over several, and what arguments on two devices do is not known,
nothing refusing them. On trial is whether several devices need anything in
a program at all. The proposal: where an argument lives is a fact read as
its extents are, the device of every other value and kernel is planned, and
a read across devices is a copy with a price, bytes over a link, so that a
model whose layers a user put on two devices runs with what the cut between
them stores copied once each way, the weights never moved; a sum of a loss
over shards held on several devices gives the summed gradient by the rule
that a value's gradient sums over its reads, the parameters copied out and
the gradients reduced back being adjoints, and replicas kept and updated on
each device being a stored value's price against a copy's; and each
collective is a primitive over an axis split across devices, a fold an
all-reduce, a shifted read an exchange of edges, a gather by index an
exchange of all with all. What one array on one device cannot say is an axis
that is split; a collection of plain arrays the user placed says it, shards
of a batch or pieces of a weight, and no array type of Tempest's or of a
package's is wanted: Tempest is `compile`. Challengers: JAX, where a
compiled function takes the sharding its committed arrays carry over a mesh
of devices and XLA partitions the program, or communication is written by
hand (`shard_map`); Reactant, which reaches the same through XLA's IFRT
runtime (`src/Sharding.jl`, `Mesh`, docs/src/tutorials/sharding.md in the
local clone at a6fbe468f), not yet run by us on several GPUs; NCCL.jl 1.0 by
hand between steps compiled for a device each, one process driving every
device (`NCCL.Communicators`), the route that stays whatever is decided
here; PyTorch's `DistributedDataParallel` and a model placed by a device
map; Dagger.jl, the Julia package nearest to the two changes, where
`@stencil` over a `DArray` of CUDA arrays on several devices exchanges a
grid's edges by `@neighbors` with nothing written by hand, and
`spawn_datadeps` places tasks over devices round-robin and copies what each
reads between them (`src/array/stencil.jl`, `src/datadeps/`,
`ext/CUDAExt.jl` at 70cf94d), each task an opaque call scheduled at some
100 μs and no graph captured; and, watched and not built, a load that
reduces over devices inside a kernel (Tile IR 13.5's multimem view
operations, on architectures and links none of our machines has). Judged on a machine of three RTX A6000s, each
against the same program written by hand with NCCL.jl and its challenger run
by its own script: a model placed over two and three devices, its results
the one-device program's and its step against the sum of its parts with the
copies; a GPT's training step with its batch in shards, by its time against
one device's at the same batch and at the batch times the devices; and the
heat equation's grid split, its edges exchanged. The next measurement is the
hand-written three, and with them what arguments on two devices do today,
whether a collective can be captured in a step's graph, and whether more
than one thread can drive the devices while a kernel's load can hang (the
lock it takes against the collector's).

What the proposal would cover, by the two changes it is, stated before any
is built. The first, a device to each kernel and stored value, a read across
devices a priced copy and a step captured across devices, gives a model
placed over devices, and a loop over small batches through one, left
unrolled, their stages overlapping as nothing makes them wait. The second, a
collection of placed arrays read as one axis split across them, a sum over
it a reduction across devices, gives with the first a batch in shards, where
one thing more is asked, replicas of the parameters a compiled step keeps
from call to call; a layer whose weights are held in pieces, the same
mechanism on another axis, an activation crossing the link at every block;
and parameters held in pieces and concatenated where read, whose gain is
memory, so the copy gathered must be let go. A grid held in pieces asks
more, a shifted read of their concatenation as an exchange of edges. A
sequence in pieces under attention is expressible, each piece reading every
other, and unlikely to pay; a table in pieces indexed by values the program
computes is doubtful, the device a read goes to being known only as it runs.
Outside it, named: several machines, an array elsewhere being no array of
this process, which NCCL.jl between steps compiled for a device each reaches
by hand; devices of different kinds in one plan, tiles and rates being a
device's; and schemes with no step, gradients applied stale. Independent
copies of a program, one compiled for each device, need nothing.

Recorded 14 and 15 November on trizzle, three RTX A6000s (sm_86, PCIe 3.0,
no NVLink), one process and one thread driving every device, the scripts and
outputs in `~/dev/jool/challengers/devices-2026-11-14`. Tempest at 241c4ff
runs on one of them as on any device, and follows the task's device, not its
arguments': arguments on another device than the task's, or on two, are
refused by CUDACore where a kernel takes their address, no pair of these
devices having access to the other's memory (`can_access_peer` false for
each, the IOMMU on); where they have, nothing would refuse them. One graph
holds kernels of two devices by the driver's own capture, begun on one
device's stream, the other's joining it by waiting on an event of the
first's, both replayed by one launch; CUDACore's `capture` refuses to change
device. A copy between devices: the driver's peer copy moves 512 MB at 7.4
GB/s and is refused under capture, and a plain copy between the two
addresses fails without access; through page-locked host memory, down on the
source's stream and up on the destination's, it is two copy nodes of one
graph at 4.0 GB/s, each leg about 8, and in chunks of 8 MB through two
buffers, one chunk's upload beside the next's download, 7.7 GB/s live and
captured with 16 MB pinned (128 nodes; 2 MB chunks 7.9, 32 MB 7.4, more
buffers or several lanes no faster, both directions at once 6.8 each).
NCCL.jl 1.0's send and receive move the same bytes at 9.9 GB/s live and 9.7
captured, a graph a device of three nodes. Its all-reduce of 512 MB takes 76
ms on two devices and 91 on three, 4 MB 0.69 and 0.89, the pair across the
two sockets within 3% of the pair on one; captured, a graph a device, it
gives the same sums in the same time (64 MB in 10.8 and 12.3 ms). A
communicator's destruction hangs while a graph that captured one of its
operations is alive, the executable's destruction not enough; with graph and
executable destroyed first it returns. The cost of a reduction of the
gradients is of a step's order here, 76 to 91 ms against the GPT-2 step's
190 on the GB10, so a batch in shards is to be read with gradients
accumulated on each device, which works today as two compiled functions, one
adding a small batch's gradient into the caller's array and one applying and
clearing it (the CPU target, toy sizes), the sum across devices belonging to
the second. Not yet measured: the three programs written by hand, and more
than one thread.

The placed model written by hand, 15 November (`placed.jl` there, 241c4ff,
cuTile and cuBLAS loaded, nothing measured, one thread): twelve residual
blocks, 1024 wide through 4096, 4096 tokens, the first six's weights on
device 0 and the last six's on device 1, each half a step compiled for its
device and waited for, the 16 MB activation crossing between. Forward, the
whole model on one device takes 61.9 ms and the halves alone 30.5 and 30.4;
placed, 59.4 ms crossing by NCCL's send and receive (1.70 ms the crossing),
60.6 by the driver's peer copy (2.46) and 60.8 by the staged copy in chunks
(3.29), 0.96 to 0.98 of the whole, its result the whole's to the bit. A
training step, the second half returning the activation's gradient, which
crosses back and seeds the first half's backward: 179 to 182 ms against the
whole's 140.6, 1.28 to 1.29 of it, the loss the same to six figures and the
weights' gradients within 2.2e-4, of which 30 ms is the first half's forward
run a second time inside its backward, two functions compiled apart sharing
no stored activation, and the rest the two crossings and the waits. So what
a plan over both devices has to beat is the whole's time, and by hand a
placed forward already meets it.

Built, 15 November, and measured on the same two RTX A6000s (main 7c214d7,
`placed_compiled.jl` there, cuTile and cuBLAS loaded, nothing measured, one
thread). A program follows its arrays' devices: where each argument lives is
read as a label, the first device met the first and home; every other value
is placed by a minimum cut of bytes over the index graph, each value a net
charged once whichever way it is read across, a result that replaces an
argument and a gradient `withgradient` returns pinned as readers on their
argument's device, a constant made on each device that reads it; a value
read on another device is a crossing, a kernel of its own kind that the
verifier holds apart (no read joins two devices but through one, a slot
holds one device's values) and that the target builds, on CUDA a copy staged
through two page-locked buffers in chunks of 8 MB, estimated over a link
rate; each buffer, constant and kernel is made on its own device, a call's
arguments checked against the plan's, bound and returned each on its own;
and a recording is a graph for each run of steps on one device, replayed in
order, the crossings run live between them. One graph over two devices is
not built: the driver allows it, but a capture CUDA.jl does not know of
fails beside another task's synchronize, reclaim or finalizer, and CUDA.jl's
own is of one context. The placed model of twelve blocks, as one `compile`:
forward 60.5 ms where the whole on one device takes 60.1 and by hand 59.4 to
60.8, one crossing of 16 MiB, 3.2 ms, its result the whole's to the bit; a
training step 135.6 ms where the whole takes 140.2 and by hand 179 to 182,
two crossings of 16 MiB, the activation forward and its gradient back, its
segments 19.9, 74.7 and 44.8 ms, every result the whole's to the bit and
every gradient on its parameter's device. On the CPU's labels the fuzzer's
seeds 1 to 400 with arrays on two devices at random are bit-equal to one
device forward and in gradient, the three that do not plan failing on one
device too. Found on the way and fixed for one device as well: a result read
from another task after a call could be the call before's, the launches
being the driver's and CUDA.jl not told the arrays were written (`written`).
Open: the link's rate is a constant, 7.7 GB/s, not fitted; a crossing's legs
are not recorded in the graphs beside it; three devices are placed by cuts
of one device against the rest, an approximation, and ran right, untimed;
and what a cut by bytes, not by time, gives where the devices' work is
unequal.

Two devices at once, 15 November (`towers.jl`, `shards.jl` there). Nothing
orders one device's work after another's but a crossing, which waits for
what wrote its source and is waited for by what reads its copy: the walk
and the replay no longer order each run of steps after the last on another
device (`follow`, removed), a step reading only its own device's values
but for a crossing. The planner orders the kernels in runs, a device
running all it can before it waits for another (`in_runs`), where passes
interleaved two towers kernel by kernel, a graph for every kernel or two;
and a
kernel takes only values that come after the same crossings (`joined`),
where the first tower's loss, read with the second's crossed to it, had
shared a kernel with the value its whole backward starts from, the
backward then waiting for the other device: 103.5 ms a step where 71.4.
Two towers of six blocks, each with its weights and batch on its device,
joined where their losses are added: forward 29.5 ms where one tower alone
takes 29.8 and both on one device 61.4; a training step 71.4 where 71.4
and 151.3; four segments, a graph on each device, the number crossing and
the sum; results the one device's to the bit. The chain of the placed model
is as it was, 137.2 ms a step. Data parallelism written by hand, a replica
of six blocks' weights (192 MiB) on each device and a batch of 8192 tokens
in two shards, the loss the mean of the shards' losses, against the whole
batch on one device, 122 ms: the gradients left on their devices 74.9 ms,
one shard alone being 71; summed on one device, twelve crossings of 16 MiB,
106.0; a step of SGD written into both replicas, the sum crossing back,
122.5, no faster than one device. The reduce is the cost: 192 MiB each way
at the staged copy's rate is 26 ms, behind the devices' work rather than
beside it, each crossing on its devices' one stream. Open beside the
above: crossings on streams of their own, and NCCL's rate, 9.7 GB/s; the
sum where each replica needs it without crossing twice; a replica the
compiler keeps, made where the weights change rather than passed; more
than two shards.

The reduce beside the work, 15 and 16 November (`reduce.jl`, and
`streams-*`, `lanes-*`, `three-*`, `order-*`, `pieces-*` there; main
a641cbc). The goal: a step of data-parallel SGD written as a plain program,
a replica of the weights on each device, the loss a mean over a generator
of shards, the gradients reduced by a map over their trees and each replica
updated from the sum, bound only by each device's work and the link, the
replicas alike to the bit. First a number: the gradient of two half batches
on one device stood 1.3e-4 from the whole batch's, and it is Float32
through ReLU, not a wrong gradient: each compiled gradient is 3e-4 from a
Float64 one in the same leaves, a few pre-activations in 33 million
rounding across zero, and with `tanh` every leaf is within 1e-6. Then, by
hand on the two A6000s: a staged copy on streams of its own runs beside
both devices' kernels, a load of 57 ms on each and a copy of 192 MiB
taking 57 ms together where the copy alone takes 27, neither slowing the
other; a lane a direction is enough; a graph holds the order as external
event nodes, a wait binding to the record launched last before its graph;
and NCCL moves no more with both directions busy and slows 1.7 to 1.9
times beside kernels bound by memory, so it is not taken. Built on that:
each step records the storage it reads and writes, and one derivation
gives the waits between streams, a device's own and the lane of each
ordered pair, and the runs a recording launches, cut only where a step
waits for one launched later (`stream_order`, `Schedule`); a call's two
ends order its lanes after what came before it and what comes after it
after them; on CUDA a crossing copies on its lane's two streams by
addresses, so that CUDA.jl never takes a lane for an array's stream; a
value takes a slot only where the program already orders every kernel
that used what the slot held before its own, so that storage never makes
one stream wait for another, 192 MiB more on the device that receives; a
value read on another device is realized as a copy or made again there,
whichever loads the heaviest device and direction less (`realizations`),
so that a sum of what each device computed, read on each, is computed on
each from the others' terms, one hop where the sum crossed back had two;
a crossing copies only the span of its source that its readers read; a
set the cover fixes holds only values that come after the same crossings,
as a grown kernel did, and each device runs what waits for fewer
crossings first, where device 1's backward had stalled behind device 0's
gradients. Two devices, the goal's spelling: 79.0 ms a compiled call and
71.8 to 73.5 polled until both devices are idle, the gradients left on
their devices being 71.3 and the whole batch on one device 122; the
4.4 ms between are the host blocked in synchronize rather than polling,
the devices' crossings finishing later the less the host does. The hand
program of the paragraph above, the sum crossing back, 122.5 then, is
77.4. Three devices, three shards of 2730 tokens: 77.0 ms where the
gradients alone take 46.0, bound by the link, each device sending and
receiving two gradients, 384 MiB a direction, where a device's link
carries 7.5 to 8 GB/s each way and nothing shared limits it. The replicas
are alike to the bit after 1 step and after 100, on two devices and on
three, and after 100 steps stand 3.7e-7 from the whole batch's training
with ReLU and 1.9e-8 with `tanh`; the weights are not the bits of a
reduce on one device, the update contracting to a fused multiply-add in
one plan and not the other, though the reduced gradient is. By hand on
three devices the scheme that keeps to the link is neither the exchange
nor NCCL: each device sums a third of every gradient, the others'
thirds sent to it and the summed third sent on, the last reduced gradient
on every device 4.0 to 4.5 ms after the last is written, where the
exchange is 20.8 and NCCL 6.3 and slowing the work 3 ms. In the plan that
is an elementwise value made in pieces, a range of its last axis on each
device, a third realization beside the two: built on branch `pieced`
(9d44ba6), not landed, 64.4 ms a step on three devices, each device
sending and receiving 256 MiB, plans on one and two devices unchanged.
Open: the pieces, whose builder names the cleaner form, the sum of terms
across devices a value of its own and the pieces put together by a
concatenation rather than nested selects; a copy to several readers, a
piece being downloaded once for each today, 256 MiB out where 192; the
kernels' order by estimated time, a piece's sum running after its
owner's whole backward while two devices wait for it, and the hand
program that only sums on one device slower by 8 ms, 69.1 to 77.3, since
a backward kernel fused with a sum that waits for a crossing had paid
there; whether a call spins at its end; the link in seconds, a short
vector being pieced by bytes alone; `prepare` by reference still taking
two arguments over one memory; and the plans' fingerprint harness, which
does not finish on the fuzzer's seeds 41 to 200.

The accounting of the reduce, 16 November (`account.jl`, `account-link.jl`,
`arrange.jl`, `probe-queue.jl`, `reduce-fmap.jl` and their outputs there;
main ff1d98c). Landed since the paragraph above: the value made in pieces
(9964758); the chain as the unit a realization is decided and built for,
an elementwise value read on another device with the elementwise values
its terms reach it through, copied, made again or made in pieces as a
whole, the load and what is built read off one description (464e09b); the
kernels in the order they are estimated to start, chosen once each is
decided, a piece's sum running within 0 to 3 ms of its terms' arrival
where every sum had ended at 39 to 42 ms (`run_order`, 26e735a); and the
order on a link (ff1d98c, below). The goal's program with `Functors.fmap`
over the trees, Functors stacked on the load path, compiles to the plan of
the hand tree map: the same segments, the same digests after 1 step and
100, 78.3 ms on two devices and 57.9 on three. The accounting: every step
of the recorded schedule timed alone, the plan's crossings run alone on
their lanes with no kernels, a model of the link fixed on that exchange
and on nothing of the step, and the schedule simulated with both, against
the step measured, live, replayed and as a compiled call. The link inside
the step moves its bytes at the rate of the exchange, 7.1 to 7.8 GB/s a
device and direction, hop by hop the same beside kernels as without. Two
devices: 72.5 ms predicted from the parts alone and 78.1 a compiled call
(noise 1.2, the 10th to the 90th percentile of 40), the 5.6 between made
of parts each measured apart from the step and none fitted to it: the
host's launches and the second device reaching its first 0.7; the
kernels slowing under load 3.4, a kernel bound by compute running 3 to
10% faster from idle than after the 30 ms spin the parts were timed
behind, 4 to 15% slower for the first 10 to 30 ms straight after a step,
and near 20% slower after 40 to 80 ms of load, where one bound by memory
is flat, and no ramp of the clock from idle, as was first supposed; and
a copy in flight on a kernel's own device 0.6, a kernel bound by memory
3 to 4% slower beside downloads, 6 to 8% beside uploads and 7 to 10%
beside both, one bound by compute 1 to 2%. That is 77.1 predicted, and
1.0 is left of the compiled call, inside its noise, and 0.9 of the
replayed step where the noise is 0.8. Calls back to back are the same
step: with what the host does between two calls varied in a shuffled
order and paired by round (`variants.jl`), a wait for the devices
between calls, a spin as long, the driver's part of the wait alone and
the host's alone each stand within 0.1 ms of nothing between, on two
devices and on three; the 0.3 to 0.5 ms first read between the two loops
was the step drifting upward through a session whose loops ran in a
fixed order. Only a rest moves it, 1.0 ms less after 5 ms of rest on two
devices and 0.6 on three, the kernels of the first 40 ms running faster,
the devices at 86 to 88 degrees and held by their power cap while they
work. Compute alone
is 70.1 ms and the link alone 29.4. Three devices did not
close, 56.6 predicted and 60.7 measured (57.3 to 64.4), the crossings
alone taking 39 ms in one run and 54 in four, and more hardware
connections changed nothing. A probe with the driver alone found why: a
device copies one chunk at a time in each direction; a copy that is ready
never waits behind one blocked on an event; but of two streams with
copies ready the driver stays with one until it has none, and picks it by
a rule of its own, not the order of submission. With a lane's downloads
on a stream of their own, a device's two lanes out were two streams, and
the driver drained one lane's backlog while the other lane's reader stood
with its link in idle: the step 56.8 to 62.3 ms by the driver's choice,
which a serial model of the link with that run's order fed in follows to
about 1 ms. Of the arrangements simulated and run on the plan's
crossings, the one that matches first come first served on every link,
no link idle while a copy for it is ready, needs no estimate: every
download leaving a device on one stream of that device, in the order
their sources are written, the uploads a stream for each ordered pair as
before; fixing the uploads' order too is worse, an upload waiting behind
one whose download has not ended. Built so: a device's link out is made
once for a schedule and shared by every lane from it (`link`, `lane`),
each crossing is a run of its own, launched in plan order, and the plan's
order takes a crossing as two hops, out over its source's link first in
first out and in over its reader's. Three devices after: 55.9 ms a
compiled call (54.8 to 57.1), 53.8 predicted, the crossings alone 38.6 ms
in every run, compute alone 40.2 and the link alone 38.5, each device
sending and receiving 256 MiB; taken again on the replayed path with the
host's launches timed, 54.2 predicted and 54.6 measured (53.6 to 55.3),
0.4 between where the noise is 0.9, the host launching the 146 crossings
over 9.5 ms and holding six kernels back by at most 0.5, the kernels'
slowing and the copies beside them moving the prediction 0.8 more, the
path that binds being a link and not a device's work, back to back the
same. The step moves with the devices' state and the accounting moves
with it (`session-host.jl`): after five idle minutes, the devices at 58
degrees while they work, 54.8 ms a compiled call where 54.5 to 55.9 is
predicted, the kernels alone 40.0 to 40.4 ms a device and the crossings
alone 38.7; straight after five minutes of load, at 84 to 87 degrees
under the power cap, 57.0 where 56.4 to 57.1 is predicted, the kernels
alone 41.2 to 41.5 and the crossings alone 41.1, which is the 57.5 two
later sessions had shown; why the crossings alone are 6% slower after
load, and the host 0.013 ms slower to launch each, is not known, and
both are in the parts. Looked for and not found (`hotlink.jl`): one
device's downloads and uploads alone run at the same rate cool, in the
first seconds after five minutes of load at 81 to 84 degrees, and while
it cools, to 0.2%, the power cap clearing within a second of the load's
end; and the host's core is no slower, a fixed loop 6.45 ms in every
state. Found then, heat against the process two by two and five fresh
processes (`twobytwo.jl`, `numa.jl`): it is neither, but where the
staging memory lies. The machine has two NUMA nodes, devices 0 and 1 on
the first and device 2 on the second; a plan's page-locked staging is
committed, all of it, on the node the Julia thread was on while the plan
was built, the first in some processes and the second in others; and a
device copies 6 to 9% slower to and from the other node's memory, 6.9
GB/s down and 7.1 up where 7.5. So the crossings alone take 38.6 to
39.0 ms with the staging on the first node, one device far, and 40.3 to
40.8 on the second, two far, in a fresh cool process, a process pinned
to a node by `taskset` giving each; heat adds 0.25 to 0.5 ms and a load
having run in the process nothing. The two sessions above match the two
layouts by their devices' rates. Built and landed (e8934bd): a crossing's staging
allocated on its source's node, by the thread's memory policy set for
the allocation and put back, the system call by its number on two
architectures since the C library does not wrap it, nothing done on one
node or elsewhere; the crossings alone then 37.8 to 38.1 ms wherever the
thread runs, the replicas' digests unchanged. Left after it: a device's
rate still moves 4% with the thread's node, 7.7 GB/s near and 7.3 to 7.4
far, likely the driver's own host memory, placed when a context is made.
Also seen: all six links busy give 7.5 GB/s where one device alone gives
8.5 down and 8.0 up; a load on a device slows its uploads 1.2 to 1.6%
and not its downloads; and a driver call alone runs 1.5 to 3 times
slower after another process's load, not known why, the crossings' own
launches unmoved. And how far the prediction itself spreads
(`spread-predict.jl`): with each part drawn from one of its own rounds,
77.4 ms on two devices (76.7 to 78.2, the 10th to the 90th percentile)
and 55.6 on three (55.0 to 56.0), so that of two devices' step less its
prediction zero lies inside one run's spread, +0.6 (-0.2 to +1.4), and
outside the medians', +0.8 (+0.3 to +1.1): the median step is 0.3 to
1.1 ms slower than its parts say, not named. On three the prediction
stands 0.2 to 1.5 ms above the step, the slowing under load being an
upper bound put on every kernel bound by compute. The accounting holds
to about 1 ms in 55 and in 78, and no closer. Two devices are as before.
On the recording of three devices, 396 steps in
182 segments, each crossing waits for one event, recorded directly after
the step that writes its source in that device's graph, no crossing waits
for a step of any lane, and nothing ahead of a crossing on its device's
link out has a source written later than its own; a recorded graph now
keeps the node that records each step's signal, and the device tests
hold every crossing that waits to the signal of its source's writer,
recorded on that step's nodes alone and before any later step (6fd1bb0).
NCCL stays as measured above
and not taken, the reduce being the value made in pieces over staged
copies, by the user's word on the goal's third item. The replicas are alike to
the bit after 1 step and after 100 on two devices and on three, and after
100 steps stand 3.7e-7 from the whole batch's training with ReLU and
1.8e-8 with `tanh`, where a compiled Float32 gradient stands 3e-4 from a
Float64 one. The whole suite passes here (34,498, 18 broken, the
eighteenth the recording's test, which needs two devices) and the device
tests on trizzle (845, 1 broken). Open, named by their builders:
the rebuild of a placed graph walks values, not chains, and a chain is
realized whole, never some of its sums copied and others in pieces; the
order the kernels run in is chosen inside `storage`; of two kernels that
can start at once the one another stream can soonest follow goes first,
and of two crossings written at once the one that can be in first, both
priorities chosen, not costs the cover shares; the estimates the order
rests on run 16% short on a device's graphs and near 2 times short on
small kernels, and the order changes under those factors; a crossing's
hop is taken to last the crossing's whole estimate, long for a value over
one staging chunk of 8 MiB; a crossing a run of its own cuts a device's
kernels into 36 graphs where 24; what rule the driver picks a stream by;
a kernel's time depending on what its device did in the tens of
milliseconds before and on how hot it is, which no estimate knows; one
call in about 200 holding a pause of the host's collector of 69 to
237 ms, from what a call allocates;
fusion across a crossing by time, the hand program that sums on one
device still 76 ms where it was 69; and from before, a copy to several
readers, a concatenation for the pieces, whether a call spins at its end,
the link in seconds for a short vector, `prepare` by reference over one
memory, and the fingerprint harness on seeds 41 to 200.

Two H100s joined by NVLink, 17 November (a rented container, eighteen
links between the two at 26.6 GB/s each, driver 610.57; scripts and
outputs in `challengers/h100-2026-11-17`: `peer.jl`, `peerkernel.jl`,
`access.jl`, `gemm.jl`, `allreduce.jl`, and the trial's `towers`,
`shards`, `placed_compiled` and `reduce`). The first devices here that
reach each other's memory. The whole suite at 25e9f26: 34,587 passed, 17
broken, 3 failed, none a miscompiled kernel, which the A6000s and the Ada
have. Two failures were the test of the staging's NUMA node: a container
refuses a process without the capability its memory policy, and `near`
already left the staging where the thread ran; the test is skipped where
the system tells no policy (a28cbc7). The third was the cover's test of
attention's recomputing, which held every comparison under
`measure = :all` to be measured: on an H100 the gradient's fold
recomputed was timed at 73.1 μs against 70.3 stored, a tie within the
noise, which `compare` gives to the estimates as it says it does; the
test now asserts a comparison measured exactly where its times part
(1dc5c59). That an estimate already refuted, 31.9 μs for the 73.1, breaks
the tie is the open rule for a measured tie above.
What moves bytes from one device to the other, 256 MiB and more: to the
host or from it alone 55 GB/s; the staged crossing 52, of chunks of 8 MiB
through two buffers, larger chunks no faster; the driver's copy between
the devices 37, slower than through the host, and CUDA.jl's `copyto!`
the same; that copy once the source's pool is granted to the reader's
device 390 to 397; a kernel on one device reading or writing the other's
memory 375, a sum reading its other term there the same; two copies in
opposite directions at once 338 each. The cause of the 37: CUDA.jl
allocates from a pool of each device's, which the driver shows to no
other device until granted (`cuMemPoolSetAccess`), and between pools not
granted it copies by a path of its own. A grant of either pool to the
other device serves copies both ways and covers what was allocated
before it; enabling access between the contexts changes nothing.
Landed (69b9c04): a crossing between two devices that reach each other
is one such copy on the source's link out, the lane's stream on the
reader waiting for it, its pool granted where the crossing is built;
between others it is staged as before (`Crossing` by its way, `Direct`
or `Staging`). On the trial's model, full Float32: a crossing of 16 MiB
0.07 ms where 0.49; the 25 crossings of a step of data-parallel SGD
together 0.59 ms where 7.13, NCCL's all-reduce of 192 MB there 0.72; the
step on two devices 30.8 ms where 31.3, the gradients left on their
devices 30.6 to 30.9, the whole batch on one 49.9; the placed model's
training step 48.7 ms where 49.2 (57.3 whole) and its forward 24.9 where
25.1 (24.6 whole); two towers 1.00 of one. Replicas alike to the bit
after 1 and 100 steps, every digest as on main. The link was 1 ms of 31
here because the products are slow, not because the link was fast:
cuBLAS reaches 44 to 51 TFLOP/s on these shapes in Float32, a step's 35
products 49.9 ms alone, the whole-batch step's time, and 200 to 360 at
TF32, the products 8.5 ms. With `precision = :tf32` the whole batch
takes 10.3 ms, and two devices 9.65 with staged crossings, 0.93 of one,
and 5.76 with direct ones, the gradients left on their devices 5.7 to
5.8: there the link decides whether a second device pays. The device
tests pass on the H100s (110, 3 broken, the third a test of three
devices) and on trizzle's A6000s, staged (869, 1 broken); the whole suite
here 34,498, 23 broken. The estimate priced every link at the A6000s'
7.7 GB/s, 2180 μs for the 16 MiB that take 70. Landed after (117dc3b): a
crossing is priced by the link between its two devices, a latency and a
rate that a decider which measures fits on first need for each ordered
pair a plan crosses, from crossings of 1 and 64 MiB timed alone
(`time_crossing`, the target's), and keeps in the rates file, as it does
each package's memory; a decider that does not measure prices on the
nominal rate as before. Fitted: between the H100s 396 and 397 GB/s with
20.6 μs from the first to the second and 9.6 back, the first twice the
second run after run, not known why; between trizzle's A6000s 7.5 to 7.7
GB/s with 0.11 to 0.14 ms, each of the six pairs. The 16 MiB is then
priced at 63 and 54 μs, and the schedule stops putting device graphs
between the crossings, 29 segments where 33; the steps are within noise
(30.7 ms at full precision, 5.8 at TF32; on trizzle 78.4 on two devices
and 55.5 on three), every digest as before, the device tests 112 and 3
broken on the H100s and 875 and 1 on trizzle. A decider now knows the
device each of its graph's labels stands for, and kept decisions are
keyed by them. Open: the rates file names a link by CUDA's device
numbers, which `CUDA_VISIBLE_DEVICES` renumbers, so that a kept link can
come to describe another pair; the whole suite on the H100s at 2659939
passed but for one worker lost in `cuda/promotion` (34,586 passed, 18
broken, 1 error): a segmentation fault inside Julia's own LLVM
(`SelectionDAG::FoldConstantArithmetic`, compiling a `Dict` lookup of
the session's for the host, a Xeon with AVX-512 FP16 and BF16), seen
once in two runs of the suite and in none of three of the file alone,
the trace in `suite-final.log`;
a kernel reading the other device's memory in place, a crossing with no
copy at all, measured at the copy's rate and not built; whether two
direct copies leaving one device share the link as two staged ones
share the copy engine, not measured (they share one stream now); a
third device and a machine where only some pairs share a link, neither
at hand; the fit of `cuTile full recompute` fails on the H100 as on the
Ada (a negative rate, the bound standing in); and half the batch takes
0.60 of the whole batch's time on one device at full precision, 30 ms
where the products alone are 25.1, the 5 ms not looked into.

Four devices, and the challenger at matched precision (18 Nov, a machine of
four RTX A6000 with no peer access between any pair,
`challengers/night-2026-11-18/devices`): the data-parallel step of the
trials above, 6 blocks 1024 wide on 8184 and on 32736 tokens, each side
including one program file, the devices cooled to 60 °C before each run, the
sides in turn in one sitting, medians of 30 calls. At full precision 124.1 ms
on one device and 66.1, 46.9 and 36.9 on two, three and four, 499.8 and
248.6, 168.4 and 126.5 at the larger size; Reactant 0.2.308, whose sharding
over a mesh of the local devices runs the file unedited for one added line,
with its products at its highest precision 125.8 and 77.4, 62.5 and 51.4,
497.5 and 253.5, 175.9 and 140.5. With TF32 products, Reactant's default on
these devices and `CUDATarget(precision = :tf32)` here: 56.8 and 30.1, 23.1
and 22.4 against 57.2 and 43.6, 37.0 and 35.0; 217.3 and 110.9, 76.2 and
59.1 against 217.3 and 121.5, 90.1 and 74.8. Replicas equal to the bit on
both sides throughout, the two sides' losses within 1e-7 of each other at
full precision and 2e-6 at TF32. Reactant's step as compiled is its devices'
work and then an all-reduce of the weights' size, 15 to 20 ms, one after the
other; with XLA's latency-hiding scheduler asked for through its compile
options the all-reduces run inside the backward pass and its steps are 68.4,
52.0 and 40.2 and 247.4, 164.6 and 128.1 at full precision, 38.5, 28.6 and
26.8 and 113.0, 78.8 and 61.7 at TF32: level at the larger size, 2 to 8 ms
behind at the smaller. Tempest's reduce runs behind the backward pass, the
step within 2 ms of the devices' own work at full precision, and at TF32 is
what bounds it: the link through host memory carries 22 GB/s a device and
direction and 18 with all four both ways (plain staged copies,
`tempest/link.jl`), the four-device reduce needs 17 ms, and four devices are
then no faster than three. Reactant's first call from nothing takes 16 to 26
s where Tempest's takes 51 to 93, of which 25 s at full precision and 56 at
TF32 are the fitting of the machine's rates, once and kept, and 14 s remain
with the stores kept (`tempest/prep.tsv`). The 4B decoding there, 16
sequences a device, as one compiled call over a tuple of replicas: 26.1 ms a
step on one device and 26.8, 26.4 and 26.9 on two, three and four, 613,
1194, 1816 and 2381 tokens a second, each device's tokens its batch's alone;
its first call 115 to 150 s on each new count of devices with every kernel
built, each replica planned anew. Reactant with a program compiled for each
device and a task for each, 28.0 and 28.3 ms on two and four, and through its
sharding 781 ms on two, its tokens right.

**The schedules are a small set.** A product is claimed under four output
tiles per class, then the depths and the split of the best, and the cover
measures them in stages; every other sketch's parameters are constants
measured on one device (`ext/cuTileExt/cuTileExt.jl`, the constants;
`contract.jl`, `product_tiles` and `product_variants`), and the neighbours
of those constants found nothing on this device (the schedules trial).
Challenger:
TVM's MetaSchedule (`python/tvm/meta_schedule`), where sketch rules
generate the space, random annotation fills the parameters, an evolutionary
search with a learned cost model picks, and a database keeps every result;
tinygrad's BEAM is its smallest form, already taken for products. Judged on
the GPT step and the guard rails, with the cold cost bounded as the staged
search bounds it, and on a second device, where the constants are a guess
and a search is not: there is one since 9 November, the RTX 6000 Ada (the
estimate on a second device, below), and the search has not been run on it.

Open, named by the audit of measured constants (21 November,
`~/dev/jool/challengers/comment-cleanup-2026-11-21/AUDIT.md`):

- No tile outside the claimed sets is reached in any mode. A product's
  variants keep its output tile, so `product_outputs` is every output tile
  there is; plain resident, streamed, pointwise and scan sketches have one
  schedule and no variants, so softmax, norms and cross-entropy run the
  constants even measuring all; `fits` refuses a claim past `HELD_BYTES`
  before it is built; only `TEMPEST_PRODUCT_TILE` reaches another.
- Measuring nothing, the default, a new device or toolchain runs the first
  claims: the tuning record is kept per device and toolchain and starts
  empty there.
- The floor's launch (`floor_split`, `ext/CUDAExt.jl`) is one shape:
  `RESIDENT_LANES` by the GB10's measure, `SHORT_FOLD` 64 from one
  measurement at 32 positions, at least four positions a lane,
  `MAXIMUM_PARTS`. No
  other is offered, and the floor's memory is fitted on kernels split so,
  which absorbs a poor split instead of showing it.

**The generator reads nothing of the device.** The counts of blocks a
schedule aims for are the GB10's: `MINIMUM_BLOCKS` (128), `SPLIT_KEPT_BLOCKS`
(32 and 64), `SPLIT_TARGET_BLOCKS` and `PARTIAL_BLOCKS` (256) in
`ext/cuTileExt/cuTileExt.jl`, which size a streamed row reduction's tile, a
streamed axis's split, a scan's kept tile and a fold's chunks where the
GB10's 48 multiprocessors ran them. No file of `ext/cuTileExt` asks the
device how many multiprocessors it has, though `floor_split` does.
`HELD_BYTES` (64 KB), the most a claim may hold before `fits` refuses it
unbuilt, was the best tile's bound on the GB10 and the Ada under tileiras
13.4, and on the Ada a BFloat16 tile spills from 16 to 32 KB (the estimate on
a second device, below). What stands trial: those constants and `fits`.
Challengers: XLA's GPU backend, whose tilings and cost model read a device
description (its multiprocessors, shared memory and registers per block)
and take a stated one to compile ahead of a device; TorchInductor, which
splits a reduction by the device's multiprocessor count
(`torch/_inductor/ir.py`, `num_splits`). Judged in two steps. First, each
count is the GB10's scaled by the device's multiprocessors, read once a
device, with the GB10's description standing where there is no device, as
the precompile workload's architecture does: every plan and kernel on the
GB10 as it was, by the plan fingerprints and the kernel sources. Then, on
the Ada (142 multiprocessors) and on an A6000 (84), the corpus's and the
4B's unmeasured steps against the same code at the GB10's counts, one
sitting each; the scaled counts are kept where they win beyond the noise,
and the entry closes with the numbers where they do not. `HELD_BYTES` then
stands trial against what the built kernel reports it holds, where tileiras
reports it.

Standing after the second step, on an A6000 of tetrizzle, 24 November: the
scaled counts lose, and are not landed (branch `device-limits-scaled`,
41ca12f). Nothing measured, both trees on one calibration, two sittings
(`~/dev/jool/challengers/device-limits-2026-11-24` there). Heat, GPT-2's
small shape and the 4B at 64 tokens plan alike; node, the LSTM, GPT-2's
full shape and the 4B at 16 tokens plan otherwise and run alike, node's full
shape 13.31 and 13.34 ms against 13.24 and 12.77 the widest apart. The 4B at
one token takes 16.28 and 16.07 ms against 14.94 and 14.86: its down
projections, 2560 rows summed over 9216 and over 4096, split eight ways
where 80 tiles of 32 rows fall under the scaled `SPLIT_KEPT_BLOCKS` (112
there), and take 105 and 53 μs where the GB10's counts stream them in 81 and
34. The streamed tiles are offered beside the split (`stepped_variants`),
estimated 86 and 34 to 39 μs against its 104 and 50 to 66; but unmeasured a
variant takes the first claim's place only where its estimate is lower by
more than the fitted error (`standing` in `src/Compiler/cover/choose.jl`,
cuTile's memory error 1.32 there), so the split stood. A count of blocks is
not a multiple of the multiprocessors; it decides the first claim, which
stands within the estimate's error on every device.

**A model written once.** Qwen3.5-4B's decode and prefill were run by Vallmo
(`~/dev/jool/Vallmo`): 1,883 lines of cuTile kernels written by hand
(`src/kernels`, speculative decoding's apart) under a model that calls them.
On trial is whether the model is array code and nothing else: one
`forward(weights, states, tokens, positions, length)` in Base's arrays, a
decode step its case of one token and a prefill its case of T, run eagerly
as it is, compiled by Tempest and traced by Reactant, from one file that
names none of them. What of Tempest stands trial with it is what such a file
asks: `compile` and the call it returns (`src/Compiler/runtime/compile.jl`,
`runtime.jl`), the tracer's families of spellings (`src/Compiler/program/`),
rolling (`program/roll.jl`), the recurrences' rides
(`src/Compiler/plan/recurrences.jl`), and the search and the estimates a
preparation decides by (`src/Compiler/cover/`). Challengers: Vallmo's
captured step and its eager prefill, stated most plainly at its commit
`16b2df6` (a model of 336 lines, an engine of 167, kernels of 1,307); the
same file under Reactant; the same file eager. Judged by tokens equal to
Vallmo's on its tiny checkpoint (`test/tiny.jl`) and on the 4B in BFloat16;
a captured decode step within 1.1 times Vallmo's at every length of the
cache (the decode entries below hold 39.3 to 43.6 ms against 39.7 to 44.9,
by a script no repository kept); a prefill against Vallmo's; and the lines
that remain against those removed.

Standing. The model with a batch is 213 lines and an engine of 147 (Vallmo's
branch `tempest`), where the kernels were 1,311 and the old model and loop
626. On the GB10 at c6b68b6, 13 November, on plans that measure nothing (the
estimate on a second device, below): the 4B decodes one sequence in 37.56
ms, measured 37.67, against Vallmo's kernels' 37.9; 4 and 16 sequences in
47.27 and 62.27; a chunk of 16 and of 64 tokens in 44.59 and 57.35. The same
file under Reactant 0.2.308, 12 November: 43.3 to 44.7, 48.8 to 49.5 and
72.6 to 73.3 ms at 1, 4 and 16 sequences, a chunk of 64 tokens in 70.7 to
76. Chunks and one token at a time part on a 3,500-token prompt at decode
token 10, two logits 0.02 to 0.21 apart at 22. What the file asked of
Tempest and what each answer measured is decided below, each entry named "A
model written once"; the long form, one paragraph of 377 lines, is this file
at 322c2d0. Its preparation's seconds are in Time to first execution, above.

Open, named:

- A prefill's extent is the prompt's length (Sizes are constants, above); a
  chunk padded to a fixed extent serves every length up to it.
- A plain loop over the compiled `forward!` stands 1.8% over the graph's
  replays, the walk of its 541 leaves and the token read on the host each
  step.
- The plan that measures did not prepare at 4 sequences under 64 GB.
- A value riding a recurrence's steps must lie along each of its lanes
  (`fits_steps`), a refusal the search needs and not what a ride is; and
  each ride offered plans its recurrence's step again from nothing, the
  LSTM's cold preparation 162 s where 82 for the same plan.
- A measured tie has no rule. The lower measurement winning was tried: the
  same step, 63 to 76 s of preparation where 44 to 47.
- Options grow from a window of 5% of the best, and six cold preparations of
  the GPT step part where an option's time falls either side of it: two of
  the six never timed the tile that beats cuBLAS's 570 μs by 12% in each
  layer's second projection.
- The LSTM's step runs in two modes, near 30.3 and near 31.0 ms, whatever
  the plan, and its cold preparation in two, 136 to 141 s and 162 to 164, by
  one measured candidate; neither explained.
- Timing a kernel while others compile reads 1.4 to 5.3% slow on the GB10,
  whose clock falls with the load on a power budget the processor shares, so
  builds and timings stay apart there.
- What compiles slowly, each alone: tileiras's seconds grow with a sweep's
  count known as it compiles, 0.4 s at 24 steps and 5.8 at 6,288, where a
  count read as it runs takes 0.4 and runs 19% slower unaligned; short
  sweeps of large tiles it unrolls whole, 52,000 lines and 13 s, which then
  run 2 to 14 times the winner's time; and no level under the highest both
  compiles faster and ranks kernels alike
  (`challengers/slow-compiles-2026-11-12`).
- The search behind a first result (`search = :after`) is not what is done
  unless asked, since calls then vary and the plan changes at a call nobody
  chose.

**Block-scaled quantized products.** A weight in MXFP8, MXFP4 or NVFP4 is
narrow elements with a scale to each block of 32 or 16 along the axis a
product sums, its value `T(e[i]) * T(s[fld1(i, k)])` (Microscaling's
`BlockScaledArray`, over Microfloats' types and BitPacking's layouts, in
`~/dev/jool`). Nothing in Tempest names any of it, and on trial is whether
anything need: the meaning stays array code in those packages and Tempest's
part is general. What stands trial: an array argument is one input whatever
wraps it (`is_input`, `src/Compiler/program/tracing.jl`), so a
`BlockScaledArray` or a packed `NarrowArray` is made dense on the host at each
call and the program never reads its scales; a traced number converts to
thirteen types (`tracing.jl`), so narrowing to a microfloat is an opaque map
inside a broadcast and overflows the stack outside one; no cast of bits
exists; an index that divides by a constant is not split into an axis of
blocks, so no library's template, whose addresses are affine
(`src/Compiler/cover/library.jl`), matches a block's scale; and the element
types cuTile and cuBLAS take (`TILE_TYPES`, `ext/cuTileExt/cuTileExt.jl`;
`FACTOR_TYPES`, `ext/cuBLASExt.jl`) hold no narrow type, so such a kernel runs
on the floor. Challengers: Vallmo's product that dequantizes in registers
(`src/kernels/gemv.jl`); cuBLASLt's block-scaled products over the 128×4
layout of scales; XLA's scaled dot as Reactant reaches it by a named operation
(the fork in `~/dev/jool/Reactant`, branch `microscaling`: three formats run
right, found by hand, and a quantized weight against BFloat16 activations
never reaches it); MLIR's `arith.scaling_extf`, block scaling as a conversion
broadcast, the nearest to Tempest's way. Judged by a program in the packages'
own types, taken as an argument, planning one kernel a product with its bytes
left packed; that kernel within 1.1 times Vallmo's on the GB10; and no name
for the product in Tempest. Recorded 10 November, on the CPU target at toy
sizes (`~/dev/jool/challengers/microscaling-2026-11-10`): written with
elements and scales as two arrays (a reshape to blocks, `repeat`,
`Float32.(w)` of a Microfloats type, Microscaling's `copy`), MXFP4, MXFP8 and
NVFP4's two levels each plan one kernel that reads the scale at `k ÷ 32` and
agree with Float64; a table indexed by code agrees, its index stored first;
`getindex.(Ref(s), k .÷ 32 .+ 1, m)`, which failed planning with a
`BoundsError` (`atom_range`), is a gather by the linear index its elements
name; and one fault stands, not yet a test: the stack overflow.

**Whole programs against their challengers.** The corpus (`test/corpus`): a
neural ODE's training step, an LSTM's, a GPT's, and a heat equation's
gradient, each written as a user writes it and run against its challengers
by one command (`run.jl`), cold and warm, timed as a captured graph and
checked against the step run in Float64, one row of a record per run
(`summarize.jl` prints the table). Judged by two gates: a step past 1.1
times its best challenger's, or a cold preparation past 60 s, opens a trial.
On the GB10, 8 November, TF32 where there are products, SM clocks 2400 to
2550 MHz as read: the neural ODE at batch 128, 6.6 to 7.3 ms a step over
four runs and 45 to 48 s cold, against Reactant's 9.9 to 11.0 ms and torch
`reduce-overhead`'s 11.2 (`max-autotune`, compiled from nothing, fails
capturing its graph, an internal cuBLAS error, twice). The LSTM at batch 64,
5.73 ms and 71 s cold, against cuDNN's 2.00 and the cell compiled by torch
3.40; at 1024, 32.8 ms and 92 s, against 24.6 and 20.7 (torch takes no
optimizer step). test/bench/gpt.jl's step, 1.19 ms and 70 s cold, against
the same model under `torch.compile` captured as a graph, 1.31 ms; at GPT-2
124M's geometry, batch 4, 878 ms and 224 s cold, against 264 ms, and since
the GPT-2 step's entry 190.7 ms and 188 s cold, against 264.6, then 189.9 ms
and 186 s, against 264.1; torch's 264 is its step with a foreach Adam and
gradients zeroed and added into, and with Adam fused and the gradients
written its compiled step's kernels sum to 215 ms (63e59ec on the branch
`corpus-bf16`, not landed). The heat
equation on a 256×256 grid, its steps `accumulate`d so that they roll: 1.89
s at 100 steps and 18.9 s at 1000, against 0.34 and 3.6 ms for a kernel a
step in CUDA.jl, both recurrences of the gradient on the floor; written as a
plain loop it unrolls, 200 kernels and 0.66 ms at 100 steps. Taken: a
recurrence whose step reads its state shifted runs a step at a time (where
cuTile's one kernel, on a grid of up to 2048 positions, had read the state
before writing it, 6% off), and a plain loop whose step selects from the
step before rolls; the heat gradient, a cuTile kernel a step forward and two
back, 1.27 ms at 100 steps and 13.1 ms at 1000 against the hand loop's 0.333
and 3.61 at 2411 MHz, 3.8 and 3.6 times, the forward alone 0.63 ms at 100,
its kernels 2.4 to 3.7 μs each against the hand loop's 1.7. Taken since: the
backward's step recomputes the maps its stencil reads at each neighbour, one
kernel a step; a step's map measures the floor beside its claim, which beats
cuTile's gather at each neighbour; and a state nothing outside its
recurrence reads is not copied after the steps: 0.563 ms at 100 steps and
5.53 at 1000 against the hand loop's 0.344 and 3.67 at 2405 MHz, 1.6 and 1.5
times, what is left each step's state written to a slice of its own, the
hand loop so written 0.494 ms. Agreement with
Float64 is 3e-4 to 1e-3 where the products are TF32, and 2e-6 for the heat
equation in Float32; the GPT's 8e-2 is a weight Adam's first step moves by
its rate times the sign of a gradient near zero, and at GPT-2's geometry,
whose Float64 gradient the interpreter holds past the host's memory, one
layer at batch 1 stands for it, 6e-2 so and its loss to 1e-6.

**The GPT-2 step.** The corpus's GPT at GPT-2 124M's geometry (12 layers,
768 wide, 12 heads of 64, FFN 3072, T 1024, vocabulary 50257, batch 4, TF32,
Adam in place) took 878 ms against `torch.compile`'s 264, where the small
shape is at parity. What stands trial: the plan of each part of the step,
profiled by kernel (`TEMPEST_CORPUS_PROFILE`, each kernel timed alone),
against its roofline, the larger of the bytes its kernels read once and
write at 230 GB/s and its flops at cuBLAS's 43 TFLOP/s. The challenger is
the same model under `torch.compile`, captured as a graph. Judged by the
corpus's gate, the step within 1.1 times the challenger's, checked by one
layer at batch 1 with the full vocabulary and length against Float64.

Standing, 10 November, SM clocks 2463 to 2483 MHz: 189.9 ms a step, 490
kernels, against `torch.compile`'s 264.1 captured as a graph, 265.1 without
and 356.5 eager, 0.72 of its time; cold preparation 186 s, warm 69; the loss
to 1.5e-6 of Float64's and the worst output 6.0e-2, a weight Adam's first
step moves by its rate times the sign of a gradient near zero. Torch's 264
is its step with a foreach Adam and gradients zeroed and added into; with
Adam fused and the gradients written its compiled step's kernels sum to 215
ms (63e59ec on the branch `corpus-bf16`, not landed), so the gate is to be
read against that once it is run as a step. By part, the kernels timed
alone, in ms and as a fraction of the roofline: the FFN's products and
SwiGLU backward 49.4, 0.66; the head's three products 28.0, 0.79; the FFN's
products forward 20.8, 0.78; Adam's 111 kernels 19.2, 1.00; RMSNorm, rotary
positions and the embedding's scatter 15.4, 1.0 to 1.7; the QKV and output
products backward 14.4, 0.89, and forward 6.2, 1.03; attention backward
13.6, 0.37 fused, and forward 3.7, 0.81; the head's softmax, cross-entropy
and its gradient 9.5, 0.75; summed 180.4. How it came from 878 is decided
below, each entry named "The GPT-2 step"; the long form, with its tables, is
this file at acc8b2d.

Open, named:

- The attention backward is a third of its fused roofline, 13.6 ms against
  5.1, under every tile, depth, occupancy and worker count the generator
  offers.
- The head's three products take 28.0 ms against 21.1 for the same products
  with the logits' leading dimension padded from 50257 to 50304, measured on
  cuBLAS alone (10.0, 9.7 and 8.3 ms against 8.1, 6.6 and 6.4): a column of
  50257 Float32 is no multiple of 16 bytes, which cuBLAS's aligned kernels
  ask of a leading dimension, and Tempest stores every value densely
  (`src/Compiler/IR/layout.jl`), so a value stored with a padded leading
  dimension is a layout it does not have.
- The head's softmax is 9.5 ms against 7.2 for one read and one write.
- With the FFN's and the projections', 119 ms of the 180 the kernels sum to
  are products cuBLAS or the generator's product kernels run at 0.66 to 0.9
  of their roofline.
- A product that recomputes a fold from a stored array in its steps runs
  hundreds of times its flops' time: the value gradient's product reading
  the probabilities through the log-sum-exp over keys recomputed from stored
  scores, 1024 keys by 1024 queries over a layer's 48 heads and batches,
  takes 471 ms under its first claim (tile 64×128 by 32) and 185 under its
  best, against 7 for reading the scores once per block of keys; loaded as
  stored and summed along its first axis by hand, 419, so the load's order
  is not the cause. The cover measured it in a layer's step (12.8 ms against
  1.5 estimated) and refused it. A fold over the keys reading the
  probabilities so runs at the memory's rate, 1.65 to 1.90 ms.
- Cold preparation is 186 s, past the gate of a minute (Time to first
  execution, above).

**The laws are hand-written matchers.** Every algorithm Tempest knows as a
rewrite lives in `src/Compiler/plan/rewrites.jl` (758 lines) as a function
that walks the index graph and tests its shape by hand: the exchanged sums
(`exchanged_sums`, `matched_axes`, `paired_axes`, `aligned`), the relative
folds (`relative_sums`, `applications`, `dependent`, `admissible`), the
statistics kept beside them (`kept_statistics`) and the folds that observe a
function of others (`compose_observes`). The file's header says laws are
data; the two that are (`Exponential`, `Square`) are the φ of one mechanism,
and everything that decides where the mechanism applies is code. The cost
showed in one day of the corpus and the checker: `dependent` took a
one-operand negation for a difference and crashed; `matched_axes` saw no
axis read through a reshape, so FA2's identity never fired on a GPT and its
attention backward cost 648 of 878 ms; and the same shape of code elsewhere
had the same holes, the stepped run refusing a wrapped index
(`src/Compiler/runtime/stepped.jl`) and cuTile's recurrence claiming a state
read at a neighbour's position. Each was closed by widening one condition,
and nothing says which conditions a law has, so the checker draws programs
over the whole algebra and finds a law's hole only by chance, and the plan
verifier cannot ask whether an application preserved the program. What
stands trial: the laws' matching and preconditions as code, in the
functions named. The challenger: a pattern layer, where a law is a pattern
over definitions and operands with variables, its preconditions as data
beside it (which operands are reads of which values, which axes a sum
reduces, which element types are exact), its rewrite a function of the
match, and one matcher applies every law. Read in tinygrad's `UPat` and
`PatternMatcher` (`tinygrad/uop/ops.py` in the local clone), where every
pass from the tensor graph to the kernel is a list of patterns over one
node type, and in Exo's scheduling rewrites, each checked for equivalence as
it is applied; the strategy review's search report weighs both and the
e-graph systems that take the same shape to its end. Judged on three
counts. First, the four laws written as patterns match what they match
today: every test in `test/plan/rewrites.jl` and every plan of the
rewritten-sums fixtures unchanged in structure, and the corpus's GPT and
attention steps within noise. Second, each law is checked alone: the checker
draws programs that meet its pattern and fails the law, not the program,
when the rewritten graph disagrees with the program run in Float64, and each
application is checked where it is made, the rewritten value against the
value it replaces on the program's own inputs, which is the equivalence
check the verifier lacks. Third, the layer costs no lines: `rewrites.jl`
with the matcher is no longer than it is now, and today's four holes read
as preconditions in the laws' own data. The trial closes against the
challenger if a law cannot be written as a pattern without a general
predicate over the whole graph, that law named; it closes for the code if
the patterns match less, or match the same at more lines.

Run, 9 November, on the branch `laws-as-patterns` (five commits from 5bf6e64,
not merged, the device's suite not run); the verdict is not written. The
first count holds: the exchanged sums, the relative folds and the statistics
kept beside them are rules, 196 fixture programs rewrite to the same graphs,
notes and `explain` text, and test/plan/rewrites.jl passes unchanged. The
second holds: each application is checked where it is made, 67 on the CPU
suite and none failing, and a checker draws 200 programs a law, none
failing, a mutant of the variance's law failing 12 by name. The third
fails: `rewrites.jl` is 837 lines against 758, the rewrite of the small GPT
0.30 s against 0.18, and `compose_observes` is no pattern, its condition
that nothing else that runs reads the fold or the values between a
predicate over the whole graph; matching axes under renaming stays code.

**A second device: the RTX 6000 Ada faults where tileiras reads a tile
transposed four deep.** On an RTX 6000 Ada (sm_89, 142 multiprocessors, 96
MiB of L2, discrete memory; driver 580.178.04 with CUDA_Driver_jll's
forward-compatible 13.3, runtime 13.4, tileiras 13.4.92 from CUDA_Tile_jll
13.4.1, Tile IR bytecode 13.4, cuTile.jl at tree 491f899), main's suite
meets `CUDA_ERROR_MISALIGNED_ADDRESS` in two tests:
test/runtime/storage.jl's training step on CUDA, in a product of 16×32
summing 4 whose left factor is read transposed, and test/cuda/cover.jl's
products grouped with a product by a constant, in its streamed kernel. The
error is sticky: what runs after it on the worker fails too, 16 errors from
the two. The storage test's fault is cuTile's alone. A Float32 tile loaded
(4, 16), permuted to (16, 4), and its product with a (4, 32) tile
accumulated by `muladd`, in cuTile.jl without Tempest, faults; with 2, 8 or
16 along the sum, or the left tile loaded (16, 4) as it lies, it agrees. The
Tile IR is the same at 4 and 8 but for its shapes. The PTX tileiras emits
for sm_89 at 4 reads the transposed tile with `ld.global.v2.b32` at
`[%rd2+4]` and `[%rd2+12]`, where %rd2 is a multiple of 32 bytes past a
128-byte-aligned base: four overlapping 8-byte loads, two of them at
addresses 4 past a multiple of 8, where four predicated loads of one element
each are meant. The grouped kernel also permutes the tiles it loads; its PTX
is not yet read. Both tests plan alike on the Ada's rates and the GB10's,
fault on the Ada under either, and run clean on the GB10 (sm_121) under the
Ada's rates, as does the cuTile.jl form: it is the device's code generation,
not a plan. Nothing in Tempest works around it. On tileiras 13.5.37, 13
November, the fault is still met, the suite's 21 errors (the entry below). The scripts, the PTX and
Tile IR at 4 and 8, and the outputs are in ~/dev/jool/challengers/sm89/:
`cutile-only.jl` the minimal form, `cutile-ptx.jl` its Tile IR and PTX,
`probe.jl` Tempest's smallest program that meets it, `(w, d) ->
(permutedims(w) * d,)` with w 4×16 and d 4×32 on the generator alone,
`misaligned.jl` the two tests' programs launch by launch. Closes when a
tileiras's PTX for the minimal form has no misaligned load and the two tests
pass on the Ada; whether to report it upstream is open.

**The estimate on a second device: what the GB10 taught it does not all
hold on the RTX 6000 Ada.** Every law and rate of the estimate was found on
two GB10s. On the Ada (sm_89, 142 multiprocessors, discrete memory;
tileiras 13.5.37), main at 84ac6bb and 948a095: the suite fails no
assertion and asserts no GB10 plan (its 21 errors are the misaligned load
of the entry above, still present), a decider with no shipped rates never
reads the GB10's and fits its own on first need (47 s over the corpus's four
programs), and the 4B's tokens agree with the reference as far as on the
GB10. What stands trial is `src/Compiler/cover/cost.jl` and `calibrate.jl`
and the tiles `ext/cuTileExt` claims; the challenger is the plan the same
code makes measuring close calls on the same device. Unmeasured against
measured steps on the Ada, one sitting each: heat 0.329 against 0.313 ms,
the neural ODE 7.19 against 6.44, the LSTM 3.30 against 3.25, the GPT 0.739
against 0.701, and the 4B's decode at one sequence 18.90 against 13.38, no
faster than at sixteen (18.63), 5.5 ms of it three families of
matrix-vector projections kept at their first tile (gate and up 128×32
where 64×64, 2.6 ms; the 8192-wide 128×32 where 128×64, 1.4; the head, 1.4),
whose estimates along the steps are flat (50 and 49 μs for tiles that take
104 and 59). Re-measured there with the scripts that found them: blocks
adding up to the bandwidth, the 32-byte sector, division's slow path on
zeros and subnormals, and the memory's bandwidth hold; a constant time per
step does not (a step's time grows with its bytes and with fewer blocks), a
step's functions' prices do not add (a silu chain estimated at 664 μs takes
168), timing beside compiling kernels costs nothing (the GB10's 1.4 to 5.3%
is its shared power budget), the unlanded run shares do not carry from
their reference to kernels, and a BF16 tile spills from 16 to 32 KB where
the GB10 holds 48. On a grid of 232 tiles a device, each timed alone
(16 to 256 kept rows by steps of 16 to 1024, the 4B's six projections and
two Float32 controls), main's estimate orders 53% of the pairs more than
1.25 times apart wrongly on the GB10 and 55% on the Ada; the best tiles are
the same on both, 16 to 32 kept rows stepping 256 or more, the first claims
13 to 18% from them on the GB10 and about twice on the Ada, the variants
offered 1 to 4% and 3 to 25%. A form fitted to each device apart orders
all but 3% and 6 to 8%: each run a tile's row brings in reaching one sector
more than its bytes (fixed; fitted it comes to 23 to 49 bytes and orders no
better), a step taking its latency and its block's bytes at one block's
rate, blocks past those resident taking further waves, and a tile past what
a block holds slower a step; a time per row per step adds nothing beside
the sector. Fits are now kept only where they lie in what the rate can be
(7223ae0): the Ada's cuTile Float32 recompute fitted negative in every
calibration, a reference of 5.8 μs being six ticks of that device's 1.024
μs event clock. Two corrections are made and held, each right on the Ada
and a loss on the GB10 until the form stands: the libraries' memory fitted
rather than taken at twice the bandwidth (cuBLAS at 2 to 16 columns over 47
MB estimated at 64 μs where 25, taking 56 to 60; on the GB10 the 64-token
chunk then takes 83.8 ms where 58.2, 119 products leaving cuBLAS for
kernels of the generator's estimated at 29.3 ms together and taking 108.5,
an optimism cuBLAS's own had hidden), and the floor counting a value its
terms load once (its bandwidth fitted at 430 GB/s on a memory of 273 and
1231 on one of 960). A sweep in steps is now offered its tiles in two stages, 16 or 32 rows
stepping 256, then the best rows' other steps from 64 to 1024, none holding
more than 64 KB of a step (4b07bc5): six tiles that reach each projection's
best within 1.4% on both tables. Measuring close calls, the 4B then decodes
one sequence in 37.3 to 37.4 ms on the GB10 where 39.2 to 39.3 (Vallmo's
hand-written kernels 37.9) and in 11.3 on the Ada where 12.7, timing 211
claims where 108 to 127 and 161 to 165 where 112; unmeasured plans are as
they were, which claim stands first being unchanged, though with the first
claim pinned to 16 rows stepping 256 the unmeasured step moves by what the
tiles timed alone say, 42.5 to 40.3 ms on the GB10 and 18.2 to 12.9 on the
Ada. A sweep in steps is now priced by the form (07902ab): each run a sector
more than its bytes, a step its block's loads at one block's rate, a wave
of blocks at a time, the step's latency, the block's rate and the error
the form leaves fitted over every tile offered on two matrix-vector
products, and unmeasured a claim gives way to a variant only past that
error. The GB10's sweeps fit to no latency at the bandwidth within 1.18,
the Ada's blocks to 1.0e10 bytes a second within 1.35. Asked of the built
kernels, a multiprocessor holds one or two stepped blocks on either device,
not the twelve its threads would allow. Unmeasured, the 4B decodes one
sequence in 37.56 ms on the GB10 where 42.44 (measured 37.67) and in 11.59
on the Ada where 18.30 (measured 11.24); at 4 and 16 sequences 47.27 and
62.27 where 47.26 and 62.33, and 16.18 and 17.01 where 16.23 and 17.02; a
16- and a 64-token chunk in 44.59 and 57.35 where 45.50 and 58.32, and
12.43 and 17.55 where 13.88 and 18.99; the corpus's plans are as they were
on both. The form orders all but 0.5% of the GB10's tile pairs and 9.4% of
the Ada's, two of the Ada's families standing at 1.11 and 1.72 of their
best, where a launch keeps fewer blocks than multiprocessors busy. What is
not yet in: main's prices cancel one another on the GB10, and each made
honest alone moves a choice the wrong way. A step of a fold recomputed
apart takes 60 to 70 ns there and is priced at 0.79 μs, which kept the
generator's product, estimated at 348.8 μs and taking 510 to 515 (523 with
its runs' sectors counted), from displacing cuBLAS's call at 349 taking
405; a product's blocks read again what other blocks brought in, and the
block's rate holds only for what comes from memory (a BFloat16 2048³
product on the Ada 152 μs so counted, 284 otherwise, taking 149, one block
resident); a launch of 6 blocks priced on its share of the device, eight
times its bytes' time, stood in for work recomputed inside it that nothing
prices (an attention's scores recomputed in its product estimated at 12.8
μs and taking 155). These, with the two held corrections, land together.
Built together on branch `stage-b` (14 Nov, GB10 only, not landed, parked):
a launch states its work as a tree of sweeps, each its steps, its loads and
what it recomputes inside (`Sweep`, `StepLoad`; every plan and estimate as
before, 75fcb58), and one law prices the tree (e0bd687): a block's chain,
each step its latency and a time per element it loads, a product's
multiply-adds at the line's rate over the device's blocks, the sweeps
inside by the same law, joined with the bytes at the bandwidth as the root
of the sum of squares. Fitted on 660 kernels timed alone on the GB10 (90 ns
a step, 84 ps an element) it prices them within 1.25 where main's estimate
2.50, sweeps of 1 to 8 blocks within 1.38 where 5.17; one block is flat to
about 8 blocks and reaches 9 to 34 GB/s, not the bandwidth; refitted to the
Ada's saved sweeps the time per element orders them within 1.32 where
bytes at a block's rate 1.44. The refold's price, the swept and inner
regimes and their references go, the rates file 82 lines where 300.
Unmeasured the 4B decodes in 37.5, 42.7 and 60.6 ms at 1, 4 and 16
sequences where main 37.6, 47.3 and 62.2, and chunks of 16 and 64 tokens
in 43.9 and 55.9 where 44.6 and 57.4; the corpus does not hold: with the
floor stating its sweep (884fd55), a launch's latency fitted among launches
of itself (cuTile 0.99 μs, the floor 0.74, where 1.75 and 2.49, one tick of
a cold launch) and loads priced warm where the bytes between writer and
reader fit the cache (f84d338), heat steps in 0.582 ms where 0.561, the GPT
in 1.174 where 1.154, the neural ODE in 8.44 where 7.72 and the LSTM in
8.28 where 5.10. Three causes stand reduced: a function's stepped price is
the device's, measured in the generator's kernels, and over-prices the
floor's (a 256×64 map of three inputs estimated at 1.75 μs taking 0.97 in
a loop, the generator's 1.57 taking 1.49); a launch's written bytes are
priced warm by its loads' share (four 256×256 products at batch 100 writing
105 MB, the generator's kernel estimated at 295 μs and taking 2722, cuBLAS
509 and 669); and that kernel is under-priced five times on main too (511),
cause unfound. Also measured: looped, a step's data in the cache, an
element costs 1 to 7 ps where 84 cold, and the floor's map launches in 1.04
to 1.08 μs where the generator's 1.2 to 1.7; a product's step slows 4 to 5
times past 64 KB loaded on the TF32 and BFloat16 paths, as a sweep's does,
though `held_bytes` exempts products; measured mode, timing each claim from
a cleared cache, now differs from a law that prices warm loads warm.
Nothing of this is re-measured on the Ada. Tables, scripts and logs:
~/dev/jool/challengers/overfit-2026-11-13/ (`m2/` the outcomes, `form/` the
grid and fits), devnum-2026-11-13/ and stageb-2026-11-14/ (`tables/` the
timings and offline fits, `box*/` the gates and reductions).

Open, named by the audit of measured constants (21 November,
`~/dev/jool/challengers/comment-cleanup-2026-11-21/AUDIT.md`):

- Whether two estimates are a close call is `ESTIMATE_ERROR`, 1.5
  (`close_call` in `src/Compiler/cover/choose.jl`, which `refuted` asks),
  while the error calibration fits for each package is read only to grow
  variants (`estimate_error`). What is estimated outside 1.5 of the best is
  never timed, and the 4B and the LSTM have been misestimated by more.
- `NOISE`, 5%, the margin of every measured decision, is a constant no
  device re-derives, though calibration repeats its timings; `OVERLAP`,
  5%, is XLA's and never fitted.
- The estimate has no occupancy and no worker warps (`Work`), so variants
  that differ only in them estimate as their parent and win only measured.
- Every fitted rate passes through the timing protocol's constants
  (`CROSSING_HOLDS`, the counts of samples, the buffer of twice the cache
  that clears it, in `ext/CUDAExt.jl`), which no device re-derives.

Closes when, on each device judged
alone, the 4B's and the corpus's unmeasured steps are within 5% of their
measured ones (the 4B at one sequence is, on both), with products, refolds,
work recomputed in a launch and the two held corrections priced by the one
form and the refold's borrowed price gone.

Not on the docket: the kernel-author question, how a kernel no implementation
claims is written by hand in a package. Pallas (a kernel in the same language
on explicit refs, transparent to tracing, with its own derivative) and Exo
(plain code scheduled by named, checked transformations) are the two designs
to read when it reopens, which is when such a kernel is first wanted.

## Decided

**A neural ODE's training step: a hundred RK4 steps of a small MLP, the
loop unrolled at trace: rolled, the challengers' program prepares in
37 to 39 s where 193 and steps in 6.3 ms where 10.9, adopted.** The vector field du/dt = dec(tanh(enc(u))), 32
dimensions through 256 hidden, batch 128, integrated over [0, 1] by 100
fixed RK4 steps written as a plain `for` loop; a mean squared error on the
final state; RAdam at 1e-3. The forward is 400 evaluations of the field,
each two products of 32 by 256 at batch 128, in a chain where every stage
reads the last: kernels too small to fill the device, so the step is
launches and latency, and the trace is 400 times one field's. What stands
trial: the trace and planning of a long unrolled program
(`src/Compiler/program/`, `src/Compiler/plan/planner.jl`), the store or
recompute partition across 400 stage states (`partition.jl`), and the
cover's kernels for products this small (`src/Compiler/cover/`). The
chain group for small batched products, probed and not built, is the
nearest answer Tempest has. Challengers, from PathMNISTReactant.jl at
7684532 (`benchmarks/julia/bench_node.jl`, `benchmarks/pytorch/bench_node.py`,
`benchmarks/results/*_node.jsonl`), on an RTX A6000 in TF32: Reactant
0.2.290 through ReactantNitro, the same plain loop unrolled at trace into one
XLA program, 10.8 ms a step and 99 s to the first; torch.compile
`reduce-overhead` 16.1 ms and 6.4 s, `max-autotune` 21.2 ms and 505 s; eager
PyTorch 127 ms and 0.4 s. Judged on the GB10, with both challengers run
there by their own scripts, by the step's time and the seconds to the first
step, cold and warm, with the losses agreeing with the same code run
eagerly.

The baseline (`test/bench/node.jl`, TF32, 4 November), by RK4 steps: at 1,
36 kernels, prepared in 17.4 s, 0.103 ms a step; at 10, 361 kernels, 69.0
s, 0.995 ms; at 30, the preparation had not finished after ten minutes, at
4.6 GB resident. Losses agree with the interpreter's to 4e-6 and the first
moments to 3e-4 relative at both. A step is about 36 kernels and 0.1 ms
per RK4 step, launches of a few microseconds each; the preparation grows
faster than the program, and the 100 steps of the challengers' program do
not prepare. Planning alone, its kernels cached: 18.4 s at 10 steps (1301
values), 99.2 s at 20 (2511), near the 2.5th power of the program; its
time is the planner's grouping (`group_values`, `try_add!`) and the
trials it prices (`trial`, `src/Compiler/cover/cover.jl`). At 20 the
preparation also compiled kernels for 180 s that the 10 steps' cache did
not hold: the step 1/K is a constant of every kernel, so each K is a
program of its own, while within one the steps share theirs (253 kernels
from 33 keys at 7). Counted, planning
alone at 1, 5, 10 and 20 steps (210, 696, 1301, 2511 values): the cover
plans the whole graph once per trial, 40, 104, 159 and 269 times, linear in
the program; each plan calls `try_add!` 202, 2466, 8625 and 31974 times,
quadratic in it, 3.4% of them adding at 20; and each call costs more as
the program grows, 0.22 ms at 10 and 0.42 ms at 20. The plans' summed
time, across threads, is 297 s at 10 and 3645 s at 20, near the fourth
power; the threads hide part of it in the wall time.

Taken since, 5 November: planning alone 2.1 s at 10 steps, 4.6 s at 20 and
11.6 s at 40, against 18.4 and 99.2 s. A group's loads are found once per
plan and its dependencies from the latest value pending (`plan/context.jl`); the
cover's trials are classed by the groups they change and planned side by
side (`cover.jl`); and a gradient summed over a value's uses accumulates
beside each product that adds to it, cuBLAS adding the product to the sum in
one call, the sum taking its slot in place (`storage.jl`,
`ext/cuBLASExt.jl`). At 100 steps, the challengers' program: 3602 kernels,
prepared in 193 s cold and 184 s warm, of which planning is 148 s; 10.9 ms a
step, against Reactant's 10.8 on the A6000. Open then: planning still grew
faster than the program, by the greedy loop's taken trials, 15 at 100 steps,
whose dependencies walk every kernel fixed, 0.22 s each at the first and
0.68 s at the last, and by their pricing; and the challengers were not yet
run on the GB10.

Closed by the rolled loop (Loops are unrolled, below): the same plain
loop rolls from the tape, and the 100 steps are 24 kernels where 3602. On
the GB10, by the corpus's runner, each scenario in a new process, at
fbbd619 on tileiras 13.5.37, 12 November
(`~/dev/jool/challengers/scoreboard-2026-11-11/table-fbbd619-fresh.txt`):
prepared cold in 36.9 to 38.8 s measuring close calls and in 21.3 to 21.5 s
measuring nothing, warm in 14.4 to 16.4 s; 6.21 to 6.45 ms a step measured
and 7.78 to 7.83 unmeasured, agreeing with the step in Float64 to 3.4e-4;
against Reactant's 9.9 to 11.0 ms and torch `reduce-overhead`'s 11.2, run
there by their own scripts on 8 November (the corpus's entry). How planning
grows for a program that stays unrolled is the trial of how preparation
grows with the program, where 32 unrolled RK4 steps prepare in 7.16 s.

**First execution: the workloads cover the CUDA planning path and a group's
candidates build at once, adopted.** The baseline, each in a new process,
wall seconds: `test/bench/prepare.jl`'s programs cold 98 and warm 34, the
GPT step cold 126 and warm 44, its preparation 120 and 37. Warm was 99%
Julia compilation, the workloads covering only the CPU target and the launch
path compiling a specialization per kernel; cold added a kernel compiled per
second, serialized, three quarters of them candidates the search times and
discards. Taken: a preparation that builds nothing, so the workloads cover
the CUDA planning path, no specialization per kernel, every proposal's trial
planned in parallel and a grouped five-axis attention in the workloads, the
GPT step's preparation warm 19.6 s and cold 85.6; every group's measured
candidates built at once before any decision (`prebuild!`), cold 85.6 to
71.6; every function a plan applies priced together, the references built
side by side (`fit_applied_all!`, `price_all!`), one precision's calibration
24.6 s against about a minute, cold 71.6 to 63.0; the staged search of a
product's tiles (decided below), 63.0 to 55.1. Standing then: the GPT step's
preparation warm 37 to 20 s and cold 120 to 55, prepare.jl's programs warm
27 to 13 and cold 92 to 63.

**First execution: worker processes for compilation, not adopted.** The
challenger was tinygrad's BEAM pool. Its premise was wrong: a process
compiles kernels in parallel on its threads already, 16 distinct GPT kernels
666 ms each in sequence and 92 on threads. A pool of eight warmed workers
lost on every measurement: the calibrated GPT step with cold kernels 69.3 s
against 60.8, 236 ms a kernel through the pool against 92, a worker's first
kernel 6 to 9 s.

**First execution: the search's order, three changes measured and left.**
Each on the cold GPT preparation, every compile burst and timing wrapped.
The kernels of the groups the search never touches, compiled last, are 27 in
a 2.5 s burst, compile throughput the bound, so an earlier burst would take
as long, and 7 of them run on buffers that alias. The candidates timed one
at a time are 140 launches in 1.2 s. The cover's trials searched together
ahead of pricing took the small bursts from about 10 s to 4, but fitted four
reference functions and measured ten candidates the sequential pricing never
reaches: 54.5, 54.3 and 53.9 s against 55.8, 56.3 and 54.5, recorded as
lost. Each group's claims and estimates found once rather than twice: no
change, 55.0, 54.7 and 55.3 against 55.4, 55.1 and 54.8. Later, the starting
plan's groups searched with the trials' and both sides of a comparison
before either is decided, with the rates shipped: the LSTM's searches of one
group 6 bursts and 12.1 s to 3 and 0.48, its cold preparation 77.0 s to 57.0
and its kernels 203 to 176; the GPT's 117.1 s to 101.5 and 346 to 341. Not
taken as built (Time to first execution, in Open).

**First execution: a second kernel package voids the first's compiled code,
the protocol called in the latest world, adopted.** The warm GPT
preparation's 20 s were 11.7 s of Julia compilation, 1214 instances, and 8.5
s of work, 3.6 of it the cover's loop. cuBLAS's CuArray constructor from a
Diagonal, reached from `upload`, invalidated 333 instances, and the
Implementation protocol's call sites, bound by inference to the one method a
package sees while it precompiles, some 60 more. The protocol called in the
latest world and the upload filled rather than constructed: the GPT step
warm 20.2 to 19.6 s. The tracer's entry points unspecialized and a
selection's indices data rather than a type parameter: 19.6 to 18.1. A
workload for the cuBLAS products: 18.1 to 17.2; prepare.jl's programs 13.0
to 10.3 over the three. Left: cuTile's integer overlays void Tempest's
tracing code in Julia 1.13's log, and tracing again after cuTile loads costs
0.03 s.

**First execution: a term hashed by its fields, hashed once, adopted.**
Qwen3.5-4B's decoding step, 5038 nodes and 440 kernels, prepared warm in 52
to 59 s, 31.8 s of it work once Julia had compiled, and its trials waited 24
s on two of the 23, a projection recomputed where it is read: each lookup of
a term in `subterms` hashed its whole subtree. `Apply` and `Recomputed` keep
a hash computed once from their parts' (`src/Compiler/IR/terms.jl`): that
trial 23.0 to 3.6 s, the 4B step's preparation in a new process 52.4 and
58.7 to 33.8 and 42.9 s, 31.8 to 12.2 once compiled, the same kernels and
tokens; the GPT step's warm preparation 24.8 to 17.9 s.

**First execution: package images rejected as they load, their calls made on
concrete types, adopted.** Warm was Julia compiling Tempest's code, 33.5 of
the LSTM's 34.5 s, most of the instances in the package images already and
rejected as they loaded: Tempest's image is compiled without cuTile,
GPUArrays or SparseArrays, which add methods to `reduce`, `prod`, `minimum`,
`count`, `vcat` and `Base.setindex`, and an instance whose inference called
one of them on a type it could not narrow failed its edges at load, with
every instance that called it. Of 4908 rejected, 1454 were Tempest's and its
extensions'. Those calls on concrete types, a selection's indices asserted,
concatenation by `push!` and `append!`: 1454 to 606, the warm preparation by
the corpus 31.1 to 23.1 s (LSTM) and 42.3 to 33.1 (GPT). Still rejected:
roots in Base, `convert(::Type{Int32}, ::Integer)` under cuTile's
`Int32(::Bool)` (193) and `unsafe_read!` under KernelAbstractions (293).
That is Julia's doing in 1.12 and 1.13, not 1.11: a method added to a method
table of one's own (`Base.Experimental.@overlay`) invalidates compiled code
that calls the function it overlays on an abstract type; with cuTile's
integer overlays removed, loading rejects 2465 rather than 3571, Tempest's
576 rather than 854. Measured and left: typing the call sites the log names
raised Tempest's rejected instances 885 to 996. The order of a user's
`using` lines decides which they get: 3571 rejected, 854 of them Tempest's,
with the kernel packages first, and 4225 and 117 with Tempest first, whose
code the kernel packages then invalidate.

**First execution: an implementation's far claims measured only once the
record refutes its best, adopted.** Of the kernels compiled for options, 125
of 141 (LSTM) and 205 of 244 (GPT) were not in the plan built. The LSTM's
are close calls, every one within 1.17 of the best estimate; the GPT's
included 14 claims of products split four ways, estimated 3.0 to 4.4 times
the best tile and measured 3 to 8 times, never fastest. An implementation's
own claims past the estimate's error of its best are measured once the
record refutes the best's estimate (`refuted`): the GPT's cold preparation
281 kernels to 219, its bursts 22.4 to 19.6 s. The calibration's lines and
memories built side by side (`fit!`, `fit_memory!`): 11.0 to 8.9 s (LSTM)
and 11.4 to 10.0 (GPT). The bursts overlap, 4.4 kernels at once for the LSTM
and 9.2 for the GPT, no lock serializing them; a burst lasts as long as its
slowest kernel, the LSTM's 4.5 to 4.8 s. By the corpus, with the package
images' change above, two runs each after: the neural ODE cold 53.4 s before
and 44.8 and 45.7 after, warm 31.6 and 22.0 and 24.2; heat cold 29.9 and
22.7 and 21.2, warm 22.0 and 15.3 and 14.6; the LSTM cold 71.6 and 57.7 and
62.6, warm 31.1 and 22.1 and 23.7; the GPT step cold 78.9 and 72.0 and 66.6,
warm 42.3 and 33.9 and 35.4; the steps within the noise.

**First execution: a system image, the floor, not offered.** PackageCompiler
2.4.5 on Julia 1.13.3, holding Tempest, its extensions, the CUDA packages
and the precompile statements of the GPT step's and the LSTM's sessions.
Warm, against the base in the same sitting: the GPT step 47.0 s to 15.9 and
20.2, the LSTM 34.1 to 4.7 and 5.6, and of programs it did not record the
neural ODE 34.5 and 31.4 to 9.3 and 13.0 and heat 20.2 and 16.6 to 8.3 and
9.0; `using` 2.7 to 3.5 s to 0.01. Not offered, nor a recipe: it takes 8.5
to 11 minutes and 30 GB of memory to build, a 1.14 GB library, again after
any change to any package in it, and does not load as built,
KernelAbstractions' OpenCL backend leaving three device intrinsics as
undefined symbols.

**First execution: recorded precompile statements, not adopted.** What a
warm session compiles splits by what reaches it without a device: of the GPT
step's 33.0 s of compilation 23.4 are reached without one and 9.6 are device
paths, of the LSTM's 22.9, 15.7 and 7.2. The statements recorded from the
two sessions, 3753, cover 8.4 s of the GPT's device paths and 19.1 of its
shapes, 6.5 and 12.7 of the LSTM's, for 54 CPU seconds more of precompiling;
those both programs compiled, 1180, cover 5.2 and 3.8, 4.1 and 3.6, for 15.
Not adopted, since a list stands in for an interface, and closures numbered
by their function are renamed as it changes. Precompiling 33 entry points by
construction gives the GPT step 0.8 s and the LSTM 0.6: the device paths
dispatch at run time below every entry point. The clean form, specified and
not built: every device operation of a prepared program through the Target
interface and a stand-in device under the CUDA target, host memory, launches
that do nothing, timings fixed, for a workload to run every path a session
runs, at most 6.8 s (GPT) and 4.9 (LSTM).

**First execution: the compiler compiles once whatever a program's shapes,
adopted.** Most of what a second program compiled after a first was Base's
generic methods on the shapes of the compiler's values, a node's inputs, a
definition's operands, an index's `Affine`s and the nested tuples of
structural keys, and the planner's methods for each function and fold.
Taken: a `Key` that hashes once and compares element by element, definitions
without type parameters, pricing by the rates table's own function objects,
walkers of nested arguments by their fields, `@nospecialize` with
`@nospecializeinfer` on what takes an index, a domain's extents or a
selection's indices, operations compared by identity, and collections of the
element types the code declares. Instances newly inferred by the second
program: the GPT after the LSTM 14,362 to 8,431, the LSTM after the GPT
8,488 to 6,250, the neural ODE after heat 8,619 to 5,883, heat after it
3,872 to 3,123; the GPT's first preparation without the device 26.1 and 23.9
s of compilation to 11.3. On the idle twin, the GPT step warm 40.4 and 41.3
s to 30.3 and 31.3, the LSTM 23.9 and 25.3 to 19.4 and 20.3, the steps the
same, and `explain` identical to main's on the four corpus programs and 300
fuzzer seeds. `test/specialization.jl` holds it, a second program of other
shapes compiling no instance of the compiler's methods again: 13 on main,
none now; it needs Julia 1.12. Held back on the branch prep-latency:
parallel structures where passes walk operands, 8,431 to 6,923 and the GPT
warm 28.6 and 26.6 s. Tried and reverted: the tracer's broadcast walkers
unspecialized, which made the user's inference less precise, 103 instances
under the user's call to 179.

**First execution: per-module compiler options, measured and left.** On the
compiler's modules and extensions, the warm LSTM, trace to prepared:
`@optlevel 1` 25.2 s, `@optlevel 0` 22.2, `@max_methods 1` 28.7, against
24.0 and 25.5 without, a module's options reaching only the methods it
defines where most of what is compiled is Base's. `infer=false` fails
precompilation, a fold's state type being inferred. `compile=min`, dry: the
GPT's first preparation 28.4 s against 31.1 and the LSTM's 13.5 against
15.4, the second preparation 10.2 against 9.7 and 0.69 against 0.52; not
taken, since no submodule can turn it off and the module kernels are
generated into is under the compiler's, so CPU-target kernels would run
interpreted.

**First execution: a warm preparation replays the decisions its cover
reached, adopted.** The challengers keep a search's results beside its
kernels (tinygrad) or a whole program's compilation (JAX, torch.compile). A
preparation keeps the proposals its cover took and each group's decision
under a key that writes out everything a decision reads, with the record's
and the rates file's entries the cover read
(`src/Compiler/cover/reached.jl`); a preparation of the same program whose
files still hold those values plans the taken proposals once and reads each
decision back, nothing priced, measured or compiled but the plan's own
kernels. The small GPT on the idle GB10, each in a new process: warm 38.4 s
to 15.5, 10.48 to 1.04 once Julia has compiled; cold 95.1 to 103.3, three
covers; the step and the plan the same, `explain` byte for byte. Decisions
are replayed only when settled, reached by a cover that wrote nothing to the
record and whose claims all built, so a preparation that measured covers
again on what it left, three times at most, 8.2 s and 2 kernels more cold,
the default; without it the fourth process is the first to replay. One
writer keeps and writes the same Float64 for the record and the rates file
(`keep!`), where the session's first timing, kept as a Float32's digits,
never compared equal in the next process. The LSTM never settled, eight
cuTile claims failing to build each time: they were one kernel's, a
candidate of a product taken with a sum riding the recurrence that computes
that product in its steps, storing nothing, which the verifier states
(invariant 3) and which threw once the corpus prepared verified. A ride is
now about what its steps compute for the sum (`Ride(value, within)`,
`fixes`), so the cover takes no such proposal with it: the LSTM's plan and
step as they were, its next process replaying in 15.3 s, and on 11 November
preparing in 53.2 s and replaying in 13.8. A cold plan differs from
another's by its measured close calls, the GPT 182, 178, 182 and 182 kernels
in four runs; what makes a plan the same in the next process is the replay.

**First execution: rates shipped for a device Tempest knows, adopted.** A
file per device in `src/Compiler/cover/rates`, stating the timing basis and
the device's reported memory bandwidth, cache and multiprocessors
(`shipped_rates`), read under the machine's own rates file and only where
name, identity and basis match; the GB10's is what `test/bench/rates.jl`
writes. Cold, by the corpus on the second GB10 in one sitting: the GPT step
90.8 s to 77.8 and 77.9, the LSTM 64.0 and 62.1 to 56.3 and 56.2, warm and
the steps the same. The second unit's two calibrations differ from the file
by no more than two calibrations of one unit do, products' rates 1 to 2% at
the median and latencies 3 to 7%. A file that misprices one package's
products a thousandfold makes the plan take the other and agree with the
interpreter (`test/cuda/cover.jl`). Whether a plan turns on the applied
lines, 190 of the file's 257, fitted at 1e-14 to 1e-11 s a position:
prepared measuring nothing on the shipped rates, on those with the 190 at
zero and on each of the second unit's calibrations, the GPT step and the
LSTM plan the same in every kernel and claim.

**First execution: the kernels' part of a cold preparation, measured; the
floor's kernels keyed as the tiles' are, adopted.** The GPT's cold
preparation compiled 346 kernels, 30 for calibration, 20 trials of whether
cuTile lowers a function and 296 for options, 36 of them in the plan built;
the LSTM's 203, 23, 16 and 164. `tileiras` is 74% (GPT) and 87% (LSTM) of a
cuTile kernel's compile. Left, the assembler's flags over the GPT's 336
kernels: 175.5 s of CPU at `-O3 --lineinfo`, cuTile's default, 172.8 without
line information, 170.6 at `-O2`, 168.4 at `-O1`, 140.2 at `-O0`; line
information makes the CUBINs 3.4 times larger, 70.4 MB against 20.6. Counted
and not built, kernels that take their extents as arguments: 217 of the
GPT's 336 distinct kernels differ in more than their extents, 105 of the
LSTM's 176. Left, a warm kernel's load, about 12 ms, the GPT's 55 loads 0.7
s. Taken: a floor kernel's key held a hash of all Tempest's sources, so any
edit compiled it again, about 0.35 s each under CUDA's compiler lock; it is
kept with what its compilation used of Tempest's code, and after an edit
that changes no code the neural ODE's warm preparation compiles none of its
12 where it compiled all. The floor of a cold preparation, its decisions
known and only its plan's kernels compiled, was counted then at about 2 s
past warm; the corpus's runner times it since: 16.0 to 16.1 s for the GPT
step against 13.9 to 15.1 warm, 15.6 to 16.1 for the LSTM against 13.4 to
14.7 (12 November).

**First execution: fewer candidates timed, and estimates scaled on the
record, measured and left.** The estimate against every claim the cold runs
timed: the generator's products 0.76 of their estimate at the median, 70%
within the close-call factor of 1.5; cuBLAS's 2.02 and 33%. Of the GPT's 98
decisions, 38 had one option, 27 were decided by estimate and 33 by 235
options timed, the time choosing other than the estimate in 14. Policies
replayed on the record: one orientation of each product, 132 timings fewer
and the decisions' time 12.9% more (GPT), 6.0% (LSTM); no options beyond a
tile's, 81 fewer and 3.9% more; the first stage's claims alone, 9.4% more
(LSTM). A record shipped as a prior by product shape: the nearest shape's
best tile within 2% of the measured best for 63% of groups, its best three
for 87%. The same claim timed in two runs, 415 claims: 1.086 at the median
and 1.266 at the 90th percentile, the pointwise kernels 1.30 and 1.68. A
scale per implementation and claim kind fitted on the GPT and the LSTM takes
the neural ODE's and heat's choices from 15.6% over the best to 12.0%;
fitted on those two it takes the GPT's and the LSTM's from 8.0% to 221%. The
error is a regime's, not an implementation's: the neural ODE's products on 2
to 4 blocks are estimated at 22 μs and run in 4, the LSTM's batched products
alike for every tile at 511 μs and run in 648 to 3413. Two terms of a launch
of few blocks fitted on the record take the first pair to 5.8% and the
second to 14.9%. Left so that no scale is fitted again; the regime is the
estimate's trial (Open).

**First execution: verifying apart from crosschecking, adopted.** `verify`
(TEMPEST_VERIFY) checked plans against the invariants and also compared
replayed decisions with a fresh cover's, a cover's cost on every warm
preparation, the LSTM's 15.3 s to 21.1. The comparison is a crosscheck of
its own (TEMPEST_CROSSCHECK), which the tests turn on and nothing else does.
The corpus prepares with every plan verified, the cover's trials among them:
0.06 to 0.67 s of a cold preparation, under 1%.

**A model written once: on the CPU at toy sizes, 59 of 60 programs agree.**
Recorded 10 November (`~/dev/jool/challengers/vallmo-2026-11-10`, the model
268 lines): 59 of 60 programs trace, plan and agree with Float64, in Float32
and in BFloat16, among them a whole model's decode step, its prefill, a
suffix prefill over a restored state, eight tokens generated greedily and a
decode loop of `replay!` alone; a chunk of 8 padded positions serves lengths
1 to 8 from one preparation. The one refused was a `push!` of a traced array
into a vector of arrays of another element type, which converts it now as
Base's does (`TracedArray{T, N}(x)`, `tracing.jl`).

**A model written once: a compiled call writes into the caller's arrays and
is built on them, adopted.** `compile` writes what the program writes into
an argument where the caller has it, the kernels and copies that use the
argument pointed at each call's array (`point!`,
`src/Compiler/runtime/runtime.jl`), where it copied every written array in
before each call and back after; and a call walks the 4B's 541 leaves once
into a record of each array and its address (`bound`, `compile.jl`), about
0.5 ms of the host's a token where four walks took 5. A plain loop over the
compiled `forward!` at extent 512 takes 39.5 to 39.6 ms a token where main
took 44.7 to 45.2, against 38.1 to 38.3 for the step's `replay!` and 38.8 to
38.9 for `forward!`'s own graph replayed, tokens equal. A compiled call
holds no copy of the arrays it is given, a buffer made for an argument only
when a call first copies one in (`own!`): the 4B step holds 8.5 MiB of the
device beyond its weights and states where it held 8,336, its chunks of 1,
4, 16 and 64 tokens together 1.75 GiB where 35. A fold by key written into
the caller's array started from a copy of the whole array, the test that its
contents are its own storage comparing two buffers as objects
(`same_storage`): a write of 2 KiB into a cache of 16 MiB 106 μs to 1.9.

**A model written once: tracing and lowering about linear in a loop's steps,
adopted.** `copyto!` of a range without a view
(`src/Compiler/program/updates.jl`), `Periods` (`program/roll.jl`) and
`Pieces` (`index/lower.jl`): `forward!` at 256 tokens traces in 1.5 s and
lowers in 6.7 where it took 133.5 and 135.1, at 1,024 in 5.8 and 27.1, the
programs and index graphs the same.

**A model written once: the attention's output projection builds at 4
tokens, adopted.** Its softmax's weights are summed inside its product, and
their tile was shaped by every axis the scores' index mentions, no claim on
it building (`tile_spans`, `ext/cuTileExt/emit.jl`). The chunk's decisions
settle, a second process replaying them in 47 s where each covered again in
111, and with nothing measured the chunk of 16 calls in 60.9 ms where 106.9.

**A model written once: a value of one step of a recurrence rides its steps,
adopted.** The delta rule's recurrence stored its state at every step for a
second kernel to read back, 46.8 ms of a 64-token call's 99 against 21.5 for
Vallmo's. A value computed from one step and that step's inputs rides the
steps, along them or at their last, by the cover's price, as a sum over them
does (`Meeting`, `src/Compiler/plan/recurrences.jl`), and a state is stored
only where something outside its group reads it. Measured, the 4B's chunk of
64 tokens calls in 67.8 ms where 99.0 and of 16 in 50.4 where 55.8, the
chunk of 64 storing 698 MiB where 6.68 GiB and preparing cold in 141 s where
232. Two faults of main stood behind it: a recurrence's floor counted its
bytes in an Int that nested recomputed folds wrapped below zero, a floor
cheaper than any kernel (`recurrence_floor_estimate`, `cost.jl`); and cuTile
computed a fold recomputed inside another at every step of the outer one
where its estimate counted it once (`emit_fold!`), a recurrence kernel 3,967
μs against an estimate of 261, and 359 after.

**A model written once: a timing has a bound, and a settling round finds
again only what the record could change, adopted.** Under `:close` a
comparison a record refutes was measured whole, the 4B's layer output riding
priced at 1.5e6 s and timed all the same. The side known faster is timed
whole and the other, its dearest kernel first, until it has lost, a kernel
priced past the bound beyond its estimate's error never begun
(`measure_sides!`, `src/Compiler/cover/choose.jl`); preparation is as long
as before, heat 27.4 and 27.3 s, the GPT 154 and 151. The 16-token chunk's
226 s cold were a first cover of 135 and two settling rounds of 35 each that
built nothing and timed one kernel between them. What the implementations
offer for a group is of the group, the target and the rates and is kept
across a preparation's rounds (`Offered`): the rounds after the first take
3.3 and 3.6 s at 16 tokens where 35 and 34, 8.8 and 3.6 at 64 where 26 and
24, the decisions the same line for line.

**A model written once: the implementations asked side by side, adopted.**
Where a cold preparation's seconds go by processor
(`challengers/prep-threads-2026-11-11`, 20 cores, 12 threads): the model's
chunk of 16 measured, 160 s, keeps 2.2 cores busy and the GPT step's 148 s
keep 4.9; asking the implementations what they claim and estimate of each
group was 24 to 43% of the main thread. It is asked side by side (`offer!`,
`side_by_side`), with no lock on the decider's tables: the chunk of 16
prepares cold in 136 to 137 s measured where 159 to 160 and 70 to 71
unmeasured where 83 to 84, the GPT step in 138 where 148 to 149 and 33 to 34
where 40 to 42, the decisions on one record the same.

**A model written once: a recurrence run a step at a time is priced at its
run timed whole, adopted.** Its price was the sum of its step's kernels'
times, each taken alone with its data out of the cache, 28 to 55% over the
run: the neural ODE's gradient's recurrence 11.43 ms where it runs in 7.30,
which made the ride of its gradient sums a close call the estimates refused
in three cold preparations of six. Priced at the run (`run_whole`,
`choose.jl`), it is taken in six of six. The LSTM takes a ride it did not, a
gradient sum added as the backward steps run, 30.34 ms a step against 30.70
over 15 rounds, 12 of them faster.

**A model written once: a kernel compiles from the moment it is asked for;
the record a file per device and toolchain, adopted; timing beside
compiling, not adopted.** The bursts, sampled
(`challengers/build-pipeline-2026-11-12`, e269bc2 on tileiras 13.5.37): each
lasts as long as its slowest compilation, one tileiras process of one thread
and the ptxas it runs, 2 to 16 s, and those slowest add to 43.3 of the 51.7
s the model's chunk of 16 spends in bursts that compile and 97.5 of the GPT
step's 103.3. A kernel is loaded or compiled on a thread from the moment it
is asked for (`cached_kernel`), where none began until the stage's last was
asked for, 8.2 s of the model's and 3.9 now. Timing each kernel as it is
built while the rest compile is not adopted on the GB10: 80 launches timed
idle and under 5, 10 and 20 compilations read 1.4 to 1.8, 3.0 and 5.3% slow.
The record and the rates a machine fits are a file per device and toolchain
(`toolchain`, `record.jl`); the shipped rates, fitted on tileiras 13.4,
stood 2.7 times off on Float32 products recomputed and were fitted again,
three fits agreeing in 47 of 48 package lines within 10%, and no step moved.
Builds side by side are each waited for before the first that failed is
thrown (`ended_all`), and a floor a decider fails to build is kept as failed
and loses every comparison, where naming it threw.

**A model written once: a preparation measures nothing unless asked,
adopted.** Nothing is timed (`measure = :none`), the first call runs the
plan the estimates pick and the plan does not change after; `measure =
:close` times the close calls, before the first result (`search = :before`)
or behind it (`search = :after`), and `TEMPEST_MEASURE` and `TEMPEST_SEARCH`
set what is done unless a keyword says. The measuring was the default and
stood for 60 to 150 s of a cold preparation for 0 to 25% of a step; a
preparation that measured and settled leaves decisions one that measures
nothing replays. The search behind the first result (`Search`, `Searching`)
prepares the same trace again on a thread of its own and asks its timings of
the program's calls, one each: the LSTM's first result in 24 s where 61 and
the GPT step's in 32 where 160, the measured plan 61 and 176 s after, calls
meanwhile 6.1 and 2.1 ms at the median and 565 and 981 at the slowest. The
search is a function of the record and the program: one record covered twice
gives the same trace byte for byte, and six cold preparations of the GPT
step share 36 or 37 of 38 decisions. A function that returns its state as
new arrays is another program than one that writes it: the GPT step
unmeasured, 166 kernels and 1.47 ms where the results replace the inputs'
storage in 170 and 1.17.

**A model written once: the model with a batch, its writes joined,
adopted.** B sequences through one `forward!`, each at its own positions.
Its caches are written by a loop over the sequences: B overwrites by key
chained, alike but for the sequence, are one overwrite with one more axis,
one kernel a cache at any B; an array of `CartesianIndex{N}` among other
indices stands for N axes as in Base (`selection`). On plans that measure
nothing the 4B decoded a token of each sequence in 49.8, 64.0 and 91.7 ms at
B of 1, 4 and 16, the writes 24.7 ms of the last, and after them in 49.6,
62.7 and 68.8, 233 tokens a second at 16; the same file untraced on the
device takes about 3 s whatever B, Einops contracting through a copy of each
weight.

**A model written once: the same file under Reactant, the challenger's
numbers.** Reactant 0.2.308 on the first GB10, its preallocation off
(`challengers/vallmo-reactant-2026-11-12`): it runs after 9 lines changed,
traced positions having no `CartesianIndex`, so a scatter a sequence, and
`argmax` over a dimension returning linear indices; Einops contracts through
its own extension, BFloat16 is a type it has, and the states are donated and
written in place. It decodes in 43.3, 48.8 and 72.6 ms at B of 1, 4 and 16
(44.7, 49.5 and 73.3 in a later sitting), a 64-token chunk in 73 to 76 (70.7
to 72.9), its BFloat16 as far from Float32 as Tempest's, 0.006 to 0.008 of a
state's norm; a shape compiles in 17 to 30 s after the process's first 70,
the chunk of 64 unrolled in 82 s, or in 10 by its own loop construct, which
then runs it in 123 to 129 ms.

**A model written once: a refusal is one case of a family of spellings, each
family answered whole, adopted.** Reactant's last line, `mapslices(argmax,
logits; dims = 1)`, Tempest refused. The same computation on each slice of
an axis, 40 spellings (`challengers/map-axis-2026-11-12/table.md`), some
returning handles of the trace in a constant, a wrong answer and no error: a
map a program states, `mapslices`, `map`, a broadcast or `stack(f, ...)`
over slices, is traced once on a slice as a loop with no state, one kernel
at any B. A host container of traced values that reaches the program, 58
spellings, 16 of them wrong without an error: it is the trace's own
arrangement of what it holds, opened as a vector of traced arrays is,
refused with what to write instead where an operation needs an array of the
program, and no operation that holds a handle can be recorded
(`holds_handle`). A traced number where Julia needs a plain one, a branch, a
store typed plain, a hash, 27 spellings, explained where Julia takes the
value. A write whose indices differ a step, each sequence at its own
positions a diagonal over two axes, is one construction of linear indices
for the tracer and for lowering (`linear_index`), five spellings refused
before. A handle that outlives its node, a value stored from inside a loop a
gradient rolled reading zeros after, 10 spellings, and an eager call leaving
traced arrays in what it stored, 24: a handle names its node while its
function is traced and until a roll retires the node, and a read of anything
else is an error (`named`). Rolling was sound throughout, the corpus and 200
seeds agreeing to rounding interpreted before and after.

**A model written once: a roll builds the rolled program as new nodes and
classifies a loop's states, adopted.** Where it rewrote the window's nodes
in place, a gradient appends the new ones and the trace's end keeps what a
result or a handle reaches, so a value that escaped a rolled loop is its
value again (20 spellings refused the day before), a 3,000-step loop under a
gradient tracing in 143 ms where 490. Of each state a loop touches it says
whether it is carried and read, a recurrence, or only written where the
steps keep apart, a map and one write, or none, a map, which rolls from two
steps where a recurrence needs three: a write loop of two over 16M elements,
1,221 μs rolled and 1,819 not. An index a program computes from others by
sums, differences and multiples is a formula of the kernel that uses it
(`formula`, `index/lower.jl`), a Cartesian read or write one kernel where
two. With these the pass that joined writes after lowering is gone
(`plan/writes.jl`, 277 lines).

**A model written once: the estimates every plan stands on unless asked, six
corrections, adopted.** A kernel timed alone took 2 to 3.6 times its time in
the program wherever its step divides, the 4B's down projection 709 μs alone
and 313 in the program: a timing's buffers were zeros and a division by zero
the device's slow path; a timing's floats are spread from 1 to 2
(`held_floats!`), the rates fitted again, a division's price a fourth of
what it was. The estimate states the steps a block takes one after another
(`Work.steps`, `stepped`) and ranks a kernel's tiles of one kept extent as
their times do, 0 of 195 pairs wrong where all 234; a fold recomputed inside
another kernel adds the steps of its own sweep (`refold_steps`): the 4B
decodes in 49.4, 57.5 and 68.6 ms at B of 1, 4 and 16 where 49.6, 62.5 and
69.3. Unmeasured, a claim's variant that differs in its steps alone and is
estimated past the estimate's error below it stands in its place
(`standing_variants`), 43.9 ms at one token where 49.4. The share of the
device a launch of few blocks reaches was counted twice for one that sweeps
in steps (estimates 1.4 to 2 times the time under 48 blocks, 0.80 to 0.93
after). A load through an index was counted as the whole value it indexes, a
row of the embedding as its 1.27 GB, 4.7 ms for a kernel of 182 μs
(`reached_elements`). What four sequences lost, each kernel of the three
plans timed alone (`challengers/batch4-2026-11-12`): of the 12.6 ms a step
grows by from 1 sequence to 4, 5.1 were the attention's output projection
recomputing the softmax's sum inside its product, 5.1 the projections whose
groups carry a norm or an activation, and 2.5 the delta rule's state; a
product whose factor its own kernel computes ran 377 to 515 μs fused where
the library's product and the factor's kernel take 216 to 418, and the
library refused it, so a library proposes a fold that is its template up to
its factors, the factors stored (`factors_stored`), 185 folds of the model.
The 4B decodes in 44.0, 51.9 and 66.9 ms at B of 1, 4 and 16 and a chunk of
64 tokens in 64 to 65 where 74 to 76; what follows is the estimate on a
second device (Open).

**A model written once: one sitting against Reactant, the same file at the
27B, and its weights' load.** Vallmo's `bench/decode.jl`, each backend twice
in turn on the first GB10, Tempest at 4323397 with nothing measured, Reactant
0.2.308 (`challengers/night-2026-11-18/table`): Tempest decodes in 39.4, 48.8
and 63.9 ms at B of 1, 4 and 16 from empty stores and in 39.4, 49.8 and 65.0
with its stores kept, Reactant in 45.4, 48.6 and 71.7 and in 44.2, 50.2 and
71.3; a 64-token chunk in 59 to 60 ms against 71 to 74; the five programs'
first calls in 200 s from empty stores and 83 with them kept, against 276 and
288; 12.1 GB held against 16.6; Tempest's tokens the old engine's on all
three prompts, Reactant's parting on the long one at its fourth. On an RTX
A6000 the same bench gives 15.1, 23.0 and 25.8 ms against Reactant's 16.3,
17.9 and 27.2, Reactant ahead at 4, and both part from the old engine's
tokens there at ties within a BFloat16 unit of the logit. The 27B of the same
architecture (64 layers, 5120 wide, a head apart from its embedding, which
Vallmo's `load` refuses and three lines of a probe read) went through
unchanged: 232, 249 and 309 ms a step, 51 tokens a second at 16, 61 GB held,
its continuations of three prompts sensible (`probe27`). Its load showed what
the 4B's had hidden: a weight copied to the device from the checkpoint's
memory map goes at 0.29 GiB/s, the driver bringing each page in by its own
fault, and at 2.6 with the tensor's pages asked for whole first (`madvise`,
`MADV_POPULATE_READ`), the 4B's load 27 s to 3 and the 27B's about 200 to 36:
Vallmo's to take, on its branch `load-populate`.

**A model written once: its gradient.** The model file given a next-token
loss beside `forward!` (Vallmo's branch `train`), `withgradient` of it with
respect to its 426 weight arrays compiles: at toy size within 6e-11 of
Richardson-extrapolated differences of the eager Float64 loss, and at the
real 4B with its BFloat16 weights a loss of 15.115 at 64 tokens where the
eager run gives 15.112, in 414 ms a call and 443 at 16 tokens with nothing
measured, 395 and 263 with the close calls measured; the step with Float32
weights 0.62 s, three steps taking the loss from 15.11 to 10.98. The
challenger, the same loss under Enzyme and Reactant 0.2.308 on the second
GB10 (`reactant-train`): 292 ms at 16 tokens, 561 at 64, and 559 at 64
tokens of four sequences in about 41 GiB, where Tempest takes 1031 ms and
holds 66 GiB, the recurrences and the kernels that read their steps' values
back over half of it; its step 0.75 s; two lines of the model respelled, a product of operands of two element types having no reverse
there. What the program asked of Tempest, each answered as its family after
a survey of the family's spellings (`train/gaps`, `sum`, `partials`): an
index range of any integer type; an index array each step of a rolled loop
computes; a traced number stored where another type is held, taken where
Base converts any value and refused where Base would check one; a cuTile
schedule a claim only where its kernel can store what it writes, without
which attention's gradient was refused from 16 positions on; a reshape of a
reshape one reshape, Einops' kept axes having hidden a shift from the
derivative's laws; Base's reductions in the type their operator returns, 55
of 248 spellings having been silently of another type and 44 refused; and a
derivative's rule reading a narrower float in the type its operation
promotes to, found by holding Tempest's Float64 gradient to Enzyme's, right
to 3.5e-8 where Enzyme's was to 9e-10. Open: what a recurrence writes over
its steps, five arrays of the state's size a layer and token where one would
do, 260 MiB a token and sequence at real size (a recurrence's facts held
once with its group, the first part of what closes it, is the branch
`recurrence-riders`, its plans unchanged; folds added by key inside the
recurrence's kernel, the second, is not built); a term recomputed inside a
product's sweep priced 36 times under, which is the 443 ms; and the element
type of a BFloat16 weight's gradient and what an update does to it, which is
the user's.

**A trial planned near the plan it changes, adopted.** The cover's trials
each plan the graph with a few of what the planner is given changed, and
each formed every kernel again: the unrolled RK4 at 32 steps tried 1,734,161
values in groups over 248 plans. Forming reads what is stored and the
kernels formed so far through a context of five functions; a recording
context notes what each kernel's forming read, and a plan kept with how it
formed (`Planned`) is formed again with a change (`replanned`), taking each
kernel whose noted reads are as they were and forming the rest. A trial
forms again a median of 4 or 5 kernels of 126 to 514. On grizzle, idle, dry
on the CPU target, 772f16b against 4a311a3: the unrolled RK4 at 8, 16 and 32
steps prepares in 1.20, 2.84 and 7.16 s where 1.98, 6.46 and 25.9, the
exponent over the last doubling 1.33 where 2.00; the GPT step at 4, 8, 16
and 32 layers in 1.96, 3.45, 6.82 and 13.6 s where 2.76, 5.20, 10.3 and
23.3, 0.99 where 1.17; the cover's trials at 32, 0.852 s where 5.45 and
0.449 where 2.94; the values tried at 32 RK4 steps 18,893. What holds a plan
formed near another to the plan formed whole is their comparison where
TEMPEST_CROSSCHECK asks, as the suite does of every trial: at 1c24f8f no
trial differed in `test/bench/scaling.jl` at 16 and 32 GPT layers (228
trials each) and 16 and 32 unrolled RK4 steps (1,100 and 2,140 trials), in
the corpus's programs cold and warm on the GB10, GPT-2 124M's geometry among
them, or in the fuzzer's seeds 20001 to 20460; `test/work.jl` holds it at 8
RK4 steps, 715 trials. What grows since is in How preparation grows with the
program (Open).

**Two compiled programs called at once: a handle per task and a workspace
per executable, adopted.** Two programs called from two tasks, which a
search behind a first result makes the ordinary case, shared the cuBLAS
extension's one handle and one 32 MiB workspace per context: on two threads
the first of 100 rounds failed on the GB10 and the RTX 6000 Ada in every
run, cuBLAS's internal error on that call and every call after. A handle per
task alone turns those errors into wrong results, 780 of 4,000 in 99 of 100
rounds, the products running beside each other on one workspace; so the two
landed together. An implementation is given what one executable's launches
share as they build (`Tempest.Compiler.Implement.resources`), cuBLAS's the
workspace and the constants one and zero, and a call sets its task's handle
to the task's stream and its executable's workspace: none of 4,000 wrong,
uncaptured and captured, on both devices. cuDNN's attention shared a handle
the same way, 33 of 1,000 results wrong in 26 of 50 rounds, and executes on
its task's handle, none wrong. The tests run in a child process with three
threads (`test/fixtures/at_once.jl`), the runner's workers having one. The
host's side of a product's launch is unchanged, 6.42 and 6.50 μs before and
6.57 and 6.46 after. The cost is memory, 32 MiB per executable with a cuBLAS
product and 32 for a preparing decider: a cold GPT preparation with its
executable built holds 203.3 MiB against 171.3. A graph captured to time a
claim and released was kept in CUDAExt's table until the table was next
cleaned, holding the decider's trial buffers; a released graph is dropped
from the table. Left: a captured executable let go still keeps its buffers
until the next graph is captured, the table cleaned only as it is written.

**Loops are unrolled: rolled from the tape and stepped, adopted.** A `for`
loop traced as its iterations, a program as long as its trip count, planned
and compiled whole: at 100 RK4 steps, 3602 kernels and 148 s of planning
(the neural ODE's step, above). The rolled loop existed, entered only by
`accumulate(f, eachslice(x); init)`: a `Loop` of the program, lowered by
batching its body over an axis of steps with one carried definition, planned
as a recurrence group, differentiated as the loop reversed, and on cuTile
one kernel sweeping the steps, else the floor. Challenger:
StructuredReactant (the branch `structured` of the owner's Reactant.jl),
which rolls structured `for` and `while` loops from Julia's IR through
IRStructurizer, without a macro. Taken instead, two pieces and no new IR.
The tape is rolled where it repeats (`src/Compiler/program/roll.jl`): the
last window whose nodes each read what the node a period back read, a period
holding a fold, at least three periods, becomes the loop `accumulate`
traces; inside `withgradient` before the reverse pass, and as the trace
ends. And a recurrence no one kernel holds runs a step at a time
(`src/Compiler/runtime/stepped.jl`): its cycle restricted to one step is a
graph planned and built as any program, its kernels launched once per step
and pointed at the step's slices, captured as a graph of the steps'
launches. On the GB10, `test/bench/node.jl`, TF32: at 10 RK4 steps, 24
kernels, 19.6 s to the first result and 0.644 ms a step against 1.06
unrolled; at 100, 25 kernels, 18.9 s and 6.80 ms against 194 s and 10.9 ms;
at 1000, 19.7 s and 68.8 ms, which unrolled did not prepare. A step forward
is 12 kernels and one back 12, against about 36 unrolled. The challengers
there, 5 November, each alone on the device by its own script: torch 2.14.0
eager 50.4 ms a step, `reduce-overhead` 12.1 ms and 48 s to the first,
`max-autotune` 10.9 ms and 254 s; Reactant 0.2.290 unrolled at trace 8.53 ms
and 48.7 s, rolled with `@trace for` 9.81 ms and 42.9 s.

**Loops: a sum over a recurrence's steps rides them, adopted.** By batch,
each stack by its own script: at 1024, Tempest 16.2 ms a step, torch
`reduce-overhead` 17.1, Reactant 18.6; at 8192, Tempest 113, torch 91.9,
Reactant 115. At 8192 Tempest's 47 ms after the loops were the parameters'
gradients, each a sum over the steps read back from the 11 GB a step the
backward stored, where torch adds each evaluation's part as its backward
runs. A sum over a recurrence's steps of what they compute may ride them
(`riding`, `src/Compiler/plan/recurrences.jl`), each step's plan adding its
part into the sum's storage, the backward storing only what the sums read;
whether it rides is the cover's choice (`Ride`), a stepped run priced by its
step's plan and measured whole. At 128 the four sums stay after the loops,
6.80 ms; at 1024, 16.0; at 8192 three ride, 79.0 ms, prepared in 25.5 s.
Against main on other loops: a GRU at batch 64, 4.62 ms against 4.58, at
1024 23.3 against 24.2; chunked linear attention's gradient 0.234 against
0.230 at 32 chunks.

**Loops: states whose cycles read each other's are one recurrence,
adopted.** An LSTM did not plan on main: its hidden state and cell, each
step reading both, were recurrences of their own, kernels depending on each
other in a cycle. They are one recurrence's (`recurrences`,
`src/Compiler/plan/recurrences.jl`), the stepped run, the floor and cuTile's
one-kernel recurrence each carrying every state: the LSTM at batch 64, 5.53
ms a step, at 1024 32.6, its gradients to 1e-3 of the interpreter's. Found
on the way: the cover had offered to join a value of a recurrence's step
into a kernel that read it, two kernels then owning it, and the neural ODE's
decoder weights had a gradient 39% off in one preparation in three; no join
takes such a value now.

**Loops: a loop selecting each step's slice rolls, adopted.** A loop written
with `xs[:, :, t]`, as most write a recurrent network, was unrolled, each
step's selection differing from the next at one index and each use of a
captured array recording a copy; at 100 steps the LSTM so written did not
prepare in 30 minutes. Selections one index apart from step to step are the
loop's scanned arrays, the loop reversed where the index falls; constants of
one value are alike; and two states starting from one value, `h, c = h0,
h0`, are told apart by what the next step reads, where they had been one
argument and the result wrong. The LSTM as a plain loop: 17.8 s to the first
result and 5.53 ms a step at batch 64, 19.9 s and 33.2 ms at 1024, as the
`accumulate` form. Since, a loop with no state carried rolls too, from two
steps (A model written once, above).

**Loops: loops drawn at random, fifteen faults in twenty-one thousand, each
a test.** 6 and 7 November, a checker outside the repository: one to three
states and a number, weights passed or captured, an input's slices forward,
back or by two, states read after the loop or collected, a second loop after
the first; each eager in Float64, traced, interpreted and prepared on the
CPU, its gradient against central differences and with sums made to ride and
folds recomputed at random, and on CUDA in Float32. Wrong results: a state
no cycle runs through read where nothing was written (on main too); crossing
states, one left without what it is carried from, main's forward 9% off;
ties of a maximum sharing its cotangent, NaN on CUDA, now the element
`findmax` finds; a step's cuTile kernels built on the first step's slices
and pointed at others less aligned, a gradient 1.25 off; and a product in a
cuTile recurrence's step whose padded lanes were a 0/0, NaN. Refusals of
programs that plan: kernels in a cycle, two states given one value, a name a
fold's launch never bound. Planning exponential in a term's paths: forty
maps each reading the last twice had taken hours. And the cover's trials
writing one dictionary from several threads. Four of the fifteen were walks
of the graph through operands, which leave out what a state is carried from.
An LSTM's first state learned as a vector and repeated over the batch had
left the recurrence to the floor, 1.76 s a training step, and is spread
where the steps start, 5.6 ms.

**Loops: a kernel's read of a sum by key another kernel computes is priced
as any read, adopted.** The fuzzer's seed 10's gradient did not prepare on
CUDA: cuTile's estimate priced the read as that kernel's own sum, and a
reader over fewer axes than the sum reduces threw. Priced by what its loads
reach: of seeds 1 to 1000, 185 programs read such a sum, as the corpus's GPT
step does; six threw and now plan; no decision of the rest changes on the
GB10's rates, the estimates of 135 kernels moving by 0.57 to 1.41 times, the
52 that read the sum where it lies nearer their times (1.46 times off to
1.43) and the 7 through a gather further (1.60 to 1.88).

**The GPT-2 step: a comparison is measured wherever the record refutes an
estimate, and the exchanged sums pair axes read at their multiples,
adopted.** Of the step's 878 ms, 648 were attention's backward, and 636 of
them two kernels a layer, 40 and 13 ms, recomputing the log-sum-exp of the
scores, an array a thousandth of their size, in a sweep that read the scores
again. The cover had chosen that by estimate, 3.5 ms against 5.9 for storing
it, when both kernels had already been measured; it measures a comparison
wherever the record refutes an estimate on either side (`compare`,
`src/Compiler/cover/choose.jl`). And the backward summed the probabilities'
gradient over the keys, as large as the scores, where FlashAttention-2 sums
the output's gradient against the output over the features: the exchange of
the two sums (`exchanged_sums`, `src/Compiler/plan/rewrites.jl`) matched
axes only where a factor reads one alone, and the GPT's values are read from
the projection they reshape, at `i1 + 64·i2`; it pairs axes read among
others at their multiples. Attention's backward 648.5 ms to 54.7, the step
275 ms and 538 kernels by the corpus, against `torch.compile`'s 262 captured
as a graph and torch eager's 356.

**The GPT-2 step: attention recomputes its scores, a fold kept stored
nesting nothing, adopted.** Attention was planned as the eager form, the
scores and the probabilities stored by the forward (201 MB a layer each) and
the scores' gradient by the backward, 97 ms of the step against under 10 for
its flops. The cover never proposed recomputing them: `recomputable_folds`
(`src/Compiler/cover/proposals.jl`) counted the folds `prepare` keeps
stored, those reading what a result replaces, among the folds recomputed
when it asked whether a fold would be recomputed inside another's sweep, and
the projections read the weights Adam replaces in place. Proposed, the cover
takes both by measurement: at one layer the kernels that differ 8.1 ms
against 2.9 for the scores, then 2.6 against 1.1 for their gradient;
recomputing the sum of the output's gradient against the output beside them,
1.25 against 1.39, not taken. By the corpus: the step 277.9 ms and 538
kernels to 190.7 and 490, attention forward 41.8 to 3.8 and backward 53.2 to
13.6, preparation cold 235 s to 188 and warm 57 to 67, against
`torch.compile`'s 264.6. The small shape recomputes its scores as well, 1.18
to 1.10 ms a step, 178 to 158 kernels, its cold preparation 78 to 100 s.

**The GPT-2 step: a streamed column swept again after its folds offers
longer steps, adopted.** The cross-entropy's gradient sweeps the logits
after their log-sum-exp; such a column offers steps of 4096, 8192 and 16384
rows beside its 1024 for measurement (`column_variants`,
`ext/cuTileExt/cuTileExt.jl`), blocks holding longer steps being fewer at
once and the second sweep finding in L2 what the first read. Over 50257
logits and 4096 columns, alone: 12.4 ms stepping 1024 rows, 11.7 at 4096,
9.1 at 8192, 9.0 at 16384 and 10.3 at 32768, against 7.2 for one read and
one write. The cover takes 8192: the part 12.4 ms to 9.5, the step 194.8 to
189.9. The attention benches beside it on fresh records, before and after:
the forward 41.3 and 41.2 μs at 1024 positions, 124.5 and 123.7 at 2048, the
step at 2048 596.4 and 601.9.

**The GPT-2 step: the FFN's backward product apart from the SwiGLU's
gradient, and more keys a block in attention's backward, measured and not
taken.** The down projection's gradient fused with the SwiGLU's gradient,
3072 by 4096 summing 768, takes 1.47 ms on the cover's trial buffers and
1.54 in a layer's step, against 1.65 for cuBLAS's product, 0.54, and the
gradient's maps in one pointwise kernel, 1.11: the estimate's choice stands.
The 1.83 the profile times it at is the kernel written over the matrices it
reads, timed alone with the cache cleared; replayed in a captured graph such
a product takes 198 μs against 206 written apart, so the profile overstates
a kernel written in place and the step does not pay it. Attention's backward
keeps 128 keys by 64 features, 32 queries a step, 1.13 ms a layer: the
search measured 17 options of it, and 64 keys a block, forced, take 1.46 to
2.58 ms.

**BFloat16 attention's forward: matrices from one product to the next,
adopted.** On trial was the product kernel's tiles laid out in the full rank
of the tiling and reshaped to matrices around each product
(`ext/cuTileExt/emit.jl`): reshaped to three dimensions and straight back,
the scores leaving the first product or the weights entering the second
cost cuTile.jl's own attention kernel (`examples/fmha.jl`) 6 to 13 μs,
tileiras moving them through shared memory, and the generated kernel did
both at every step, in 2224 instructions against that kernel's 992. The
challenger was that kernel, FlashAttention-2's algorithm written by hand in
the same tile language, whose scores and weights stay matrices. A product
kernel's term spanning two of its tile axes of more than one lane is now also
computed as a matrix over them, and an exponential fold whose shifted part is
one steps in that plane, its weights entering the next product as they are;
the tiles over the whole tiling beside them, unused, compile to nothing
(`plane`, `in_plane`, `matrix_of`; `step_plane` in `ext/cuTileExt/build.jl`).
The softmax's weights are powers of two with denormals flushed, and products
that recompute a fold are searched at an occupancy of two, as that kernel
asks. Judged on the GB10 at 64 features, 8 heads, batch 2, causal, on fresh
records, the answers agreeing as before:

| μs | 1024 positions | 2048 positions |
|---|---|---|
| forward, before | 67.4 | 220.4 |
| forward, after | 36.2 | 123.7 |
| cuTile's own kernel, 64×64 tile | 37.4 | 121.5 |
| FlashAttention-2 (SDPA flash) | 41 | 128 |
| training step, before / after | 217 / 191 | 735 / 597 |

What is not judged, named: at 1024 positions the staged search's pick
differs between records, 36.2 or 41.1 μs, two schedules within one percent
of each other timed from memory; a 64×64 tile with products 64 deep inside
the scores at an occupancy of two runs in 33.5 μs, and the search, one
variant at a time, does not reach it; TF32 moves little (92.6 μs against
97.2 at 1024); and the backward's transposed sweep still reshapes the query
gradient's matrix to add it at each step.

**Attention's training step: the code wins.** On trial was the step's
cost against the forward's, near six forwards at 1024 positions (TF32,
causal, 64 features, 8 heads, batch 2), judged against FlashAttention-2's,
held near two and a half. The step now runs in three kernels: the forward
writing the log-sum-exp beside the output, the loss, and one backward
kernel whose transposed sweep adds the query gradient atomically. The
challengers ran on the GB10 on the same problem with torch 2.14:
`scaled_dot_product_attention` under each backend that takes it, and
FlexAttention compiled with a causal block mask; the loss the sum of the
output's squares, the gradients those of the queries, keys and values,
replayed as CUDA graphs, TF32 allowed:

| μs, forward / step | 1024 positions | 2048 positions |
|---|---|---|
| Tempest, BFloat16 | 50 / 197 | 166 / 637 |
| FlashAttention-2 (SDPA flash), BFloat16 | 41 / 310 | 128 / 807 |
| FlexAttention, BFloat16 | 43 / 293 | 141 / 841 |
| cuDNN (SDPA), BFloat16 | 60 / 341 | 163 / 938 |
| Tempest, TF32 | 95 / 410 | 330 / 1408 |
| FlexAttention, TF32 | 91 / 746 | 305 / 2511 |
| SDPA memory-efficient, TF32 | 219 / 1098 | 737 / 3690 |

On this device FlashAttention-2's step costs 6.3 to 7.5 of its forwards, not
two and a half, and Tempest's step is the fastest in both precisions: the
ratio was the wrong judge, and the step's time is the right one. What is not
judged, named: the BFloat16 step's gradients against the interpreter, which
these runs did not compare; the forward, which trailed, had its own trial, above.

**A kernel is keyed without Tempest's code and checked by what it uses of it,
adopted.** On trial was the kernel cache's key holding the identity of every
package a kernel names, Tempest's a hash of all its sources while it is
developed: an edit anywhere in Tempest, a comment included, made every
kernel compile again. The challenger, Julia's own answer for its code: a
cuTile kernel's key names Tempest without its identity (`content_key`'s
`checked`, `src/Compiler/runtime/cache.jl`), and the kernel is stored with
what its compilation used of Tempest's code, the methods its inference
reached through the edges it keeps, the globals they read and the types they
were specialized on, each with its lowered code or value
(`dependencies`). A kernel loads while each is unchanged (`current`, checked
once per session per record). A failure has no inference to read that from
and is kept under the whole key (`cached_failure`). Judged on the GB10 by
preparation's wall time over the guard rails and the coverage compositions
(61 programs), the tuning record warm and the store large enough to keep
every kernel:

| | warm | after a comment edit to the planner |
|---|---|---|
| before | 16.5 s, 0 compiled | 39.8 s, 87 of 110 compiled |
| after | 15.2 s, 0 compiled | 17.7 s, 0 compiled |

An edit to a fold's `observe` compiles again the one kernel whose inference
reached it. What is not judged, named: Julia 1.11, whose inference keeps no
such edges, keeps the whole key (`EDGES`); and the store's bound, 512 MiB by
default and shared by every process and checkout on the machine, which the
guard rails and the test suite together outgrow, so that warm runs compile
again what it removed whatever the key.

**What a generator lowers is asked before it claims: a trial kernel per
function, adopted.** On trial was learning it from builds that fail:
cuTile's `expressible` (`ext/cuTileExt/cuTileExt.jl`) checked element types
and folds but not whether a scalar function lowers, so a group applying
`exp10` or `log10` was claimed, failed to build, and was planned again
(`prepare`, `build_group`). The challenger, the answer declared: the cover
asks (`Implement.lowers`), and the generator answers by compiling a kernel
that applies the function once to tiles of its argument types, through the
kernel cache, so that it compiles once per machine and a failure loads as
one (`ext/cuTileExt/lowers.jl`); a map stored apart is proposed on the
answer rather than on a failure (`unlowered`, `src/Compiler/cover/cover.jl`).
A preparation that builds nothing compiles no trial (`compiling`). Judged on
the GB10 by the builds that fail and by preparation's wall time, cold (no
kernel cache, an empty record) and warm, over the guard rails and the
coverage compositions (61 programs), and over the four programs of
`test/cuda/failures.jl`:

| | builds that failed | cold | warm |
|---|---|---|---|
| guard rails and compositions, before | 0 | 114.2 s | 15.6 s |
| after | 0 | 111.7 s | 15.3 s |
| programs applying `exp10` or `log10`, before | 4 | 15.8 s | 2.9 s |
| after | 0 | 13.2 s | 2.0 s |

The trials are 25 of the first set's 323 kernels cold, and cost nothing
measurable: a trial compiles in 0.1 to 0.9 s and loads from the cache in 1 to
40 ms. What is not judged, named: a function the trial lowers and the
group's kernel does not, as at a literal other than the trial's two or at a
shape its one-dimensional tiles do not take, still fails at build and is
planned around.

**Scores past the length the device holds are computed: a tile every mask
rules out is skipped, adopted.** On trial was Qwen3.5-4B's whole decoding
step over a cache of 32768 positions, prepared once and run at lengths 512
to 32256 (prompts the first tokens of Julia's `HISTORY.md`), against
Vallmo's captured step over the same cache. The sum over keys skipped the
steps past the length; the product into the scores did not, since the
positions are among its outputs, and the mask comes after it, one buffer
the layers share: every token read the whole key cache, 64 MiB per layer.
The challengers, FlexAttention's block mask, which skips the blocks of both
products a mask rules out, and FlashAttention's decode, which bounds both
by `cache_seqlens`; Vallmo's split kernel (`mha_decode_split_fwd`) the bar.
Now a block whose tile the masks of everything its kernel stores rule out
skips its sweep and stores their literal (`ruled_out`,
`ext/cuTileExt/mask.jl`), the tile found from the masks' formulas as a
sweep's steps are. Only sums are skipped, a sum over nothing being the
finite statistic a mask's literal takes a fold to be. The sweep is guarded,
not counted: with a count the block reads, the step's kernels over the
cache took 10.1 ms at the whole cache against 4.7.

| ms per token, captured, GB10 | 512 | 4096 | 16384 | 32256 |
|---|---|---|---|---|
| before | 41.37 | 41.57 | 42.40 | 43.72 |
| after | 39.27 | 39.78 | 41.54 | 43.59 |
| Vallmo | 39.69 | 43.96 | 44.36 | 44.87 |

The kernels over the cache take 0.58 ms at 512 positions, against 2.37
before. Tokens: 63 of 63 agree with Vallmo's at 512, 16384 and 32256; at
4096 the fifth is a three-way near-tie, logits 16.354, 16.303 and 16.264,
which Tempest takes the other way, its logits the same bit for bit with no
step skipped. Over a cache of 4096, 38.79 to 38.47 ms, 63 of 63 tokens; the
GPT step 1.230 and 1.247 to 1.255 and 1.243 ms; the guard rails 8992 and
8987 to 8994 and 8995 μs; GPT preparation the same once the changed kernels
are compiled (42.3 and 41.6 to 41.9 and 42.0 s). Vallmo loses from 4096
positions on by its design: its eight splits are of the cache's extent, so
one block sweeps the first 4096 keys. What is not judged, named: a split
sum's partial states and a resident kernel skip nothing; and the skip needs
the masked scores stored, as a mask the layers share makes them, where a
mask written as a formula may let the plan store the scores bare and mask
them where they are read, and then every tile is computed (judged in the
next entry).

**Scores stored bare and chosen by a stored condition are computed whole:
a condition masks itself, and a value is computed only where it is
observed, adopted.** On trial was the same step as Vallmo's model now
spells it, `ifelse.(seen, scores, -Inf32)` with `seen` the cache's
positions compared with the position the device holds. The plan stores
`seen` once for the eight attention layers, and each layer's scores bare,
chosen by the loaded condition inside the sum over keys. The generator
followed a loaded condition back to no comparison, so that sum swept the
whole cache, 420 to 436 μs a layer at every fill; and the product into the
scores computed every key, 290 μs a layer, though nothing reads the scores
past the length. The challengers as before, FlexAttention's block mask and
FlashAttention's decode, both bounding both products; Vallmo's split
kernel the bar. Now a condition of comparisons is a masked value itself,
false where it fails, and a choice by a condition known there is the
branch it takes (`masked`, `src/Compiler/plan/masks.jl`; `masked_result`),
so the sum over keys finds the formula as the planner does. And a walk
from the readers back finds where a value is observed at all
(`observed`): a choice observes the branch it takes where its condition
holds only there, a map observes its operands where it is observed itself,
through a read that permutes or broadcasts their axes, and a fold, a
gather or a result observes everything. A block of a sum whose tile no
reader observes skips its sweep as one its mask rules out does, so nothing
need decide whether the scores are stored bare or masked. The integers
such formulas read are among the reads of the kernels that bound their
sweeps by them (`group_reads`): an additive mask stored apart had left the
length unread, and its sums, built to be measured on no buffer for it,
fell to the floor's kernels, 50 ms a token against 38.

| ms per token at 32768, captured, GB10 | fill 8 | 16376 | 32736 |
|---|---|---|---|
| before | 43.92 | 43.91 | 43.94 |
| after | 37.95 | 40.81 | 43.75 |
| Vallmo | 37.87 | 42.99 | 44.02 |

Medians of 15 samples, three processes each, alternating, cold first.
The tokens of the 512 run's three prompts are main's, bit for bit; a toy
step of two layers, 64 features over 1024 positions, gives the same
results bit for bit with `TEMPEST_SKIP_MASKED=0`, both spellings of the
mask. Plans of the fuzzer's seeds 1 to 200 are main's line for line, and
its failures main's one. What is not judged, named: at the whole cache the
sum over keys is 16 blocks each sweeping every key, where Vallmo and
FlashAttention's decode split the keys among blocks, which a sum relative
to its maximum cannot here (`splittable`); and an additive mask's scores
are observed everywhere, since a sum with minus infinity read where nothing
computed the other summand could be not-a-number, so their product
computes every tile.

**A write at positions the device holds is refused: writes by key, in
place, adopted.** On trial was a write at an array of integers, refused
where the array was traced, and every write a select over its whole array:
an append to a decode step's cache rewrote the cache, at Qwen3.5-4B's
attention over 32768 positions 64 MiB read and 64 MiB written per cache,
per layer, per token, for 2 KiB of new contents
(`src/Compiler/program/updates.jl`). The challengers, XLA's in-place
dynamic-update-slice and scatter, which write only the update's elements
into an operand whose buffer the result shares
(`CanEmitFusedDynamicUpdateSliceInPlaceForGpu`,
`xla/service/gpu/ir_emission_utils.cc`), with vLLM's `reshape_and_cache`
and FlashAttention's `flash_attn_with_kvcache` as the hand-written bars. A
write at index arrays, a traced integer among them, is now a fold by key
that overwrites (`Overwrite`, `src/Compiler/IR/folds.jl`), starting from the old
contents, and a scatter a sum by key in the kernel computing its elements;
a fold by key whose contents nothing reads after it takes their storage, so
the floor and cuTile skip the copy, as XLA's scatter emitter does
(`overwrites`, `src/Compiler/plan/storage.jl`). Judged by Vallmo's append
written as a traced write, k-norm and partial RoPE at the position the
device holds and keys and values into caches the step replaces, one
sequence, captured on the GB10: 4.11 μs per step at 4096 positions and 4.19
at 32768, 4 KiB stored beyond the inputs, against `knorm_rope_append!`'s
4.14 and 4.11. Where several elements land at one position, one of them
does, unspecified which, as in JAX; the reference and the CPU's floor write
in order and the last lands, as Base does, and those are checked on the CPU
(`REPEATED_WRITES`, `test/fixtures/programs.jl`). The derivative masks the
old contents' gradient where the write lands and gathers the values' there,
and where positions may repeat keeps the gradient of the element that
landed, as JAX does. On cuTile, a sum by key whose key moves only along
gathered axes adds a box at a time by a TMA reduction (`atomic_store_add`):
the RMSNorm backward over gathered rows 150 to 14.5 μs, the GPT step 2.127
to 2.09 ms. What is not judged, named: a write at ranges the host holds is
still a mask over its whole array; the cover prices the copy an in-place
fold skips, so the whole 4B step's two cache writes per attention layer are
estimated at 443 and 1760 μs where their timings bound them below 70 and
14; and sums by key are not bitwise reproducible.

**Scans are refused: Base's scans trace as ordered folds, adopted.** On
trial was `cumsum`, `cumprod` and `accumulate` throwing
(`src/Compiler/program/tracing.jl`): the fold algebra had no ordered fold.
The challenger, Futhark's `scanomap`, the fused form of a map into a scan,
and its segmented scans (`futhark/src/Futhark/IR/SOACS`, and `SegScan` in
the GPU backend). A scan is now a fold that keeps the axes it folds along
(`Accumulate`, `src/Compiler/program/program.jl`), as Base's `accumulate`
defines it, forward or reversed, inclusive or exclusive, and a linear
recurrence is `accumulate` over pairs by their combine. A reduction's
combine must associate and commute; a scan's need only associate, which the
recurrence's does without commuting. A scan's group is one kernel sweeping
the scanned axes, the map before it its operand's term and the maps after
it reading the scan where the sweep has it, as `scanomap` fuses them; on
cuTile a block per tile of the kept axes sweeps the scanned ones
(`scan_kernel`, `ext/cuTileExt/build.jl`). A cumulative sum's derivative is
a cumulative sum the other way, any other scan's a linear recurrence the
other way from its combine's partials. Judged by a cumulative sum and a
linear recurrence agreeing with eager Julia, exactly in the interpreter in
Float64 and Float32, and by their time against a hand loop. On the CPU's
floor over 2^20 elements: the cumulative sum 568 μs against the hand loop's
569, the recurrence 1378 against 1389, a map, a scan and a map fused 5661
against 6343. On the GB10 against the floor: a cumulative sum down
4096×1024 147 μs against 1828, across 1024×4096 205 against 1599, the
recurrence down 4096×256 16 against 1015. What is not judged, named: a
vector's scan runs in one block, 2^20 elements in 655 μs against the
floor's 34 ms, where Futhark splits it by chunks; Base's `accumulate` by a
function of the user's, which claims no law, and an exclusive scan, which
only derivatives make, stay on the floor; and no hand-written device scan
(CUB's) was timed.

**Claims are timed from the cache: timed from memory instead, adopted.** On
trial was how the cover times a claim (`time_launch`, `ext/CUDAExt.jl`): a
captured graph of a millisecond of its launches, replayed back to back, so
that a launch whose data fit the 24 MiB cache was timed from it. A step
reads its weights once, from memory. The challengers, nvbench's cold
measurement and Triton's `do_bench` (`triton/testing.py`), clear the cache
before each sample by writing a buffer and time each launch with events.
Written, the buffer leaves the cache dirty, and the launch is timed writing
it back; read through instead, it leaves it clean. Each sample is now the
launch's graph replayed alone between events after a buffer twice the
cache's size is read through, twenty enqueued before one wait, the minimum
taken, less what timing one replay alone adds over its place among a
graph's launches (an empty kernel's 2.5 μs on the GB10, against 0.43 in a
graph). A decoding step's output projection on the GB10 at 2411 MHz,
4096×2560 BFloat16 weights, 21 MB, against the truth: the same launch over
copies of the weights, rotated so that every launch reads memory:

| output projection | truth | from the cache | cleared by writing | cleared by reading |
|---|---|---|---|---|
| one token, step 32 | 106.1 μs | 69.9 μs | 174.8 μs | 106.9 μs |
| one token, step 128 | 92.6 μs | 25.6 μs | 159.6 μs | 91.1 μs |
| 16 tokens, depth 32 | 105.8 μs | 27.5 μs | 173.6 μs | 101.5 μs |
| 16 tokens, depth 128 | 93.5 μs | 22.8 μs | 161.3 μs | 93.3 μs |

From the cache the 16-token projections chose depth 32, at 107 μs in use;
they now choose 128, at 98.5, against Vallmo's 96.8. The other judged, each
from an empty record, before and after:

| case | from the cache | from memory |
|---|---|---|
| Qwen3.5-4B's decode projections per token, one token | 36.90 ms | 36.95 ms |
| the same, 16 tokens | 37.89 ms | 37.80 ms |
| decode attention, trial 2's, lengths 200 to 32768 | 15.5 to 1478 μs | 15.3 to 1478 μs |
| guard rails, 36 cases | 8998 μs | 8915 μs |
| GPT step at TF32, device time, four runs | 1.250 to 1.261 ms | 1.240 to 1.257 ms |
| its preparation from an empty record, kernels compiled | 23.1 s | 20.3 s |
| claims it times, and the seconds timing them | 190, 1.44 s | 143, 1.30 s |

Six guard rails are 9 to 26% faster (Float16 column sums, row sums, softmax
down columns at 1024×4096), one 6% slower (Float16 `sum(abs2)`), timed by a
benchmark that replays from the cache itself. Over ten repeats a timing
spreads ±0.1 μs at 4.3 μs and ±0.27 at 93, and takes 5 to 7 ms. Graphs of
a clearing and a launch less graphs of the clearings alone, which keep the
launch's place in a graph without the correction, spread ±2.9 μs at 94 and
cost 70 ms a timing: not adopted. The first preparation after the change
compiled the claims its search newly reached, 10 s more on the GPT step;
the table's is the next. The rates are timed alike, so the estimates price
from memory too: the projection above is estimated at 83 to 101 μs, where
it was priced at the cache's rate. The record's and the rates' files are
named for the timing (`record_path`, `src/Compiler/cover/record.jl`), so
that times taken from the cache are not compared with these. Timed from
memory, one estimate that decides misses by more than the close-call
factor: cuBLAS's 256×512·384 product at full precision, 9.1 μs against
14.0 (11.8 from the cache), a launch of one wave whose loads and products
add where the cost model overlaps them (a gap in `test/decisions.jl`).
What is not judged, named: a value a launch writes stays in the cache, its
write to memory left to the launches after it, and one that reads it just
after finds it there; timed here, the write is free and the read is from
memory, the one charged in place of the other.

**A length the device holds does not bound a sweep: an integer the block
reads bounds it, and is adopted.** On trial was the generator sweeping every
key of a cache whose keys past each sequence's length are masked,
`ifelse(position <= len[b], score, -Inf32)`: the planner found masks only in
comparisons of index formulas, and this one compares a position with a load.
The challenger, FlashAttention's `flash_attn_with_kvcache`, bounds each
sequence's key loop by its `cache_seqlens`. Here an integer read is a
formula, a gather known to lie in its type's range (`held_formula`,
`src/Compiler/IR/masks.jl`), so the comparison is a mask as a causal one is
(`masked`, `src/Compiler/plan/masks.jl`); where every variable of its index
lies on a kept tile axis of one lane, the generator loads it once per block
into the bound on the sweep (`block_read`, `ext/cuTileExt/mask.jl`). Judged
on the GB10 at 2411 MHz, at Qwen3.5-4B's attention: 256 features, 16 query
heads over 4 key heads, one sequence, BFloat16, a 32768-position cache in
Vallmo's layout, one preparation bound to each length, against Vallmo's
`decode_attention`, the tuning record empty:

| length | streaming plan | the cover's plan | `decode_attention` |
|---|---|---|---|
| 200 | 14.8 μs | 15.5 μs | 52.9 μs |
| 2048 | 94.5 μs | 94.5 μs | 329 μs |
| 16384 | 729 μs | 741 μs | 653 μs |
| 32768 | 1478 μs | 1478 μs | 722 μs |

Before, the two plans took 1500 and 1325 μs at every length. The answers
agree with plain Julia over the keys up to each length to the rounding of
the scores to BFloat16, 2e-3 relative, and the masked-attention table holds:
the causal forward 146 and 463 μs at 1024 and 2048 positions, the step 2.89
and 10.77 ms. Corrected after the close: the table first held only through
the tuning record. The cover timed its claims on buffers of ones, so the
length bounded every timed sweep to one key; on an empty record the 16-key
tile measured best there and took 25.1 and 3243 μs at 200 and 32768
positions, twice the 64-key tile's time. The entries that hid it were
measured before the length bounded anything, under keys that did not change
with the generator; the cover's plan, storing the scores (333 to 1581 μs),
was chosen on those entries, where it was the faster. Now a bound compared
with positions is timed at the far end of them, and an index spread over
its axis (`held_integers`, `src/Compiler/cover/choose.jl`): the cover
chooses the streaming plan itself, and its tile. What is not judged, named.
With a key head per query head, where the scores of a query are one row, the
generator claims no streaming plan, and it runs on the floor (a gap in
`test/runtime.jl`). At the whole cache Vallmo is twice as fast: it splits
the keys across eight blocks per key head and combines them by the
log-sum-exp (`mha_decode_split_fwd`), where the streaming kernel runs on 16
blocks; its split is of the cache's extent, not of the length, so one block
holds every live key below 4096, which is where it loses. A loop whose count
the kernel reads costs the sweep over stored scores 27% at the whole cache
(1288 against 1015 μs, as much with a count computed from the block's index
as with one loaded); a constant count with the dead steps guarded off
recovers it there (957 μs) but costs the streaming plan 30 μs at 200
positions, so the read count stays.

**The schedule search's cold cost: the staged search wins and is adopted.**
On trial was the search over a product's tiles, every tile of every product
compiled and timed once per device and shape (`ext/cuTileExt/contract.jl`,
`product_claims`; `src/Compiler/cover/choose.jl`, `measured_ranks`). The
challenger, the staged form of the same search, which tinygrad's BEAM
(`tinygrad/engine/search.py`) approximates with its beam width: every
output tile at the class's default depth first, then the variants of the
tile that measured best, its other depths and its sum split the other way,
and so on until the best has no variant left. Now an implementation may
stage its claims (`Tempest.Compiler.Implement.variants`), and the cover searches
every group's options in stages, all groups in each: a stage's kernels
compile side by side and are timed one at a time, and every measured option
within the noise of the best is expanded (`search!`, `expand!`); the record
replays the search without the device. Judged on the GB10, each
preparation in a new process with an empty kernel cache and tuning
directory, the same plans agreeing with the interpreter:

| case | before | staged |
|---|---|---|
| GPT step, cold preparation, full precision | 63.0 s | 55.1 s |
| GPT step, cold preparation, tf32 | 65.2 s | 56.7 s |
| GPT step, warm preparation | 19.6 s | 20.2 s |
| prepare.jl's programs, cold | 68.6 s | 63.2 s |
| product claims compiled and timed, GPT step and prepare.jl | 192, 84 | 100, 65 |
| GPT step, device time, two runs | 2.098, 2.102 ms | 2.095, 2.093 ms |
| GPT step, tf32, device time | 1.256 ms | 1.262 ms |
| guard rails, full precision, 36 cases, two runs | 8980, 8948 μs | 8969, 8947 μs |

The claims measured halve and the seconds fall by an eighth: each stage's
kernels compile together, but its candidates are still timed one at a time
and the stages run in sequence. On a 256×4096·4096×256 product at full
precision on cuTile alone, the staged search tried 10 of the 14 tiles and
found the exhaustive search's best, three tiles tied within the noise and
each expanded. What was not judged, named: a product whose best tile lies
off the greedy path, which the step's and the guard rails' times would have
shown.

**Masked attention does twice the work: the mask's formula bounds the
sweep, and is adopted.** On trial was the generator visiting every tile of
a product's sweep where a mask rules whole tiles out
(`ext/cuTileExt/build.jl`). The challenger, FlexAttention's block mask
(`torch/_inductor/kernel/flex_attention.py`): the key blocks a mask rules
out entirely are skipped, found by evaluating the mask on blocks. Here the
mask is a formula, so the planner reads it: a value `ifelse(cond, x,
literal)` with `cond` a conjunction of comparisons between index formulas,
or a map of one that is a known number where the mask fails, as the
probabilities of masked scores are zero, carries its formulas and that
number in the view (`src/Compiler/plan/masks.jl`, `masked`). A fold whose
body is that number's identity where the mask fails, in its own term or in
a stored value it loads, sees nothing of a step whose tile fails every
comparison; interval arithmetic on the formulas over the block's indices
bounds the live steps, an interval of the sweep, and the kernel's loop runs
over it (`ext/cuTileExt/mask.jl`, `live_steps`). Judged on the GB10 at
TF32, 64 features, 8 heads, batch 2, the answers agreeing with the
interpreter at 512 positions:

| case | non-causal | causal | ratio |
|---|---|---|---|
| forward, 1024 positions | 195 μs | 145 μs | 0.74 |
| forward, 2048 positions | 771 μs | 457 μs | 0.59 |
| training step, 1024 positions | 3.14 ms | 2.79 ms | 0.89 |
| training step, 2048 positions | 11.95 ms | 10.57 ms | 0.88 |

The forward approaches half at 2048, where the sixteen key steps a query
block would take become eight and a half; at 1024, eight become four and a
half, the diagonal step and the block's fixed cost weighing more. The step
skips in three of its seven kernels: the probabilities' product with the
values, and the two backward products that read the stored, masked
probabilities or their gradient, each from the formula carried with the
stored value; the kernel computing both query and key gradients in one
sweep sees the mask both ways, and runs the union, every step. What is not
judged, named: the step's other kernels, the scores' product and the
resident softmax and its gradient, still visit every tile, since their
sweeps are not along the masked axis or they are no sweep; and the two
WRONG marks the guard rails give TF32 at a sum of 8192 are the tolerance,
not the mask.

**The generator's schedules: a measured set of product tiles wins and is
adopted; neighbours of the other sketches' constants do not, on this
device.** On trial were the cuTile generator's tiles, splits and occupancy
from six constants measured once on one device and a decision tree over
them (`ext/cuTileExt/cuTileExt.jl`, `default_tiles`;
`ext/cuTileExt/contract.jl`, `product_tiles`). The challenger, tinygrad's
BEAM search (`tinygrad/engine/search.py`), the small version: a fixed set of
options per kernel, each compiled and timed on the device, the fastest
kept. For products, the generator now claims a group under each tile of a
set (four output tiles and two depths per class, two and three for a
product that recomputes a fold, with and without split-K where the grid is
small), and the cover measures every claim of the implementation whose
claim it ranks best, since the estimate cannot rank tiles of one product;
unmeasured, each implementation stands by its first claim, the constants'
tile. The tuning record keeps what was found. Judged on
the GB10 by measured time, the same plans agreeing with the interpreter:

| case | before | after |
|---|---|---|
| GPT step, 4 layers, T=64, B=16, tf32, steady | 1.914 ms | 1.382 ms |
| GPT step, full precision, steady | 2.291 ms | 2.190 ms |
| attention's weighted sum, tf32, one kernel | 77 μs | 22.7 μs |
| guard rails, full precision, 36 cases | 8937 μs | 8957 μs |
| guard rails, tf32 | 6255 μs | 6249 μs |
| GPT cold preparation, full and tf32 | 71 s, 76 s | 142 s, 156 s |

The cold preparation doubles: every tile of every product is compiled and
timed once per device and shape, which the record then remembers. For the
other sketches, neighbours of each constant (the elements of a pointwise or
full tile, what a resident tile packs and its occupancy, a streamed
column's rows per step, a streamed row's columns, a split sum's ways) were
claimed and measured the same way: the guard rails came to 8945 μs against
8937, a few small kernels twenty percent faster and as many twenty percent
slower under measurement, and the one occupancy neighbour measured four
times slower than the constant. Not adopted; the patch is kept with the
session. What was not judged, named: a device the constants were not
measured on, where the neighbours are the only way the constants would be
corrected, and the staged search (output tile first, then depth, then
split) that would cut the cold cost by half.

**The constants of the cost model: the fit does not win yet, and is not
adopted.** On trial were the constants a kernel's estimate is made of,
each measured at a few shapes: a package's product line, a memory line, the
seconds per position of each scalar function in each regime, the device's
share from a block count, the overlap of memory and compute
(`src/Compiler/cover/cost.jl`, `seconds`). The challenger, after the
cost model of Halide's Adams autoscheduler (`src/autoschedulers/adams2019`):
the estimate as a sum of its terms with non-negative coefficients fitted to
the tuning record, each measured launch's error relative to its seconds,
drawn toward the prior, with the terms kept beside each measurement. Judged
on the GB10 over the 46 launches the coverage compositions measure, held
out one at a time:

| estimate | mean relative error | median | worst | within 1.5× |
|---|---|---|---|---|
| the constants | 0.359 | 0.238 | 1.43 | 33 of 46 |
| the fit, held out | 0.357 | 0.339 | 1.07 | 35 of 46 |

The worst misses are one kind of kernel: a product of sixteen blocks whose
sweep applies an exponential or a softcap to each stored score, measured at
82 μs where the estimate says 17 at tf32, and at 129 μs where it says 315
at full precision. The same kernel costs about the same in both precisions,
and the per-class table says otherwise: what a function adds to a product
at the calibration shape is not what it costs in a sweep of sixteen blocks.
A term for the serial steps each block takes was offered and given weight
zero, since the same step count is over-priced in one precision and
under-priced in the other. The constraint, named: 46 launches of six
compositions cannot fit nine coefficients, and the misses need a term the
record does not yet discriminate. The entry reopens when the generator's
schedule trial has filled the record with many measured schedules per
group; the fit, the held-out test and the terms file are kept as a patch
with the session, not in the code.

**The cost of a kernel: a measured table of scalar functions, in three
regimes, is adopted.** On trial were estimates that priced a product by its
flops on a fitted line and a kernel's bytes at a bandwidth, and pointwise
work not at all (`src/Compiler/cover/cost.jl`, `seconds`). Where a
product's sweep applies a tanh or a SiLU to each score, the estimate chose
to store the scores, and the measurement said to recompute them. The
challenger, XLA's GPU performance model (`xla/service/gpu/model/`), prices
each elementwise op by a per-op cycle count and combines memory and compute
as the larger plus a twentieth of the smaller. Adopted as a table of seconds
per position for each scalar function, measured on the device on first need
and kept in the rates file: streamed, as what eight applications add to a
fold; swept, as what computing a product's factor by the function adds to
the product; inner, the same for a product that recomputes the fold the
function is applied to. The last two per product class, since what a
function adds to a tf32 product's sweep is a fifth of what it adds to an
FP32 one. The generator reports which functions each kernel applies, at how
many positions, in which regime. Judged by the estimate test on the GB10,
each comparison's two sides estimated against measured, in μs:

| composition, precision | before | after | decision before, after |
|---|---|---|---|
| softcap attention, full | 66/154 vs 358/164 | 337/203 vs 356/163 | stored, wrong; streams |
| SiLU attention (HSTU), full | 66/307 vs 300/135 | a close call, measured | stored, wrong; streams |
| SiLU attention (HSTU), tf32 | 20/67 vs 51/36 | a close call, measured | stored, wrong; streams |
| attention, full | 66/154 vs 97/128 | 76/171 vs 96/127 | streams, both |
| softcap attention, tf32 | measured | 121/34 vs 408/54 | streams, both |
| HSTU step, full, forward | 144/771 vs 120/568 | 163/848 vs 119/559 | stored, both |

What the challenger's model does not see, named: a function's price per
position is one constant per regime and class, measured at one shape at full
occupancy, and the HSTU step's recomputing kernels and the softcap's tf32
kernels run at other shapes and occupancies, where the estimate misses by up
to three times while the decision stands. That is the constants' trial. The
device's division and square root cost twenty times its exponential in the
generated code, which the table now says rather than hides. The table costs
a minute per precision to measure on a cold cache, each function under its
reference product, which a fresh tuning directory, as the test suite uses,
pays at the start.

**Store or recompute across forward and backward: the min-cut partition
wins, and is adopted.** On trial was the cover deciding store against
recompute one proposal at a time, by estimate (`src/Compiler/cover/cover.jl`,
`cover`), which could not express recomputing a map in the backward from a
smaller saved value at all. The challenger, PyTorch's rematerialization
partitioner (`torch/_functorch/partitioners.py`), read in full: a minimum cut
of the joint graph with bytes as the capacity of saving a value, infinite
edges for reads, a source feeding what may not be recomputed, a sink
draining what the backward reads, and recomputation counted as free.
Implemented as `src/Compiler/plan/partition.jl` on the forward-backward
boundary, with Tempest's bytes, folds and opaque work banned, maps
recomputable, a map a backward product reads as a factor banned, and the
cut pinned into the planner; the cover still prices folds. Judged by
measured step time on the GB10, every plan agreeing with the interpreter:

| step | stored, before | stored, after | time, before | time, after |
|---|---|---|---|---|
| SwiGLU block | 62.0 MiB | 38.0 MiB | 1609 μs | 1324 μs |
| norm, SwiGLU, residual | 74.0 MiB | 50.0 MiB | 1552 μs | 1281 μs |
| attention | 10.5 MiB | 10.5 MiB | 212 μs | 210 μs |
| tanh MLP, residual | 28.0 MiB | 28.0 MiB | 654 μs | 660 μs |
| GPT, 4 layers, T=64, B=16, steady | | 4 kernels fewer | 2.450 ms | 2.279 ms |

The first measurement lost by two to six times: the planner's rule that
maps of a recomputed value are recomputed with it, written for folds,
cascaded a recomputed map into a backward product's factor, which cuBLAS
cannot claim and the generator runs at seven times the cost. Limiting the
cascade to folds was the whole difference. What the challenger's objective
does not see, named: bytes stand for time only where a recomputed map lands
in a kernel that absorbs it, which Tempest's products do not; the ban on
product factors is the constraint, and the cost-model trial is where it
would be priced instead of banned.
