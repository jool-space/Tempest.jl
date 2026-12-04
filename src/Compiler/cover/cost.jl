# What a launch costs: the device's rates, each package's line for products of
# a class and its memory, the link from one device to another, and the
# seconds of a launch's work on them, after XLA's GPU performance model. The
# rates are the device's as it reports them (`device_rates`); lines,
# memories, links and the price of each scalar function are measured on
# first need (see calibrate.jl) and kept in the rates file beside the tuning
# record.

"""
A device's rates for estimates: seconds per launch in a captured graph, bytes
per second from memory for a launch that moves at most `cache` bytes and for
one that moves more, the blocks that fill the device, and the relative margin
within which two measurements tie.
"""
struct Rates
    launch::Float64
    cached::Float64
    bandwidth::Float64
    cache::Float64
    blocks::Int
    noise::Float64
end

"""
A package's products of one class: a launch of `flops`, `recomputed` of them
in folds it recomputes inside the products, takes `latency + flops / rate`
seconds; when its blocks split the sums among them, the products take `split`
and the recomputed flops `recompute`. A borrowed line is another package's,
for a package that claims no reference product.
"""
struct Line
    latency::Float64
    rate::Float64
    split::Float64
    recompute::Float64
    borrowed::Bool
end

"""
A package's memory: a launch that moves `bytes` within the cache takes
`latency + bytes / bandwidth` seconds, and one whose blocks sweep `steps`
tiles one after another at least `latency + waves * steps * (step +
loaded / block)`, a step waiting for what a block loads in it, `loaded`
bytes, at the rate one block reaches, `block` bytes a second, in each wave
of the blocks the device runs at once (see `seconds`). Two such launches'
estimates are told apart beyond `error`, the factor the fit of their form
leaves unexplained (see `fit_step!`). A step of a fold a block recomputes
apart takes `refold` (see `fit_refold!`). Each block a launch states takes
`start` to start, whatever it computes (see `fit_start!`).
"""
struct Memory
    latency::Float64
    bandwidth::Float64
    step::Float64
    block::Float64
    error::Float64
    refold::Float64
    start::Float64
end

"""
The link from one device to another, the way a crossing between them takes
(see `crossing`): a crossing of `bytes` takes `latency + bytes / rate`
seconds (see `link!`).
"""
struct Link
    latency::Float64
    rate::Float64
end

crossing_seconds(link::Link, bytes) = link.latency + bytes / link.rate

# A launch of fewer blocks than the device runs at once computes on that
# share of the device, a block on a multiprocessor. A launch whose blocks
# sweep in steps (see `Work`) moves its bytes at the memory's bandwidth, each
# run of them reaching one sector more than its bytes (see `SECTOR_BYTES`),
# and no faster than its steps: a block waits on a step's loads at a time,
# the step's latency and its bytes, each run with its sector, at the rate
# one block reaches, and the device runs a block on each multiprocessor at
# once, its blocks in waves of `Rates.blocks`: a multiprocessor holds one
# or two of the generator's stepped blocks, as tileiras gives each thread
# 255 registers and stages a block's steps in 13 to 92 KB of shared memory
# (GB10's built projections), one at the steps that run fastest. Of the
# 4B's projections and Float32 ones, timed alone at every tile the
# generator offers, the form ranks 0.5% of the pairs apart by more than
# 1.25 the wrong way on GB10 and 9.4% on the RTX 6000 Ada, most of them
# where a launch keeps fewer blocks than multiprocessors busy, which run
# slower than its steps say. A launch that states no steps moves its bytes
# on its share of the device: a product's sweep, priced by its line, and
# the floor's items, each sweeping its fold a position at a time.

"Whether the stepped form prices launch `w` (see `seconds`): one whose blocks sweep more than one step."
stepped(w::Work) = w.steps > 1
# Memory time and compute time overlap all but a little: the combination is
# the larger plus a share of the smaller (XLA's GPU performance model uses
# 0.05 of the smaller, chosen empirically).
const OVERLAP = 0.05

function seconds(w::Work, r::Rates, memory::Memory, line, price = (regime, f) -> 0.0)
    share = min(1.0, w.blocks / r.blocks)
    in_steps = stepped(w)
    sectors = in_steps ? w.steps * w.blocks * sum(((run, b),) -> b / run * SECTOR_BYTES, w.step_runs; init = 0.0) : 0.0
    # What blocks read again comes from the cache, at the rate of a launch
    # whose bytes fit it, where the cache holds all that the blocks the
    # device runs at once come back to, their share of each (see `Reread`);
    # where it does not, the cache has let go of it by the time they read it
    # again, and it comes from memory. So do partial results one launch
    # passes to the next, where they fit.
    held = sum(x -> x.held * min(1.0, r.blocks / x.among), w.rereads; init = 0.0)
    reread = sum(x -> x.bytes, w.rereads; init = 0.0) / (held <= r.cache ? r.cached : r.bandwidth)
    passed = w.passed / (w.passed <= r.cache ? r.cached : r.bandwidth)
    moved = w.bytes + sectors
    memory_seconds = memory.latency + (moved / (moved <= r.cache ? memory.bandwidth : r.bandwidth) + reread + passed) / (in_steps ? 1.0 : share)
    # Elementwise work: each function at its positions, at the seconds per
    # position measured for it on the device, in the regime it is applied in.
    cost(regime, pairs) = sum(((f, n),) -> n * price(regime, f), pairs; init = 0.0)
    elementwise = (cost(:streamed, w.applied) + cost(:swept, w.swept) + cost(:inner, w.inner)) / share
    products = w.flops + w.recomputed == 0 ? 0.0 :
        line.latency + (w.split ? w.flops / line.split + w.recomputed / line.recompute : (w.flops + w.recomputed) / line.rate) / share
    # A launch of many more blocks than the device runs at once takes its
    # blocks' starts, however little each computes: on the GB10 a map of
    # 8192×16 as 131,072 blocks of an element took 115 μs where 128 blocks
    # of 1024 took 4, and of 65536×16 913 μs where 18, the same 0.87 ns a
    # block under a body of 32 functions as under one. Qwen3.5-4B's
    # gradient stored a factor by such a kernel, 190 μs for the 6.6
    # estimated, where its tile of 1024 took 8.
    starting = isfinite(w.blocks) ? w.blocks * memory.start : 0.0
    compute = products + elementwise + starting
    # A sweep of many steps waits on each step's loads and on the chain of
    # functions it computes on them, one step after another, while the
    # blocks sweep side by side, a wave at a time: its time is the steps',
    # however few bytes each step moves (see `Work`).
    loaded = sum(((run, b),) -> b + b / run * SECTOR_BYTES, w.step_runs; init = 0.0)
    waves = in_steps ? ceil(w.blocks / r.blocks) : 0.0
    stepping = !in_steps ? 0.0 : memory.latency + waves * w.steps * (memory.step + loaded / memory.block) + cost(:stepped, w.stepped)
    longest = max(memory_seconds, compute, stepping)
    # A fold a block recomputes waits on its own loads, step by step, before
    # the block goes on (see `Work`): its steps add to the rest, each at the
    # step a sweep took before sweeps were priced by their loads (see
    # `fit_refold!`), about thirteen times what a refold's step takes on
    # GB10, standing until recomputed work is priced inside its launch.
    refolding = w.refold_steps * memory.refold
    longest + OVERLAP * (memory_seconds + compute + stepping - longest) + refolding
end

"The class of products of `T` factors: a half type by name, Float32 by the target's precision."
product_class(target::CUDATarget, T) = T <: HalfFloat ? nameof(T) : target.precision
product_class(target, T) = nameof(T)

# The package an implementation is priced as, asked as the protocol is (see
# `options`).
package_name(implementation) = Base.invokelatest(package_of, implementation)

const NOISE = 0.05

# The bytes per second between two devices where a decider does not fit the
# link between them (see `link!`): a copy staged through page-locked host
# memory moved 7.7 GB/s between two RTX A6000s in the trial of the devices.
const LINK = 7.7e9

# A target that cannot measure, or a decider that must not, has nominal
# rates: no latency, one line for every product (see `line!`).
rates(::Target) = Rates(0.0, 2.0e10, 2.0e10, Inf, 1, NOISE)

value_bytes(v::Value) = sizeof(v.eltype) * storage_length(v)

# A fold by key that starts from contents in storage is priced in place, as
# XLA prices a dynamic-update-slice and a scatter (`HloCostAnalysis`): it moves
# the elements it combines, a write writing them and a sum reading them too,
# and none of the contents it starts from.
starts_from_storage(graph, v) = keyed(graph, v) && graph.values[v].definition.into isa Read

function combined_bytes(val::Value)
    d = val.definition
    (d.fold isa Overwrite ? 1 : 2) * sizeof(val.eltype) * prod(d.iteration::Tuple{Vararg{Int}}; init = 1)
end

# A recurrence's floor kernel: an item per position of its parallel axes,
# loading what each member's term reads at every point it computes the
# member, a recomputed fold's body at each of its own positions too. The
# bytes are counted in floating point: folds recomputed one inside another
# multiply their extents, six products of 1024 columns past what an Int
# holds, and a count wrapped below zero priced the kernel under any other.
function recurrence_floor_estimate(p::Plan, g::Group)
    (; axis, parallel, places) = g.kind.recurring
    points(m) = prod(k -> k == axis || any(e -> mentions(e, k), places[m]) ? g.domain[k] : 1, eachindex(g.domain); init = 1)
    items = prod(k -> g.domain[k], parallel; init = 1)
    known = Dict{Term, Float64}()
    [Work(sum(m -> points(m) * loaded_bytes(g.terms[m], p.graph, known), g.outputs; init = 0.0) + group_bytes(p, g); blocks = items / 256)]
end

# The bytes a term loads, a load counted on each path that reaches it. Each
# subterm's are found once (`known`), as a term reaches one along many paths
# (see `IR.revalued`).
loaded_bytes(t::Term, graph, known) = get!(() -> loaded_bytes_parts(t, graph, known), known, t)
loaded_bytes_parts(t::Load, graph, known) = Float64(sizeof(graph.values[t.value].eltype))
loaded_bytes_parts(t::Recomputed, graph, known) = prod(Float64, t.extents; init = 1.0) * loaded_bytes(t.body, graph, known)
loaded_bytes_parts(t::Apply, graph, known) = sum(a -> loaded_bytes(a, graph, known), t.args; init = 0.0)
loaded_bytes_parts(t::Term, graph, known) = 0.0

"Bytes a group moves: what it reads from storage once, and what it writes."
function group_bytes(p::Plan, g::Group, reads::Set{Int} = group_reads(p.graph, g))
    graph = p.graph
    loaded(a) = any(m -> haskey(g.terms, m) && a in stored_reads(g.terms[m]) ||
        haskey(g.guards, m) && a in stored_reads(g.guards[m]) || a in key_reads(graph, m), members(g))
    for v in members(g)
        starts_from_storage(graph, v) || continue
        a = graph.values[v].definition.into.value
        loaded(a) || delete!(reads, a)
    end
    written_bytes(v) = !p.stored[v] ? 0 : starts_from_storage(graph, v) ? combined_bytes(graph.values[v]) : value_bytes(graph.values[v])
    found = GroupLoads(graph, g)
    Float64(sum(v -> read_bytes(p, g, found, v), reads; init = 0) + sum(written_bytes, members(g); init = 0))
end

"""
What `read_bytes` asks of a group's terms, found once for every value the
group reads: whether every member has a term, the values a fold by key's
key reads, those an index gathers from, and each value's loads. Asked of
each value afresh, a sum of many values, as a gradient of an input many
branches read, walked its whole term once for each.
"""
struct GroupLoads
    termed::Bool
    keys::Set{Int}
    gathered::Set{Int}
    loading::Dict{Int, Vector{Load}}
end

function GroupLoads(graph, g::Group)
    termed = all(m -> haskey(g.terms, m), members(g))
    keys = Set{Int}(v for m in members(g) for v in key_reads(graph, m))
    gathered, loading = Set{Int}(), Dict{Int, Vector{Load}}()
    termed || return GroupLoads(termed, keys, gathered, loading)
    terms = [g.terms[m] for m in members(g)]
    for s in subterms(terms; nested = true)
        s isa Load && foreach(e -> union!(gathered, indirect_values(e)), s.index)
        s isa Ix && union!(gathered, indirect_values(s.expr))
    end
    for t in terms, l in loads(t)
        push!(get!(() -> Load[], loading, l.value), l)
    end
    GroupLoads(termed, keys, gathered, loading)
end

# The bytes of value `v` group `g` reads, by what it loads (`found`): where
# its loads reach, a step's slice of a value along the steps say, when the
# group only loads it; whole when the group gathers from it or reads it
# otherwise.
function read_bytes(p::Plan, g::Group, found::GroupLoads, v)
    val = p.graph.values[v]
    found.termed && !(v in found.keys) || return value_bytes(val)
    v in found.gathered && return value_bytes(val)
    ts = get(found.loading, v, Load[])
    isempty(ts) && return value_bytes(val)
    sizeof(val.eltype) * min(storage_length(val), reached_elements(ts, val.dims, Domain(g.domain); run = sector_elements(val.eltype)))
end

# The floor reads each value a member loads at every point of the domain,
# one item a thread; a fold's or a scan's item sweeps the axes it folds
# along. A value a member loads at several positions of a point, a stencil's
# neighbours, is read from memory once: its other loads find it in the
# cache, where neighbouring items brought it. A fold a point recomputes it
# sweeps at each of its positions, and reads its body's values again at
# every position past the one counted (see `refold_visits`), what
# neighbouring items read too (see `Reread`); a load whose index does not
# move with the items' first axis is one read for the `lanes` items side by
# side along it (see `floor_lanes`). Each column's sum of squares over 2304
# rows recomputed at each of 2304×512 elements took 1.44 ms on GB10, priced
# at 0.04 for reading each value once a point, at 19.9 for each lane's
# reads, and at 0.65 for a warp's. Where the target splits a reduction's
# items (`split`, see `Split`), the lanes of their parts share the device,
# and each phase of folds is a launch more.
floor_estimate(p::Plan, g::Group, split = (items, positions, adjacent) -> nothing, lanes = 1) = floor_estimate(g.kind, p, g, split, lanes)
floor_estimate(::RecurrenceKind, p::Plan, g::Group, split, lanes) = recurrence_floor_estimate(p, g)

# A crossing's work is the bytes it reads and writes; it is priced over the
# link between its devices (see `floor_seconds`).
function floor_estimate(::Union{ReductionKind, ScanKind, PointwiseKind, CrossingKind}, p::Plan, g::Group, split, lanes)
    points = prod(g.domain; init = 1)
    loaded(m) = unique(l.value for l in loads(g.terms[m]))
    per_point = sum(m -> sum(v -> sizeof(p.graph.values[v].eltype), loaded(m); init = 0), members(g); init = 0)
    bytes = Float64(points * per_point) + group_bytes(p, g)
    folds = unique(t for m in members(g) for t in subterms((g.terms[m],)) if t isa Recomputed)
    folded = unique(l.value for t in folds for l in loads(t.body))
    held = sum(v -> Float64(value_bytes(p.graph.values[v])), folded; init = 0.0)
    # A group of maps has no primary axes: its items are its points.
    kept = kept_dims(g.domain, primary_axes(p.graph, g))
    items = prod(kept; init = 1)
    s = group_split(p.graph, g, split)
    first_axis = findfirst(>(1), kept)
    side = first_axis === nothing ? 1 : min(kept[first_axis], s === nothing ? lanes : s.side)
    again = points * sum(t -> refold_visits(t, p.graph, first_axis, side), folds; init = 0.0)
    blocks = s === nothing ? items / 256 : items * s.parts * s.lanes / 256
    rereads = again > 0 ? [Reread(again, held, blocks)] : Reread[]
    s === nothing && return [Work(bytes; rereads, blocks)]
    phases = length(unique(g.phase[r] for r in g.reductions if primary(p.graph, g, r)))
    [Work(bytes; rereads, blocks); [Work(0.0; blocks) for _ in 1:phases]]
end

# The bytes a point reads of recomputed fold `t` past the one read of each
# value the floor counts it (see `floor_estimate`): its body's values at
# each of its positions, a fold recomputed inside it at each of that fold's,
# a value no load of which mentions `axis` read once by `lanes` points.
refold_visits(t::Recomputed, graph, axis, lanes) =
    max(0.0, fold_visits(t, graph, axis, lanes) - sum(v -> sizeof(graph.values[v].eltype), unique(l.value for l in loads(t.body)); init = 0))

function fold_visits(t::Recomputed, graph, axis, lanes)
    within = subterms((t.body,))
    direct = [l for l in within if l isa Load]
    shared(v) = axis === nothing || !any(l -> l.value == v && mentions(l, axis), direct)
    read(v) = sizeof(graph.values[v].eltype) / (shared(v) ? lanes : 1)
    prod(Float64, t.extents; init = 1.0) * (sum(read, unique(l.value for l in direct); init = 0.0) +
        sum(f -> fold_visits(f, graph, axis, lanes), (f for f in within if f isa Recomputed); init = 0.0))
end
