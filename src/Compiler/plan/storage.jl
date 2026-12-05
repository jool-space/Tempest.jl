# Storage, the last step of the decision procedure: where each stored value
# lives. Inputs, constants and results have storage of their own. Every other
# stored value lives in a slot, and a value takes a slot only where every
# kernel that used what it held runs before the one that writes it by the
# program's own order (see `plan_order`): on one stream earlier, or before it
# through the values it reads. Storage so never orders two streams the
# program leaves apart, which would hold a crossing back until the kernels of
# a device it does not need have run, or a device until a crossing has; on
# one device, whose kernels are one stream, values whose lifetimes do not
# overlap share a slot.
# A result that replaces an argument is written into the argument's storage
# where the kernel that writes it reads the argument only at the address it
# writes; it is staged otherwise, in storage of its own and copied after the
# last kernel. A fold by key that starts from contents nothing reads after it
# takes their storage, so that its kernel writes only the elements it
# combines, as an append to a cache writes one position: a result written
# from an argument it replaces, through such folds, is the argument's storage.
# A value its kernel writes where it reads, for the last time, a value of its
# size takes that value's slot, as each sum of a gradient accumulating over a
# value's uses takes the last one's.

"""
    Storage

Where a plan's stored values live: for each value, the kernels from the one
that writes it to the last that reads it (`lifetimes`) and its slot (`slots`,
zero for a value with storage of its own); the bytes of each slot (`sizes`)
and the device it is on (`devices`, see `with_devices`), whose values alone
it holds.
`donated` holds the results written into the storage of the arguments they
replace and `staged` those copied there after the last kernel, each as
`result value => argument value`; `overwrites` the folds by key written over
the storage of the contents they start from, as `fold value => value`; and
`reused` the values written over the slot of a value their kernel reads last,
as `value => value`.
"""
struct Storage
    lifetimes::Vector{UnitRange{Int}}
    slots::Vector{Int}
    sizes::Vector{Int}
    devices::Vector{Int}
    donated::Vector{Pair{Int, Int}}
    staged::Vector{Pair{Int, Int}}
    overwrites::Vector{Pair{Int, Int}}
    reused::Vector{Pair{Int, Int}}
end

"""
    storage(plan, replaces = [], in_place = k -> true, seconds = k -> 0.0) -> (plan, order, storage)

The plan's storage, and the plan with its kernels in the order they run (the
plan's kernel `order[k]` runs `k`th), kernel `k` estimated to take
`seconds(k)` (see `run_order`). `replaces` pairs result values with the
argument values they replace; `in_place(k)` says whether the realization of
kernel `k` reads each element a set of outputs needs before it writes any of
them. A kernel that writes a result into an argument's storage, or a fold by
key over the contents it starts from, runs after the other kernels that read
them, when the plan allows it and a kernel it would so run after is on its
stream or before it already. Slots are assigned in the order of kernels:
each value takes the smallest slot free for its kernel that fits it, or else
grows the largest free slot, or else a new one; a slot is free for a kernel
once every kernel using what it holds runs before it (see `plan_order`).
"""
Base.@nospecializeinfer function storage(p::Plan, replaces = Pair{Int, Int}[], @nospecialize(in_place = k -> true), @nospecialize(seconds = k -> 0.0))
    reads = [group_reads(p.graph, g) for g in p.groups]
    writes = overwriting(p, reads, replaces, in_place)
    order = run_order(writes.needs, writes.streams, Float64[seconds(k) for k in eachindex(p.groups)])
    position = invperm(order)
    ordered = Plan(p.graph, p.stored, p.groups[order], map(o -> o == 0 ? 0 : position[o], p.owner))
    reading = [sort!(collect(reads[j])) for j in order]
    placed = slotting(ordered, reading, order, writes.overwrites, in_place)
    ordered, order, Storage(placed.lifetimes, placed.slots, placed.pool.sizes, placed.pool.devices, writes.donated, writes.staged,
        writes.overwrites, placed.reused)
end

# The kernel-level dependency state `overwriting` and `split_keyed_cycles!`
# share: the kernels each kernel needs (`needs`), those that need each
# (`after`), the kernels that read each value (`readers`), and each kernel's
# stream (`streams`). When `only_readers` is a `Set{Int}`, `readers` is
# populated only for values in that set.
function kernel_order_state(graph::IndexGraph, groups::Vector{Group}, owner::Vector{Int}, reads; only_readers::Union{Nothing, Set{Int}} = nothing)
    n = length(groups)
    needs = Vector{Set{Int}}(undef, n)
    readers = Dict{Int, Vector{Int}}()
    after = [Int[] for _ in 1:n]
    for k in 1:n
        rs = reads[k]
        nk = Set{Int}()
        for r in rs
            d = owner[r]
            if d > 0 && d != k && !(d in nk)
                push!(nk, d)
                push!(after[d], k)
            end
            if only_readers === nothing || r in only_readers
                push!(get!(() -> Int[], readers, r), k)
            end
        end
        needs[k] = nk
    end
    streams = if isempty(graph.devices) || allequal(graph.devices)
        d0 = isempty(graph.devices) ? 1 : first(graph.devices)
        fill((d0, d0), n)
    else
        [isempty(members(g)) ? (0, 0) : (g.kind isa CrossingKind ? graph.devices[crossed_from(graph, only(g.outputs))] : graph.devices[first(members(g))],
            graph.devices[first(members(g))]) for g in groups]
    end
    (; needs, after, readers, streams)
end

kernel_order_state(p::Plan, reads = [group_reads(p.graph, g) for g in p.groups]; only_readers = nothing) =
    kernel_order_state(p.graph, p.groups, p.owner, reads; only_readers)

# The kernels on kernel `k`'s stream that read value `a` and are not yet
# ordered before `k`, where `k` can run after every other kernel that reads
# `a`; nothing where one on its stream runs after `k` already (which would make
# kernels need each other in a cycle), or one on another stream does not run
# before `k` already (which would hold one stream for another by storage
# alone). The needs are acyclic, so a cycle would pass through `k`, and only
# what runs after `k` is walked.
function readers_to_precede(state, k, a)
    (; needs, after, readers, streams) = state
    readers_on_other_streams = Int[]
    readers_on_stream = Int[]
    for j in get(readers, a, Int[])
        j == k || j in needs[k] || push!(streams[j] == streams[k] ? readers_on_stream : readers_on_other_streams, j)
    end
    all(j -> runs_after(after, j, [k]), readers_on_other_streams) || return nothing
    isempty(readers_on_stream) && return readers_on_stream
    runs_after(after, k, readers_on_stream) && return nothing
    readers_on_stream
end

can_run_after_readers(state, k, a) = readers_to_precede(state, k, a) !== nothing

# Kernel `k` made to run after every other kernel that reads value `a`, when
# `readers_to_precede` allows it: whether it was. Each kernel `k` now needs is
# recorded in `added`, for `undo!`.
function run_after_readers!(state, added, k, a)
    readers_on_stream = readers_to_precede(state, k, a)
    readers_on_stream === nothing && return false
    for j in readers_on_stream
        push!(state.needs[k], j)
        push!(state.after[j], k)
        push!(added, k => j)
    end
    true
end

# What kernels of `p` write over storage they or others read, kernel `k`
# reading the values `reads[k]`, and the needs that order them so: each
# kernel's stream, the kernels each needs, the results written into the
# arguments they replace (`donated`) and those copied there after the last
# kernel (`staged`), and the folds by key written over the contents they
# start from (`overwrites`).
Base.@nospecializeinfer function overwriting(p::Plan, reads, replaces, @nospecialize(in_place))
    graph = p.graph
    state = kernel_order_state(p, reads)
    (; needs, after, streams) = state
    results = result_value_set(graph)
    base(v) = p.owner[v] > 0 ? overwritable(graph, p.groups[p.owner[v]], v) : nothing
    overwrites, overwritten, bases = Pair{Int, Int}[], Set{Int}(), Set{Int}()
    undo!(added) = foreach(((k, j),) -> (delete!(needs[k], j); pop!(after[j])), Iterators.reverse(added))
    # Each fold by key of `pairs` writes over its value, if the kernels can run
    # in an order where it does so after every other kernel reading the value.
    function overwrite!(pairs)
        any(((v, b),) -> v in overwritten || b in bases, pairs) && return false
        added = Pair{Int, Int}[]
        for (v, b) in pairs
            run_after_readers!(state, added, p.owner[v], b) && continue
            undo!(added)
            return false
        end
        append!(overwrites, pairs)
        foreach(((v, b),) -> (push!(overwritten, v); push!(bases, b)), pairs)
        true
    end
    donated, staged, taking = Pair{Int, Int}[], Pair{Int, Int}[], Set{Int}()
    for (r, a) in replaces
        r == a && continue
        # Folds by key from the argument to the result, each over the last.
        chain, v, b = Pair{Int, Int}[], r, base(r)
        while b !== nothing && b != a && !(b in results)
            push!(chain, v => b)
            v, b = b, base(b)
        end
        if b == a && overwrite!([chain; v => a])
            push!(donated, r => a)
            push!(taking, r)
            continue
        end
        k = p.owner[r]
        if k > 0 && !(r in taking) && in_place(k) && writes_over(graph, p.groups[k], r, a) && run_after_readers!(state, Pair{Int, Int}[], k, a)
            push!(donated, r => a)
            push!(taking, r)
            continue
        end
        push!(staged, r => a)
    end
    for v in eachindex(graph.values)
        b = base(v)
        b === nothing || v in results || b in results || p.owner[b] == 0 || overwrite!([v => b])
    end
    (; needs, streams, donated, staged, overwrites)
end

# Folds by key that `overwriting` considers for in-place overwrite, in
# deterministic order: chains from a result through `overwritable` folds to an
# argument (`Input`), and internal folds over a value the plan owns (neither a
# result). Because the planner has no `result => argument` pairs, a result chain
# ending at an argument is a candidate whether or not that result replaces it.
function keyed_overwrite_candidates(graph::IndexGraph, groups::Vector{Group}, owner::Vector{Int})
    results = result_value_set(graph)
    base(v) = owner[v] > 0 ? overwritable(graph, groups[owner[v]], v) : nothing
    candidates = Pair{Int, Int}[]
    seen = Set{Int}()
    function add!(v, b)
        v in seen && return
        push!(seen, v)
        push!(candidates, v => b)
    end
    for o in graph.results
        o isa Read || continue
        r = o.value
        chain, v, b = Pair{Int, Int}[], r, base(r)
        while b !== nothing
            push!(chain, v => b)
            if graph.values[b].definition isa Input
                for pair in chain
                    add!(pair.first, pair.second)
                end
                break
            end
            b in results && break
            v, b = b, base(b)
        end
    end
    for g in groups, v in g.reductions
        keyed(graph, v) || continue
        v in results && continue
        b = overwritable(graph, g, v)
        (b === nothing || b in results || owner[b] == 0) && continue
        add!(v, b)
    end
    candidates
end

# Whether fold by key `v`'s operand or guard reaches an unstored fold of its
# group `g` without passing a stored value.
function reaches_unstored_fold(graph::IndexGraph, stored::Vector{Bool}, g::Group, v::Int)
    unstored_folds = Set(r for r in g.reductions if r != v && !stored[r])
    isempty(unstored_folds) && return false
    d = graph.values[v].definition::Keyed
    seen = Set{Int}()
    pending = Int[]
    function enqueue!(o)
        for r in gathered_values(o)
            r in unstored_folds && return true
        end
        if o isa Read
            r = o.value
            r in unstored_folds && return true
            if !stored[r] && !(r in seen)
                push!(seen, r)
                push!(pending, r)
            end
        end
        false
    end
    enqueue!(d.operand) && return true
    d.guard !== nothing && enqueue!(d.guard) && return true
    while !isempty(pending)
        for o in operands(graph.values[pop!(pending)].definition)
            enqueue!(o) && return true
        end
    end
    false
end

# Group `g` with fold by key `v` removed; becomes `PointwiseKind` if no folds remain.
function without_keyed(g::Group, v::Int)
    reds = filter(!=(v), g.reductions)
    outs = copy(g.outputs)
    terms = Dict{Int, Term}(m => t for (m, t) in g.terms if m != v)
    phase = Dict{Int, Int}(m => ph for (m, ph) in g.phase if m != v)
    guards = Dict{Int, Term}(m => t for (m, t) in g.guards if m != v)
    kind = isempty(reds) ? PointwiseKind() : g.kind
    Group(kind, g.domain, reds, outs, terms, phase, guards)
end

# A singleton reduction group computing fold by key `v` against `cx`'s storage.
function singleton_keyed_group(graph::IndexGraph, cx::Forming, v::Int)
    d = graph.values[v].definition::Keyed
    g = Group(ReductionKind(), d.iteration)
    index = identity_index(g.domain)
    dom = Domain(g.domain)
    t = operand_term(graph, cx, g, d.operand, index, dom)
    gt = d.guard === nothing ? nothing : operand_term(graph, cx, g, d.guard, index, dom)
    push!(g.reductions, v)
    g.terms[v] = t
    gt === nothing || (g.guards[v] = gt)
    g.phase[v] = 1
    g
end

# Split fold by key `v` (overwriting `b`) out of its multi-member group `k`
# into a singleton group `k_v`, keeping the split only if `can_run_after_readers`
# accepts `(k_v, b)` on the split kernel graph.
function try_split_keyed!(graph::IndexGraph, stored::Vector{Bool}, cx::Forming, groups::Vector{Group}, owner::Vector{Int},
        reads::Vector{Set{Int}}, state, relevant::Set{Int}, use_direct::Bool, v::Int, b::Int)
    k = owner[v]
    g = groups[k]
    length(members(g)) > 1 || return false
    reaches_unstored_fold(graph, stored, g, v) && return false
    can_run_after_readers(state, k, b) && return false
    g_rem = without_keyed(g, v)
    g_v = singleton_keyed_group(graph, cx, v)
    r_old = reads[k]
    r_rem = use_direct ? direct_reads(graph, g_rem) : group_reads(graph, g_rem)
    r_v = use_direct ? direct_reads(graph, g_v) : group_reads(graph, g_v)
    k_v = length(groups) + 1
    old_needs_k = copy(state.needs[k])
    v_users = copy(get(state.readers, v, Int[]))
    dropped_k_from = Int[]

    groups[k] = g_rem
    push!(groups, g_v)
    owner[v] = k_v
    reads[k] = r_rem
    push!(reads, r_v)
    push!(state.streams, state.streams[k])
    for x in r_old
        x in relevant && !(x in r_rem) && filter!(!=(k), state.readers[x])
    end
    for x in r_rem
        x in relevant && !(x in r_old) && push!(get!(() -> Int[], state.readers, x), k)
    end
    for x in r_v
        x in relevant && push!(get!(() -> Int[], state.readers, x), k_v)
    end
    for d in old_needs_k
        filter!(!=(k), state.after[d])
    end
    new_needs_k = Set(owner[r] for r in r_rem if owner[r] > 0 && owner[r] != k)
    state.needs[k] = new_needs_k
    for d in new_needs_k
        push!(state.after[d], k)
    end
    needs_v = Set(owner[r] for r in r_v if owner[r] > 0 && owner[r] != k_v)
    push!(state.needs, needs_v)
    push!(state.after, Int[])
    for d in needs_v
        push!(state.after[d], k_v)
    end
    for j in v_users
        push!(state.needs[j], k_v)
        push!(state.after[k_v], j)
        if !any(r -> owner[r] == k, reads[j])
            delete!(state.needs[j], k)
            filter!(!=(j), state.after[k])
            push!(dropped_k_from, j)
        end
    end

    can_run_after_readers(state, k_v, b) && return true

    # The split kernel still cannot run after every reader of `b`: roll back.
    for j in dropped_k_from
        push!(state.needs[j], k)
        push!(state.after[k], j)
    end
    for j in v_users
        delete!(state.needs[j], k_v)
    end
    for d in state.needs[k_v]
        filter!(!=(k_v), state.after[d])
    end
    pop!(state.needs)
    pop!(state.after)
    for d in state.needs[k]
        filter!(!=(k), state.after[d])
    end
    state.needs[k] = old_needs_k
    for d in old_needs_k
        push!(state.after[d], k)
    end
    for x in r_v
        x in relevant && filter!(!=(k_v), state.readers[x])
    end
    for x in r_rem
        x in relevant && !(x in r_old) && filter!(!=(k), state.readers[x])
    end
    for x in r_old
        x in relevant && !(x in r_rem) && push!(state.readers[x], k)
    end
    pop!(state.streams)
    pop!(reads)
    reads[k] = r_old
    owner[v] = k
    pop!(groups)
    groups[k] = g
    false
end

"""
    split_keyed_cycles!(grounds, k::Kernels) -> Bool

Split any overwritable fold by key out of a multi-member kernel in `k` when
fusing it there prevents it from running after every other reader of the
contents it starts from, and splitting it into its own kernel allows
`overwriting`'s order rule (`can_run_after_readers`) to accept it. Storage
(`k.stored`) is unchanged: a fold whose term reaches an unstored fold of its
kernel without passing a stored value stays where it is.
"""
function split_keyed_cycles!(grounds::Grounds, k::Kernels)
    graph, stored, groups, owner = grounds.graph, k.stored, k.groups, k.owner
    has_multi_keyed(gs) = any(g -> length(members(g)) > 1 && any(r -> keyed(graph, r), g.reductions), gs)
    has_multi_keyed(groups) || return false
    candidates = keyed_overwrite_candidates(graph, groups, owner)
    splittable = filter(((v, _),) -> (g = groups[owner[v]]; length(members(g)) > 1 && !reaches_unstored_fold(graph, stored, g, v)), candidates)
    isempty(splittable) && return false

    has_crossings = any(v -> v.definition isa Crossed, graph.values)
    relevant = Set{Int}()
    any_int_base = false
    for g in groups, r in g.reductions
        keyed(graph, r) || continue
        push!(relevant, r)
        into = graph.values[r].definition.into
        if into isa Read
            push!(relevant, into.value)
            graph.values[into.value].eltype <: Integer && (any_int_base = true)
        end
    end
    # Mask reads are always Integer inputs, constants, or Crossed copies of them.
    # Without crossings or Integer bases, `direct_reads` (already cached in
    # `k.reads`) gives the exact same `needs`, `after`, and `readers[b]` as
    # `group_reads`, avoiding `masked`/`observed` analysis during cover trials.
    use_direct = !has_crossings && !any_int_base
    reads = use_direct ?
        Set{Int}[get!(() -> direct_reads(graph, groups[j]), k.reads, j) for j in eachindex(groups)] :
        Set{Int}[group_reads(graph, g) for g in groups]
    state = kernel_order_state(graph, groups, owner, reads; only_readers = relevant)
    cx = Plain(Kernels(stored, grounds.up))
    changed = false
    while true
        split_any = false
        for (v, b) in splittable
            k_old = owner[v]
            if try_split_keyed!(graph, stored, cx, groups, owner, reads, state, relevant, use_direct, v, b)
                split_any = true
                changed = true
                k_new = owner[v]
                if use_direct
                    k.reads[k_old] = reads[k_old]
                    k.reads[k_new] = reads[k_new]
                else
                    delete!(k.reads, k_old)
                end
            end
        end
        split_any || break
        has_multi_keyed(groups) || break
        candidates = keyed_overwrite_candidates(graph, groups, owner)
        splittable = filter(((v, _),) -> (g = groups[owner[v]]; length(members(g)) > 1 && !reaches_unstored_fold(graph, stored, g, v)), candidates)
        isempty(splittable) && break
    end
    changed
end

# Plan-level entry point (used by tests): split cycles and return an ordered `Plan`.
function split_keyed_cycles(grounds::Grounds, p::Plan)
    k = Kernels(p.stored, copy(p.owner), copy(p.groups), grounds.up, Dict{Int, Set{Int}}(), Dict{Term, Vector{Int}}(),
        DependsWalk(length(p.stored)))
    split_keyed_cycles!(grounds, k) || return p
    order_plan(grounds, k)
end

# The slots of the stored values of `p`, its kernels in the order they run,
# the `k`th reading `reading[k]` and being the plan's kernel `order[k]` before
# it was so ordered; with each value's lifetime, the pool the slots were taken
# from, and the values that took the slot of one their kernel reads last.
Base.@nospecializeinfer function slotting(p::Plan, reading, order, overwrites, @nospecialize(in_place))
    graph = p.graph
    results = result_value_set(graph)
    n = length(graph.values)
    ordering = plan_order(p)
    last_kernel = copy(p.owner)
    last_use_on_stream = zeros(Int, length(ordering.streams), n)
    foreach(v -> p.owner[v] > 0 && (last_use_on_stream[ordering.on[p.owner[v]], v] = p.owner[v]), 1:n)
    for (k, rs) in enumerate(reading), r in rs
        last_kernel[r] = max(last_kernel[r], k)
        last_use_on_stream[ordering.on[k], r] = k
    end
    lifetimes = [p.owner[v] > 0 ? (p.owner[v]:last_kernel[v]) : (1:0) for v in 1:n]
    slots = zeros(Int, n)
    pool = SlotPool(ordering)
    over = Dict(overwrites)
    reused, taken = Pair{Int, Int}[], Set{Tuple{Int, Int}}()
    # A value its kernel reads for the last time, at the address the kernel
    # writes `v`, a value of `v`'s size in a slot no other value of the kernel
    # took so: its storage, which `v` may take; nothing otherwise.
    function dying_under(v)
        k = p.owner[v]
        g = p.groups[k]
        # A scan's or a recurrence's kernel writes a step before it reads the next.
        g.kind isa Union{ReductionKind, PointwiseKind} && in_place(order[k]) || return nothing
        read_last_here(b) = slots[b] > 0 && vacated(pool, slots[b], k) && !((slots[b], k) in taken) && last_kernel[b] == k && p.owner[b] != k && !(b in results)
        same_size(b) = value_bytes(graph.values[b]) == value_bytes(graph.values[v]) && graph.values[b].eltype == graph.values[v].eltype
        for b in reading[k]
            read_last_here(b) && same_size(b) && writes_over(graph, g, v, b) && return b
        end
        nothing
    end
    for v in sort!([v for v in 1:n if p.stored[v] && p.owner[v] > 0 && !(v in results)]; by = v -> (p.owner[v], v))
        if haskey(over, v)
            # The slot of the contents it writes over; none over an argument's storage.
            s = slots[over[v]]
            s > 0 && occupy!(pool, s, view(last_use_on_stream, :, v))
            slots[v] = s
            continue
        end
        b = dying_under(v)
        if b !== nothing
            s = slots[b]
            push!(taken, (s, p.owner[v]))
            occupy!(pool, s, view(last_use_on_stream, :, v))
            slots[v] = s
            push!(reused, v => b)
            continue
        end
        slots[v] = place!(pool, value_bytes(graph.values[v]), p.owner[v], view(last_use_on_stream, :, v), graph.devices[v])
    end
    (; lifetimes, slots, pool, reused)
end

"""
The slots stored values take: each slot's bytes (`sizes`), on each stream
the last kernel that uses what it holds (`busy`), and its device
(`devices`), by the order the slots are free in (`order`, see
`plan_order`). The slots free for the kernels of each stream are kept by
size, the least of each first, and the busy ones by the kernel of each
stream that each awaits, so that a value finds its slot without a pass
over every slot: with one, the backward of a stack of layers, whose
activations live from the forward on, took a pass over thousands of slots
for each value it stored. A slot is free for a stream's kernels once they
run after its kernel on every stream, which, the streams' kernels running
in order, each kernel of a stream finds in its turn: once for a slot,
counted by the streams it awaits (`pending`). An entry for a slot from
before it was taken or held longer (`held`) is stale.
"""
struct SlotPool
    order::StreamOrder
    sizes::Vector{Int}
    busy::Vector{Vector{Int}}
    devices::Vector{Int}
    held::Vector{Int}
    # The streams that write on each device.
    writers::Dict{Int, Vector{Int}}
    # For each stream, a heap of the slots free for its kernels of each
    # size, and the sizes, in order.
    free::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}
    free_sizes::Dict{Int, Vector{Int}}
    # For each stream and each it awaits, a heap of the slots by the kernel
    # awaited; and for each stream and slot, the streams it awaits yet.
    freeing::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int, Int}}}
    pending::Dict{Tuple{Int, Int}, Int}
end

function SlotPool(order::StreamOrder)
    writers = Dict{Int, Vector{Int}}()
    foreach(((σ, stream),) -> push!(get!(() -> Int[], writers, last(stream)), σ), enumerate(order.streams))
    SlotPool(order, Int[], Vector{Int}[], Int[], Int[], writers, Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(), Dict{Int, Vector{Int}}(),
        Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int, Int}}}(), Dict{Tuple{Int, Int}, Int}())
end

# Slot `s` held until the kernels `until`, on each stream, at least: awaited
# by each stream that writes on its device until they have run.
function occupy!(pool::SlotPool, s, until)
    busy = pool.busy[s]
    all(τ -> until[τ] <= busy[τ], eachindex(busy)) && return
    busy .= max.(busy, until)
    held = pool.held[s] += 1
    for σ in pool.writers[pool.devices[s]]
        awaited = findall(>(0), busy)
        pool.pending[(σ, s)] = length(awaited)
        foreach(τ -> heap_push!(get!(() -> Tuple{Int, Int, Int}[], pool.freeing, (σ, τ)), (busy[τ], s, held)), awaited)
    end
end

"Whether kernel `k` uses what slot `s` holds, and every other kernel that does runs before it."
function vacated(pool::SlotPool, s, k)
    after = pool.order.after[k]
    busy = pool.busy[s]
    busy[pool.order.on[k]] == k && all(τ -> busy[τ] <= after[τ], eachindex(busy))
end

"""
    place!(pool, bytes, k, until, device) -> slot

The slot of a value of `bytes` on `device`, written by kernel `k` and used
last on each stream by kernel `until[τ]`: of the device's slots free for
`k`, the smallest that fits it, or else the largest, grown to fit it, or
else a new one; the least slot of those alike.
"""
function place!(pool::SlotPool, bytes, k, until, device)
    (; order, sizes, busy, devices, held, free, freeing, pending) = pool
    σ = order.on[k]
    after = order.after[k]
    for τ in eachindex(order.streams)
        heap = get(freeing, (σ, τ), nothing)
        heap === nothing && continue
        # A kernel of its own stream before `k`, or of another that `k` runs after.
        reached = min(k - 1, after[τ])
        while !isempty(heap) && first(heap[1]) <= reached
            _, s, h = heap_pop!(heap)
            h == held[s] || continue
            (pending[(σ, s)] -= 1) == 0 || continue
            sizes_free = get!(() -> Int[], pool.free_sizes, σ)
            haskey(free, (σ, sizes[s])) || insert!(sizes_free, searchsortedfirst(sizes_free, sizes[s]), sizes[s])
            heap_push!(get!(() -> Tuple{Int, Int}[], free, (σ, sizes[s])), (s, h))
        end
    end
    s = take_free!(pool, σ, bytes)
    if s == 0
        push!(sizes, 0)
        push!(busy, zeros(Int, length(order.streams)))
        push!(devices, device)
        push!(held, 0)
        s = length(sizes)
    end
    sizes[s] = max(sizes[s], bytes)
    occupy!(pool, s, until)
    s
end

# The slot free for the kernels of stream `σ` that a value of `bytes` takes,
# the smallest that fits it or else the largest; zero for none. A slot
# another stream took since it was freed is stale and passed over.
function take_free!(pool::SlotPool, σ, bytes)
    (; free, held) = pool
    sizes_free = get!(() -> Int[], pool.free_sizes, σ)
    while !isempty(sizes_free)
        i = min(searchsortedfirst(sizes_free, bytes), length(sizes_free))
        heap = free[(σ, sizes_free[i])]
        while !isempty(heap)
            s, h = heap_pop!(heap)
            h == held[s] && (isempty(heap) && (delete!(free, (σ, sizes_free[i])); deleteat!(sizes_free, i)); return s)
        end
        delete!(free, (σ, sizes_free[i]))
        deleteat!(sizes_free, i)
    end
    0
end

# Whether any kernel of `js` runs after kernel `k`, by the kernels that need
# each (`after`): what runs after `k` walked once.
function runs_after(after, k, js)
    targets = Set(js)
    seen, pending = Set(k), [k]
    while !isempty(pending)
        for j in after[pop!(pending)]
            j in targets && return true
            j in seen && continue
            push!(seen, j)
            push!(pending, j)
        end
    end
    false
end

# A heap, the least on top.
function heap_push!(h, x)
    push!(h, x)
    i = length(h)
    while i > 1 && h[i >> 1] > h[i]
        h[i], h[i >> 1] = h[i >> 1], h[i]
        i >>= 1
    end
    h
end

function heap_pop!(h)
    top, last = h[1], pop!(h)
    isempty(h) && return top
    h[1] = last
    i, n = 1, length(h)
    while 2i <= n
        c = 2i < n && h[2i + 1] < h[2i] ? 2i + 1 : 2i
        h[c] < h[i] || break
        h[i], h[c] = h[c], h[i]
        i = c
    end
    top
end

"""
The value whose storage fold by key `r`, in kernel `g`, may take: the contents
it starts from, where it reads them as they are stored and nothing else in the
kernel reads them; nothing otherwise. The kernel then need not copy them.
"""
function overwritable(graph, g::Group, r)
    keyed(graph, r) || return nothing
    val = graph.values[r]
    o = val.definition.into
    o isa Read && isempty(gathered_values(o)) || return nothing
    b = o.value
    graph.values[b].eltype == val.eltype && reads_storage(graph.values[b], o.index, val.dims) || return nothing
    others = Group(g.kind, g.domain, filter(!=(r), g.reductions), g.outputs, g.terms, g.phase, g.guards)
    other_reads = graph.values[b].eltype <: Integer ? group_reads(graph, others) : direct_reads(graph, others)
    b in other_reads || any(t -> b in stored_reads(t), member_terms(g, r)) || b in key_reads(graph, r) ? nothing : b
end

"""
Whether kernel `g` may write output `r` into the storage of `a`: it reads `a`
only at the address where it writes `r`, and only in folds over its primary
axes, which complete before any output is written, or in outputs of `r`'s
shape, which a kernel computes together before it stores any of them. A fold
by key reads what it starts from and its key before it writes, but not at its
address.
"""
function writes_over(graph, g::Group, r, a)
    r in g.outputs || return false
    any(m -> a in keyed_reads(graph, m), members(g)) && return false
    D = Domain(g.domain)
    at = dense_address(graph.values[r].dims, placement(graph, g, r), D)
    for m in members(g), t in subterms(member_terms(g, m))
        t isa Recomputed && a in stored_reads(t) && return false
        t isa Union{Load, Ix} && a in stored_reads(t) || continue
        t isa Load && t.value == a && !(a in indirect_values(t.index)) || return false
        dense_address(graph.values[a].dims, t.index, D) == at || return false
        (m in g.reductions ? primary(graph, g, m) : graph.values[m].dims == graph.values[r].dims) || return false
    end
    true
end

function explain(io::IO, p::Plan, s::Storage)
    slotted = [v for v in eachindex(s.slots) if s.slots[v] > 0]
    apart = sum(v -> value_bytes(p.graph.values[v]), slotted; init = 0)
    println(io, "storage: ", length(slotted), " values in ", length(s.sizes), " slots (", Base.format_bytes(sum(s.sizes; init = 0)),
        ", against ", Base.format_bytes(apart), " stored apart)")
    for (how, pairs) in (("in place of", s.donated), ("staged, then copied into", s.staged)), (r, a) in pairs
        println(io, "  result ", describe_value(p.graph, r), " ", how, " input ", p.graph.values[a].definition.argument)
    end
    for (v, b) in s.overwrites
        println(io, "  fold by key ", describe_value(p.graph, v), " written over ", describe_value(p.graph, b))
    end
    for (v, b) in s.reused
        println(io, "  ", describe_value(p.graph, v), " written over ", describe_value(p.graph, b), ", which its kernel reads last")
    end
end
