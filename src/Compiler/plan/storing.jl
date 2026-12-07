# What is stored, decided before kernels form. Each rule after the first
# decides again some of what those before it did, so their order in
# `storing` is the policy.

"""
    Resolution(graph, forms = Dict())

What planning `graph` with each site in the form `forms` chooses (see
`resolved`) shares, whatever else the planner is given: the graph resolved
with its results stored (see `with_stored_results`), what runs, the values
that read each and that each feeds, how many read each, the recurrences
and the results. Found
once for a choice of forms: every trial that keeps them plans on it, where
each found them again, a fifth of a trial on Inkling's 48 sites of grouped
forms. A form not chosen reads nothing and runs nowhere in it.
"""
struct Resolution
    source::IndexGraph
    forms::Dict{Int, Int}
    graph::IndexGraph
    live::BitVector
    users::Vector{Vector{Int}}
    feeds::Vector{Vector{Int}}
    counts::Vector{Int}
    recurring::Vector{Cycle}
    results::Set{Int}
    base_materialized::BitVector
    base_stored_by_reads::Vector{Bool}
    of_positions::Vector{Int}
    accumulators::Vector{Int}
    widenings::Vector{Pair{Int, Int}}
end

function Resolution(source::IndexGraph, forms = Dict{Int, Int}(), graph::IndexGraph = with_stored_results(resolved(source, forms)),
        up::Union{Nothing, Vector{BitVector}} = nothing)
    values = graph.values
    n = length(values)
    live, results = running_values(graph), result_value_set(graph)
    users = readers(graph)
    feeds = feeding(graph)
    counts = read_counts(graph, live, results)
    recurring = recurrences(graph, up)
    base_materialized = falses(n)
    for id in 1:n
        live[id] || continue
        d = values[id].definition
        for o in operands(d)
            foreach(r -> base_materialized[r] = true, gathered_values(o))
        end
        d isa Keyed && d.into !== nothing && foreach(r -> base_materialized[r] = true, read_values(d.into))
        d isa Crossed && (base_materialized[d.operand.value] = base_materialized[id] = true)
    end
    base_stored_by_reads = Vector{Bool}(undef, n)
    of_pos_mask = falses(n)
    of_positions = Int[]
    accumulators = Int[]
    widenings = Pair{Int, Int}[]
    for id in 1:n
        d = values[id].definition
        base_stored_by_reads[id] = if d isa Union{Pointwise, Reduction, Scan, Keyed, Crossed, Unchosen} && !live[id]
            false
        elseif id in results || base_materialized[id]
            true
        elseif !(d isa Pointwise)
            true
        else
            counts[id] != 1 || fold_slice(values, d)
        end
        if d isa Pointwise
            if all_elements(o -> o isa Literal || o isa IndexOperand || o isa Read && of_pos_mask[o.value], d.operands)
                of_pos_mask[id] = true
                push!(of_positions, id)
            end
            if live[id] && accumulates(values, id) && any(u -> live[u] && accumulates(values, u), users[id])
                push!(accumulators, id)
            end
            if widened(graph, d)
                o = only(d.operands)
                o isa Read && push!(widenings, id => o.value)
            end
        end
    end
    Resolution(source, Dict{Int, Int}(forms), graph, live, users, feeds, counts, recurring, results,
        base_materialized, base_stored_by_reads, of_positions, accumulators, widenings)
end

# What `plan` decides before it forms kernels, of `graph` with each site in
# the form `forms` chooses (see `resolved`), or of resolution `r`. The
# values in `store` are stored as those a gather reads are; each in `ride`
# rides the steps of a recurrence that reaches it (`NotAGroup` where none
# can carry it).
storing(graph::IndexGraph; recompute = (), store = (), ride = (), forms = Dict{Int, Int}()) =
    storing(Resolution(graph, forms); recompute, store, ride)

function storing(r::Resolution; recompute = (), store = (), ride = ())
    (; graph, live, users, recurring, results) = r
    riders, between = isempty(ride) ? (Dict{Int, Vector{Pair{Int, Meeting}}}(), Dict{Int, Set{Int}}()) :
        riders_by_state(graph, live, recurring, users, r.feeds, ride)
    materialized, added_mat = read_from_storage(r, store, riders)
    recomputed, recomputed_ids = recomputed_where_read(r, recompute, between)
    s = Storing(graph, live, users, recurring, riders, between, results, materialized, recomputed, r.counts)
    stored = copy(r.base_stored_by_reads)
    values = graph.values
    for id in added_mat
        d = values[id].definition
        (live[id] || !(d isa Union{Pointwise, Reduction, Scan, Keyed, Crossed, Unchosen})) && (stored[id] = true)
    end
    for id in recomputed_ids
        always_stored(s, id) || (stored[id] = false)
    end
    store_accumulations!(stored, s, r.accumulators)
    store_recurrences!(stored, s)
    recompute_maps_of_positions!(stored, s, r.of_positions)
    widen_where_read!(stored, s, r.widenings)
    store_riders!(stored, s)
    (; graph, stored, live, results, materialized, riders, resolution = r)
end

# `riders` and `between` are by the first state of the recurrence whose
# steps the values ride (see `riding`).
struct Storing
    graph::IndexGraph
    live::BitVector
    users::Vector{Vector{Int}}
    recurring::Vector{Cycle}
    riders::Dict{Int, Vector{Pair{Int, Meeting}}}
    between::Dict{Int, Set{Int}}
    results::Set{Int}
    materialized::BitVector
    recomputed::BitVector
    counts::Vector{Int}
end

always_stored(s::Storing, id) = id in s.results || s.materialized[id]

# A state read keeps what it is carried from, which comes after it, so the
# sweep repeats: once, a state whose next value only another state's reads,
# as crossing states' are, was left with no kernel.
function running_values(graph)
    values = graph.values
    n = length(values)
    live = falses(n)
    for o in graph.results, r in read_values(o)
        live[r] = true
    end
    while true
        for id in n:-1:1
            live[id] || continue
            for o in operands(values[id].definition), r in read_values(o)
                live[r] = true
            end
        end
        grown = false
        for (id, v) in enumerate(values)
            d = v.definition
            live[id] && d isa Carried && d.from isa Read && !live[d.from.value] && (live[d.from.value] = grown = true)
        end
        grown || return live
    end
end

function riders_by_state(graph, live, recurring, users, feeds, ride)
    riders = Dict{Int, Vector{Pair{Int, Meeting}}}()
    between = Dict{Int, Set{Int}}()
    # Asked of each recurrence for each value riding, Qwen3.5-4B's 96 took
    # 12 s a plan.
    reachings = Dict{Int, Reaching}()
    reaching(k) = get!(() -> reaching_from(graph, recurring[k].values, users, feeds), reachings, k)
    for r in ride
        found = nothing
        for (k, e) in enumerate(recurring)
            live[first(e.states)] && reaching(k).reaches[r] || continue
            rider = riding(graph, live, e, r, reaching(k))
            rider === nothing || (found = (k, rider); break)
        end
        found === nothing && throw(NotAGroup([r]))
        k, rider = found
        c = first(recurring[k].states)
        push!(get!(() -> Pair{Int, Meeting}[], riders, c), r => rider.how)
        union!(get!(() -> Set{Int}(), between, c), rider.between)
    end
    riders, between
end

# A gather reads its indices from storage, a fold by key the contents it
# starts from, and a crossing copies storage on one device into storage on
# another (precomputed in `r.base_materialized`); `store` and recurrence
# starts ridden by a sum are added per call.
function read_from_storage(r::Resolution, store, riders)
    values = r.graph.values
    materialized = copy(r.base_materialized)
    added = Int[]
    for v in store
        materialized[v] || (materialized[v] = true; push!(added, v))
    end
    # A recurrence a sum rides runs a step at a time (see `build_stepped`),
    # which starts each state from storage: a start recomputed in the
    # recurrence's kernel, as `tanh.(a)` read once, left the steps nothing to
    # start from.
    if !isempty(riders)
        for recurrence in r.recurring
            any(((_, how),) -> folded(how), get(riders, first(recurrence.states), ())) || continue
            for c in recurrence.states
                init = values[c].definition.init
                init isa Read && !materialized[init.value] && (materialized[init.value] = true; push!(added, init.value))
            end
        end
    end
    materialized, added
end

# A recomputed fold has no storage, so a map of it is a map of its term, and
# a map of that one too. Their readers may still be stored; they recompute
# them inside.
function recomputed_where_read(r::Resolution, recompute, between)
    values = r.graph.values
    n = length(values)
    maps_of_folds = falses(n)
    recomputed_ids = Int[]
    isempty(recompute) && isempty(between) && return maps_of_folds, recomputed_ids
    pending = Int[]
    seen_red = Set{Int}()
    function seed_red!(v::Int)
        values[v].definition isa Reduction && !(v in seen_red) && (push!(seen_red, v); push!(pending, v))
    end
    for v in recompute
        seed_red!(v)
    end
    for b in Base.values(between), v in b
        seed_red!(v)
    end
    users = r.users
    while !isempty(pending)
        w = pop!(pending)
        for u in users[w]
            maps_of_folds[u] && continue
            values[u].definition isa Pointwise || continue
            maps_of_folds[u] = true
            push!(recomputed_ids, u)
            push!(pending, u)
        end
    end
    for v in recompute
        maps_of_folds[v] || (maps_of_folds[v] = true; push!(recomputed_ids, v))
    end
    for b in Base.values(between), v in b
        maps_of_folds[v] || (maps_of_folds[v] = true; push!(recomputed_ids, v))
    end
    maps_of_folds, recomputed_ids
end

# A reader that reads a value several times at one index computes it once.
function read_counts(graph, live, results)
    counts = zeros(Int, length(graph.values))
    for (id, v) in enumerate(graph.values), o in unique(operands(v.definition))
        live[id] && o isa Read && (counts[o.value] += 1)
    end
    foreach(r -> counts[r] += 1, results)
    counts
end

# A fold's slice is stored so that what reads it reads the slice, not the
# whole fold (see `fold_slice`).
function stored_by_reads(s::Storing, id)
    d = s.graph.values[id].definition
    d isa Union{Pointwise, Reduction, Scan, Keyed, Crossed, Unchosen} && !s.live[id] && return false
    always_stored(s, id) && return true
    s.recomputed[id] && return false
    d isa Pointwise || return true
    s.counts[id] != 1 || fold_slice(s.graph.values, d)
end

# The sums of a value used many times, as its gradient accumulates over each
# use, are stored: recomputed, the last one's reader would load every term,
# a kernel growing with the uses; stored, each is written beside the fold it
# adds.
function store_accumulations!(stored, s::Storing, accumulators)
    for id in accumulators
        !stored[id] && !s.recomputed[id] && (stored[id] = true)
    end
end

# A recurrence's group computes its cycle at each step, the value a state is
# carried from becoming the state one step on (see `recurrence_group`), and
# stores only what something outside reads: Qwen3.5-4B's delta rule, its
# outputs riding the steps, had stored 2 MiB of state a step it never read
# again. A kernel that keeps the states in storage between steps keeps its
# own (see `floor_stored`, and the stepped run's `own`).
function store_recurrences!(stored, s::Storing)
    values = s.graph.values
    for recurrence in s.recurring
        states, from, cycle = recurrence.states, recurrence.from, recurrence.values
        c = first(states)
        within = union(Set(cycle), first.(get(s.riders, c, Pair{Int, Meeting}[])), get(s.between, c, Set{Int}()))
        read_outside(w) = any(u -> s.live[u] && !(u in within), s.users[w])
        read_in_step(w) = any(u -> s.live[u] && u in cycle && !(u in states), s.users[w])
        recomputed_outside(u) = u in cycle && !stored[u] && values[u].definition isa Pointwise && read_outside(u)
        foreach(w -> stored[w] = true, states)
        for w in cycle
            w in states && continue
            stored[w] = if always_stored(s, w)
                true
            elseif w in from
                # As an LSTM's hidden state reads its cell's.
                read_outside(w) || read_in_step(w)
            else
                read_outside(w) && !map_of_stored(stored, values[w].definition)
            end
        end
        for w in states
            stored[w] = always_stored(s, w) || read_outside(w) || any(recomputed_outside, s.users[w])
        end
    end
end

map_of_stored(stored, d) = d isa Pointwise && all(o -> !(o isa Read) || stored[o.value], d.operands)

# A map of positions, as a mask `j != k` is, and `!(j == k)` too, is cheaper
# to recompute where it is read than to load. It is said of what a map
# reads, not of what is stored: a map a recurrence computes at each step is
# not stored either, and a map of that one reads what the recurrence stores.
function recompute_maps_of_positions!(stored, s::Storing, of_positions)
    for id in of_positions
        always_stored(s, id) || (stored[id] = false)
    end
end

# A reader of the half value loads half the bytes, and a product takes it on
# the half tensor cores (see `widened`), where it would take a stored Float32
# copy at Float32's precision. BFloat16 attention with its output rounded,
# as cuDNN computes it, stored its output's gradient so for the product into
# the values' gradient: the step took 515 μs at TF32 and 900 at full
# precision, and 412 and 430 widened where read.
function widen_where_read!(stored, s::Storing, widenings)
    for (id, src) in widenings
        stored[id] && !always_stored(s, id) && stored[src] && (stored[id] = false)
    end
end

function store_riders!(stored, s::Storing)
    foreach(b -> foreach(u -> stored[u] = false, b), Base.values(s.between))
    foreach(rs -> foreach(((r, _),) -> stored[r] = true, rs), Base.values(s.riders))
end

# Whether value `v` sums two operands, a fold among them: a step of an accumulation.
function accumulates(values, v)
    d = values[v].definition
    d isa Pointwise && d.f === (+) && length(d.operands) == 2 && any_element(o -> o isa Read && values[o.value].definition isa Reduction, d.operands)
end

# Whether `d` widens a half-precision value to Float32, as `Float32.(k)` does
# before a product: a product takes the half value as it is, its products
# exact in Float32, and the tensor cores accumulate them in Float32.
widened(graph, d) = d isa Pointwise && d.f isa Cast{Float32} && length(d.operands) == 1 &&
    eltype_of(graph, only(d.operands)) <: HalfFloat

# Whether `d` is a slice of a fold: the fold read at constants along some of
# its axes. It is stored, so that what reads it reads the slice and not the
# whole fold, which the fold's group need not write (see `slice_placement`).
function fold_slice(values, d::Pointwise)
    d.f === identity && length(d.operands) == 1 || return false
    o = only(d.operands)
    o isa Read && values[o.value].definition isa Reduction && any(e -> isempty(e.terms), o.index)
end

# Zero-allocation check matching `o.index == identity_index(dims)`.
Base.@nospecializeinfer function is_identity_for_dims(@nospecialize(index), @nospecialize(dims))
    n = nfields(dims)
    nfields(index) == n || return false
    for k in 1:n
        e = getfield(index, k)::Affine
        e.constant == 0 || return false
        if getfield(dims, k)::Int == 1
            isempty(e.terms) || return false
        else
            length(e.terms) == 1 && e.terms[1].second == 1 && e.terms[1].first === Var(k) || return false
        end
    end
    true
end

Base.@nospecializeinfer function any_mentions_gather(@nospecialize(index), w::Int)
    for i in 1:nfields(index)
        mentions_gather(getfield(index, i)::Affine, w) && return true
    end
    false
end

function mentions_gather(e::Affine, w::Int)
    for (a, _) in e.terms
        mentions_gather_atom(a, w) && return true
    end
    false
end
mentions_gather_atom(::Var, ::Int) = false
mentions_gather_atom(a::Union{Div, Mod}, w::Int) = mentions_gather(a.e, w)
function mentions_gather_atom(a::Indirect, w::Int)
    a.value == w && return true
    any_mentions_gather(a.index, w)
end

Base.@nospecializeinfer function operand_reads_identically(@nospecialize(o::Operand), w::Int, @nospecialize(dims))
    o isa Literal && return true
    o isa IndexOperand && return !mentions_gather(o.expr, w)
    if o isa Read
        o.value == w && return is_identity_for_dims(o.index, dims)
        return !any_mentions_gather(o.index, w)
    end
    true
end

Base.@nospecializeinfer function def_reads_identically(d::Definition, w::Int, @nospecialize(dims))
    if d isa Pointwise
        ops = d.operands
        for i in 1:nfields(ops)
            operand_reads_identically(getfield(ops, i), w, dims) || return false
        end
        return true
    end
    d isa Union{Reduction, Scan, Crossed} && return operand_reads_identically(d.operand, w, dims)
    d isa Carried && return operand_reads_identically(d.init, w, dims)
    for o in operands(d)
        operand_reads_identically(o, w, dims) || return false
    end
    true
end

# Whether stored pointwise value `id` is read only within one group over its
# domain, at the domain's index: by the group's members, or by values the
# group recomputes where it reads them, which read it so in turn.
function recomputable(p::Plan, users, id, live, results, materialized)
    values = p.graph.values
    v = values[id]
    v.definition isa Pointwise && p.stored[id] && live[id] && !(id in results) && !materialized[id] || return false
    # What a recurrence computes is read from it: its members read it where
    # a step stored it (see `stepwise`), and recomputed outside, its reader
    # would read the state of each step, which the recurrence stores only
    # where something outside reads it.
    owner_id = p.owner[id]
    owner_id > 0 && stepwise(p.groups[owner_id].kind) && return false
    target_group = 0
    pending = nothing
    seen = nothing
    dims = v.dims
    for u in users[id]
        live[u] || continue
        seen !== nothing && u in seen && continue
        def_reads_identically(values[u].definition, id, dims) || return false
        ou = p.owner[u]
        if ou == 0 && !p.stored[u]
            if pending === nothing
                pending = Int[u]
                seen = Set{Int}()
                for prev in users[id]
                    live[prev] && push!(seen, prev)
                    prev == u && break
                end
            else
                push!(seen, u)
                push!(pending, u)
            end
        else
            ou == 0 && return false
            if target_group == 0
                target_group = ou
            elseif target_group != ou
                return false
            end
            seen === nothing || push!(seen, u)
        end
    end
    if pending !== nothing
        while !isempty(pending)
            w = pop!(pending)
            wdims = values[w].dims
            for u in users[w]
                live[u] && !(u in seen) || continue
                push!(seen, u)
                def_reads_identically(values[u].definition, w, wdims) || return false
                ou = p.owner[u]
                if ou == 0 && !p.stored[u]
                    push!(pending, u)
                else
                    ou == 0 && return false
                    if target_group == 0
                        target_group = ou
                    elseif target_group != ou
                        return false
                    end
                end
            end
        end
    end
    target_group != 0 && target_group != owner_id && !stepwise(p.groups[target_group].kind) && p.groups[target_group].domain == v.dims
end

# Every result becomes a value read whole, so results are buffers: a result
# that is a layout of a value, or a constant, gets a value of its own. A fold
# or pointwise value that only one result reads, through a permutation of its
# axes, is stored in the result's order instead of copied: its domain is
# permuted, and its id stays.
function with_stored_results(graph::IndexGraph)
    values = copy(graph.values)
    results = copy(graph.results)
    devices = copy(graph.devices)
    users = readers(graph)
    for (k, r) in enumerate(results)
        r isa Read || continue
        v = values[r.value]
        p = permutation(r.index)
        (p === nothing || issorted(p)) && continue
        v.definition isa Union{Pointwise, Reduction} && !v.scalar || continue
        isempty(users[r.value]) && count(o -> o isa Read && o.value == r.value, results) == 1 || continue
        values[r.value] = permuted(v, p)
        results[k] = Read(r.value, identity_index(values[r.value].dims))
    end
    for (k, r) in enumerate(results)
        dims = graph.result_dims[k]
        # A value read whole, or a reshape of it, presents its storage as it is.
        r isa Read && values[r.value].scalar == graph.result_scalar[k] && values[r.value].bits == graph.result_bits[k] && reads_storage(values[r.value], r.index, dims) && continue
        copy, index = result_copy(graph, k, r)
        push!(values, copy)
        # A result's copy is made where what it copies lives; one that copies
        # no value is on its device already (see `with_devices`), or on 1.
        push!(devices, r isa Read ? devices[r.value] : 1)
        results[k] = Read(length(values), index)
    end
    IndexGraph(values, graph.arguments, results, graph.result_dims, graph.result_scalar, graph.result_eltype, graph.rewrites,
        vcat(graph.backward, falses(length(values) - length(graph.backward))), devices, graph.result_bits)
end

# A value holding result `k`, read as `r`, as storage of the result's
# extents, and the index the result reads it at.
function result_copy(graph, k, r)
    dims = graph.result_dims[k]
    (Value(narrow(Pointwise(identity, (r,)), dims), map(k -> dims[k], wide_axes(dims)), graph.result_eltype[k], graph.result_scalar[k], graph.result_bits[k]),
        wide_index(dims))
end

# The axes an index reads a value at, when it is a permutation of the reader's
# variables.
function permutation(index)
    p = Int[]
    for e in index
        e.constant == 0 && length(e.terms) == 1 && e.terms[1].first isa Var && e.terms[1].second == 1 || return nothing
        push!(p, e.terms[1].first.n)
    end
    sort(p) == 1:length(p) ? p : nothing
end

# Value `v` stored with its axes permuted: `v′[x] = v[x[p[1]], …, x[p[n]]]`. A
# fold permutes the kept axes of its iteration; its reduced axes stay.
function permuted(v::Value, p)
    dims = Tuple(v.dims[findfirst(==(j), p)] for j in eachindex(p))
    Value(permuted(v.definition, p, dims), dims, v.eltype, v.scalar, v.bits)
end

function permuted(d::Pointwise, p, dims)
    σ = Tuple(var(p[j]) for j in eachindex(p))
    Pointwise(d.f, map(o -> through(o, σ, Domain(dims)), d.operands))
end

function permuted(d::Reduction, p, dims)
    kept = Tuple(k for k in eachindex(d.iteration) if !(k in d.reduced))
    iteration = collect(d.iteration)
    σ = Vector{Affine}(map(var, 1:length(d.iteration)))
    for (j, k) in enumerate(kept)
        iteration[kept[p[j]]] = d.iteration[k]
        σ[k] = var(kept[p[j]])
    end
    iteration = Tuple(iteration)
    operand = through(d.operand, Tuple(σ), Domain(iteration))
    Reduction(d.fold, operand, iteration, d.reduced)
end
