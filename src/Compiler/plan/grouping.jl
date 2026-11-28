# A product whose operand is read through a key the program computes, one
# element per pair of the axes the key reads, as a mixture of experts reads
# each (choice, token) pair's expert, reads one copy of what the key selects
# per pair: at many pairs per key value, the same expert many times over. The
# pairs bucketed by key value into padded blocks, a block's pairs share one
# key, and the product reads it once per block: the grouped product of
# llama.cpp's `mm_ids_helper`, vLLM's `moe_align_block_size` and MegaBlocks,
# as values of the graph, so that the planner prices both forms and the
# bucketing stays on the device. At one pair per key value the bucketing is
# launches the gathered form does without; the price chooses.

"""
    GroupedByKey(blocks = (16, 32, 64, 128))

The law that computes the values a key's pairs carry, from a read through
the key to the products it feeds and the maps after them, with the pairs
bucketed by key value into blocks of `bm` slots, one form per `bm` of
`blocks` (see `key_regions` and `grouped!`). Each output element is the
same fold of the same elements, so its forms round as the program's own.
"""
struct GroupedByKey <: FormLaw
    blocks::Vector{Int}
    # The regions of each graph the law is asked of, and what each builder
    # holds of each region's forms, by the objects' ids: with_forms asks one
    # value at a time.
    regions::Dict{UInt, Any}
    made::Dict{UInt, Any}
end

GroupedByKey(blocks = (16, 32, 64, 128)) = GroupedByKey(collect(Int, blocks), Dict{UInt, Any}(), Dict{UInt, Any}())

rounds_as_program(::GroupedByKey) = true

"""
A key: value `value` read at `index`, whose expressions are constants and
the pairs' variables, pair `j` the variable `j`, its reads lying in `lo:hi`.
Its pairs, of extents `dims`, are the positions of `value` the variables
range over, flattened first fastest.
"""
struct PairKey
    value::Int
    index::Tuple{Vararg{Affine}}
    lo::Int
    hi::Int
    dims::Vector{Int}
end

Base.:(==)(a::PairKey, b::PairKey) = (a.value, a.index, a.lo, a.hi) == (b.value, b.index, b.lo, b.hi)
Base.hash(k::PairKey, h::UInt) = hash((k.value, k.index, k.lo, k.hi), h)

# The key a gather is, read over a domain of extents `extents`, and the axes
# of the domain its pairs are, in the pairs' order; nothing where its index
# is not constants and distinct variables, each spanning its axis.
function pair_key(a::Indirect, extents, values)
    index = Affine[]
    axes = Int[]
    dims = Int[]
    for (p, e) in enumerate(a.index)
        if isconstant(e)
            push!(index, e)
        elseif e.constant == 0 && length(e.terms) == 1 && e.terms[1].first isa Var && e.terms[1].second == 1
            n = e.terms[1].first.n
            n in axes && return nothing
            extents[n] == values[a.value].dims[p] || return nothing
            push!(axes, n)
            push!(dims, extents[n])
            push!(index, var(length(axes)))
        else
            return nothing
        end
    end
    isempty(axes) && return nothing
    PairKey(a.value, Tuple(index), a.lo, a.hi, dims), axes
end

# Each gather in an expression, those inside another's index among them.
function gathers!(found, e::Affine)
    for (a, _) in e.terms
        gathers!(found, a)
    end
    found
end
gathers!(found, ::Var) = found
gathers!(found, a::Union{Div, Mod}) = gathers!(found, a.e)
function gathers!(found, a::Indirect)
    push!(found, a)
    foreach(e -> gathers!(found, e), a.index)
    found
end

operand_expressions(o::Read) = collect(o.index)
operand_expressions(o::IndexOperand) = [o.expr]
operand_expressions(::Literal) = Affine[]

# Whether `e` mentions one of variables `axes` other than inside gathers
# that are `key` at those axes.
function mentions_apart(e::Affine, axes, key, values, extents)
    any(t -> mentions_apart(t.first, axes, key, values, extents), e.terms)
end
mentions_apart(a::Var, axes, key, values, extents) = a.n in axes
mentions_apart(a::Union{Div, Mod}, axes, key, values, extents) = mentions_apart(a.e, axes, key, values, extents)
function mentions_apart(a::Indirect, axes, key, values, extents)
    is_key(a, key, axes, values, extents) && return false
    any(e -> mentions_apart(e, axes, key, values, extents), a.index)
end

function is_key(a::Indirect, key, axes, values, extents)
    found = pair_key(a, extents, values)
    found !== nothing && found[1] == key && found[2] == axes
end

"""
What a key's region holds of a value of it: the axes of its own domain that
are the pairs, in the pairs' order, and whether it gathers, reading a value
outside the region at an index that varies with the pairs other than
through the key.
"""
struct Member
    pairs::Vector{Int}
    gathers::Bool
end

"""
A key's region (see `key_regions`): its members by value, and its exits,
the members something outside the region reads.
"""
struct KeyRegion
    key::PairKey
    members::Dict{Int, Member}
    exits::Vector{Int}
end

# The domain a value's operands are read over, and its axes that are its
# own domain's, in order: a fold's are the iteration's axes it does not
# reduce.
reading_extents(v::Value) = v.definition isa Reduction ? v.definition.iteration : v.dims
own_axes(v::Value) = v.definition isa Reduction ? [a for a in eachindex(v.definition.iteration) if !(a in v.definition.reduced)] : collect(eachindex(v.dims))

# Value `id` as a member of `key`'s region given the members before it: the
# axes of its reading domain that are the pairs, from its reads through the
# key and of members, which agree; nothing where it is not one.
function membership(graph, id, key, members)
    v = graph.values[id]
    v.definition isa Union{Pointwise, Reduction} || return nothing
    extents = reading_extents(v)
    pairs = nothing
    agree(found) = pairs === nothing ? (pairs = found; true) : pairs == found
    for o in operands(v.definition)
        if o isa Read && haskey(members, o.value)
            found = Int[]
            for p in members[o.value].pairs
                e = o.index[p]
                e.constant == 0 && length(e.terms) == 1 && e.terms[1].first isa Var && e.terms[1].second == 1 || return nothing
                n = e.terms[1].first.n
                extents[n] == graph.values[o.value].dims[p] || return nothing
                push!(found, n)
            end
            agree(found) || return nothing
        end
        for e in operand_expressions(o), a in gathers!(Indirect[], e)
            k = pair_key(a, extents, graph.values)
            k === nothing || k[1] != key || agree(k[2]) || return nothing
        end
    end
    pairs === nothing && return nothing
    allunique(pairs) || return nothing
    v.definition isa Reduction && any(in(v.definition.reduced), pairs) && return nothing
    gathers = any(operands(v.definition)) do o
        o isa Read && haskey(members, o.value) && return false
        any(e -> mentions_apart(e, pairs, key, graph.values, extents), operand_expressions(o))
    end
    own = own_axes(v)
    Member([findfirst(==(n), own) for n in pairs], gathers)
end

"""
    key_regions(graph) -> Vector{KeyRegion}

Each key of `graph` that a product reads a shared operand through, and the
values it carries: a map or fold is a member where it reads through the key
or reads members at their pairs, all its reads agreeing on which of its axes
are the pairs, and a fold reduces none of them. A member that gathers
another value by the pairs is a product's operand, which in slot order is
read once per slot: it is one only where it leads, through members, to a
fold among them, so that the slot order is kept through maps after a
product only where they read nothing else that varies with the pairs; a map
that does reads the products' results back at the pairs instead, as
gathering its other operand by slot is the gather undone. A region is
offered only where it holds a fold and a read through the key whose index
mentions no pair otherwise, so that a block reads one tile of it. A
recurrence's values carry no key, and a value carries one key, the first.
"""
function key_regions(graph::IndexGraph)
    values = graph.values
    stepped = falses(length(values))
    foreach(span -> stepped[span] .= true, recurrence_regions(graph))
    found = PairKey[]
    for (id, v) in enumerate(values)
        v.definition isa Union{Pointwise, Reduction} && !stepped[id] || continue
        for o in operands(v.definition), e in operand_expressions(o), a in gathers!(Indirect[], e)
            k = pair_key(a, reading_extents(v), values)
            k === nothing || k[1] in found || push!(found, k[1])
        end
    end
    claimed = copy(stepped)
    users = readers(graph)
    results = Set(r for o in graph.results for r in read_values(o))
    regions = KeyRegion[]
    for key in found
        members = key_members(graph, key, claimed, users)
        any(id -> values[id].definition isa Reduction, keys(members)) || continue
        shares_operand(graph, key, members) || continue
        exits = sort!([id for id in keys(members) if id in results || any(u -> !haskey(members, u), users[id])])
        foreach(id -> claimed[id] = true, keys(members))
        push!(regions, KeyRegion(key, members, exits))
    end
    regions
end

function key_members(graph, key, claimed, users)
    left = copy(claimed)
    while true
        members = Dict{Int, Member}()
        for id in eachindex(graph.values)
            left[id] && continue
            m = membership(graph, id, key, members)
            m === nothing || (members[id] = m)
        end
        leads = Set{Int}()
        for id in sort!(collect(keys(members)); rev = true)
            (graph.values[id].definition isa Reduction || any(in(leads), users[id])) && push!(leads, id)
        end
        dropped = [id for (id, m) in members if m.gathers && !(id in leads)]
        isempty(dropped) && return members
        foreach(id -> left[id] = true, dropped)
    end
end

# Whether a member reads a value outside the region through the key at an
# index that mentions no pair otherwise: what a block of slots reads once.
function shares_operand(graph, key, members)
    any(members) do (id, m)
        v = graph.values[id]
        extents = reading_extents(v)
        pairs = own_axes(v)[m.pairs]
        any(operands(v.definition)) do o
            o isa Read && !haskey(members, o.value) || return false
            found = Indirect[]
            foreach(e -> gathers!(found, e), o.index)
            any(a -> is_key(a, key, pairs, graph.values, extents), found) &&
                !any(e -> mentions_apart(e, pairs, key, graph.values, extents), o.index)
        end
    end
end

function regions_of(law::GroupedByKey, graph)
    get!(() -> key_regions(graph), law.regions, objectid(graph))::Vector{KeyRegion}
end

function forms!(law::GroupedByKey, b::Builder, graph, id)
    k = findfirst(r -> id in r.exits, regions_of(law, graph))
    k === nothing && return nothing
    region = regions_of(law, graph)[k]
    made = get!(() -> Dict{Tuple{Int, Int}, Any}(), law.made, objectid(b))::Dict{Tuple{Int, Int}, Any}
    [Read(read_back!(get!(() -> Grouped(b, graph, region, bm), made, (k, bm)), id), identity_index(graph.values[id].dims)) for bm in law.blocks]
end

## The bucketing and the members in slot order.

"""
A key's region in slot order, blocks of `bm` slots, in builder `b`: the
bucketing's values (`slot`, each pair's slot from 1; `pair`, each slot's
pair from 1, 1 in padding; `block_key`, each block's key less `lo`), the
number of blocks, and each member's value over its domain with the pairs
replaced by a slot within a block and the block, made as asked.
"""
struct Grouped
    b::Builder
    graph::IndexGraph
    region::KeyRegion
    bm::Int
    blocks::Int
    slot::Int
    pair::Int
    block_key::Int
    values::Dict{Int, Int}
end

# Slots enough for every pair: each key value present pads its pairs to
# whole blocks, at most `bm - 1` slots each, and at most `min(P, R)` are.
function Grouped(b::Builder, graph::IndexGraph, region::KeyRegion, bm::Int)
    key = region.key
    P, R = prod(key.dims), key.hi - key.lo + 1
    blocks = cld(P + min(P, R) * (bm - 1), bm)
    S = blocks * bm
    over_pairs = Domain((P,))
    whole(n) = Tuple(var(k) for k in 1:n)
    # Pair `j` of the pairs flattened, first fastest.
    strides = cumprod([1; key.dims[1:(end - 1)]])
    coordinate(lin, j, d) = fmod(fdiv(lin, strides[j], d), key.dims[j], d)
    key_at(lin, d) = normalize(0, (Indirect(b.ids[key.value], Tuple(substitute(e, Tuple(coordinate(lin, j, d) for j in eachindex(key.dims)), d) for e in key.index),
        key.lo, key.hi) => 1,), d)
    over_hits = Domain((P, R))
    equal = add!(b, Pointwise(==, (IndexOperand(key_at(var(1), over_hits), Int32), IndexOperand(add(var(2), key.lo, over_hits), Int32))), (P, R), Bool)
    hits = add!(b, Pointwise(Int32, (Read(equal, whole(2)),)), (P, R), Int32)
    counts = add!(b, Reduction(SumFold(), Read(hits, whole(2)), (P, R), (1,)), (R,), Int32)
    held = add!(b, Pointwise(cld, (Read(counts, whole(1)), Literal(Int32(bm)))), (R,), Int32)
    padded = add!(b, Pointwise(*, (Read(held, whole(1)), Literal(Int32(bm)))), (R,), Int32)
    starts = add!(b, Scan(SumFold(), Read(padded, whole(1)), (1,), false, true), (R,), Int32)
    ends = add!(b, Scan(SumFold(), Read(padded, whole(1)), (1,), false, false), (R,), Int32)
    within = add!(b, Scan(SumFold(), Read(hits, whole(2)), (1,), false, false), (P, R), Int32)
    offset = add(key_at(var(1), over_pairs), -key.lo, over_pairs)
    slot = add!(b, Pointwise(+, (Read(starts, (offset,)), Read(within, (var(1), offset)))), (P,), Int32)
    slot_of = add(normalize(0, (Indirect(slot, (var(1),), 1, S) => 1,), over_pairs), -1, over_pairs)
    pair_of = add!(b, Keyed(Overwrite(), IndexOperand(add(var(1), 1, over_pairs), Int32), (P,), (slot_of,), Literal(Int32(0))), (S,), Int32)
    pair = add!(b, Pointwise(max, (Read(pair_of, whole(1)), Literal(Int32(1)))), (S,), Int32)
    over_blocks = Domain((R, blocks))
    ended = add!(b, Pointwise(<=, (Read(ends, (var(1),)), IndexOperand(mul(var(2), bm, over_blocks), Int32))), (R, blocks), Bool)
    before = add!(b, Pointwise(Int32, (Read(ended, whole(2)),)), (R, blocks), Int32)
    passed = add!(b, Reduction(SumFold(), Read(before, whole(2)), (R, blocks), (1,)), (blocks,), Int32)
    block_key = add!(b, Pointwise(min, (Read(passed, whole(1)), Literal(Int32(R - 1)))), (blocks,), Int32)
    Grouped(b, graph, region, bm, blocks, slot, pair, block_key, Dict{Int, Int}())
end

# A member's domain in slot order: its pairs' axes replaced by the slot
# within a block and the block, where its first pair axis was; each old axis
# that is not a pair's by its new position, and the slot's axis, the block's
# the next.
function slot_axes(extents, pairs, g::Grouped)
    dims = Int[]
    at = zeros(Int, length(extents))
    m = 0
    for (a, n) in enumerate(extents)
        if a == minimum(pairs)
            m = length(dims) + 1
            push!(dims, g.bm, g.blocks)
        elseif !(a in pairs)
            push!(dims, n)
            at[a] = length(dims)
        end
    end
    dims, at, m
end

# The value of member `id` in slot order, and those of the members it reads
# first.
function grouped_value!(g::Grouped, id)
    haskey(g.values, id) && return g.values[id]
    v = g.graph.values[id]
    m = g.region.members[id]
    for o in operands(v.definition)
        o isa Read && haskey(g.region.members, o.value) && grouped_value!(g, o.value)
    end
    extents = reading_extents(v)
    pairs = own_axes(v)[m.pairs]
    dims, at, m = slot_axes(extents, pairs, g)
    d = Domain(dims)
    lin = add(normalize(0, (Indirect(g.pair, (add(var(m), mul(var(m + 1), g.bm, d), d),), 1, prod(g.region.key.dims)) => 1,), d), -1, d)
    strides = cumprod([1; g.region.key.dims[1:(end - 1)]])
    arguments = Tuple(a in pairs ? fmod(fdiv(lin, strides[findfirst(==(a), pairs)], d), extents[a], d) : var(at[a]) for a in eachindex(extents))
    block_key = add(normalize(0, (Indirect(g.block_key, (var(m + 1),), 0, g.region.key.hi - g.region.key.lo) => 1,), d), g.region.key.lo, d)
    expression(e) = in_slots(e, arguments, block_key, g, pairs, extents, d)
    function operand(o)
        if o isa Read && haskey(g.region.members, o.value)
            u = g.graph.values[o.value]
            upairs = g.region.members[o.value].pairs
            index = Affine[]
            for (p, e) in enumerate(o.index)
                p in upairs || push!(index, expression(e))
                p == minimum(upairs) && push!(index, var(m), var(m + 1))
            end
            Read(g.values[o.value], Tuple(index))
        elseif o isa Read
            Read(g.b.ids[o.value], Tuple(expression(e) for e in o.index))
        elseif o isa IndexOperand
            typeof(o)(expression(o.expr))
        else
            o
        end
    end
    def = v.definition
    new = def isa Reduction ?
        Reduction(def.fold, operand(def.operand), Tuple(dims), Tuple(sort!([at[a] for a in def.reduced]))) :
        Pointwise(def.f, Tuple(operand(o) for o in def.operands))
    out = def isa Reduction ? Tuple(dims[k] for k in eachindex(dims) if !(k in new.reduced)) : Tuple(dims)
    backward, device = g.b.in_backward[], g.b.on_device[]
    g.b.in_backward[], g.b.on_device[] = g.graph.backward[id], g.graph.devices[id]
    g.values[id] = add!(g.b, new, out, v.eltype, v.scalar)
    g.b.in_backward[], g.b.on_device[] = backward, device
    g.values[id]
end

# Expression `e` of a member's reading domain over its domain in slot order:
# each variable as `arguments` gives it, the key at the pairs the block's
# key, and every other gather of the graph being built.
function in_slots(e::Affine, arguments, block_key, g, pairs, extents, d)
    out = constant(e.constant)
    for (a, c) in e.terms
        out = add(out, scale(in_slots(a, arguments, block_key, g, pairs, extents, d), c), d)
    end
    out
end
in_slots(a::Var, arguments, block_key, g, pairs, extents, d) = arguments[a.n]
in_slots(a::Div, arguments, block_key, g, pairs, extents, d) = fdiv(in_slots(a.e, arguments, block_key, g, pairs, extents, d), a.d, d)
in_slots(a::Mod, arguments, block_key, g, pairs, extents, d) = fmod(in_slots(a.e, arguments, block_key, g, pairs, extents, d), a.d, d)
function in_slots(a::Indirect, arguments, block_key, g, pairs, extents, d)
    is_key(a, g.region.key, pairs, g.graph.values, extents) && return block_key
    normalize(0, (Indirect(g.b.ids[a.value], Tuple(in_slots(e, arguments, block_key, g, pairs, extents, d) for e in a.index), a.lo, a.hi) => 1,), d)
end

# Exit `id` read back at its pairs: each pair's slot, within its block and
# the block.
function read_back!(g::Grouped, id)
    grouped = grouped_value!(g, id)
    v = g.graph.values[id]
    pairs = g.region.members[id].pairs
    d = Domain(v.dims)
    strides = cumprod([1; g.region.key.dims[1:(end - 1)]])
    lin = constant(0)
    for (j, a) in enumerate(pairs)
        lin = add(lin, mul(var(a), strides[j], d), d)
    end
    slot = add(normalize(0, (Indirect(g.slot, (lin,), 1, g.blocks * g.bm) => 1,), d), -1, d)
    index = Affine[]
    for a in eachindex(v.dims)
        a in pairs || push!(index, var(a))
        a == minimum(pairs) && push!(index, fmod(slot, g.bm, d), fdiv(slot, g.bm, d))
    end
    add!(g.b, Pointwise(identity, (Read(grouped, Tuple(index)),)), v.dims, v.eltype, v.scalar)
end
