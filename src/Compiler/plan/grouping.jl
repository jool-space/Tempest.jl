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
    GroupedByKey(blocks = [16, 32, 64, 128])

The law that computes the values carrying a key's pairs to the products
that read a tile through it with the pairs bucketed by key value into
blocks of `bm` slots, one form per `bm` of `blocks` (see `key_regions` and
`Grouped`). Each output element is the same fold of the same elements, so
its forms round as the program's own.
"""
struct GroupedByKey <: FormLaw
    blocks::Vector{Int}
end

GroupedByKey() = GroupedByKey([16, 32, 64, 128])

rounds_as_program(::GroupedByKey) = true

"""
A key: value `value` read at `index`, whose expressions are constants and
the pairs' variables, pair `j` the variable `j`, or the digits of one pair
variable (see `flat_key`), its reads lying in `lo:hi`. Its pairs, of
extents `dims`, are the positions of `value` the variables range over,
flattened first fastest.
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
# is not constants and distinct variables, each spanning its axis, nor
# constants and one variable's digits (`flat_key`).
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
            extents[n] == values[a.value].dims[p] || return flat_key(a, extents, values)
            push!(axes, n)
            push!(dims, extents[n])
            push!(index, var(length(axes)))
        else
            return flat_key(a, extents, values)
        end
    end
    isempty(axes) && return nothing
    PairKey(a.value, Tuple(index), a.lo, a.hi, dims), axes
end

# The key a gather is where its index is constants and the digits of one
# variable spanning the positions the others leave, first fastest, as
# `w[:, :, vec(idx)]` reads `idx` at `(p mod k, p ÷ k)`: its pairs are that
# variable's positions, one axis.
function flat_key(a::Indirect, extents, values)
    d = Domain(extents)
    dims = values[a.value].dims
    free = [p for (p, e) in enumerate(a.index) if !isconstant(e)]
    variables = unique(t.first.n for e in a.index[free] for t in variable_terms(e))
    length(variables) == 1 && only(variables) > 0 || return nothing
    n = only(variables)
    extents[n] == prod(dims[free]) || return nothing
    stride = 1
    index = Affine[]
    for (p, e) in enumerate(a.index)
        isconstant(e) && (push!(index, e); continue)
        fmod(fdiv(var(n), stride, d), dims[p], d) == e || return nothing
        push!(index, fmod(fdiv(var(1), stride, Domain((extents[n],))), dims[p], Domain((extents[n],))))
        stride *= dims[p]
    end
    PairKey(a.value, Tuple(index), a.lo, a.hi, [extents[n]]), [n]
end

# The variables an expression mentions, inside divisions and remainders, a
# gather standing as variable 0: its value is no variable's digit.
variable_terms(e::Affine) = reduce(vcat, (variable_terms(t.first) for t in e.terms); init = Pair{Var, Int}[])
variable_terms(a::Var) = [a => 1]
variable_terms(a::Union{Div, Mod}) = variable_terms(a.e)
variable_terms(::Indirect) = [Var(0) => 1]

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
A key's region (see `key_regions`): its members by value, each with the axes
of its own domain that are the pairs, in the pairs' order; its exits, the
members something outside the region reads; and the keys it can hold,
`lo:hi`, as the reads of its products bound them.
"""
struct KeyRegion
    key::PairKey
    lo::Int
    hi::Int
    members::Dict{Int, Vector{Int}}
    exits::Vector{Int}
end

# The domain a value's operands are read over, and its axes that are its
# own domain's, in order: a fold's are the iteration's axes it does not
# reduce.
reading_extents(v::Value) = v.definition isa Reduction ? v.definition.iteration : v.dims
own_axes(v::Value) = v.definition isa Reduction ? [a for a in eachindex(v.definition.iteration) if !(a in v.definition.reduced)] : collect(eachindex(v.dims))

# The axes of value `id`'s reading domain that carry `key`'s pairs, from its
# reads through the key and of values that carry them (`carriers`), which
# agree; nothing where it carries none, and for a fold that reduces one.
function carried_pairs(graph, id, key, carriers)
    v = graph.values[id]
    v.definition isa Union{Pointwise, Reduction} || return nothing
    extents = reading_extents(v)
    pairs = nothing
    agree(found) = pairs === nothing ? (pairs = found; true) : pairs == found
    for o in operands(v.definition)
        if o isa Read && haskey(carriers, o.value)
            found = Int[]
            for p in carriers[o.value]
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
    pairs
end

# Whether `r.index` is the identity over a value of `ndims` axes.
function is_identity_index(index, ndims::Int)
    length(index) == ndims || return false
    for (k, e) in enumerate(index)
        e.constant == 0 && length(e.terms) == 1 && e.terms[1].second == 1 && e.terms[1].first === Var(k) || return false
    end
    true
end

# The reads of values outside `carriers` whose index mentions `key.value`,
# reachable from a `Pointwise` carrier `u` through `Pointwise` carriers alone,
# expressed over `u`'s own axes (memoized per carrier so deep residual chains
# walk each carrier once instead of per reduction).
function carrier_key_reads(graph, u, key, carriers, memo)
    get!(memo, u) do
        val = graph.values[u]
        d = Domain(val.dims)
        found = Tuple{Int, Vector{Affine}}[]
        seen = Set{Tuple{Int, Vector{Affine}}}()
        for r in reads(val.definition)
            if haskey(carriers, r.value) && graph.values[r.value].definition isa Pointwise
                prev = carrier_key_reads(graph, r.value, key, carriers, memo)
                isempty(prev) && continue
                id_idx = is_identity_index(r.index, length(graph.values[r.value].dims))
                for (src, idx) in prev
                    sub = id_idx ? idx : Affine[substitute(e, r.index, d) for e in idx]
                    (src, sub) in seen || (push!(seen, (src, sub)); push!(found, (src, sub)))
                end
            elseif !haskey(carriers, r.value)
                any(e -> any(a -> a.value == key.value, gathers!(Indirect[], e)), r.index) || continue
                sub = collect(Affine, r.index)
                (r.value, sub) in seen || (push!(seen, (r.value, sub)); push!(found, (r.value, sub)))
            end
        end
        found
    end
end

# The reads fold `id` makes, through the maps among `carriers` its operand
# reads, of a tile through `key`: of a value outside them, at an index over
# the fold's iteration that holds the key at the fold's pairs and otherwise
# mentions no pair, an axis it reduces and one it keeps. Each as the value
# read and that index.
function tile_reads(graph, id, key, carriers, memo = Dict{Int, Vector{Tuple{Int, Vector{Affine}}}}())
    v = graph.values[id]
    d = Domain(v.definition.iteration)
    pairs = own_axes(v)[carriers[id]]
    kept = setdiff(own_axes(v), pairs)
    found = Tuple{Int, Vector{Affine}}[]
    seen = Set{Tuple{Int, Vector{Affine}}}()
    function check!(src, index)
        (src, index) in seen && return
        push!(seen, (src, index))
        keyed = any(e -> any(a -> is_key(a, key, pairs, graph.values, d.extents), gathers!(Indirect[], e)), index)
        keyed && !any(e -> mentions_apart(e, pairs, key, graph.values, d.extents), index) &&
            any(e -> any(n -> mentions(e, n), v.definition.reduced), index) && any(e -> any(n -> mentions(e, n), kept), index) &&
            push!(found, (src, index))
    end
    o = v.definition.operand
    if haskey(carriers, o.value) && graph.values[o.value].definition isa Pointwise
        for (src, idx) in carrier_key_reads(graph, o.value, key, carriers, memo)
            check!(src, Affine[substitute(e, o.index, d) for e in idx])
        end
    elseif !haskey(carriers, o.value)
        check!(o.value, collect(Affine, o.index))
    end
    found
end

# The keys a read of `graph` through `key` at `pairs` can hold: an index
# expression that is the key and a constant reads within its value's axis;
# nothing where no read is one.
function key_bounds(graph, reads, key, pairs, extents)
    lo, hi = typemin(Int), typemax(Int)
    for (value, index) in reads, (p, e) in enumerate(index)
        length(e.terms) == 1 && e.terms[1].second == 1 && e.terms[1].first isa Indirect &&
            is_key(e.terms[1].first, key, pairs, graph.values, extents) || continue
        lo = max(lo, -e.constant)
        hi = min(hi, graph.values[value].dims[p] - 1 - e.constant)
    end
    lo == typemin(Int) ? nothing : (lo, hi)
end

"""
    key_regions(graph) -> Vector{KeyRegion}

Each key of `graph` that a product reads a tile through, and the values that
carry its pairs to the products: a map or fold carries them where it reads
through the key or reads values that carry them at their pairs, all its reads
agreeing on which of its axes are the pairs, and a fold reduces none of them.
A product of the key is a fold that reads, through maps that carry the pairs,
a tile through the key: an operand whose index otherwise mentions an axis it
reduces and one it keeps, and no pair, as an expert's matrix is read for
each (choice, token) pair. Slotted by key, a block of pairs reads the tile
once; a slice that varies along the reduced axes alone is a vector per pair,
which the product's tiles along its kept axes already share in the gathered
form. A region's members are the values that carry the pairs and lead,
through such values, to a product: so the slot order is kept through the maps
between two products of a key, and undone where the last's results are read
by what reads them otherwise. Its keys lie within what the products' reads
of the tile bound them to, as a gather reads within its value, and a key no
read bounds has no region. A
recurrence's values carry no key, and a value carries one key, the first.
"""
# A tiny binary min-heap over value ids, so a forward walk visits reachable
# values in strictly ascending id order without scanning the whole graph.
function push_min!(heap::Vector{Int}, x::Int)
    push!(heap, x)
    i = length(heap)
    while i > 1
        p = i >> 1
        heap[p] <= heap[i] && break
        heap[p], heap[i] = heap[i], heap[p]
        i = p
    end
end

function pop_min!(heap::Vector{Int})
    top = heap[1]
    last_val = pop!(heap)
    if !isempty(heap)
        heap[1] = last_val
        i, n = 1, length(heap)
        while true
            l, r = i << 1, (i << 1) + 1
            s = l <= n && heap[l] < heap[i] ? l : i
            r <= n && heap[r] < heap[s] && (s = r)
            s == i && break
            heap[i], heap[s] = heap[s], heap[i]
            i = s
        end
    end
    top
end

function key_regions(graph::IndexGraph)
    values = graph.values
    n = length(values)
    stepped = falses(n)
    foreach(span -> stepped[span] .= true, recurrence_regions(graph))
    found = PairKey[]
    starts = Dict{PairKey, Vector{Int}}()
    for (id, v) in enumerate(values)
        v.definition isa Union{Pointwise, Reduction} && !stepped[id] || continue
        for o in operands(v.definition), e in operand_expressions(o), a in gathers!(Indirect[], e)
            k = pair_key(a, reading_extents(v), values)
            k === nothing && continue
            key = k[1]
            list = get!(starts, key) do
                push!(found, key)
                Int[]
            end
            (isempty(list) || last(list) != id) && push!(list, id)
        end
    end
    isempty(found) && return KeyRegion[]
    claimed = copy(stepped)
    users = readers(graph)
    results = Set(r for o in graph.results for r in read_values(o))
    regions = KeyRegion[]
    queued = falses(n)
    heap = Int[]
    touched = Int[]
    for key in found
        carriers = Dict{Int, Vector{Int}}()
        empty!(heap)
        empty!(touched)
        for id in starts[key]
            id > key.value && !claimed[id] && !queued[id] || continue
            queued[id] = true
            push!(touched, id)
            push_min!(heap, id)
        end
        while !isempty(heap)
            id = pop_min!(heap)
            claimed[id] && continue
            pairs = carried_pairs(graph, id, key, carriers)
            pairs === nothing && continue
            own = own_axes(values[id])
            carriers[id] = [findfirst(==(ax), own) for ax in pairs]
            for u in users[id]
                u > id && !claimed[u] && !queued[u] || continue
                queued[u] = true
                push!(touched, u)
                push_min!(heap, u)
            end
        end
        for id in touched
            queued[id] = false
        end
        lo, hi = key.lo, key.hi
        products = Int[]
        pw_memo = Dict{Int, Vector{Tuple{Int, Vector{Affine}}}}()
        for (id, pairs) in carriers
            values[id].definition isa Reduction || continue
            tiles = tile_reads(graph, id, key, carriers, pw_memo)
            isempty(tiles) && continue
            push!(products, id)
            bounds = key_bounds(graph, tiles, key, own_axes(values[id])[pairs], values[id].definition.iteration)
            bounds === nothing || ((lo, hi) = (max(lo, bounds[1]), min(hi, bounds[2])))
        end
        # A key no product's read bounds, `(k + 1) mod n` where the lowering
        # took the read to lie within the axis, holds keys the bucketing
        # cannot count by; and a dense `(P, R)` bucketing scan is bounded to
        # avoid multi-gigabyte tables on vocab-sized key ranges.
        hi - lo < typemax(Int32) || continue
        P, R = prod(key.dims), hi - lo + 1
        # A key of one value or one pair leaves nothing to bucket, and one the
        # program holds as a constant whose pairs hold distinct values shares no
        # tile: its forms only add work, as GPT's rotary half swap would.
        (isempty(products) || P <= 1 || lo >= hi || R > 4096 || P * R > 32_000_000 || distinct_constant(graph, key)) && continue
        leads = Set(products)
        for id in sort!(collect(keys(carriers)); rev = true)
            any(in(leads), users[id]) && push!(leads, id)
        end
        members = Dict(id => carriers[id] for id in leads)
        exits = sort!([id for id in keys(members) if id in results || any(u -> !haskey(members, u), users[id])])
        foreach(id -> claimed[id] = true, keys(members))
        push!(regions, KeyRegion(key, lo, hi, members, exits))
    end
    regions
end

# Whether `key` reads a constant array whose values at the pairs are distinct.
function distinct_constant(graph, key)
    d = graph.values[key.value].definition
    d isa ConstantArray || return false
    at(pair) = Tuple(evaluate_index(e, pair) + 1 for e in key.index)
    allunique(d.data[at(pair)...] for pair in Iterators.product((0:(n - 1) for n in key.dims)...))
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
    lo, hi = region.lo, region.hi
    P, R = prod(key.dims), hi - lo + 1
    blocks = cld(P + min(P, R) * (bm - 1), bm)
    S = blocks * bm
    over_pairs = Domain((P,))
    whole(n) = Tuple(var(k) for k in 1:n)
    # Pair `j` of the pairs flattened, first fastest.
    strides = cumprod([1; key.dims[1:(end - 1)]])
    coordinate(lin, j, d) = fmod(fdiv(lin, strides[j], d), key.dims[j], d)
    key_at(lin, d) = normalize(0, (Indirect(b.ids[key.value], Tuple(substitute(e, Tuple(coordinate(lin, j, d) for j in eachindex(key.dims)), d) for e in key.index),
        lo, hi) => 1,), d)
    over_hits = Domain((P, R))
    equal = add!(b, Pointwise(==, (IndexOperand(key_at(var(1), over_hits), Int32), IndexOperand(add(var(2), lo, over_hits), Int32))), (P, R), Bool)
    hits = add!(b, Pointwise(Int32, (Read(equal, whole(2)),)), (P, R), Int32)
    counts = add!(b, Reduction(SumFold(), Read(hits, whole(2)), (P, R), (1,)), (R,), Int32)
    held = add!(b, Pointwise(cld, (Read(counts, whole(1)), Literal(Int32(bm)))), (R,), Int32)
    padded = add!(b, Pointwise(*, (Read(held, whole(1)), Literal(Int32(bm)))), (R,), Int32)
    starts = add!(b, Scan(SumFold(), Read(padded, whole(1)), (1,), false, true), (R,), Int32)
    ends = add!(b, Scan(SumFold(), Read(padded, whole(1)), (1,), false, false), (R,), Int32)
    within = add!(b, Scan(SumFold(), Read(hits, whole(2)), (1,), false, false), (P, R), Int32)
    offset = add(key_at(var(1), over_pairs), -lo, over_pairs)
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
    for o in operands(v.definition)
        o isa Read && haskey(g.region.members, o.value) && grouped_value!(g, o.value)
    end
    extents = reading_extents(v)
    pairs = own_axes(v)[g.region.members[id]]
    dims, at, m = slot_axes(extents, pairs, g)
    d = Domain(dims)
    lin = add(normalize(0, (Indirect(g.pair, (add(var(m), mul(var(m + 1), g.bm, d), d),), 1, prod(g.region.key.dims)) => 1,), d), -1, d)
    strides = cumprod([1; g.region.key.dims[1:(end - 1)]])
    arguments = Tuple(a in pairs ? fmod(fdiv(lin, strides[findfirst(==(a), pairs)], d), extents[a], d) : var(at[a]) for a in eachindex(extents))
    block_key = add(normalize(0, (Indirect(g.block_key, (var(m + 1),), 0, g.region.hi - g.region.lo) => 1,), d), g.region.lo, d)
    expression(e) = in_slots(e, arguments, block_key, g, pairs, extents, d)
    function operand(o)
        if o isa Read && haskey(g.region.members, o.value)
            u = g.graph.values[o.value]
            upairs = g.region.members[o.value]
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
    pairs = g.region.members[id]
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

## The law applied to a graph.

# Its regions, and the forms of each region and block size made so far,
# which every exit of the region reads.
struct KeyGrouping
    blocks::Vector{Int}
    regions::Vector{KeyRegion}
    made::Dict{Tuple{Int, Int}, Grouped}
end

applied(law::GroupedByKey, graph) = KeyGrouping(law.blocks, key_regions(graph), Dict{Tuple{Int, Int}, Grouped}())

function forms!(law::KeyGrouping, b::Builder, graph, id)
    k = findfirst(r -> id in r.exits, law.regions)
    k === nothing && return nothing
    region = law.regions[k]
    [Read(read_back!(get!(() -> Grouped(b, graph, region, bm), law.made, (k, bm)), id), identity_index(graph.values[id].dims)) for bm in law.blocks]
end
