# Writes into traced arrays, as functional updates. Any traced array may be
# written: each write records the array's new contents as a node and moves the
# array, with every array sharing its memory, to it. Later reads see the
# latest contents; reads before a write keep what they read. A write of part
# of an array is an `Update`: the old contents with the values written at the
# positions a selection by integers, ranges and arrays of integers, traced or
# not, names. So the program states which elements each write replaces, and
# its derivative masks the old contents and selects the values written. Where
# several land at one position, one of them does, unspecified which, as in
# JAX.
#
# A write into an input, or into a view, reshape or transpose of one, is a
# write into the caller's array: the input's contents when the program ends
# are a result that replaces it (see `trace`).

# Allocation. Julia leaves the contents of `similar` undefined; in a traced
# program they are zero, so reading them before a write is defined.
element_type(::Type{Traced{T}}) where {T} = T
element_type(T) = T

function Base.similar(@nospecialize(x::TracedArray), ::Type{T}, dims::Dims) where {T}
    E = element_type(T)
    E <: Number || throw(ArgumentError("cannot allocate a traced array of non-numeric element type $E; bit-packed outputs are not supported"))
    TracedArray(x.tape, record!(x.tape, Constant(zero(E)), (), dims, E))
end

Base.fill(@nospecialize(v::Traced), dims::Dims) = TracedArray(v.tape, filled(v.tape, v.id, dims))
Base.fill(@nospecialize(v::Traced), dims::Tuple{}) = TracedArray(v.tape, filled(v.tape, v.id, dims))
Base.fill(@nospecialize(v::Traced), dims::Integer...) = fill(v, Dims(dims))

"""
    write!(x, contents, indices = nothing)

Make node `contents` the contents of `x`, or with `indices`, a selection's
integers, ranges and arrays of integers, traced or not, one per axis of `x`,
the elements of `x` they select: the array that owns its memory (`x`, or the
parent of the layouts that make `x`) takes the contents written through those
layouts, and every layout made from it reads them.
"""
function write!(@nospecialize(x::TracedArray), contents::Int, indices = nothing)
    owner = x
    while owner.layout !== nothing
        owner = owner.layout.parent
    end
    isempty(owner.tape.steps) || owner.id > last(owner.tape.steps) || throw(ArgumentError(STEP_WRITE))
    while x.layout !== nothing
        indices, contents = written_through(x.layout.op, x, indices, contents)
        x = x.layout.parent
    end
    x.id = indices === nothing ? contents : written(x, indices, contents)
    moved!(x)
    x
end

# The contents of `x` with the elements `indices` select replaced by node `c`.
written(x, indices, c) = update(x, index_inputs(x.tape, indices)..., c)

# A write of node `c` into layout `x`, at `indices` or whole, as a write into
# its parent: `(indices, c)` there. Elements of a selection or a permutation
# are its parent's at positions a selection of the parent names, and are
# written there as the same write on the parent writes them: in place of
# those positions alone, where the layout's contents written back whole would
# copy them and write over all of the layout. Elements of a reshape at a
# selection are no selection of its parent's, so a reshape is written whole.
# Drop trailing singleton axes of `c` belonging to indices past `n` (which
# index virtual trailing axes of extent one of `x`).
function trim_trailing_indices(tape, n, indices, c)
    length(indices) <= n && return (indices, c)
    extra = sum(i -> i isa Integer ? 0 : ndims(i), indices[(n + 1):end]; init = 0)
    if extra > 0
        dims = tape.nodes[c].dims
        c = record!(tape, Reshape(), (c,), dims[1:(end - extra)], tape.nodes[c].eltype)
    end
    (indices[1:n], c)
end

function written_through(op::Select, x, indices, c)
    selected = map(i -> i isa IndexInput ? TracedArray(x.tape, x.layout.inputs[i.input - 1]) : i, op.indices)
    indices === nothing && return (selected, c)
    indices, c = trim_trailing_indices(x.tape, ndims(x), indices, c)
    (composed(selected, indices), c)
end

function written_through(op::Permute, x, indices, c)
    p, back = x.layout.parent, invperm(op.perm)
    indices === nothing && return (nothing, record!(p.tape, Permute(Tuple(back)), (c,), p.dims, eltype(p)))
    indices, c = trim_trailing_indices(p.tape, ndims(x), indices, c)
    at = ntuple(k -> get(indices, k, 1), ndims(x))
    # The written elements' axes, a block an index, in the parent's order.
    widths = map(i -> i isa Integer ? 0 : ndims(i), at)
    starts = cumsum((0, widths...))
    order = reduce(vcat, [starts[k] .+ (1:widths[k]) for k in back]; init = Int[])
    dims = p.tape.nodes[c].dims
    issorted(order) || (c = record!(p.tape, Permute(Tuple(order)), (c,), map(a -> dims[a], Tuple(order)), eltype(p)))
    (map(a -> at[a], Tuple(back)), c)
end

function written_through(::Reshape, x, indices, c)
    indices === nothing || (c = written(x, indices, c))
    p = x.layout.parent
    (nothing, record!(p.tape, Reshape(), (c,), p.dims, eltype(p)))
end

# A selection by `outer`, then by `inner` of what it selects, as one
# selection: along each axis, the outer index read at the inner indices along
# the axes it keeps, which an integer keeps none of. Inner indices may leave
# out trailing axes of extent one, as Base's do, each at its one position.
function composed(outer, inner)
    indices, j = Any[], 0
    for o in outer
        n = o isa Integer ? 0 : o isa AbstractRange ? 1 : ndims(o)
        push!(indices, o isa Integer ? o : read_at(o, ntuple(k -> get(inner, j + k, 1), n)))
        j += n
    end
    Tuple(indices)
end

# An index read at indices along its axes: itself where they take each
# position; a range, where they are traced, a constant of the program read
# at them.
function read_at(o, at)
    all(k -> at[k] isa AbstractRange && at[k] == 1:size(o, k), eachindex(at)) && return o
    o isa AbstractRange || return index_array(o[at...])
    i = only(at)
    i isa TracedArray || return selection_index(o[i])
    index_array(TracedArray(i.tape, constant!(i.tape, o))[i])
end

# The layouts made from `x` read its new contents. A layout nothing holds any
# more is dropped.
function moved!(x::TracedArray)
    filter!(r -> r.value !== nothing, x.views)
    for r in x.views
        y = r.value
        y === nothing && continue
        y.id = record!(x.tape, y.layout.op, (x.id, y.layout.inputs...), y.dims, eltype(y))
        moved!(y)
    end
end

"""
    joined_write(tape, x, indices, arrays, values, j, positions) -> node

The contents of node `x` with the writes of a loop's steps made at once, as
one write: step `s` writes, as `Update(indices)` does, its slice of node
`values`, the steps its last axis, with the index `j` at `positions[s]`, an
integer or a range, and each index array `IndexInput(k)` the node `first`
of `arrays(k)`, an array every step reads or, where `last` of it says so,
one with the steps its last axis, of which the step reads its slice. The
positions keep the steps' writes apart. The axes from the first to the last
whose index differs from step to step are merged into one, which the write
indexes by the linear index of each element's position along them (see
`linear_index`); the other axes it indexes as each step does.
"""
function joined_write(tape::Tape, x::Int, indices, arrays, values::Int, j, positions; guard = nothing)
    nodes = tape.nodes
    A, T, P = nodes[x].dims, nodes[x].eltype, length(positions)
    stepwise(k) = indices[k] isa IndexInput && last(arrays(indices[k].input))
    function block_of(k)
        i = indices[k]
        i isa Integer && return ()
        i isa IndexInput || return (length(i),)
        id = first(arrays(i.input))
        stepwise(k) ? nodes[id].dims[1:(end - 1)] : nodes[id].dims
    end
    blocks = [block_of(k) for k in eachindex(indices)]
    a, b = extrema([j; filter(stepwise, eachindex(indices))])
    inner = Tuple(Iterators.flatten(blocks[a:b]))
    # The values in the order of the axes the write's index along them
    # gives: the steps beside the axes merged, before those of the indices
    # after them.
    outer = sum(length, blocks[1:(a - 1)]; init = 0)
    V = nodes[values].dims
    perm = (1:(outer + length(inner))..., length(V), (outer + length(inner) + 1):(length(V) - 1)...)
    values = issorted(perm) ? values : record!(tape, Permute(perm), (values,), map(d -> V[d], perm), nodes[values].eltype)
    written = (V[1:outer]..., prod(inner) * P, V[(outer + length(inner) + 1):(end - 1)]...)
    nodes[values].dims == written || (values = record!(tape, Reshape(), (values,), written, nodes[values].eltype))
    nodes[values].eltype === T || (values = record!(tape, Map(Cast{T}()), (values,), written, T))
    guard_id = if guard === nothing
        nothing
    else
        gid, gvaries = guard
        if !gvaries
            gid = record!(tape, Reshape(), (gid,), (nodes[gid].dims..., 1), Bool)
            gid = record!(tape, Map(identity), (gid,), V, Bool)
        end
        gid = issorted(perm) ? gid : record!(tape, Permute(perm), (gid,), map(d -> V[d], perm), Bool)
        nodes[gid].dims == written || (gid = record!(tape, Reshape(), (gid,), written, Bool))
        gid
    end
    # The other indices as each step has them, their index arrays the write's.
    others = Int[]
    renumbered(i) = i isa IndexInput ? (push!(others, first(arrays(i.input))); IndexInput(1 + length(others))) : i
    head = map(renumbered, indices[1:(a - 1)])
    tail = map(renumbered, indices[(b + 1):end])
    only_one_differs = a == b
    following = all(r -> r isa Integer || step(r) == 1, positions) && all(s -> first(positions[s + 1]) == last(positions[s]) + 1, 1:(P - 1))
    if only_one_differs && following
        return update(TracedArray(tape, x), (head..., first(first(positions)):last(last(positions)), tail...), others, values, guard_id)
    end
    # Else of the axes from `a` to `b` merged, by the linear index of each
    # element's position along them, its axes in their block, the steps last.
    before = 0
    components = map(a:b) do k
        i, block = indices[k], blocks[k]
        shape = (ntuple(_ -> 1, before)..., block..., ntuple(_ -> 1, length(inner) - before - length(block))...)
        before += length(block)
        k == j && return sliding_index(tape, positions, shape)
        i isa Integer && return i
        i isa IndexInput || return Traced(tape, constant!(tape, reshape(collect(i), shape..., 1)))
        id = first(arrays(i.input))
        r = record!(tape, Reshape(), (id,), (shape..., stepwise(k) ? P : 1), nodes[id].eltype)
        Traced(tape, record!(tape, Map(BoundedIndex(1, A[k])), (r,), nodes[r].dims, nodes[r].eltype))
    end
    linear = linear_index(components, A[a:b])
    push!(others, record!(tape, Reshape(), (linear.id,), (prod(inner) * P,), node(linear).eltype))
    merged = TracedArray(tape, record!(tape, Reshape(), (x,), (A[1:(a - 1)]..., prod(A[a:b]), A[(b + 1):end]...), T))
    w = update(merged, (head..., IndexInput(1 + length(others)), tail...), others, values, guard_id)
    record!(tape, Reshape(), (w,), A, T)
end

# The index `positions[s]` of each step `s` of a joined write, its elements
# along axes `shape` and the steps last: where each step's starts, stepping
# evenly over the steps, so that lowering sees its first index and the steps'.
function sliding_index(tape, positions, shape)
    P = length(positions)
    stride = first(positions[2]) - first(positions[1])
    steps = Traced(tape, record!(tape, Reshape(), (constant!(tape, 0:stride:((P - 1) * stride)),), (ntuple(_ -> 1, length(shape))..., P), Int))
    start = first(positions)
    start isa Integer && return steps + start
    steps + Traced(tape, record!(tape, Reshape(), (constant!(tape, start),), (shape..., 1), Int))
end

# The arrays that share the memory of `x`: the array that owns it and every
# layout made from it that something still holds, each at the node of its
# contents now.
function sharing(x::TracedArray)
    owner = x
    while owner.layout !== nothing
        owner = owner.layout.parent
    end
    found, pending = TracedArray[], TracedArray[owner]
    while !isempty(pending)
        y = pop!(pending)
        push!(found, y)
        foreach(r -> r.value === nothing || push!(pending, r.value), y.views)
    end
    found
end

"""
    update(x, indices, inputs, v) -> node

The contents of `x` with the elements that `indices` select replaced by those
of node `v`, an array of the selection's shape and the element type of `x`.
`indices` are a selection's, its index arrays the nodes `inputs`.
"""
function update(@nospecialize(x::TracedArray), indices, inputs, v::Int, guard::Union{Nothing, Int} = nothing)
    full = guard === nothing && isempty(inputs) && length(indices) == ndims(x) &&
        all(k -> indices[k] isa AbstractRange && indices[k] == 1:size(x, k), 1:ndims(x))
    full && return v
    # The write's index arrays follow the contents written among its inputs,
    # with any guard last.
    written = map(i -> i isa IndexInput ? IndexInput(i.input + 1) : i, Tuple(indices))
    tail = guard === nothing ? inputs : (inputs..., guard)
    record!(x.tape, Update(written, guard !== nothing), (x.id, v, tail...), x.dims, eltype(x))
end

unguarded_keyed_update(n::Node) = n.op isa Update && !n.op.guarded && any(i -> i isa IndexInput, n.op.indices)

function has_unguarded_keyed(nodes::Vector{Node}, lo::Int, seen = Base.IdSet{LoopBody}())
    for id in lo:length(nodes)
        n = nodes[id]
        unguarded_keyed_update(n) && return true
        if n.op isa Loop && !(n.op.body in seen)
            push!(seen, n.op.body)
            has_unguarded_keyed(n.op.body.program.nodes, 1, seen) && return true
        end
    end
    false
end

"""
    mask_updates(nodes, backward, lo, required) -> (nodes, backward, at)

Recognize masked keyed writes (`cache[key] = ifelse(c, x, cache[key])` or the
swapped branch) among `nodes[lo:end]` once at the program level, rewriting each
matching `Update` to a guarded `Update` so lowering, both interpreters, and
`pullback` share the same masked-write semantics. Uses `lower` directly to
decide read-back address equality (no second address algebra). Returns `nodes`
unchanged when nothing matches.
"""
function mask_updates(nodes::Vector{Node}, backward::BitSet, lo::Int, required)
    has_unguarded_keyed(nodes, lo) || return (nodes, backward, collect(eachindex(nodes)))
    # First rewrite any LoopBody programs referenced in `lo:end`.
    rewritten_bodies = IdDict{LoopBody, LoopBody}()
    body_changed = false
    for id in lo:length(nodes)
        n = nodes[id]
        n.op isa Loop || continue
        body = n.op.body
        haskey(rewritten_bodies, body) && continue
        bp = body.program
        bnodes, bback, bat = mask_updates(bp.nodes, bp.backward, 1, [bp.results; bp.arguments])
        if bnodes !== bp.nodes
            body_changed = true
            new_bp = prune(Program(bnodes, map(a -> bat[a], bp.arguments), map(r -> bat[r], bp.results),
                bp.input_structure, bp.output_structure, bback, bp.writes, bp.gradients))
            rewritten_bodies[body] = LoopBody(new_bp, body.steps, body.carried, body.sliced, body.reverse)
        else
            rewritten_bodies[body] = body
        end
    end
    if body_changed
        nodes = Node[id >= lo && n.op isa Loop ? Node(Loop(rewritten_bodies[n.op.body], n.op.result), n.inputs, n.dims, n.eltype, n.scalar, n.bits, n.prototype) : n
                     for (id, n) in enumerate(nodes)]
    end
    candidates = Int[id for id in lo:length(nodes) if unguarded_keyed_update(nodes[id])]
    isempty(candidates) && return (nodes, backward, collect(eachindex(nodes)))
    # Ask existing lowering to identify masked writes and their ifelse/branch.
    tmp_nodes = any(n -> n.op isa Placeholder, nodes) ?
        Node[n.op isa Placeholder ? Node(Argument(), (), n.dims, n.eltype, n.scalar, n.bits, n.prototype) : n for n in nodes] : nodes
    tmp_args = Int[id for (id, n) in enumerate(tmp_nodes) if n.op isa Argument]
    tmp_results = unique(Int[required; candidates])
    detected = Dict{Int, Tuple{Int, Vector{Int}, Symbol, Bool}}()
    lower(Program(tmp_nodes, tmp_args, tmp_results, nothing, nothing, backward); detect_masked = detected)
    filter!(p -> p.first >= lo, detected)
    isempty(detected) && return (nodes, backward, collect(eachindex(nodes)))
    out = Node[nodes[id] for id in 1:(lo - 1)]
    out_back = BitSet(i for i in backward if i < lo)
    at = zeros(Int, length(nodes))
    at[1:(lo - 1)] .= 1:(lo - 1)
    emit!(n::Node, in_back::Bool) = (push!(out, n); idx = length(out); in_back && push!(out_back, idx); idx)
    function replay_layout(cur::Int, chain::Vector{Int}, T::DataType, in_back::Bool)
        for cid in chain
            cn = nodes[cid]
            cur = if cn.op isa Union{Reshape, Permute}
                emit!(Node(cn.op, (cur,), cn.dims, T, cn.scalar), in_back)
            elseif cn.op isa Select
                emit!(Node(cn.op, (cur, map(i -> at[i], Base.tail(cn.inputs))...), cn.dims, T, cn.scalar), in_back)
            elseif cn.op isa Map
                emit!(Node(Map(identity), (cur,), cn.dims, T, cn.scalar), in_back)
            else
                error("unexpected node $(cn.op) in masked write layout chain")
            end
        end
        cur
    end
    for id in lo:length(nodes)
        n = nodes[id]
        in_back = id in backward
        if !haskey(detected, id)
            at[id] = emit!(Node(n.op, map(i -> at[i], n.inputs), n.dims, n.eltype, n.scalar, n.bits, n.prototype), in_back)
            continue
        end
        ifelse_id, chain, branch, always_write = detected[id]
        u = update_inputs(n.op::Update, n.inputs)
        ifn = nodes[ifelse_id]
        cond_id, yes_id, no_id = ifn.inputs
        kept_id = branch === :no ? yes_id : no_id
        k = at[kept_id]
        kn = out[k]
        val_at_if = if kn.eltype !== ifn.eltype
            emit!(Node(Map(Cast{ifn.eltype}()), (k,), ifn.dims, ifn.eltype, ifn.scalar), in_back)
        elseif kn.dims != ifn.dims || kn.scalar != ifn.scalar
            emit!(Node(Map(identity), (k,), ifn.dims, ifn.eltype, ifn.scalar), in_back)
        else
            k
        end
        new_v = replay_layout(val_at_if, chain, ifn.eltype, in_back)
        mapped_indices = map(i -> at[i], u.indices)
        if always_write
            at[id] = emit!(Node(Update(n.op.indices, false), (at[u.contents], new_v, mapped_indices...), n.dims, n.eltype, n.scalar, n.bits, n.prototype), in_back)
        else
            c = at[cond_id]
            cn = out[c]
            if branch === :yes
                c = emit!(Node(Map(!), (c,), cn.dims, Bool, cn.scalar), in_back)
                cn = out[c]
            end
            guard_at_if = (cn.dims != ifn.dims || cn.scalar != ifn.scalar) ?
                emit!(Node(Map(identity), (c,), ifn.dims, Bool, ifn.scalar), in_back) : c
            new_guard = replay_layout(guard_at_if, chain, Bool, in_back)
            at[id] = emit!(Node(Update(n.op.indices, true), (at[u.contents], new_v, mapped_indices..., new_guard), n.dims, n.eltype, n.scalar, n.bits, n.prototype), in_back)
        end
    end
    (out, out_back, at)
end

function mask_updates!(tape::Tape, lo::Int, required)
    masked_nodes, masked_backward, at = mask_updates(tape.nodes, tape.backward, lo, required)
    masked_nodes === tape.nodes && return identity
    place = zeros(Int, length(masked_nodes))
    place[1:(lo - 1)] .= 1:(lo - 1)
    for id in lo:length(masked_nodes)
        n = masked_nodes[id]
        push!(tape.nodes, Node(n.op, map(x -> place[x], n.inputs), n.dims, n.eltype, n.scalar, n.bits, n.prototype))
        place[id] = length(tape.nodes)
        id in masked_backward && push!(tape.backward, place[id])
    end
    r -> place[at[r]]
end

# The node holding `v`, a number, a handle or an array, with element type `T`.
function converted(tape, v, ::Type{T}) where {T}
    holds_traced(v) && throw(ArgumentError(HOST_CONTAINER))
    v isa Union{Traced, TracedArray} || return constant!(tape, v isa AbstractArray ? convert(AbstractArray{T}, v) : convert(T, v))
    n = node(v)
    n.eltype === T ? v.id : record!(tape, Map(Cast{T}()), (v.id,), n.dims, T; scalar = n.scalar)
end

function Base.setindex!(@nospecialize(x::TracedArray), v, I...)
    holds_traced(v) && return written_each!(x, v, I)
    y, indices = selection(x, I)
    indices = map(i -> i isa AbstractVector{<:Integer} && !(i isa TracedArray) ? linear_range(i) : i, indices)
    for (k, i) in enumerate(indices)
        i isa TracedArray || all(j -> 1 <= j <= size(y, k), i) || throw(BoundsError(x, I))
    end
    dims = Tuple(n for i in indices if !(i isa Integer) for n in size(i))
    T = eltype(x)
    contents = if v isa AbstractArray
        Base.setindex_shape_check(v, map(length, indices)...)
        id = converted(x.tape, v, T)
        size(v) == dims ? id : record!(x.tape, Reshape(), (id,), dims, T)
    else
        isempty(dims) || throw(ArgumentError("indexed assignment with a single value to possibly \
            many locations is not supported; perhaps use broadcasting `.=` instead?"))
        converted(x.tape, v, T)
    end
    write!(y, contents, indices)
    x
end

# `x .= ...`, `broadcast!` and `x ./= n`: the broadcast's result, filled out to
# the shape of `x` and converted to its element type, is its new contents.
function assign!(@nospecialize(x::TracedArray), bc::Broadcast.Broadcasted)
    h = cast(eltype(x), broadcast_handle(bc, x.tape))
    write!(x, filled(x.tape, h.id, x.dims))
    x
end

# Base writes a broadcast by the style of the destination and the broadcast
# combined, which is `TracedStyle` wherever either is traced, whatever array
# the other side holds: the one place every such write comes through.
Broadcast.materialize!(::TracedStyle, @nospecialize(x::TracedArray), bc::Broadcast.Broadcasted) = assign!(x, bc)

# An array the function allocates itself, as `zeros(Float32, n)` does, is a
# constant of the program and holds numbers: what a traced broadcast computes
# is the program's, and is written into arrays allocated from traced ones.
const PLAIN_WRITE = "a traced value cannot be written into an array the function allocates itself, such as `zeros(Float32, n)`; allocate it from a traced array: `similar(x, …)`, `zero(x)` or `fill!(similar(x, …), v)`"

Broadcast.materialize!(::TracedStyle, ::AbstractArray, ::Broadcast.Broadcasted) = throw(ArgumentError(PLAIN_WRITE))

# So is one traced number written into an element of such an array, which
# needs no method here: Base's `setindex!` converts it to the element type,
# which a traced number never is, and the trace explains the `TypeError`
# (see `plain_error`), as for `push!` or a typed field.

# A host array of traced numbers (see `HOST_CONTAINER`) written into a
# traced array is written as Base's loop writes it, each number at its
# position: a write of one number a position, each a choice of that number
# at its position and the contents elsewhere, the choices one kernel's.
# Faster still is the array made by array code, which no loop of numbers is.
function written_each!(@nospecialize(x::TracedArray), v, I)
    J = to_indices(x, I)
    Base.setindex_shape_check(v, (length(i) for i in J if !(i isa Integer))...)
    for (at, e) in zip(Iterators.product(map(i -> i isa Integer ? (i,) : i, J)...), v)
        x[at...] = e
    end
    x
end

function Base.copyto!(@nospecialize(dest::TracedArray), src::AbstractArray)
    length(src) <= length(dest) || throw(ArgumentError("destination has fewer elements than required"))
    holds_traced(src) && return written_each!(dest, src, (1:length(src),))
    length(src) == length(dest) || return copyto!(dest, 1, src, 1, length(src))
    id = converted(dest.tape, src, eltype(dest))
    write!(dest, size(src) == size(dest) ? id : record!(dest.tape, Reshape(), (id,), dest.dims, eltype(dest)))
    dest
end

# The `n` elements of `src` from its `s`th on, written over those of `dest`
# from its `d`th on in linear order: an update of the contents of `dest` laid
# out along one axis, laid back. The layout is a node of this write alone,
# not a view of `dest`: a view is moved by every later write into `dest` until
# the collector drops it (see `moved!`), and Base's `stack` copies each slice
# so, which moved the views of all the slices before at each one, T²/2 nodes
# for a stack of T slices.
function Base.copyto!(@nospecialize(dest::TracedArray), d::Integer, src::AbstractArray, s::Integer, n::Integer)
    n >= 0 || throw(ArgumentError("tried to copy n=$n elements, but n should be nonnegative"))
    n == 0 && return dest
    checkbounds(dest, d:(d + n - 1))
    elements = vec(src)[s:(s + n - 1)]
    tape, T = dest.tape, eltype(dest)
    at = (linear_range(d:(d + n - 1)),)
    ndims(dest) == 1 && (write!(dest, converted(tape, elements, T), at); return dest)
    flat = TracedArray(tape, record!(tape, Reshape(), (dest.id,), (length(dest),), T))
    write!(dest, record!(tape, Reshape(), (update(flat, at, (), converted(tape, elements, T)),), dest.dims, T))
    dest
end

function Base.fill!(@nospecialize(x::TracedArray), v)
    write!(x, filled(x.tape, converted(x.tape, v, eltype(x)), x.dims))
    x
end

function Base.permutedims!(@nospecialize(dest::TracedArray), src::AbstractArray, perm)
    p = permutedims(src, perm)
    size(p) == size(dest) || throw(DimensionMismatch("destination of size $(size(dest)) for a permutation of size $(size(p))"))
    write!(dest, converted(dest.tape, p, eltype(dest)))
    dest
end

function Base.map!(f, @nospecialize(dest::TracedArray), xs::AbstractArray...)
    all(x -> size(x) == size(dest), xs) || throw(DimensionMismatch("map! over arrays of sizes $(map(size, (dest, xs...)))"))
    dest .= f.(xs...)
end
