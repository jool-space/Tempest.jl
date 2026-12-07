# From the program level to the index level. Layout operations become
# formulas; every other node becomes a value over its own domain.

# How a program node is read: a value through a formula over the node's own
# domain, a constant, or an integer computed from the index (a range).
abstract type Access end

struct ValueAccess <: Access
    value::Int
    index::Tuple{Vararg{Affine}}
    ValueAccess(value, @nospecialize(index)) = new(value, index::Tuple{Vararg{Affine}})
end

struct LiteralAccess{T} <: Access
    value::T
end

struct IndexAccess <: Access
    expr::Affine
    eltype::DataType
end

# Each variable of a domain, read as itself; an axis of extent one reads zero,
# the canonical form of its only index.
identity_index(@nospecialize(dims)) = ntuple(k -> dims[k] == 1 ? constant(0) : var(k), length(dims)::Int)

# A value ranges over the axes of its node wider than one, so programs that
# differ by axes of extent one have the same values; the node reads its value
# at the variables of those axes.
wide_index(@nospecialize(dims)) = map_elements(var, wide_axes(dims))

# Expressions over a shape as expressions over its axes `keep`: each kept axis
# its variable among them, any other (of extent one) zero; and their domain.
#
# The functions of this file take shapes, indices and operands as the tuples
# a program makes them, of its ranks and kinds, and are compiled once for
# all of them: those arguments unspecialized, mapped by `map_elements`.
function narrowing(@nospecialize(dims), @nospecialize(keep))
    index = ntuple(k -> (j = findfirst(==(k), keep)) === nothing ? constant(0) : var(j), length(dims)::Int)
    (index, Domain(map_elements(k -> dims[k], keep)))
end

narrow(o::Read, @nospecialize(n)) = Read(o.value, substituted(o.index, n[1], n[2]))
narrow(o::Literal, @nospecialize(_)) = o
narrow(o::IndexOperand{T}, @nospecialize(n)) where {T} = IndexOperand(substitute(o.expr, n[1], n[2]), T)

# A definition over a node of shape `dims` as one over its value's domain.
narrow(d::Input, @nospecialize(dims)) = d
narrow(d::ConstantArray, @nospecialize(dims)) = ConstantArray(reshape(d.data, map_elements(k -> dims[k], wide_axes(dims))))
narrow(d::Pointwise, @nospecialize(dims)) = (n = narrowing(dims, wide_axes(dims)); Pointwise(d.f, map_elements(@nospecialize(o) -> narrow(o, n), d.operands)))

# A fold ranges over the axes of its iteration wider than one, and over its
# reduced axes even of extent one when all of them are.
function narrow(d::Reduction, @nospecialize(dims))
    s = d.iteration
    keep = all(k -> s[k] == 1, d.reduced) ? Tuple(k for k in eachindex(s) if s[k] != 1 || k in d.reduced) : wide_axes(s)
    n = narrowing(s, keep)
    Reduction(d.fold, narrow(d.operand, n), n[2].extents, Tuple(j for (j, k) in enumerate(keep) if k in d.reduced))
end

# A fold by key keeps the key's formulas for its value's wide axes, and reads
# the contents it starts from over them; its iteration is narrowed where it is
# formed.
narrow(d::Keyed, @nospecialize(dims)) = Keyed(d.fold, d.operand, d.iteration, map_elements(k -> d.key[k], wide_axes(dims)),
    d.into === nothing ? nothing : narrow(d.into, narrowing(dims, wide_axes(dims))), d.guard)

# A scan ranges over its node's wide axes, as a map does; along an axis of
# extent one, each position is its own prefix.
function narrow(d::Scan, @nospecialize(dims))
    keep = wide_axes(dims)
    n = narrowing(dims, keep)
    Scan(d.fold, narrow(d.operand, n), Tuple(j for (j, k) in enumerate(keep) if k in d.axes), d.reverse, d.exclusive)
end

# A recurrence's state keeps its axis among the wide ones: its steps are more than one.
function narrow(d::Carried, @nospecialize(dims))
    n = narrowing(dims, wide_axes(dims))
    Carried(narrow(d.init, n), narrow(d.from, n), findfirst(==(d.axis), wide_axes(dims)), d.reverse)
end

# Julia broadcasts a node into a reader's domain by reading each of its axes at
# the reader's variable for it, as `identity_index` does.
broadcast_index(@nospecialize(dims)) = identity_index(dims)

operand(a::ValueAccess, @nospecialize(dims), reader::Domain) =
    Read(a.value, substituted(a.index, broadcast_index(dims), reader))
operand(a::LiteralAccess, @nospecialize(dims), ::Domain) = Literal(a.value)
operand(a::IndexAccess, @nospecialize(dims), reader::Domain) =
    IndexOperand(substitute(a.expr, broadcast_index(dims), reader), a.eltype)

function linear_index(@nospecialize(dims), d::Domain)
    linear = constant(0)
    stride = 1
    for (k, n) in enumerate(dims)
        linear = add(linear, scale(var(k), stride), d)
        stride *= n
    end
    linear
end

delinearize(linear, @nospecialize(dims), d::Domain) = map_elements((n, stride) -> fmod(fdiv(linear, stride, d), n, d), dims, dense_strides(dims))

# The index of a layout node's input, for each index of the node, as
# expressions over the node's domain. `held(i, axis, extent)` is the index
# that index array `i` of a selection holds where its axes are the node's from
# `axis + 1` on, and how many axes it has.
Base.@nospecializeinfer layout_index(::Reshape, @nospecialize(dims), @nospecialize(parentdims), d, held) = delinearize(linear_index(dims, d), parentdims, d)

Base.@nospecializeinfer function layout_index(op::Permute, @nospecialize(dims), @nospecialize(parentdims), d, held)
    index = Vector{Affine}(undef, length(parentdims))
    for (k, p) in enumerate(op.perm)
        index[p] = var(k)
    end
    Tuple(index)
end

Base.@nospecializeinfer function layout_index(op::Select, @nospecialize(dims), @nospecialize(parentdims), d, held)
    index = Vector{Affine}(undef, length(op.indices))
    axis = 0
    for (p, i) in enumerate(op.indices)
        if i isa Integer
            index[p] = constant(Int(i) - 1)
        elseif i isa AbstractRange
            axis += 1
            index[p] = add(scale(var(axis), Int(step(i))), Int(first(i)) - 1, d)
        else
            e, rank = held(i, axis, parentdims[p])
            axis += rank::Int
            index[p] = e
        end
    end
    Tuple(index)
end

# The zero-based index that an array of one-based indices into an axis of
# `extent` holds at `at`, its index over `d`. A value is read through an
# indirect term, a gather, whose entries lie in the axis (between a constant
# array's extremes); an index computed from the position is a formula, and
# so is one a map computes from others by sums, differences and products by
# constants (see `formula`).
function held_index(a::ValueAccess, @nospecialize(at), d, values, extent)
    index = substituted(a.index, at, d)
    computed = formula(ValueAccess(a.value, index), values, d)
    computed === nothing || return add(computed, -1, d)
    data = values[a.value].definition
    lo, hi = data isa ConstantArray && !isempty(data.data) ? extrema(data.data) : (1, extent)
    add(normalize(0, (Indirect(a.value, index, lo, hi) => 1,), d), -1, d)
end

"""
    formula(access, values, d) -> Affine or nothing

The integers a value holds where `access` reads it, as a formula over `d`
in what they are computed from, where a map computes them from integers by
sums, differences, negations, products by a constant and conversions to
another integer type: the formula of each, an integer read from a value no
such map computes as an indirect term, between its type's extremes, or a
constant array's. Nothing for anything else: a product of two reads, a
division, a minimum or a choice is no formula, and its value is stored, as
an index Julia computes is an array. So the index of an index stays in the
kernel reading by it, as the linear index over axes merged, the Cartesian
index's or a joined write's, which a kernel of its own stored before.
"""
function formula(a::ValueAccess, values, d)
    v = values[a.value]
    def = v.definition
    def isa Pointwise && v.eltype <: Integer || return nothing
    if def.f isa BoundedIndex
        return bounded_formula(access(only(def.operands), a.index, d), values, d, def.f.lo, def.f.hi)
    end
    terms = map_elements(@nospecialize(o) -> formula_term(access(o, a.index, d), values, d), def.operands)
    any_element(isnothing, terms) && return nothing
    combined(def.f, terms, d)
end

function bounded_formula(a::ValueAccess, values, d, blo::Int, bhi::Int)
    computed = formula(a, values, d)
    if computed !== nothing
        if length(computed.terms) == 1 && computed.terms[1].first isa Indirect && abs(computed.terms[1].second) == 1
            ind, s = computed.terms[1]
            nlo = s == 1 ? max(ind.lo, blo - computed.constant) : max(ind.lo, computed.constant - bhi)
            nhi = s == 1 ? min(ind.hi, bhi - computed.constant) : min(ind.hi, computed.constant - blo)
            nlo <= nhi && return Affine(computed.constant, (Indirect(ind.value, ind.index, nlo, nhi) => s,))
        end
        return computed
    end
    v = values[a.value]
    v.eltype <: Integer || return nothing
    lo, hi = v.definition isa ConstantArray && !isempty(v.definition.data) ? extrema(v.definition.data) : (blo, bhi)
    normalize(0, (Indirect(a.value, a.index, max(Int(lo), blo), min(Int(hi), bhi)) => 1,), d)
end
bounded_formula(a::IndexAccess, values, d, blo::Int, bhi::Int) = a.expr
bounded_formula(a::LiteralAccess, values, d, blo::Int, bhi::Int) = a.value isa Integer ? constant(Int(a.value)) : nothing

# A read of a value no map of sums computes is an indirect term: an integer
# that indexes an array once added to others, within an index's range, so
# that the formulas' ranges are an index's too, where its type's extremes,
# scaled, would overflow.
const INDEX_RANGE = (-typemax(Int32), typemax(Int32))
function formula_term(a::ValueAccess, values, d)
    computed = formula(a, values, d)
    computed === nothing || return computed
    v = values[a.value]
    v.eltype <: Integer || return nothing
    lo, hi = v.definition isa ConstantArray && !isempty(v.definition.data) ? extrema(v.definition.data) : INDEX_RANGE
    normalize(0, (Indirect(a.value, a.index, Int(lo), Int(hi)) => 1,), d)
end
formula_term(a::IndexAccess, values, d) = a.expr
formula_term(a::LiteralAccess, values, d) = a.value isa Integer ? constant(Int(a.value)) : nothing

combined(::typeof(+), terms, d) = foldl((x, y) -> add(x, y, d), terms)
combined(::typeof(-), (x,)::Tuple{Affine}, d) = scale(x, -1)
combined(::typeof(-), (x, y)::Tuple{Affine, Affine}, d) = add(x, scale(y, -1), d)
combined(::typeof(*), (x, y)::Tuple{Affine, Affine}, d) = isconstant(x) ? mul(y, x.constant, d) : isconstant(y) ? mul(x, y.constant, d) : nothing
combined(::Cast{T}, (x,)::Tuple{Affine}, d) where {T <: Integer} = x
combined(::typeof(identity), (x,)::Tuple{Affine}, d) = x
combined(f, terms, d) = nothing
held_index(a::IndexAccess, @nospecialize(at), d, values, extent) = add(substitute(a.expr, at, d), -1, d)
held_index(a::LiteralAccess, @nospecialize(at), d, values, extent) = constant(Int(a.value) - 1)

# The `held` that `layout_index` asks of the index arrays of a selection, which
# are inputs of the node.
function held_by_inputs(inputs, input_dims, d, values)
    function (i, axis, extent)
        rank = length(input_dims[i.input])
        (held_index(inputs[i.input], ntuple(j -> var(axis + j), rank), d, values, extent), rank)
    end
end

compose(a::ValueAccess, @nospecialize(index), d) = ValueAccess(a.value, substituted(a.index, index, d))
compose(a::LiteralAccess, @nospecialize(index), d) = a
compose(a::IndexAccess, @nospecialize(index), d) = IndexAccess(substitute(a.expr, index, d), a.eltype)

# A read of a select by positions, where its condition is decided at every
# position the read reaches, is a read of the branch taken there: a slice of
# a write that misses what was written reads the contents written over, as
# XLA simplifies a slice of a dynamic update. So the cotangent of a
# concatenation reaches each piece as a slice of it, rather than through the
# masks of every piece written after.
function taken(a::ValueAccess, values, d::Domain)
    while true
        def = values[a.value].definition
        def isa Pointwise && def.f === ifelse || return a
        c = decided(values, def.operands[1], a.index, d)
        c === nothing && return a
        a = access(def.operands[c ? 2 : 3], a.index, d)
        a isa ValueAccess || return a
    end
end
taken(a::Access, values, d::Domain) = a

access(o::Read, @nospecialize(index), d) = ValueAccess(o.value, substituted(o.index, index, d))
access(o::Literal, @nospecialize(index), d) = LiteralAccess(o.value)
access(o::IndexOperand{T}, @nospecialize(index), d) where {T} = IndexAccess(substitute(o.expr, index, d), T)

# Whether a condition read at `index` holds at every position of `d`, at
# none, or neither (nothing): comparisons of positions, by the ranges of
# their formulas, and conjunctions, disjunctions and negations of those.
decided(values, o::Literal{Bool}, @nospecialize(index), d::Domain) = o.value
decided(values, o::Operand, @nospecialize(index), d::Domain) = nothing
function decided(values, o::Read, @nospecialize(index), d::Domain)
    def = values[o.value].definition
    def isa Pointwise || return nothing
    at = substituted(o.index, index, d)
    xs = def.operands
    if def.f === (&) || def.f === (|)
        cs = map_elements(@nospecialize(x) -> decided(values, x, at, d), xs)
        all = def.f === (&)
        any_element(==(!all), cs) && return !all
        all_elements(==(all), cs) ? all : nothing
    elseif def.f === (!)
        c = decided(values, only(xs), at, d)
        c === nothing ? nothing : !c
    elseif def.f in (<, <=, >, >=, ==, !=) && length(xs) == 2
        es = map_elements(@nospecialize(x) -> position_formula(x, at, d), xs)
        any_element(isnothing, es) && return nothing
        lo, hi = affine_range(add(es[1], scale(es[2], -1), d), d)
        holds_throughout(def.f, lo, hi) ? true : fails_throughout(def.f, lo, hi) ? false : nothing
    else
        nothing
    end
end

# Whether a comparison of two positions holds at every one, or at none, where
# the first less the second ranges from `lo` to `hi`.
holds_throughout(::typeof(<), lo, hi) = hi < 0
holds_throughout(::typeof(<=), lo, hi) = hi <= 0
holds_throughout(::typeof(>), lo, hi) = lo > 0
holds_throughout(::typeof(>=), lo, hi) = lo >= 0
holds_throughout(::typeof(==), lo, hi) = lo == hi == 0
holds_throughout(::typeof(!=), lo, hi) = fails_throughout(==, lo, hi)

fails_throughout(::typeof(<), lo, hi) = lo >= 0
fails_throughout(::typeof(<=), lo, hi) = lo > 0
fails_throughout(::typeof(>), lo, hi) = hi <= 0
fails_throughout(::typeof(>=), lo, hi) = hi < 0
fails_throughout(::typeof(==), lo, hi) = lo > 0 || hi < 0
fails_throughout(::typeof(!=), lo, hi) = holds_throughout(==, lo, hi)

# A position compared, as a formula over `d`: one of an integer type its
# range fits, so that the comparison in that type is the formulas'.
function position_formula(o::IndexOperand{T}, @nospecialize(at), d::Domain) where {T}
    T <: Integer || return nothing
    e = substitute(o.expr, at, d)
    lo, hi = affine_range(e, d)
    typemin(T) <= lo && hi <= typemax(T) ? e : nothing
end
position_formula(o::Literal{<:Integer}, @nospecialize(at), d::Domain) = o.value isa Bool ? nothing : constant(Int(o.value))
position_formula(o::Operand, @nospecialize(at), d::Domain) = nothing

# Pieces that cover a value together are a formula, as a scatter that covers
# its result is: a select between reads of one value, or a sum of such reads
# each selected over zero, where each read is the first a step on and is
# selected where one formula of the position lies in a block of its own, the
# blocks one width apart and covering the formula's range, is that value read
# at the block the position lies in. Slices concatenated are one, the results
# of a recurrence's steps concatenated say, and so is their adjoint, a sum of
# what each slice receives, scattered. Nothing for any other definition.
# `found` keeps the pieces of the values read (see `pieces`).
function covering(values, def::Pointwise, d::Domain, T, found)
    def.f === ifelse || def.f === (+) || return nothing
    set = pieces(values, def, identity_index(d.extents), d, found)
    set === nothing && return nothing
    set.count >= 2 && set.value != 0 && values[set.value].eltype === T && set.formula !== nothing || return nothing
    # The formula the masks bound, from either side; the blocks, which
    # cover its range only where they hold as many positions as it has.
    e = set.formula
    lo, hi = affine_range(e, d)
    set.held == hi - lo + 1 || return nothing
    ps = listed(set)
    blocks = map(p -> p.block, ps)
    order = sortperm(blocks)
    width = equal_width(blocks, order, lo, hi)
    width === nothing && return nothing
    base, next = ps[order[1]].read.index, ps[order[2]].read.index
    steps = map_elements((x, y) -> add(y, scale(x, -1), d), base, next)
    all_elements(isconstant, steps) || return nothing
    for (j, k) in enumerate(order)
        ps[k].read.index == map_elements((x, s) -> add(x, (j - 1) * s.constant, d), base, steps) || return nothing
    end
    block = fdiv(add(e, -lo, d), width, d)
    Read(ps[1].read.value, map_elements((x, s) -> add(x, mul(block, s.constant, d), d), base, steps))
end

# The width of the blocks, in order, where they follow one another from `lo` to
# `hi`, each as wide as the first but the last, which may stop at `hi`.
function equal_width(blocks, order, lo, hi)
    first_block = blocks[order[1]]
    width = first_block[2] - first_block[1] + 1
    width >= 1 || return nothing
    for (j, k) in enumerate(order)
        a, b = blocks[k]
        a == lo + (j - 1) * width && b == min(a + width - 1, hi) || return nothing
    end
    blocks[order[end]][2] == hi || return nothing
    width
end

"""
A read a select chooses where its mask holds, and the block of positions
that mask bounds: the formula of the position its first bound bounds, its
first term positive, and the least and the most the formula is over the
domain where the mask holds; or no formula, where the mask bounds none, or
another besides.
"""
struct Piece
    read::Read
    formula::Union{Nothing, Affine}
    block::Tuple{Int, Int}
end

unbounded_piece(read::Read) = Piece(read, nothing, (0, -1))

function Piece(read::Read, mask, d::Domain)
    isempty(mask) && return unbounded_piece(read)
    e = Affine(0, first(mask).terms)
    isempty(e.terms) && return unbounded_piece(read)
    e = e.terms[1].second < 0 ? scale(e, -1) : e
    lo, hi = affine_range(e, d)
    a, b = lo, hi
    for m in mask
        if m.terms == e.terms
            b = min(b, -m.constant)
        elseif m.terms == scale(e, -1).terms
            a = max(a, m.constant)
        else
            return unbounded_piece(read)
        end
    end
    Piece(read, e, (a, b))
end

"""
The pieces a select, or a sum of selects over zero, chooses between, as
`pieces` finds them: those of this select or sum, and of the selects below
it, which it shares with every value it reads them through; and what is
read where none is chosen. With what all of them have in common: how many
they are, the value their reads read, or 0 where they read several, the
formula their masks bound, or nothing where they bound several or not one,
and how many positions their blocks hold. So pieces that cannot cover their
value, a concatenation written part of the way, are known without listing
them.
"""
struct Pieces
    own::Vector{Piece}
    below::Vector{Pieces}
    rest::Operand
    count::Int
    value::Int
    formula::Union{Nothing, Affine}
    held::Int
end

function Pieces(own::Vector{Piece}, below::Vector{Pieces}, rest::Operand)
    reads = Int[[p.read.value for p in own]; [s.value for s in below]]
    formulas = Union{Nothing, Affine}[[p.formula for p in own]; [s.formula for s in below]]
    value = all(==(first(reads)), reads) ? first(reads) : 0
    formula = all(f -> f !== nothing && f == first(formulas), formulas) ? first(formulas) : nothing
    held = sum(p -> p.block[2] - p.block[1] + 1, own; init = 0) + sum(s -> s.held, below; init = 0)
    Pieces(own, below, rest, length(own) + sum(s -> s.count, below; init = 0), value, formula, held)
end

# The pieces listed, each select's before those below it.
listed(set::Pieces) = foldl((out, s) -> append!(out, listed(s)), set.below; init = copy(set.own))

# The pieces `def`, its variables at `at`, selects between: each a read and the
# mask, formulas at most zero, where it is selected; and what `def` is where
# none is, zero for a sum. Nothing when it is no such select or sum. The
# pieces of a value read are kept in `found`, by the value, where it is read
# and the domain: a concatenation's every write is a select over the write
# before, and each sought its pieces through all the writes before it, T²/2
# selects for T slices.
function pieces(values, def::Pointwise, @nospecialize(at), d::Domain, found)
    through(o::Read) = Read(o.value, substituted(o.index, at, d))
    through(o) = o
    function inner(o)
        o isa Read && values[o.value].definition isa Pointwise || return nothing
        r = through(o)
        get!(() -> pieces(values, values[r.value].definition, r.index, d, found), found, (r.value, r.index, d))
    end
    if def.f === ifelse && length(def.operands) == 3
        c, x, y = def.operands
        m = block_mask(values, c, at, d)
        (m === nothing || !(x isa Read)) && return nothing
        rest = inner(y)
        piece = Piece(through(x), m, d)
        return rest === nothing ? Pieces([piece], Pieces[], through(y)) : Pieces([piece], [rest], rest.rest)
    elseif def.f === (+) && length(def.operands) == 2
        zeros = Pieces[]
        for o in def.operands
            p = inner(o)
            p !== nothing && p.rest isa Literal && iszero(p.rest.value) || return nothing
            push!(zeros, p)
        end
        return Pieces(Piece[], zeros, zeros[1].rest)
    end
    nothing
end

# A condition read at `at` as a mask: comparisons of positions and their
# conjunctions.
function block_mask(values, o::Read, @nospecialize(at), d::Domain)
    def = values[o.value].definition
    def isa Pointwise || return nothing
    at = substituted(o.index, at, d)
    if def.f === (&)
        parts = map_elements(@nospecialize(x) -> block_mask(values, x, at, d), def.operands)
        return any_element(isnothing, parts) ? nothing : reduce(vcat, parts)
    end
    def.f in (<, <=, >, >=, ==) && length(def.operands) == 2 || return nothing
    a, b = map_elements(@nospecialize(x) -> position_formula(x, at, d), def.operands)
    (a === nothing || b === nothing) && return nothing
    def.f === (==) && return [comparison_mask(<=, a, b, d); comparison_mask(>=, a, b, d)]
    comparison_mask(def.f, a, b, d)
end
block_mask(values, o::Literal{Bool}, @nospecialize(at), d::Domain) = o.value ? Affine[] : nothing
block_mask(values, o::Operand, @nospecialize(at), d::Domain) = nothing

# A node of shape `dims` filled out to a larger shape, as Julia broadcasts.
fill_out(a::ValueAccess, @nospecialize(dims), d) = ValueAccess(a.value, substituted(a.index, broadcast_index(dims), d))
fill_out(a::LiteralAccess, @nospecialize(dims), d) = a
fill_out(a::IndexAccess, @nospecialize(dims), d) = IndexAccess(substitute(a.expr, broadcast_index(dims), d), a.eltype)

indexed_by_positions(op) = !any(i -> i isa IndexInput, op.indices)

# A scatter or a write by integers and ranges places its input: each element
# lands at one position, and every other position is `otherwise`, zero or the
# contents written over. At each position, a select between the input, read
# where the position came from, and `otherwise`. The read wraps around the
# input's axes, so that it stays inside them where it is not selected; a
# scatter that covers its result is a formula.
function placement!(value!, indices, input, otherwise, n, d)
    i = identity_index(n.dims)
    # Of no elements none is placed: every position is `otherwise`.
    any(s -> !(s isa Integer) && isempty(s), indices) && return access(otherwise, i, d)
    conditions = ValueAccess[]
    condition!(f, e, c) = push!(conditions, value!(Pointwise(f, (IndexOperand(e, Int32), Literal(Int32(c)))), n.dims, Bool))
    source = Affine[]
    for (k, s) in enumerate(indices)
        if s isa Integer
            n.dims[k] == 1 || condition!(==, i[k], s - 1)
            continue
        end
        stride = abs(step(s))
        distance = step(s) > 0 ? add(i[k], 1 - Int(first(s)), d) : add(scale(i[k], -1), Int(first(s)) - 1, d)
        push!(source, fmod(fdiv(distance, stride, d), length(s), d))
        lo, hi = affine_range(distance, d)
        lo < 0 && condition!(>=, distance, 0)
        hi > (length(s) - 1) * stride && condition!(<=, distance, (length(s) - 1) * stride)
        stride > 1 && condition!(==, fmod(distance, stride, d), 0)
    end
    placed = compose(input, Tuple(source), d)
    isempty(conditions) && return placed
    read(a) = operand(a, n.dims, d)
    mask = foldl((a, b) -> value!(Pointwise(&, (read(a), read(b))), n.dims, Bool), conditions)
    # A `true` placed over `false` is the mask itself.
    otherwise == Literal(false) && read(placed) == Literal(true) && return mask
    value!(Pointwise(ifelse, (read(mask), read(placed), otherwise)), n)
end

# The elements of a scatter or a write by index arrays, input `k` of the
# node, each at the position a selection by `indices` reads: the elements over
# their wide axes, and the selection's formula over them, the key. Where the
# elements are a value read in its storage order, they are taken over that
# value's domain, so that a fold of them can join the kernel computing it.
function keyed_elements(indices, k, inputs, input_dims, n, values; guard_input = nothing)
    dims = input_dims[k]
    d = Domain(dims)
    held = held_by_inputs(inputs, input_dims, d, values)
    index, iteration = narrowing(dims, wide_axes(dims))
    key = substituted(layout_index(Select(indices), dims, n.dims, d, held), index, iteration)
    elements = narrow(operand(inputs[k], dims, d), (index, iteration))
    guard = guard_input === nothing ? nothing : narrow(operand(guard_input, dims, d), (index, iteration))
    in_storage_order = elements isa Read && values[elements.value].dims != iteration.extents &&
                       reads_storage(values[elements.value], elements.index, iteration.extents)
    if in_storage_order
        own = Domain(values[elements.value].dims)
        at = delinearize(linear_index(own.extents, own), iteration.extents, own)
        key = substituted(key, at, own)
        elements = Read(elements.value, identity_index(own.extents))
        guard === nothing || (guard = narrow(guard, (at, own)))
        iteration = own
    end
    (elements, iteration.extents, key, guard)
end

# A scatter by index arrays adds each element at the position the selection
# it is the adjoint of reads it from: a sum by key. Half-precision elements are
# summed in Float32 and rounded once, after the fold.
function scattered!(value!, op::Scatter, inputs, input_dims, n, values)
    elements, iteration, key, _ = keyed_elements(op.indices, 1, inputs, input_dims, n, values)
    A = n.eltype <: HalfFloat ? Float32 : n.eltype
    sums = value!(Keyed(SumFold(), elements, iteration, key), n.dims, A; scalar = n.scalar)
    A === n.eltype && return sums
    value!(Pointwise(Cast{n.eltype}(), (operand(sums, n.dims, Domain(n.dims)),)), n)
end

# Detect whether an unguarded write of `ifelse(c, x, into[key])` (or the
# swapped branch) reads back the contents it starts from at its own key.
# Used by `mask_updates` via `lower(...; detect_masked)` so recognition runs
# once at the program level with the exact address algebra of lowering.
function detect_masked_write(values, elements, iteration, key, into)
    into isa Read && elements isa Read || return nothing
    def = values[elements.value].definition
    def isa Pointwise && def.f === ifelse && length(def.operands) == 3 || return nothing
    d = Domain(iteration)
    into_at_key = substituted(into.index, key, d)
    through(o::Read) = Read(o.value, substituted(o.index, elements.index, d))
    through(o::IndexOperand{T}) where {T} = IndexOperand{T}(substitute(o.expr, elements.index, d))
    through(o::Literal) = o
    reads_into_at_key(o) = o isa Read && o.value == into.value && same_address(o.index, into_at_key)
    cond, yes, no = through(def.operands[1]), through(def.operands[2]), through(def.operands[3])
    eltype_of(values, cond) === Bool || return nothing
    if reads_into_at_key(no)
        return (elements.value, :no, cond == Literal(true))
    elseif reads_into_at_key(yes)
        return (elements.value, :yes, cond == Literal(false))
    end
    nothing
end

# Walk back from an `Update`'s value input through elementwise layout nodes to
# the `Map(ifelse)` node that lowered to `target_val`. Never looks through
# `stopgrad` or `Stated` maps, whose derivatives differ from their values'.
function unwrap_to_ifelse(nodes::Vector{Node}, start_id::Int, target_val::Int, access::Vector{Access})
    chain = Int[]
    cur = start_id
    while true
        n = nodes[cur]
        if n.op isa Map && n.op.f === ifelse && isassigned(access, cur) && access[cur] isa ValueAccess && access[cur].value == target_val
            return (cur, reverse!(chain))
        elseif n.op isa Union{Reshape, Permute, Select} ||
               (n.op isa Map && n.op.f === identity && nodes[only(n.inputs)].eltype === n.eltype)
            push!(chain, cur)
            cur = first(n.inputs)
        else
            return nothing
        end
    end
end

# A write by index arrays places each element at the position the selection
# reads, over the contents written: an overwrite by key into them.
function written!(value!, op::Update, inputs, input_dims, n, values;
        detect_masked = nothing, orig_id = nothing, node_id = 0, nodes = nothing, access = nothing)
    u = update_inputs(op, inputs)
    elements, iteration, key, guard = keyed_elements(op.indices, 2, inputs, input_dims, n, values; guard_input = u.guard)
    into = operand(u.contents, n.dims, Domain(n.dims))
    if detect_masked !== nothing && !op.guarded && orig_id[node_id] != 0
        hit = detect_masked_write(values, elements, iteration, key, into)
        if hit !== nothing
            target_val, branch, always_write = hit
            u_node = update_inputs(op, nodes[node_id].inputs)
            unwrapped = unwrap_to_ifelse(nodes, u_node.values, target_val, access)
            if unwrapped !== nothing
                ifelse_id, chain = unwrapped
                if orig_id[ifelse_id] != 0 && all(cid -> orig_id[cid] != 0, chain)
                    detect_masked[orig_id[node_id]] = (orig_id[ifelse_id], Int[orig_id[cid] for cid in chain], branch, always_write)
                end
            end
        end
    end
    guard == Literal(true) && (guard = nothing)
    value!(Keyed(Overwrite(), elements, iteration, key, into, guard), n)
end

# A product is a sum fold of a pointwise product: over the domain of the
# result's axes then the summed ones, the two operands (converted to Float32
# when they are half precision) are multiplied and summed over the summed axes.
# The result reads that reduction through a formula. Kernels recognize the
# pattern; nothing else needs to. A product that sums no axis, an outer
# product, is the pointwise product itself.
function contraction!(value!, op::Contract, inputs, input_dims, n)
    summed = [l for l in op.a if l in op.b && !(l in op.out)]
    labels = [collect(op.out); summed]
    extent = Dict{Int, Int}()
    foreach((l, e) -> extent[l] = e, (op.a..., op.b...), (input_dims[1]..., input_dims[2]...))
    iteration = Tuple(extent[l] for l in labels)
    d = Domain(iteration)
    # A factor read at the labels `ls`: a value, or a constant or positions
    # filling the factor's shape.
    read(access, ls) = operand(compose(access, Tuple(var(findfirst(==(l), labels)) for l in ls), d), iteration, d)
    A = n.eltype <: HalfFloat ? Float32 : n.eltype
    function factor(access, ls)
        r = read(access, ls)
        A === n.eltype && return r
        cast = value!(Pointwise(Cast{A}(), (r,)), iteration, A)
        Read(cast.value, cast.index)
    end
    product = value!(Pointwise(*, (factor(inputs[1], op.a), factor(inputs[2], op.b))), iteration, A)
    reduced = Tuple((length(op.out) + 1):length(labels))
    if isempty(reduced)
        A === n.eltype && return product
        return value!(Pointwise(Cast{n.eltype}(), (Read(product.value, product.index),)), iteration, n.eltype)
    end
    kept = ntuple(k -> k in reduced ? 1 : iteration[k], length(iteration)::Int)
    # The result's axes come first, so its value is read at the same variables.
    value!(Reduction(SumFold(), Read(product.value, product.index), iteration, reduced), kept, n.eltype)
end

# What a fold over no elements is, where its value has some: what it starts
# from. A reduction's is the fold's value of none, a constant; a fold by key's
# is the contents it folds into, or its initial state. Nothing for a fold of
# elements, and for what is no fold.
started(values, d::Definition, dims, T) = nothing
started(values, d::Reduction, dims, T) =
    0 in d.iteration ? LiteralAccess(convert(T, fold_of_none(d.fold, eltype_of(values, d.operand)))) : nothing
function started(values, d::Keyed, dims, T)
    0 in d.iteration || return nothing
    d.into === nothing ? LiteralAccess(only(fold_init(d.fold, T))) : access(d.into, ntuple(var, length(dims)::Int), Domain(dims))
end

# The one array of a shape and an element type that has no elements.
none(T, dims) = ConstantArray(Array{T}(undef, dims))

# Integer arithmetic on ranges and literals stays a formula: `(1:n) .- 1` is
# the index shifted, `2 .* (1:n)` scaled, `fld.(1:n, 4)` divided. Sums,
# differences, multiples by a constant, division and remainder by a positive
# constant (truncating ones where the dividend is never negative), and
# conversions between integer types, as long as the result stays within its
# type.
Base.@nospecializeinfer function index_arithmetic(@nospecialize(f), @nospecialize(inputs), @nospecialize(input_dims), n::Node, d::Domain)
    n.eltype <: Integer && any(a -> a isa IndexAccess, inputs) || return nothing
    all(a -> a isa IndexAccess || a isa LiteralAccess && a.value isa Integer, inputs) || return nothing
    es = map((a, dims) -> a isa LiteralAccess ? constant(Int(a.value)) : substitute(a.expr, broadcast_index(dims), d), inputs, input_dims)
    binary = length(es) == 2
    scaling = f === (*) && binary && (isconstant(es[1]) || isconstant(es[2]))
    dividing = f in (fld, mod, div, rem) && binary && isconstant(es[2]) && es[2].constant > 0 &&
               (f in (fld, mod) || affine_range(es[1], d)[1] >= 0)
    e = if f === (+) && binary
        add(es[1], es[2], d)
    elseif f === (-) && binary
        add(es[1], mul(es[2], -1, d), d)
    elseif f === (-) && length(es) == 1
        mul(es[1], -1, d)
    elseif scaling
        isconstant(es[1]) ? mul(es[2], es[1].constant, d) : mul(es[1], es[2].constant, d)
    elseif dividing
        f in (fld, div) ? fdiv(es[1], es[2].constant, d) : fmod(es[1], es[2].constant, d)
    elseif f isa Cast && length(es) == 1
        es[1]
    else
        return nothing
    end
    # A formula is exact; integers wrap. Where the result could leave the
    # type, the arithmetic stays as written.
    lo, hi = affine_range(e, d)
    typemin(n.eltype) <= lo && hi <= typemax(n.eltype) || return nothing
    IndexAccess(e, n.eltype)
end

# A quotient by a constant whose reciprocal is exact in the result's type, a
# power of two, is the product by that reciprocal, which rounds alike: so
# `x / 8` and `x * 0.125` are one value.
function map_definition(f, operands, T)
    if f === (/) && T <: Union{Base.IEEEFloat, BFloat16} && length(operands) == 2 && operands[2] isa Literal && operands[2].value isa Real
        divisor = T(operands[2].value)
        reciprocal = inv(divisor)
        exact = divisor == operands[2].value && isfinite(reciprocal) && !iszero(reciprocal) &&
                is_power_of_two(divisor) && is_power_of_two(reciprocal)
        exact && return Pointwise(*, (operands[1], Literal(reciprocal)))
    end
    Pointwise(f, operands)
end

is_power_of_two(x) = abs(significand(x)) == 1

# Recurrences: each loop's step spliced into the program, every node of the
# step over its own shape and a last axis of the steps, as JAX batches a
# function over a mapped axis. A slice of a scanned array is the array, its
# sliced axis last; a value the step captures is the same at every step; a
# product takes the steps as a batch; and the state is a `Carry`, the value
# the step computes one step back. So below the program level a recurrence
# is values over its steps like any others, and one definition, `Carried`.
function inline_loops_mapped(p::Program)
    any(n -> n.op isa Loop, p.nodes) || return (p, collect(eachindex(p.nodes)))
    nodes = Node[]
    orig_id = Int[]
    new = zeros(Int, length(p.nodes))
    spliced = IdDict{LoopBody, Vector{Int}}()
    backward = BitSet()
    for (id, n) in enumerate(p.nodes)
        if n.op isa Loop
            new[id] = get!(spliced, n.op.body) do
                from = length(nodes) + 1
                results = splice_step!(nodes, n.op.body, map(i -> new[i], n.inputs))
                append!(orig_id, zeros(Int, length(nodes) - from + 1))
                id in p.backward && union!(backward, from:length(nodes))
                results
            end[n.op.result]
        else
            push!(nodes, Node(n.op, map(i -> new[i], n.inputs), n.dims, n.eltype, n.scalar, n.bits, n.prototype))
            push!(orig_id, id)
            new[id] = length(nodes)
            id in p.backward && push!(backward, new[id])
        end
    end
    (Program(nodes, map(i -> new[i], p.arguments), map(i -> new[i], p.results), p.input_structure, p.output_structure, backward, p.writes, p.gradients), orig_id)
end

inline_loops(p::Program) = first(inline_loops_mapped(p))

# The nodes of a loop's step over its steps, appended to `nodes`, the loop's
# inputs at `inputs`; the node of each of its results.
function splice_step!(nodes, body::LoopBody, inputs)
    steps, step = body.steps, body.program
    nstate, nscanned = length(body.carried), length(body.sliced)
    over(n::Node) = n.scalar ? (steps,) : (n.dims..., steps)
    emit!(op, ins, dims, T) = (push!(nodes, Node(op, Tuple(ins), Tuple(dims), T, false)); length(nodes))
    # The same nodes as a tape, for what traced arithmetic records on them.
    tape = Tape(nodes)
    # A node of rank `r` over the steps, read where a node of rank `rank`
    # broadcasts it: its axes, then axes of extent one, then the steps.
    function broadcast(id, r, rank)
        n = nodes[id]
        r >= rank && return id
        emit!(Reshape(), (id,), (n.dims[1:(end - 1)]..., ntuple(_ -> 1, rank - r)..., steps), n.eltype)
    end
    rank(n::Node) = n.scalar ? 0 : length(n.dims)
    shifted = steps > 1 ? shifted_states(body) : falses(nstate)
    at = zeros(Int, length(step.nodes))
    # Each capture as the loop is given it, once rather than at each step.
    captured = Dict{Int, Int}()
    carries = Dict{Int, Int}()
    for (k, a) in enumerate(step.arguments)
        n = step.nodes[a]
        outer = nodes[inputs[k]]
        k > nstate + nscanned && (captured[a] = inputs[k])
        k <= nstate && shifted[k] && continue
        at[a] = if k <= nstate
            # One step: the state is where it starts.
            steps == 1 ? emit!(Reshape(), (inputs[k],), over(n), n.eltype) :
                (carries[k] = emit!(Carry(0, body.reverse), (inputs[k],), over(n), n.eltype))
        elseif k <= nstate + nscanned
            axis = body.sliced[k - nstate]
            m = length(outer.dims)
            axis == m ? inputs[k] : emit!(Permute((1:(axis - 1)..., ((axis + 1):m)..., axis)), (inputs[k],), over(n), n.eltype)
        else
            # A capture, the same at each step.
            shaped = emit!(Reshape(), (inputs[k],), outer.scalar ? (1,) : (outer.dims..., 1), outer.eltype)
            emit!(Map(identity), (shaped,), over(n), n.eltype)
        end
    end
    # A state no cycle of states runs through, its next value read of no
    # state that reads it, is that value one step back, or where it starts:
    # its next value written one step on over the start at every step,
    # emitted once its next value is, before what reads it.
    function shift!(k)
        a = step.arguments[k]
        n = step.nodes[a]
        next = at[step.results[body.carried[k]]]
        dims = n.scalar ? () : n.dims
        whole = map(d -> 1:d, dims)
        start = emit!(Reshape(), (inputs[k],), (dims..., 1), n.eltype)
        held = emit!(Map(identity), (start,), (dims..., steps), n.eltype)
        moved = emit!(Select((whole..., body.reverse ? (2:steps) : (1:(steps - 1)))), (next,), (dims..., steps - 1), n.eltype)
        at[a] = emit!(Update((whole..., body.reverse ? (1:(steps - 1)) : (2:steps))), (held, moved), (dims..., steps), n.eltype)
    end
    for id in emission_order(body, shifted)
        n = step.nodes[id]
        if n.op isa Argument
            k = findfirst(==(id), step.arguments)
            k <= nstate && shifted[k] && shift!(k)
            continue
        end
        op = n.op
        ins = map(i -> at[i], n.inputs)
        # An array of indices the steps share indexes its axis at each step
        # alike, the steps an axis more, as a range does: it is read as the
        # loop is given it. One a step computes indexes each step's slice by
        # its own slice (see `batched_indexing!`).
        indexing = indexing_inputs(op)
        ins = map((i, j) -> j in indexing && haskey(captured, n.inputs[j]) ? captured[n.inputs[j]] : i, ins, ntuple(identity, length(ins)))
        computed = filter(j -> !haskey(captured, n.inputs[j]), indexing)
        at[id] = if !isempty(computed)
            batched_indexing!(tape, n, step.nodes, ins, computed, steps)
        elseif op isa Map
            emit!(op, map((i, j) -> broadcast(i, rank(step.nodes[j]), rank(n)), ins, n.inputs), over(n), n.eltype)
        elseif op isa Reduce
            r = emit!(op, ins, n.scalar ? (ntuple(_ -> 1, length(step.nodes[only(n.inputs)].dims))..., steps) : over(n), n.eltype)
            n.scalar ? emit!(Reshape(), (r,), (steps,), n.eltype) : r
        elseif op isa Contract
            label = maximum((op.a..., op.b..., op.out...); init = 0) + 1
            emit!(Contract((op.a..., label), (op.b..., label), (op.out..., label)), ins, over(n), n.eltype)
        elseif op isa Permute
            emit!(Permute((op.perm..., length(op.perm) + 1)), ins, over(n), n.eltype)
        elseif op isa Select
            emit!(Select((op.indices..., 1:steps)), ins, over(n), n.eltype)
        elseif op isa Scatter
            emit!(Scatter((op.indices..., 1:steps)), ins, over(n), n.eltype)
        elseif op isa Update
            emit!(Update((op.indices..., 1:steps), op.guarded), ins, over(n), n.eltype)
        elseif op isa Union{Reshape, Accumulate}
            emit!(op, ins, over(n), n.eltype)
        else
            throw(ArgumentError("a $(op_name(op)) in a recurrence's step is not supported yet"))
        end
    end
    alike = lowered_alike(nodes, carries)
    taken = Set{Int}()
    for (k, c) in sort!(collect(carries))
        n = nodes[c]
        next = at[step.results[body.carried[k]]]
        # A state carried from a state as it was, `(x, last) -> (f(x, last),
        # x)`, is carried from a copy of it: a value of its own, as each
        # state's next one is; so is a state whose next value another's is,
        # `s1, s2 = tanh.(z), tanh.(z)`.
        next_is_shared = nodes[next].op isa Carry || alike[next] in taken
        if next_is_shared
            unit = (push!(nodes, Node(Constant(one(n.eltype)), (), (), n.eltype, true)); length(nodes))
            next = emit!(Map(*), (next, unit), n.dims, n.eltype)
        end
        push!(taken, get(alike, next, next))
        nodes[c] = Node(Carry(next, body.reverse), n.inputs, n.dims, n.eltype, n.scalar, n.bits)
    end
    [at[r] for r in step.results]
end

# The step's nodes in an order that has each after what it reads: a shifted
# state's next value before it, which it reads at one step back.
function emission_order(body::LoopBody, shifted)
    step, nstate = body.program, length(body.carried)
    order = Int[]
    placed = falses(length(step.nodes))
    for root in eachindex(step.nodes)
        pending = [(root, false)]
        while !isempty(pending)
            id, ready = pop!(pending)
            placed[id] && continue
            k = findfirst(==(id), step.arguments)
            if ready
                placed[id] = true
                push!(order, id)
                continue
            end
            push!(pending, (id, true))
            if k !== nothing && k <= nstate && shifted[k]
                push!(pending, (step.results[body.carried[k]], false))
            elseif k === nothing
                foreach(i -> placed[i] || push!(pending, (i, false)), reverse(step.nodes[id].inputs))
            end
        end
    end
    order
end

# The inputs of a selection, scatter or write that are arrays of indices.
indexing_inputs(op) = op isa Union{Select, Scatter, Update} ? [i.input for i in op.indices if i isa IndexInput] : Int[]

# Nodes lowering makes one value: one operation on alike inputs, each state
# its own. Where there is one state, no two nodes are alike.
function lowered_alike(nodes, carries)
    alike = collect(eachindex(nodes))
    length(carries) > 1 || return alike
    table = Dict{Key, Int}()
    for (i, nd) in enumerate(nodes)
        (nd.op isa Carry || isempty(nd.inputs) && !(nd.op isa Constant)) && continue
        alike[i] = get!(table, Key((nd.op, map(j -> alike[j], nd.inputs), nd.dims, nd.eltype, nd.scalar)), i)
    end
    alike
end

"""
    batched_indexing!(tape, n, step_nodes, ins, computed, steps) -> Int

Step node `n`, a gather, scatter or write whose index arrays at the inputs
`computed` each step computes, over the steps: its inputs `ins` over them, an
array a step computes with the steps its last axis. Each step indexes its own
slice by its own arrays, which a selection's indices, one per axis taken
together as every combination, do not state: the axes those arrays index are
moved beside the steps and merged with them into one, indexed by the linear
index each step's elements name there (`linear_index`), as an array of
Cartesian indices indexes the axes it stands for. The result's axes are put
back in the step's order, the steps last.
"""
function batched_indexing!(tape::Tape, n::Node, step_nodes, ins, computed, steps)
    op = n.op
    nodes = tape.nodes
    record(op, inputs, dims, T) = record!(tape, op, inputs, dims, T)
    m = length(op.indices)
    # The array indexed, at a step and over the steps: a gather's source, or
    # the array a write writes into or a scatter makes.
    A = op isa Select ? step_nodes[n.inputs[1]].dims : n.dims
    T = n.eltype
    along = [k for k in 1:m if op.indices[k] isa IndexInput && op.indices[k].input in computed]
    rest = [k for k in 1:m if !(k in along)]
    perm = (rest..., along..., m + 1)
    merged = (A[rest]..., prod(A[along]) * steps)
    # The axes of each index's block among the step's result, in order.
    extent(k) = (i = op.indices[k]; i isa Integer ? () : i isa IndexInput ? Tuple(nodes[ins[i.input]].dims[1:(end - (i.input in computed))]) : (length(i),))
    blocks = [extent(k) for k in 1:m]
    starts = cumsum([0; length.(blocks)])
    # The linear index: each computed array, its axes in its block and the
    # steps last, beside the position of each step.
    R = sum(length, blocks[along]; init = 0) + 1
    offset = 0
    components = map(along) do k
        b = blocks[k]
        shape = (ntuple(_ -> 1, offset)..., b..., ntuple(_ -> 1, R - 1 - offset - length(b))..., steps)
        offset += length(b)
        j = ins[op.indices[k].input]
        r = record(Reshape(), (j,), shape, nodes[j].eltype)
        Traced(tape, record(Map(BoundedIndex(1, A[k])), (r,), shape, nodes[j].eltype))
    end
    # The steps' positions are in `Int` whatever integer type the arrays
    # hold, each component a traced number of its own type.
    positions = record!(tape, Constant(1:steps), (), (steps,), Int)
    position = Traced(tape, record(Reshape(), (positions,), (ntuple(_ -> 1, R - 1)..., steps), Int))
    linear = linear_index((components..., position), (A[along]..., steps))
    # The indices on the merged array: the others as they were, their index
    # arrays numbered anew after the inputs the operation takes first, then
    # the linear index.
    first_inputs = op isa Update ? 2 : 1
    others = Int[]
    indices = map(rest) do k
        i = op.indices[k]
        i isa IndexInput || return i
        push!(others, ins[i.input])
        IndexInput(first_inputs + length(others))
    end
    indices = (indices..., IndexInput(first_inputs + length(others) + 1))
    # The result's axes: each block of the others, then the computed arrays'
    # and the steps, in the step's order, the steps last.
    order = [[starts[k] .+ (1:length(blocks[k])) for k in rest]...; [starts[k] .+ (1:length(blocks[k])) for k in along]...]
    order = Tuple([reduce(vcat, order; init = Int[]); starts[end] + 1])
    identity_order(o) = o == ntuple(identity, length(o))
    # Values in the step's order of the result's axes, in the merged order.
    reordered(id) = identity_order(order) ? id :
        record(Permute(order), (id,), map(a -> nodes[id].dims[a], order), nodes[id].eltype)
    # The array indexed over the steps with the axes `along` and the steps
    # merged, last; and back.
    merged_array(id) = record(Reshape(), (identity_order(perm) ? id : record(Permute(perm), (id,), map(a -> nodes[id].dims[a], perm), T),), merged, T)
    function unmerged(id)
        q = record(Reshape(), (id,), map(a -> (A..., steps)[a], perm), T)
        identity_order(perm) ? q : record(Permute(Tuple(invperm(collect(perm)))), (q,), (A..., steps), T)
    end
    if op isa Select
        dims = Tuple(d for k in rest for d in blocks[k])
        r = record(Select(indices), (merged_array(ins[1]), others..., linear.id), (dims..., nodes[linear.id].dims...), T)
        identity_order(order) ? r : record(Permute(Tuple(invperm(collect(order)))), (r,), (n.dims..., steps), T)
    elseif op isa Update
        u_ins = update_inputs(op, ins)
        tail = u_ins.guard === nothing ? (others..., linear.id) : (others..., linear.id, reordered(u_ins.guard))
        unmerged(record(Update(indices, op.guarded), (merged_array(u_ins.contents), reordered(u_ins.values), tail...), merged, T))
    else
        unmerged(record(Scatter(indices), (reordered(ins[1]), others..., linear.id), merged, T))
    end
end

# Of a loop's states, those no cycle of states runs through: a state reads
# another where its next value reads it, and a state is a recurrence only
# where it reads itself so.
function shifted_states(body::LoopBody)
    step, nstate = body.program, length(body.carried)
    reads = [BitSet() for _ in step.nodes]
    for (id, n) in enumerate(step.nodes)
        k = findfirst(==(id), step.arguments)
        k !== nothing && k <= nstate && push!(reads[id], k)
        foreach(i -> union!(reads[id], reads[i]), n.inputs)
    end
    next(k) = reads[step.results[body.carried[k]]]
    map(1:nstate) do k
        seen, pending = BitSet(), collect(next(k))
        while !isempty(pending)
            j = pop!(pending)
            j == k && return false
            j in seen && continue
            push!(seen, j)
            append!(pending, next(j))
        end
        true
    end
end

"""
    lower(program) -> IndexGraph

The program at the index level.
"""
function lower(p::Program; detect_masked = nothing)
    p, orig_id = inline_loops_mapped(p)
    nodes = p.nodes
    keep = live(nodes, p.results)
    values = Value[]
    backward = BitVector()
    in_backward = false
    numbered = Dict{Value, Int}()
    found = Dict{Tuple{Int, Tuple{Vararg{Affine}}, Domain}, Union{Nothing, Pieces}}()
    access = Vector{Access}(undef, length(nodes))
    # A value defined over a node's shape, over the node's wide axes instead.
    # Two nodes with one definition are one value: a subexpression written
    # twice is computed once, and spellings that repeat it read the same value.
    # A value of no elements is the one array of its shape and type, a
    # constant, whatever would compute it, and a fold over no elements is what
    # it starts from: so nothing computed ranges over an axis of extent zero,
    # and no kernel is asked for one.
    Base.@nospecializeinfer function value!(@nospecialize(definition), @nospecialize(dims), @nospecialize(T);
            scalar::Bool = false, bits::Int = 8 * sizeof(T))
        0 in dims && !(definition isa Union{Input, ConstantArray}) && (definition = none(T, dims))
        begun = started(values, definition, dims, T)
        begun === nothing || return begun
        whole = !scalar && definition isa Pointwise ? covering(values, definition, Domain(dims), T, found) : nothing
        whole === nothing || return ValueAccess(whole.value, whole.index)
        v = Value(narrow(definition, dims), map(k -> dims[k], wide_axes(dims)), T, scalar, bits)
        id = get!(numbered, v) do
            push!(values, v)
            push!(backward, in_backward)
            length(values)
        end
        ValueAccess(id, wide_index(dims))
    end
    value!(definition, n::Node) = value!(definition, n.dims, n.eltype; scalar = n.scalar, bits = n.bits)
    arguments = Int[]
    carried = Tuple{Int, Int}[]
    for (id, n) in enumerate(nodes)
        if n.op isa Argument
            access[id] = value!(Input(findfirst(==(id), p.arguments)), n)
            push!(arguments, access[id].value)
            continue
        end
        keep[id] || continue
        in_backward = id in p.backward
        d = Domain(n.dims)
        op = n.op
        inputs = map(i -> access[i], n.inputs)
        input_dims = map(i -> nodes[i].dims, n.inputs)
        access[id] = if 0 in n.dims
            value!(none(n.eltype, n.dims), n)
        elseif op isa Constant && op.value isa AbstractRange
            r = op.value
            IndexAccess(add(mul(only(identity_index(n.dims)), Int(step(r)), d), Int(first(r)), d), n.eltype)
        elseif op isa Constant
            op.value isa AbstractArray ? value!(ConstantArray(op.value), n) : LiteralAccess(op.value)
        elseif op isa Map && all(a -> a isa LiteralAccess, inputs)
            LiteralAccess(convert(n.eltype, op.f(map(a -> a.value, inputs)...)))
        elseif op isa Map && (arithmetic = index_arithmetic(op.f, inputs, input_dims, n, d)) !== nothing
            arithmetic
        elseif op isa Map && (op.f === identity || (detect_masked === nothing && op.f === stopgrad) ||
                (detect_masked !== nothing && op.f isa BoundedIndex)) &&
                nodes[only(n.inputs)].eltype === n.eltype && nodes[only(n.inputs)].bits == n.bits
            # Filling out to a larger shape is a formula, as a layout is. A
            # stopped gradient is its input once the program is differentiated,
            # but stays opaque during masked-write recognition so derivatives
            # are preserved.
            fill_out(only(inputs), only(input_dims), d)
        elseif op isa Map && op.f isa Stated && detect_masked === nothing
            # So is a result whose derivative was stated (also opaque during
            # masked-write recognition).
            fill_out(first(inputs), first(input_dims), d)
        elseif op isa Map
            value!(map_definition(op.f, map((a, dims) -> operand(a, dims, d), inputs, input_dims), n.eltype), n)
        elseif op isa Reduce
            parent = only(input_dims)
            value!(Reduction(op.fold, operand(only(inputs), parent, Domain(parent)), parent, op.axes), n)
        elseif op isa Accumulate
            value!(Scan(op.fold, operand(only(inputs), only(input_dims), d), op.axes, op.reverse, op.exclusive), n)
        elseif op isa Carry
            # Defined once the state it carries is lowered, after it.
            push!(values, Value(Carried(Literal(nothing), Literal(nothing), 0), map(k -> n.dims[k], wide_axes(n.dims)), n.eltype, false))
            push!(backward, in_backward)
            push!(carried, (length(values), id))
            ValueAccess(length(values), wide_index(n.dims))
        elseif op isa Contract
            contraction!(value!, op, inputs, input_dims, n)
        elseif op isa Scatter && indexed_by_positions(op)
            placement!(value!, op.indices, only(inputs), Literal(zero(n.eltype)), n, d)
        elseif op isa Update && indexed_by_positions(op)
            @assert !op.guarded
            u = update_inputs(op, inputs)
            placement!(value!, op.indices, u.values, operand(u.contents, n.dims, d), n, d)
        elseif op isa Update
            written!(value!, op, inputs, input_dims, n, values; detect_masked, orig_id, node_id = id, nodes, access)
        elseif op isa Union{Reshape, Permute, Select}
            held = held_by_inputs(inputs, input_dims, d, values)
            taken(compose(first(inputs), layout_index(op, n.dims, first(input_dims), d, held), d), values, d)
        else
            scattered!(value!, op, inputs, input_dims, n, values)
        end
    end
    for (v, id) in carried
        n = nodes[id]
        d = Domain(n.dims)
        init = operand(access[only(n.inputs)], nodes[only(n.inputs)].dims, d)
        values[v] = Value(narrow(Carried(init, operand(access[n.op.from], n.dims, d), length(n.dims), n.op.reverse), n.dims), values[v].dims, n.eltype, false)
    end
    results = Operand[operand(access[r], nodes[r].dims, Domain(nodes[r].dims)) for r in p.results]
    IndexGraph(
        values,
        arguments,
        results,
        [nodes[r].dims for r in p.results],
        [nodes[r].scalar for r in p.results],
        [nodes[r].eltype for r in p.results],
        Pair{Int, String}[],
        backward,
        ones(Int, length(values)),
        Int[let n = nodes[r]; n.prototype !== nothing ? storage_bits(n.prototype) : n.bits end for r in p.results],
    )
end
