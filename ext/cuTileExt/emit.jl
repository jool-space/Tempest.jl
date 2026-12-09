# Emitting tile programs from a group and its schedule.
#
# Index names and tile shapes reach the emitters as tuples of symbols and
# expressions whose types differ with each kernel's rank and spelling, so
# the emitters take them unspecialized and compile once rather than for each
# kernel's (`@nospecialize`).

"A kernel argument: a buffer as a strided view."
struct ArgSpec
    buffer::Any # a value id, or a key into the kernel's workspace
    offset::Int
    sizes::Tuple{Vararg{Int}}
    strides::Tuple{Vararg{Int}}
    pack::Int   # elements per UInt8 byte when sub-byte packed, else 1
end

ArgSpec(buffer, offset, sizes, strides) = ArgSpec(buffer, offset, sizes, strides, 1)

# The elements a view can reach: those of its index space, each bringing in
# up to `run` of its neighbours in memory, the elements moved at once (see
# `sector_elements`), where its nearest axis steps over them; or, where its
# axes overlap in memory, those it spans. A value read at a head's offset,
# `4096h` for `h` the position over 16, is a view whose last axis steps one
# element at a time over every offset of the heads but the last, 126977 of
# them for 32. A matrix's every 16th row of Float32, a sector for each
# element, moves half the matrix: counted by its elements, the sum over it
# was estimated at 71 μs and took 1161.
function reachable(a::ArgSpec, run = 1)
    nearest = minimum((abs(s) for (n, s) in zip(a.sizes, a.strides) if n > 1); init = typemax(Int))
    min(prod(a.sizes; init = 1) * clamp(nearest, 1, run), 1 + sum(((n, s),) -> (n - 1) * abs(s), zip(a.sizes, a.strides); init = 0))
end

# A view keeps only the tile axes it spans, in the order of their strides, so
# loads and stores have the shape and order a hand-written kernel would give
# them: the unit-stride axis first. Tiles are permuted and reshaped to the
# kernel's tile axes in registers (a transposed operand is loaded in storage
# order, then permuted).
# Compiled once, whatever the view's rank and the kinds of what it compacts.
Base.@nospecializeinfer compact(@nospecialize(spans), @nospecialize(xs)) = Tuple(x for (s, x) in zip(spans, xs) if s)
storage_order(v::View) = sortperm(Int[only(ax).stride for (s, ax) in zip(v.spans, v.axes) if s])

# Kernels read and write memory through these. A Bool buffer reaches a kernel
# as bytes (`tile_array`), a 0 or 1 each as Julia stores a Bool, compared with
# zero where it is loaded: tileiras 13.4 (13.4.46 to 13.4.92) miscompiles a
# product's sweep of two or more steps 128 deep whose operand a Bool tile
# loaded from memory selects, its sums wrong and differing between launches,
# and is right on the bytes. No kernel's tile is otherwise of bytes
# (`TILE_TYPES`).
const Bytes = ct.TileArray{UInt8}
tile_load(a; kws...) = ct.load(a; kws...)
tile_load(a::Bytes; kws...) = ct.load(a; kws...) .!= UInt8(0)
tile_gather(a, lanes; kws...) = ct.gather(a, lanes; kws...)
tile_gather(a::Bytes, lanes; kws...) = ct.gather(a, lanes; kws...) .!= UInt8(0)
tile_store(a; index, tile) = ct.store(a; index, tile)
tile_store(a::Bytes; index, tile) = ct.store(a; index, tile = convert(ct.Tile{UInt8}, tile))
tile_scatter(a, lanes, x; kws...) = ct.scatter(a, lanes, x; kws...)
tile_scatter(a::Bytes, lanes, x; kws...) = ct.scatter(a, lanes, convert(ct.Tile{UInt8}, x); kws...)

# The element type a buffer reaches kernels as.
kernel_eltype(T) = T === Bool ? UInt8 : T

# The tile of each axis a view spans, one where it does not.
spanned_tiles(v, tiles) = map((s, t) -> s ? t : 1, v.spans, tiles)

# A view's spanned factors in storage order, plus its per-block offset axis
# (if any) at the step the offset moves in (see `offset_align`).
function spec(v::View; pack::Int = 1)
    tail_sizes, tail_strides = v.dynamic === nothing ? ((), ()) : ((cld(v.reach, v.align),), (v.align,))
    spanned = Factor[f for ax in v.axes for f in ax if f.stride != 0]
    isempty(spanned) && return ArgSpec(v.value, v.offset, (1, tail_sizes...), (1, tail_strides...), pack)
    order = sortperm(Int[f.stride for f in spanned])
    ArgSpec(v.value, v.offset, (Tuple(spanned[k].extent * spanned[k].blocks for k in order)..., tail_sizes...),
        (Tuple(spanned[k].stride for k in order)..., tail_strides...), pack)
end

# The block indices of a view's groups, those it counts from the end counted so.
counted(v, @nospecialize(indices)) = map_elements((n, i) -> n == 0 ? i : :(Int32($(n + 1)) - $i), v.reversed, Tuple(indices))

# `at` is the one-based offset per block of a view that has one.
Base.@nospecializeinfer function load_nd(sym, v::View, @nospecialize(tiles), @nospecialize(indices), @nospecialize(at = nothing); val = nothing)
    indices = counted(v, indices)
    full = spanned_tiles(v, tiles)
    extra, one = v.dynamic === nothing ? ((), ()) : ((at,), (1,))
    any(v.spans) || return :(reshape($(tile_load)($sym; index = (Int32(1), $(extra...)), shape = (1, $(one...))), $full))
    strides = Int[]
    extents = Int[]
    factor_indices = Any[]
    local_v = is_local(v)
    for (i, ax) in enumerate(v.axes)
        for f in ax
            f.stride == 0 && continue
            push!(strides, f.stride)
            push!(extents, local_v ? f.extent : tiles[i])
            push!(factor_indices, local_v && f.blocks == 1 ? :(Int32(1)) : indices[i])
        end
    end
    order = sortperm(strides)
    shape = Tuple(extents)
    index = Tuple(factor_indices)
    ord_shape = shape[order]
    loaded = if val !== nothing && value_packed(val)
        r = 8 ÷ val.bits
        byte_shape = (ord_shape[1] ÷ r, ord_shape[2:end]...)
        raw = :($(ct.load)($sym; index = ($(index[order]...), $(extra...)), shape = $((byte_shape..., one...)),
            padding_mode = $(ct.PaddingMode.Zero)))
        isempty(one) || (raw = :(reshape($raw, $byte_shape)))
        :(reinterpret($(val.eltype), $raw))
    else
        x = :($(tile_load)($sym; index = ($(index[order]...), $(extra...)), shape = $((ord_shape..., one...)),
            padding_mode = $(ct.PaddingMode.Zero)))
        isempty(one) ? x : :(reshape($x, $ord_shape))
    end
    order == 1:length(order) || (loaded = :(permutedims($loaded, $(Tuple(invperm(order))))))
    if local_v
        lanes = Tuple(f.stride != 0 ? f.extent : 1 for ax in v.axes for f in ax)
        filled = Tuple(v.spans[i] ? f.extent : 1 for (i, ax) in enumerate(v.axes) for f in ax)
        loaded = :(reshape($loaded, $lanes))
        lanes == filled || (loaded = :($(ct.broadcast_to)($loaded, $filled)))
        :(reshape($loaded, $full))
    else
        shape == full ? loaded : :(reshape($loaded, $full))
    end
end

# A value as a tile: a constant term is a number when the kernel is generated.
tile_of(x) = x isa Number ? :($(ct.Tile)($x)) : x

converted_tile(T, x) = :(convert($(ct.Tile){$T}, $x))

# With `add`, the tile is added into the view atomically rather than stored.
Base.@nospecializeinfer function store_nd(sym, v, @nospecialize(tiles), @nospecialize(indices), @nospecialize(value); add = false)
    indices = counted(v, indices)
    full = spanned_tiles(v, tiles)
    tile = :($(ct.broadcast_to)($(tile_of(value)), $full))
    put(index, tile) = add ? :($(ct.atomic_store_add)($sym, $index, $tile)) : :($(tile_store)($sym; index = $index, tile = $tile))
    any(v.spans) || return put(:((Int32(1),)), :(reshape($tile, (1,))))
    order = storage_order(v)
    shape, index = compact(v.spans, tiles), compact(v.spans, indices)
    shape == full || (tile = :(reshape($tile, $shape)))
    order == 1:length(order) || (tile = :(permutedims($tile, $(Tuple(order)))))
    put(:(($(index[order]...),)), tile)
end

struct Workspace
    key::Any
    eltype::DataType
    length::Int
end

# `before`: launches the kernel reads the workspaces of, each under its
# workspace's key (see `before!`).
mutable struct TileKernel
    name::String
    args::Vector{ArgSpec}
    symbols::Dict{ArgSpec, Symbol}
    body::Vector{Any}
    grid::Tuple{Vararg{Int}}
    uses_occupancy::Bool
    uses_workers::Bool
    before::Vector{Pair{Any, Tuple{Workspace, TileKernel}}}
end

TileKernel(name, grid; uses_occupancy = false, uses_workers = false) =
    TileKernel(name, ArgSpec[], Dict{ArgSpec, Symbol}(), Any[], grid, uses_occupancy, uses_workers, Pair{Any, Tuple{Workspace, TileKernel}}[])

kernel_hints(k::TileKernel, s::TileSchedule) =
    (k.uses_occupancy ? s.occupancy : nothing, k.uses_workers ? s.options.workers : nothing)

# Workspace `w`, under `key`, written by the kernel `f` returns, launched
# before `k`: once however many of `k`'s reads ask for it.
function before!(f, k::TileKernel, key, w::Workspace)
    any(b -> b.first == key, k.before) || push!(k.before, key => (w, f()))
    argument!(k, ArgSpec(key, 0, (w.length,), (1,)))
end

# Kernels in launch order, each after those it reads the workspaces of, each
# of those once, with their workspaces registered.
function with_before(kernels, workspaces)
    ordered = TileKernel[]
    for k in kernels
        for (key, (w, b)) in k.before
            haskey(workspaces, key) && continue
            workspaces[key] = w
            push!(ordered, b)
        end
        push!(ordered, k)
    end
    ordered
end

function argument!(k::TileKernel, spec::ArgSpec)
    get!(k.symbols, spec) do
        push!(k.args, spec)
        Symbol(:arg, length(k.args))
    end
end

function source(k::TileKernel)
    :(function ($(map(i -> Symbol(:arg, i), eachindex(k.args))...),)
        $(k.body...)
        return
    end)
end

# Everything a kernel of a group needs to know while emitting, with the values
# it holds on chip: each a tile, the tile axis each of the value's axes lies
# along, and the tile's shape, which loads of it read instead of its buffer
# where they can (see `held_tile`).
struct Context
    g::GroupView
    s::TileSchedule
    held::Dict{Int, Tuple{Symbol, Vector{Int}, Tuple}}
    approx::Bool
    offsets::Dict{Any, Symbol}
end
Context(g, s, held, approx) = Context(g, s, held, approx, Dict{Any, Symbol}())
Context(g, s; approx::Bool = false) = Context(g, s, Dict{Int, Tuple{Symbol, Vector{Int}, Tuple}}(), approx, Dict{Any, Symbol}())

tile(c::Context) = tiles(c.s)
groups(c::Context) = groups(c.s)

function value_spec(c::Context, v::View)
    val = c.g.values[v.value]
    spec(v; pack = value_packed(val) ? 8 ÷ val.bits : 1)
end

# Whether a sub-byte packed value's view can be loaded as a UInt8 tile and
# reinterpreted in registers: whole-byte offset and per-block step, unit-stride
# fastest factor whose tile and extent are multiples of the pack ratio `r`,
# and outer strides that are multiples of `r`.
function packed_view_ok(v::View, tiling, val::ValueView)
    r = 8 ÷ val.bits
    v.offset % r == 0 || return false
    v.dynamic === nothing || v.align % r == 0 || return false
    local_v = is_local(v)
    best_stride = typemax(Int)
    best_extent = 0
    best_tile = 0
    strides = Int[]
    for (i, ax) in enumerate(v.axes)
        for f in ax
            f.stride == 0 && continue
            push!(strides, f.stride)
            if f.stride < best_stride
                best_stride = f.stride
                best_extent = f.extent
                best_tile = local_v ? f.extent : tiling[i].tile
            end
        end
    end
    isempty(strides) && return false
    best_stride == 1 && best_tile % r == 0 && best_extent % r == 0 || return false
    skipped = false
    for s in strides
        if !skipped && s == 1
            skipped = true
            continue
        end
        s % r == 0 || return false
    end
    true
end

# Tile axes of extent one per tile are bound by the grid (or a loop): one index
# per block, so a load may depend on them through any formula.
scalar_groups(c::Context) = Tuple(i for (i, ax) in enumerate(c.s.tiling) if ax.tile == 1)
function load_view(c::Context, v, index)
    view = view_of(c.g, v, index, groups(c)...; scalar = scalar_groups(c))
    view === nothing && (view = local_view(c.g, v, index, c.s.tiling))
    view === nothing && return nothing
    val = c.g.values[v]
    value_packed(val) && !packed_view_ok(view, c.s.tiling, val) ? nothing : view
end

# The tile axis of the tiling that domain variable `n` lies on, or nothing.
tile_axis_of(c::Context, n) = findfirst(ax -> n in ax.axes, c.s.tiling)

kept_axes(c::Context) = [i for i in eachindex(c.s.tiling) if !c.s.tiling[i].reduced]

terms_of(c::Context, ms) = Term[t for m in ms for t in member_terms(c.g, m)]

# A tile of one lane along every tile axis.
unit_shape(c::Context) = ntuple(_ -> 1, length(c.s.tiling))

# Positions. Domain variable `n` at the tile of block indices `indices`: the
# lanes of its tile axis, their collapsed index decoded into the axes of the
# axis's group; an Int32 tile over the tile axes, zero outside the tiling.
function variable_tile(c::Context, n, @nospecialize(indices))
    ones = unit_shape(c)
    i = tile_axis_of(c, n)
    i === nothing && return :($(ct.broadcast_to)($(ct.Tile)(Int32(0)), $ones))
    ax = c.s.tiling[i]
    lanes = :(reshape($(ct.arange)($(ax.tile)), $(lane_shape(length(ones), i, ax.tile))))
    decode(c, ax, n, :($lanes .+ (($(indices[i]) - Int32(1)) * Int32($(ax.tile)) - Int32(1))); tile = true)
end

# Variable `n` of a tile axis's group from the axis's collapsed index `x`.
function decode(c::Context, ax::TileAxis, n, x; tile)
    q = findfirst(==(n), ax.axes)
    below = prod(k -> c.g.domain[k], ax.axes[1:(q - 1)]; init = 1)
    if below > 1
        x = tile ? :(div.($x, Int32($below))) : :(div($x, Int32($below)))
    end
    if q < length(ax.axes)
        x = tile ? :(rem.($x, Int32($(c.g.domain[n])))) : :(rem($x, Int32($(c.g.domain[n]))))
    end
    x
end

# A formula as an Int32 tile; an index it reads from a value is loaded by
# kernel `k`.
index_tile(k, c::Context, e::Affine, @nospecialize(indices)) =
    foldl(e.terms; init = :($(ct.broadcast_to)($(ct.Tile)(Int32($(e.constant))), $(unit_shape(c))))) do x, (atom, n)
        :($x .+ Int32($n) .* $(index_tile(k, c, atom, indices)))
    end
index_tile(k, c::Context, a::Var, @nospecialize(indices)) = variable_tile(c, a.n, indices)
index_tile(k, c::Context, a::Div, @nospecialize(indices)) = :(fld.($(index_tile(k, c, a.e, indices)), Int32($(a.d))))
index_tile(k, c::Context, a::Mod, @nospecialize(indices)) = :(mod.($(index_tile(k, c, a.e, indices)), Int32($(a.d))))
index_tile(k, c::Context, a::Indirect, @nospecialize(indices)) =
    converted_tile(Int32, load_tile(k, c, Load(a.value, a.index), indices))

# A load as a tile: a view of its buffer or, when its formula reads an index
# from a value (a gather) or it is such an index and no view, the buffer's
# elements at addresses computed lane by lane, zero outside the domain as a
# view's padding is.
Base.@nospecializeinfer function load_tile(k::TileKernel, c::Context, t::Load, @nospecialize(indices))
    if haskey(c.held, t.value)
        x = held_tile(c, t, indices)
        x === nothing || return x
    end
    v = load_view(c, t.value, t.index)
    v === nothing || return load_nd(argument!(k, value_spec(c, v)), v, tile(c), indices, offset_at(k, c, v, indices); val = c.g.values[t.value])
    shape = spanned_shape(c, t)
    linear = address(c.g.values[t.value], t.index, Domain(c.g.domain))
    flat = argument!(k, flat_spec(c, t.value))
    lanes = :($(ct.broadcast_to)($(index_tile(k, c, linear, indices)), $shape) .+ Int32(1))
    axes = findall(>(1), shape)
    mask = isempty(axes) ? nothing : :($(ct.broadcast_to)($(inside(c, axes, indices)), $shape))
    :($(tile_gather)($flat, $lanes; mask = $mask))
end

# A load of a value the kernel holds, as its tile or a piece of it: each of the
# value's axes read at a tile axis of the tiling, the same tile when it is the
# axis the held tile lies along, else a piece of its lanes along it at a step
# known when the kernel is generated (an unrolled fold's, see `emit_fold!`);
# or nothing.
function held_tile(c::Context, t::Load, @nospecialize(indices))
    x, along, shape = c.held[t.value]
    n = length(c.s.tiling)
    at = map(eachindex(t.index)) do q
        findfirst(m -> c.s.tiling[m].axes == [m] && t.index[q] == var(m), 1:n)
    end
    (any(isnothing, at) || !allunique(at)) && return nothing
    piece, size = ones(Int, length(shape)), collect(shape)
    for (q, (a, m)) in enumerate(zip(along, at))
        tm = tile(c)[m]
        if m == a
            tm == shape[a] || return nothing
        else
            c.s.tiling[m].extent == c.g.values[t.value].dims[q] && shape[a] % tm == 0 || return nothing
            step = tm == shape[a] ? Int32(1) : indices[m]
            step isa Int32 || return nothing
            piece[a], size[a] = Int(step), tm
        end
    end
    size == collect(shape) || (x = :($(ct.extract)($x, $(Tuple(piece)), $(Tuple(size)))))
    # Its lanes, in the held tile's order, moved to the tile axes read.
    lanes = sort([q for q in eachindex(along) if size[along[q]] > 1]; by = q -> along[q])
    order = sortperm(at[lanes])
    if order != eachindex(order)
        x = :(permutedims(reshape($x, $(Tuple(size[along[lanes]]))), $(Tuple(order))))
    end
    :(reshape($x, $(ntuple(m -> m in at ? tile(c)[m] : 1, n))))
end

gathers(t::Load) = any(e -> !isempty(indirect_values(e)), t.index)

# Whether term `t` addresses memory element by element where a view may not:
# a load that gathers or wraps, or a position read through an index.
addressed(t::Term) = t isa Load ? gathers(t) || wraps(t) || backward(t) : t isa Ix && !isempty(indirect_values(t.expr))

indirect_atoms(e::Affine) = [x for (a, _) in e.terms for x in indirect_atoms(a)]
indirect_atoms(::Var) = Indirect[]
indirect_atoms(a::Union{Div, Mod}) = indirect_atoms(a.e)
indirect_atoms(a::Indirect) = [a]
indirect_atoms(index::Tuple) = Indirect[x for e in index for x in indirect_atoms(e)]

# A formula with divisions or remainders, such as a read that wraps around an
# axis, which no strided view may express.
wraps(t::Load) = any(e -> any(a -> a.first isa Union{Div, Mod}, e.terms), t.index)

# A formula that runs backward along an axis of the domain, as a read of an
# array reversed or stepped down an axis does. A view tiles an axis forward
# and reads backward only along an axis the grid binds a position at a time
# (see `view_of`).
backward(t::Load) = any(e -> any(((a, k),) -> a isa Var && k < 0, e.terms), t.index)

# Whether every position `t` reads in the domain lies inside its value: a view
# ends at the value's extent (see `view_limits`), addresses computed lane by
# lane do not.
function within(g::GroupView, t::Load)
    val = g.values[t.value]
    val.scalar && return true
    d = Domain(g.domain)
    all(p -> ((lo, hi) = affine_range(t.index[p], d); 0 <= lo && hi < val.dims[p]), eachindex(t.index))
end

# Whether the generator loads `t` element by element: it is no view, and its
# formula gathers, wraps or runs backward inside its value. Hand-written
# kernels read a reversed array so, at addresses counted down lane by lane;
# Inkling's short convolutions read their taps reversed along the lag they sum.
elementwise(c::Context, t::Load) =
    !value_packed(c.g.values[t.value]) &&
    (gathers(t) || wraps(t) || backward(t) && within(c.g, t)) && load_view(c, t.value, t.index) === nothing

# Whether a schedule loads some value backward element by element, which a
# schedule binding its axis to the grid views (see `preferred`).
reads_backward_by_element(c::Context) =
    any(l -> !gathers(l) && backward(l) && load_view(c, l.value, l.index) === nothing, (l for t in group_terms(c.g) for l in loads(t)))

# Whether the generator can load `t`: as a view, or element by element when
# it gathers, wraps, runs backward or, as the `index` of a gather, it is no
# view. Int32 lanes address the buffer, and the indices are integers it loads
# in turn.
function loadable(c::Context, t::Load; index = false)
    tile_loadable_value(c.g.values[t.value]) || return false
    load_view(c, t.value, t.index) !== nothing && return true
    (index || elementwise(c, t)) && !value_packed(c.g.values[t.value]) && storage_length(c.g.values[t.value]) < typemax(Int32) || return false
    all(a -> c.g.values[a.value].eltype in (Int32, Int64) && loadable(c, Load(a.value, a.index); index = true),
        reduce(vcat, map(indirect_atoms, t.index)))
end

# A formula of axes bound by the grid, as a scalar per block; an index it
# reads, loaded by kernel `k`.
block_scalar(k, c::Context, e::Affine, @nospecialize(indices)) =
    foldl(e.terms; init = :(Int32($(e.constant)))) do x, (atom, n)
        :($x + Int32($n) * $(block_scalar(k, c, atom, indices)))
    end
function block_scalar(k, c::Context, a::Var, @nospecialize(indices))
    i = tile_axis_of(c, a.n)
    i === nothing && return :(Int32(0))
    decode(c, c.s.tiling[i], a.n, :($(indices[i]) - Int32(1)); tile = false)
end
block_scalar(k, c::Context, a::Div, @nospecialize(indices)) = :(fld($(block_scalar(k, c, a.e, indices)), Int32($(a.d))))
block_scalar(k, c::Context, a::Mod, @nospecialize(indices)) = :(mod($(block_scalar(k, c, a.e, indices)), Int32($(a.d))))
function block_scalar(k, c::Context, a::Indirect, @nospecialize(indices))
    flat = argument!(k, flat_spec(c, a.value))
    at = block_scalar(k, c, address(c.g.values[a.value], a.index, Domain(c.g.domain)), indices)
    :(Int32($flat[Int32(1) + $at]))
end

function offset_at(k, c::Context, v::View, @nospecialize(indices))
    v.dynamic === nothing && return nothing
    stepped = in_steps(v.dynamic, v.align)
    key = (is_local(v), stepped)
    haskey(c.offsets, key) && return c.offsets[key]
    :(Int32(1) + $(is_local(v) ? block_number(k, c, stepped, indices) : block_scalar(k, c, stepped, indices)))
end

# An offset counted in steps of `align`, which divides it.
in_steps(e::Affine, align) = IR.Affine(e.constant ÷ align, Tuple(a => k ÷ align for (a, k) in e.terms))

# A formula of the groups' blocks, counted from zero, as a scalar per block;
# an index it reads, loaded by kernel `k`.
block_number(k, c::Context, e::Affine, @nospecialize(indices)) =
    foldl(e.terms; init = :(Int32($(e.constant)))) do x, (atom, n)
        :($x + Int32($n) * $(block_number(k, c, atom, indices)))
    end
block_number(k, c::Context, a::Var, @nospecialize(indices)) = :($(indices[a.n]) - Int32(1))
block_number(k, c::Context, a::Div, @nospecialize(indices)) = :(fld($(block_number(k, c, a.e, indices)), Int32($(a.d))))
block_number(k, c::Context, a::Mod, @nospecialize(indices)) = :(mod($(block_number(k, c, a.e, indices)), Int32($(a.d))))
function block_number(k, c::Context, a::Indirect, @nospecialize(indices))
    flat = argument!(k, flat_spec(c, a.value))
    blocks = Domain(Tuple(cld(ax.extent, ax.tile) for ax in c.s.tiling))
    at = block_number(k, c, address(c.g.values[a.value], a.index, blocks), indices)
    :(Int32($flat[Int32(1) + $at]))
end

# A function over tiles and numbers, as an expression of cuTile's broadcast.
# A bare number there takes the element type of a tile of its kind, so that a
# literal never widens a narrow tile; the program's number is of its own type
# and widens the tile as Julia's arithmetic does, which a number in a `Ref`,
# handed to the function as it is, keeps.
Base.@nospecializeinfer over_tiles(@nospecialize(f), args) = :($f.($(map(as_typed, args)...)))
as_typed(x::Number) = :($(Ref)($x))
as_typed(x) = x

Base.@nospecializeinfer apply_tiles(t::Apply, @nospecialize(args)) =
    t.f isa Cast ? converted_tile(t.eltype, only(args)) : over_tiles(t.f, args)

# Float32 tile division lowers to `cuda_tile.divf`, whose `rounding<approx>`
# modifier (Tile IR admits it on f32 alone) emits `div.approx.f32` (within 2
# ulp) instead of IEEE division's range-checking slow path on zeros and
# subnormals. Emitted only when the target permits rounding changes (`c.approx`).
approx_div(c::Context, t::Apply) =
    c.approx && t.eltype === Float32 && (t.f === (/) || t.f === (\) || t.f === inv)

Base.@nospecializeinfer function emit_binding!(statements, name::Symbol, @nospecialize(expr), approx::Bool)
    if approx
        push!(statements, :($(ct.Intrinsics.fpmode_begin)($(ct.Rounding.Approx), nothing)))
        push!(statements, :($name = $expr))
        push!(statements, :($(ct.Intrinsics.fpmode_end)()))
    else
        push!(statements, :($name = $expr))
    end
end

# Statements for `roots`, each subterm once, at the tile of block indices
# `indices` (one per tile axis). `names` maps terms already in scope (loads
# hoisted out of a loop, reductions) to their symbols.
Base.@nospecializeinfer function emit_tiles!(k::TileKernel, statements, c::Context, @nospecialize(roots), @nospecialize(names), @nospecialize(indices...); planar::Bool = true)
    for t in subterms(roots; known = t -> haskey(names, t))
        if t isa Lit
            names[t] = t.value
            continue
        elseif t isa Apply && t.f === tuple
            # A tuple is a fold's element, a tile for each component.
            names[t] = Any[names[a] for a in t.args]
            continue
        elseif t isa Apply && all_elements(a -> names[a] isa Number, t.args)
            names[t] = convert(t.eltype, t.f(map_elements(a -> names[a], t.args)...))
            continue
        end
        name = gensym(:t)
        matrix = planar ? Ref{Any}(nothing) : nothing
        expr = if t isa Load
            load_tile(k, c, t, indices)
        elseif t isa Recomputed
            emit_fold!(k, statements, c, t, indices; matrix)
        elseif t isa Ix
            x = index_tile(k, c, t.expr, indices)
            T = term_eltype(t, c.g)
            T === Int32 ? x : converted_tile(T, x)
        elseif t isa Apply
            args = map_elements(a -> names[a], t.args)
            apply_tiles(t, args)
        else
            error("no tile lowering for $(typeof(t))")
        end
        approx = t isa Apply && approx_div(c, t)
        emit_binding!(statements, name, expr, approx)
        names[t] = name
        planar || continue
        P = plane(c, t)
        P === nothing && continue
        if t isa Apply && !any_element(a -> names[a] isa Vector, t.args)
            args = map_elements(a -> in_plane(c, names, a, P), t.args)
            matrix[] = apply_tiles(t, args)
        end
        matrix[] === nothing && continue
        m = gensym(:m)
        emit_binding!(statements, m, matrix[], approx)
        names[matrix_key(c, t)] = m
    end
    names
end

fold_of(c::Context, r) = c.g.values[r].fold
accumulator(c::Context, r) = fold_types(fold_of(c, r), term_eltype(c.g.terms[r], c.g)).accumulator

# Whether a fold's state and result are tiles.
function tile_fold(f, T)
    types = try
        fold_types(f, T)
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
    all(S -> S <: TILE_TYPES, fieldtypes(types.state)) && types.result <: TILE_TYPES
end

# A fold's functions as cuTile maps them over tiles, which takes functions of
# numbers to numbers: lifting and combining one component of the state at a
# time. A tuple element is one tile per component. `Pairwise` combines as
# cuTile's reductions take it, one state or a tuple of them at a time.
struct Lift{I, F}
    f::F
end
Lift{I}(f) where {I} = (g = combining(f); Lift{I, typeof(g)}(g))

# What lifting and combining need of a fold: a generic fold without its
# observe, into which the plan composes what is computed from the fold's
# result, numbers among it, and without its derivative. cuTile reduces and
# scans only with functions of no size.
combining(f) = f
combining(f::GenericFold) = GenericFold(f.init, f.lift, f.combine, identity, nothing)
(l::Lift{I})(x...) where {I} = fold_lift(l.f, length(x) == 1 ? only(x) : x)[I]

struct Combine{I, N, F}
    f::F
end
Combine{I, N}(f) where {I, N} = (g = combining(f); Combine{I, N, typeof(g)}(g))
(c::Combine{I, N})(x...) where {I, N} = fold_combine(c.f, ntuple(i -> x[i], Val(N)), ntuple(i -> x[N + i], Val(N)))[I]

struct Pairwise{F}
    f::F
end
(p::Pairwise)(a::Tuple, b::Tuple) = fold_combine(p.f, a, b)
(p::Pairwise)(a, b) = only(fold_combine(p.f, (a,), (b,)))

struct Observe{F}
    f::F
end
(o::Observe)(s...) = fold_observe(o.f, s)

# A fold's combine as cuTile's scans call it: the components of two states
# interleaved, the later state's first. Its `swap_pairs` notes the other
# order, but a recurrence, whose combine does not commute, scans in this one.
struct ScanCombine{N, F}
    f::F
end
ScanCombine{N}(f) where {N} = (g = combining(f); ScanCombine{N, typeof(g)}(g))
function (c::ScanCombine{N})(x...) where {N}
    later = ntuple(i -> x[2i - 1], Val(N))
    earlier = ntuple(i -> x[2i], Val(N))
    s = fold_combine(c.f, earlier, later)
    N == 1 ? only(s) : s
end

state_symbols(r, f, A) = [Symbol(:acc_, r, :_, i) for i in eachindex(fold_init(f, A))]

# Accumulators `names` at the fold's identity, over tiles of `shape`.
init_state!(st, names, f, A, shape) = foreach((x, init) -> push!(st, :($x = fill($init, $shape))), names, fold_init(f, A))

# Elements `x` (a tile, or one per component of a tuple element) lifted into
# states, lanes outside `valid` at the fold's identity.
function lift!(st, f, A, x, valid)
    xs = x isa Vector ? x : [x]
    map(enumerate(fold_init(f, A))) do (i, init)
        name = gensym(:lift)
        lifted = :($(Lift{i}(f)).($(xs...)))
        push!(st, :($name = $(valid === nothing ? lifted : :(ifelse.($valid, $lifted, $init)))))
        name
    end
end

# Merge states `parts` into accumulators `acc` of the same shape, lanes outside
# `valid` excepted.
function combine!(st, f, A, acc, parts, valid = nothing)
    if valid !== nothing
        parts = map(parts, fold_init(f, A)) do x, init
            name = gensym(:part)
            push!(st, :($name = ifelse.($valid, $x, $init)))
            name
        end
    end
    n = length(acc)::Int
    merged = [gensym(:acc) for _ in acc]
    foreach(i -> push!(st, :($(merged[i]) = $(Combine{i, n}(f)).($(acc...), $(parts...)))), 1:n)
    foreach((a, m) -> push!(st, :($a = $m)), acc, merged)
end

accumulate_elements!(st, f, A, acc, x, valid) = combine!(st, f, A, acc, lift!(st, f, A, x, valid))

# The accumulators folded along `dims`: a state, still unobserved. A fold
# with a faster way to fold many states at once (`fold_reduce`) takes
# it.
function reduce_state!(st, f, A, acc, dims)
    names = [gensym(:state) for _ in acc]
    folder = fold_reduce(f)
    init = fold_init(f, A)
    expr = folder !== nothing ? :($folder(($(acc...),), $dims)) : length(acc) == 1 ?
        :((reduce($(Pairwise(combining(f))), $(only(acc)); dims = $dims, init = $(only(init))),)) :
        :(mapreduce(identity, $(Pairwise(combining(f))), $(acc...); dims = $dims, init = $init))
    push!(st, :(($(names...),) = $expr))
    names
end

# States `lifted` scanned along tile axis `p`, in the sweep's direction, and
# `carry`, the state before the tile, combined before each prefix: the
# prefixes. The carry then takes the tile's last prefix, in that direction.
function scan_state!(st, f, A, carry, lifted, p, reverse, shape)
    n = length(carry)
    scanned = [gensym(:scan) for _ in carry]
    prefixes = [gensym(:prefix) for _ in carry]
    push!(st, :(($(scanned...),) = $(ct.Intrinsics.scan)(($(lifted...),), $(p - 1), $(ScanCombine{n}(f)), $(fold_init(f, A)), $reverse)))
    foreach(i -> push!(st, :($(prefixes[i]) = $(Combine{i, n}(f)).($(carry...), $(scanned...)))), 1:n)
    last = ntuple(q -> q == p && !reverse ? shape[p] : 1, length(shape))
    foreach((a, x) -> push!(st, :($a = $(ct.extract)($x, $last, $(Base.setindex(shape, 1, p))))), carry, prefixes)
    prefixes
end

# A whole tile of elements folded along `dims`, lanes outside `valid` excepted.
direct_state!(st, f, A, x, valid, dims) = reduce_state!(st, f, A, lift!(st, f, A, x, valid), dims)

function observe!(st, f, A, T, state)
    name = gensym(:stat)
    value = :($(Observe(f)).($(state...)))
    R = fold_types(f, A).observed
    push!(st, :($name = $(R === T ? value : converted_tile(T, value))))
    name
end

# Elements converted to the accumulator's type and broadcast to `shape`; a
# tuple element component by component.
function as_accumulator(st, x, A, T, shape)
    x isa Vector && return map((x, A, T) -> as_accumulator(st, x, A, T, shape), x, fieldtypes(A), fieldtypes(T))
    name = gensym(:x)
    converted = A === T ? tile_of(x) : converted_tile(A, tile_of(x))
    push!(st, :($name = $(ct.broadcast_to)($converted, $shape)))
    name
end

# A tile of `lanes` along tile axis `axis` of `rank`, one along the others.
lane_shape(rank, axis, lanes) = ntuple(q -> q == axis ? lanes : 1, rank)

# Whether each of `lanes` along `shape`'s axis, in the block `block` of tiles of
# that many, lies inside `extent`.
Base.@nospecializeinfer lanes_inside(lanes, extent, @nospecialize(shape), @nospecialize(block)) =
    :(reshape($(ct.arange)($lanes), $shape) .<= Int32($extent) - ($block - Int32(1)) * Int32($lanes))

conjoined(masks) = foldl((a, b) -> :($a .& $b), masks)

# A mask of the lanes of tile `t` along the swept axis the schedule tiles
# inside the domain.
function valid_mask!(st, c::Context, t)
    p = sweep_axis(c.s)
    T, E = c.s.tiling[p].tile, c.s.tiling[p].extent
    name = gensym(:valid)
    push!(st, :($name = $(lanes_inside(T, E, lane_shape(length(c.s.tiling), p, T), t))))
    name
end

# Whether each lane of the tile at block indices `indices` lies inside the
# domain along tile axes `axes`.
function inside(c::Context, axes, @nospecialize(indices))
    n = length(c.s.tiling)
    conjoined(map(axes) do i
        T, E = c.s.tiling[i].tile, c.s.tiling[i].extent
        lanes_inside(T, E, lane_shape(n, i, T), indices[i])
    end)
end

# A mask of the tile's lanes inside the domain, along every tile axis.
function tile_mask!(st, c::Context, @nospecialize(indices))
    name = gensym(:valid)
    push!(st, :($name = $(inside(c, 1:length(c.s.tiling), indices))))
    name
end

# Folds over the swept axes complete in a block (or by merging splits) before
# what reads them, in phases; folds over other axes complete by merging
# partial states; folds by key combine each element at its key as the
# group's work reaches it, atomically.
primary_folds(c::Context) = [r for r in c.g.reductions if !c.g.values[r].keyed && c.g.values[r].reduced == c.g.primary_axes]
partial_folds(c::Context) = [r for r in c.g.reductions if !c.g.values[r].keyed && c.g.values[r].reduced != c.g.primary_axes]
keyed_folds(c::Context) = [r for r in c.g.reductions if c.g.values[r].keyed]

# Fold by key `r`'s values as one flat buffer, which its keys address.
flat_spec(c::Context, r) = ArgSpec(r, 0, (storage_length(c.g.values[r]),), (1,))

# Combine the elements of the folds by key `rs` over the tile at block indices
# `indices` into their values at their keys, the lanes inside the domain: a
# sum's add atomically, box by box where it can, a write's are stored, one of
# those landing at a position winning.
Base.@nospecializeinfer function scatter_tiles!(k, st, c::Context, rs, @nospecialize(names), @nospecialize(indices))
    isempty(rs) && return
    emit_tiles!(k, st, c, terms_of(c, rs), names, indices...)
    valid = tile_mask!(st, c, indices)
    any(r -> c.g.values[r].guard !== nothing, rs) && !endswith(k.name, ", masked write") && (k.name *= ", masked write")
    for r in rs
        val = c.g.values[r]
        x = as_accumulator(st, names[c.g.terms[r]], val.eltype, term_eltype(c.g.terms[r], c.g), tile(c))
        dense = box_axes(c, r)
        dense === nothing || (add_boxes!(k, st, c, r, x, valid, dense, indices); continue)
        at = address(val, c.g.placement[r], Domain(c.g.domain))
        lanes = :($(ct.broadcast_to)($(index_tile(k, c, at, indices)), $(tile(c))) .+ Int32(1))
        flat = argument!(k, flat_spec(c, r))
        mask = if val.guard === nothing
            valid
        else
            m = gensym(:mask)
            push!(st, :($m = $(over_tiles(&, (valid, names[val.guard])))))
            m
        end
        push!(st, if val.fold isa Overwrite
            :($(tile_scatter)($flat, $lanes, $x; mask = $mask))
        elseif val.fold isa SumFold
            :($(ct.atomic_add)($flat, $lanes, $x; mask = $mask, memory_order = $(ct.MemoryOrder.Relaxed)))
        elseif val.fold isa MaxFold
            :($(ct.atomic_max)($flat, $lanes, $x; mask = $mask, memory_order = $(ct.MemoryOrder.Relaxed)))
        else
            error("unsupported keyed fold $(val.fold)")
        end)
    end
end

# A sum by key adds a box at a time, a TMA reduction, rather than an atomic
# per element, where each axis of its value is either read at a tile axis of
# one domain axis as it is, the box spanning that tile axis, or keyed by a
# formula that moves along none of those: one box per lane of the other tile
# axes, which unroll. `dense[d]` is the tile axis of value axis `d`, or
# nothing for a keyed one; nothing when the fold does not add so.
const BOX_LANES = 16

function box_axes(c::Context, r)
    val = c.g.values[r]
    val.fold isa SumFold && val.guard === nothing && !val.scalar && 1 <= length(val.dims) <= 5 || return nothing
    P = c.g.placement[r]
    dense = map(P) do e
        e.constant == 0 && length(e.terms) == 1 && e.terms[1].first isa Var && e.terms[1].second == 1 || return nothing
        findfirst(ax -> ax.axes == [e.terms[1].first.n], c.s.tiling)
    end
    spanned = [i for i in dense if i !== nothing]
    allunique(spanned) && issorted(spanned) || return nothing
    prod(i -> i in spanned ? 1 : c.s.tiling[i].tile, eachindex(c.s.tiling); init = 1) <= BOX_LANES || return nothing
    moves(e) = any(i -> any(n -> coefficient(e, n) != 0, c.s.tiling[i].axes), spanned)
    any(d -> dense[d] === nothing && moves(P[d]), eachindex(P)) && return nothing
    dense
end

# Fold by key `r`'s elements `x` added box by box. A box's elements are the
# tile masked to its lane and summed over the unrolled axes: an extracted
# slice adds zeros below 256 bytes in tileiras 13.4. A key outside the value
# drops its elements and is clamped into it, since a box at a negative
# position traps; lanes outside the domain add zeros.
function add_boxes!(k, st, c::Context, r, x, valid, dense, @nospecialize(indices))
    val = c.g.values[r]
    shape = tile(c)
    n = length(shape)
    keys = Dict(d => gensym(:key) for d in eachindex(dense) if dense[d] === nothing)
    kept = valid
    for (d, key) in keys
        push!(st, :($key = $(ct.broadcast_to)($(index_tile(k, c, c.g.placement[r][d], indices)), $shape)))
        kept = :($kept .& ($key .>= Int32(0)) .& ($key .< Int32($(val.dims[d]))))
    end
    elements = gensym(:x)
    push!(st, :($elements = ifelse.($kept, $x, $(zero(val.eltype)))))
    arr = argument!(k, ArgSpec(r, 0, val.dims, Tuple(cumprod([1; collect(val.dims[1:(end - 1)])]))))
    box = Tuple(i === nothing ? 1 : shape[i] for i in dense)
    unrolled = [i for i in 1:n if !(i in dense) && shape[i] > 1]
    for lane in Iterators.product((1:shape[i] for i in unrolled)...)
        point = ntuple(i -> i in unrolled ? lane[findfirst(==(i), unrolled)] : 1, n)
        part = isempty(unrolled) ? elements : begin
            mask = conjoined(:(reshape($(ct.arange)($(shape[i])), $(lane_shape(n, i, shape[i]))) .== Int32($(point[i]))) for i in unrolled)
            :(sum(ifelse.($mask, $elements, $(zero(val.eltype))); dims = $(Tuple(unrolled))))
        end
        index = map(eachindex(dense)) do d
            dense[d] === nothing ? :(clamp($(keys[d])[$(point...)], Int32(0), Int32($(val.dims[d] - 1))) + Int32(1)) : indices[dense[d]]
        end
        push!(st, :($(ct.atomic_store_add)($arr, ($(index...),), reshape($part, $box))))
    end
end

function reduction_phases(c::Context)
    folds = primary_folds(c)
    phases = sort!(unique(c.g.phase[r] for r in folds))
    [[r for r in folds if c.g.phase[r] == p] for p in phases]
end

"The tile axes fold `r` reduces, or nothing when its axes are not whole tile axes."
function fold_tiles(c::Context, r)
    S = c.g.values[r].reduced
    tiles = [i for (i, ax) in enumerate(c.s.tiling) if issubset(ax.axes, S)]
    covered = reduce(vcat, (c.s.tiling[i].axes for i in tiles); init = Int[])
    all(k -> k in covered || c.g.domain[k] == 1, S) ? tiles : nothing
end

kept_tiles_of(c::Context, r) = [i for i in eachindex(c.s.tiling) if !(i in fold_tiles(c, r))]
fold_tile_shape(c::Context, r) = ntuple(i -> i in fold_tiles(c, r) ? 1 : tile(c)[i], length(c.s.tiling))

# The tile axes fold `r`'s term (or any earlier fold statistic it reads) spans.
function fold_tile_spans(c::Context, r)
    term = c.g.terms[r]
    spans = tile_spans(c, term)
    for s in subterms((term,))
        if s isa Stat
            sub = fold_tile_spans(c, s.value)
            for q in something(fold_tiles(c, s.value), Int[])
                sub[q] = false
            end
            spans .|= sub
        end
    end
    spans
end

# The kept tile axes fold `r` spans: its output view when stored, else the axes
# its term (and any earlier statistics it reads) spans. Unstored narrower folds
# (such as `logsumexp` beside attention's weighted sum) omit unspanned kept
# axes so their partial and fold workspaces never inflate along wider axes.
function partial_kept_tiles(c::Context, r)
    kept = kept_tiles_of(c, r)
    if c.g.values[r].stored
        v = output_view(c, r)
        v === nothing ? kept : [i for i in kept if v.spans[i]]
    else
        spans = fold_tile_spans(c, r)
        [i for i in kept if spans[i]]
    end
end

# A fold's value as a view over the tiling: its own buffer when stored, else a
# workspace over the kept tile axes it actually spans (for later launches).
function fold_spec!(c::Context, r, workspaces)
    v, spec = fold_view(c, r)
    val = c.g.values[r]
    val.stored || (workspaces[spec.buffer] = Workspace(spec.buffer, val.eltype, prod(spec.sizes; init = 1)))
    (v, spec)
end

function fold_view(c::Context, r)
    if c.g.values[r].stored
        v = output_view(c, r)
        return (v, value_spec(c, v))
    end
    kept = partial_kept_tiles(c, r)
    n = length(c.s.tiling)
    strides_list = zeros(Int, n)
    s = 1
    for q in kept
        strides_list[q] = s
        s *= c.s.tiling[q].extent
    end
    axes = ntuple(q -> (Factor(c.s.tiling[q].extent, strides_list[q]),), n)
    v = View(r, 0, axes, nothing, 0, ntuple(_ -> 0, n))
    spec = value_spec(c, v)
    (v, ArgSpec(fold_key(r), spec.offset, spec.sizes, spec.strides))
end

fold_key(r) = (:fold, r)

# Load the values of folds `rs` at the tile of block indices `indices`.
Base.@nospecializeinfer function load_folds!(k, st, c::Context, rs, @nospecialize(names), @nospecialize(indices), workspaces)
    for r in rs
        v, spec = fold_spec!(c, r, workspaces)
        index = ntuple(i -> i in fold_tiles(c, r) ? :(Int32(1)) : indices[i], length(c.s.tiling))
        name = gensym(:stat)
        push!(st, :($name = $(load_nd(argument!(k, spec), v, tile(c), index))))
        names[Stat(r)] = name
    end
end

# Partial states. A fold a block does not complete leaves its partial state per
# slot in a workspace laid out as (the extents of the tile axes it keeps...,
# slots); `merge_kernel` completes it.
partial_key(r, i) = (:partials, r, i)

function partial_spec!(c::Context, r, i, slots, workspaces)
    sizes = (Tuple(c.s.tiling[q].extent for q in partial_kept_tiles(c, r))..., slots)
    strides = Tuple(prod(sizes[1:(d - 1)]; init = 1) for d in eachindex(sizes))
    key = partial_key(r, i)
    workspaces[key] = Workspace(key, typeof(fold_init(fold_of(c, r), accumulator(c, r))[i]), prod(sizes))
    ArgSpec(key, 0, sizes, strides)
end

# Store fold `r`'s partial state (a tile with its reduced tile axes at one) at
# block indices `indices` along the axes its output spans, in `slot`. When `r`
# omits a kept axis the grid tiles over, only the first block along that axis
# writes the partial to avoid duplicate concurrent writes.
function store_partial!(k, st, c::Context, r, state, @nospecialize(indices), slot, slots, workspaces)
    all_kept = kept_tiles_of(c, r)
    kept = partial_kept_tiles(c, r)
    omitted = [q for q in all_kept if !(q in kept)]
    target_shape = ntuple(i -> i in kept ? tile(c)[i] : 1, length(c.s.tiling))
    shape = (Tuple(tile(c)[q] for q in kept)..., 1)
    index = (Tuple(indices[q] for q in kept)..., slot)
    body = isempty(omitted) ? st : Any[]
    for (i, s) in enumerate(state)
        sym = argument!(k, partial_spec!(c, r, i, slots, workspaces))
        value = :(reshape($(ct.broadcast_to)($s, $target_shape), $shape))
        push!(body, :($(tile_store)($sym; index = ($(index...),), tile = $value)))
    end
    isempty(omitted) || push!(st, :(if $(conjoined([:($(indices[q]) == Int32(1)) for q in omitted]))
        $(body...)
    end))
end

# The partial state of each fold in `rs` over the tile at `indices`.
Base.@nospecializeinfer function tile_states!(k, st, c::Context, rs, @nospecialize(names), @nospecialize(indices))
    states = Dict{Int, Vector{Symbol}}()
    isempty(rs) && return states
    emit_tiles!(k, st, c, terms_of(c, rs), names, indices...)
    valid = tile_mask!(st, c, indices)
    for r in rs
        f, A = fold_of(c, r), accumulator(c, r)
        kept = partial_kept_tiles(c, r)
        reduced = fold_tiles(c, r)
        omitted = [q for q in kept_tiles_of(c, r) if !(q in kept)]
        shape = isempty(omitted) ? tile(c) : ntuple(i -> i in omitted ? 1 : tile(c)[i], length(c.s.tiling))
        valid_r = isempty(omitted) ? valid : inside(c, [i for i in eachindex(c.s.tiling) if !(i in omitted)], indices)
        x = as_accumulator(st, names[c.g.terms[r]], A, term_eltype(c.g.terms[r], c.g), shape)
        states[r] = direct_state!(st, f, A, x, valid_r, Tuple(reduced))
    end
    states
end

# A linear slot from block indices along tile axes `axes`, whose counts are
# `counts`; the number of slots.
function slot_expr(@nospecialize(indices), axes, counts)
    isempty(axes) && return (:(Int32(1)), 1)
    expr = :(Int32(0))
    stride = 1
    for (q, n) in zip(axes, counts)
        expr = :($expr + ($(indices[q]) - Int32(1)) * Int32($stride))
        stride *= n
    end
    (:($expr + Int32(1)), stride)
end

statistic_outputs(c::Context) = [m for m in c.g.outputs if c.g.values[m].dims != c.g.domain]
full_outputs(c::Context) = [m for m in c.g.outputs if c.g.values[m].dims == c.g.domain]

output_view(c::Context, m) = view_of(c.g, m, c.g.placement[m], groups(c)...)

# Store values the group computes (outputs, or reductions as `Stat`s) at the
# tile of block indices `indices`.
Base.@nospecializeinfer function store_values!(k, st, c, vs, @nospecialize(names), @nospecialize(indices...))
    for m in vs
        v = output_view(c, m)
        value = m in c.g.reductions ? names[Stat(m)] : names[c.g.terms[m]]
        push!(st, store_nd(argument!(k, value_spec(c, v)), v, tile(c), indices, as_rows(c, v, c.g.values[m].eltype, value)))
    end
end

# A product kernel's tile of the output's columns alone, as a log-sum-exp
# beside attention's weighted sum, is stored as the maximum of its copies
# along the output's rows, which is the tile: tileiras then lays it out as
# the output tile's rows. Stored as it is beside the weighted sum, it moved
# attention's forward to three warp groups of 168 registers, which spilled:
# 275 μs against 149, at 1024 positions, 64 features, causal, TF32.
function as_rows(c::Context, v, T, value)
    c.s.sketch === :product && T <: AbstractFloat && !(value isa Number) || return value
    rows = tile(c)[1]
    rows > 1 && !v.spans[1] && v.spans[3] || return value
    full = spanned_tiles(v, tile(c))
    :(maximum($(ct.broadcast_to)($value, $(Base.setindex(full, rows, 1))); dims = 1))
end

# The one product rule of the fold algebra: a sum over tile axis `p` whose
# contribution is `x * y`, where x and y both span `p` and each spans one
# other tiled axis, different ones, accumulates as a matrix product of their
# tiles, `muladd` on tensor cores. Returns the factors and their other axes,
# or nothing.
function bilinear_over(c::Context, f, t::Term, p)
    f isa SumFold && t isa Apply && t.f === (*) && length(t.args) == 2 || return nothing
    x, y = t.args
    sx, sy = term_spans(c, x), term_spans(c, y)
    (sx === nothing || sy === nothing) && return nothing
    sx[p] && sy[p] || return nothing
    tiled(spans) = [q for q in eachindex(spans) if spans[q] && q != p && c.s.tiling[q].tile > 1]
    ix, iy = tiled(sx), tiled(sy)
    length(ix) == 1 && length(iy) == 1 && ix != iy || return nothing
    (x, y, only(ix), only(iy))
end

function bilinear(c::Context, r)
    p = sweep_axis(c.s)
    all(q -> q == p || c.s.tiling[q].tile == 1, swept(c.s)) || return nothing
    bilinear_over(c, fold_of(c, r), c.g.terms[r], p)
end

# The tile axes a term's tile extends along, as the kernel computes it (see
# `load_tile`): a load read through a view, the groups the view extends
# along, which leave out a tile axis its address holds across a tile, as a
# head's index is held across a tile of the head's features; a position, a
# recomputed fold or a load gathered lane by lane, every axis it mentions. A
# fold's statistic mentions none. A term's tile, every tile shaped from it
# (see `spanned_shape`) and the product rule (see `term_spans`) read these
# alike: an accumulator shaped by the axes a term mentions, Qwen3.5-4B's
# softmax weights summed inside its output projection's product, held 32
# copies of each weight along the features where the product rule took them
# as a matrix of positions and queries, and no claim on the projection built.
Base.@nospecializeinfer function tile_spans(c::Context, @nospecialize(t::Term))
    spans = fill(false, length(c.s.tiling))
    for s in subterms((t,))
        v = s isa Load ? load_view(c, s.value, s.index) : nothing
        if v !== nothing
            spans .|= collect(v.spans)
        elseif s isa Union{Ix, Recomputed, Load}
            for (i, ax) in enumerate(c.s.tiling)
                any(k -> mentions(s, k), ax.axes) && (spans[i] = true)
            end
        end
    end
    spans
end

# The tile axes a term spans (see `tile_spans`), or nothing if it reads a
# reduction, or a value at an address no view reads and no gather is asked
# for, as a product's factor does not.
Base.@nospecializeinfer function term_spans(c::Context, @nospecialize(t::Term))
    for s in subterms((t,))
        s isa Stat && return nothing
        s isa Load && !elementwise(c, s) && load_view(c, s.value, s.index) === nothing && return nothing
    end
    tile_spans(c, t)
end

# A half-precision factor converted to Float32 enters the matrix product as
# it is: tensor cores accumulate its products in Float32 exactly.
function product_factor(c::Context, t::Term)
    t isa Apply && t.f isa Cast{Float32} || return t
    inner = only(t.args)
    term_eltype(inner, c.g) <: HalfFloat ? inner : t
end

# A tile whose lanes lie along tile axes `u` and `w` only, as a `(u, w)`
# matrix; and back.
function matrix_tile(c::Context, x, u, w)
    tu, tw = tile(c)[u], tile(c)[w]
    m = :(reshape($(ct.broadcast_to)($(tile_of(x)), $(matrix_lanes(c, u, w))), $(u < w ? (tu, tw) : (tw, tu))))
    by_tiling_order(m, u, w)
end

from_matrix(c::Context, m, u, w) = :(reshape($(by_tiling_order(m, u, w)), $(matrix_lanes(c, u, w))))

# The tile along axes `u` and `w`, one along the others.
matrix_lanes(c::Context, u, w) = ntuple(q -> q == u || q == w ? tile(c)[q] : 1, length(c.s.tiling))

# A matrix between its `(u, w)` order and the tiling's, the same exchange each way.
by_tiling_order(m, u, w) = u < w ? m : :(permutedims($m, (2, 1)))

# Accumulate step `t` of a product over tile axis `p` into `acc`.
function accumulate_product!(st, c::Context, names, @nospecialize(product), acc, t, p = sweep_axis(c.s))
    a, b, i, j = product
    tk = tile(c)[p]
    fa, fb = product_factor(c, a), product_factor(c, b)
    xa, xb = gensym(:a), gensym(:b)
    push!(st, :($xa = $(matrix_of(c, names, fa, i, p))))
    push!(st, :($xb = $(matrix_of(c, names, fb, p, j))))
    # Padded steps of the swept axis read zeros from loads, but a computed
    # factor need not vanish there, nor be finite: each is zero there, as a
    # load's zero times a computed infinity is not. A value the kernel holds,
    # as a recurrence's step computes its members, is computed, not loaded:
    # a step's 0/0 in its padded lanes made the product NaN.
    E = c.s.tiling[p].extent
    if E % tk != 0
        loaded(f) = f isa Load && !haskey(c.held, f.value)
        loaded(fa) || push!(st, :($xa = ifelse.($(lanes_inside(tk, E, (1, tk), t)), $xa, $(zero(term_eltype(fa, c.g))))))
        loaded(fb) || push!(st, :($xb = ifelse.($(lanes_inside(tk, E, (tk, 1), t)), $xb, $(zero(term_eltype(fb, c.g))))))
    end
    Ta, Tb = term_eltype(fa, c.g), term_eltype(fb, c.g)
    if Ta !== Tb
        # A half-precision factor meets one computed in Float32, a softmax's
        # weight: the computed one rounds to the half type, and the product
        # runs on the half tensor cores, as attention in half precision does.
        H = Ta <: HalfFloat ? Ta : Tb
        Ta === H || push!(st, :($xa = $(converted_tile(H, xa))))
        Tb === H || push!(st, :($xb = $(converted_tile(H, xb))))
    end
    single = Ta === Float32 && Tb === Float32
    if c.s.precision === :tf32x3 && single
        # Each factor as a TF32 high part and a TF32 remainder; the product of
        # the remainders is below Float32 rounding and is dropped.
        TF = :($(ct.Tile){$(ct.TFloat32)})
        F = :($(ct.Tile){Float32})
        ah, al, bh, bl = gensym(:ah), gensym(:al), gensym(:bh), gensym(:bl)
        push!(st, :($ah = convert($TF, $xa)), :($al = convert($TF, $xa .- convert($F, $ah))))
        push!(st, :($bh = convert($TF, $xb)), :($bl = convert($TF, $xb .- convert($F, $bh))))
        push!(st, :($acc = muladd($al, $bh, $acc)), :($acc = muladd($ah, $bl, $acc)), :($acc = muladd($ah, $bh, $acc)))
        return
    end
    if c.s.precision === :tf32 && single
        push!(st, :($xa = $(converted_tile(ct.TFloat32, xa))))
        push!(st, :($xb = $(converted_tile(ct.TFloat32, xb))))
    end
    push!(st, :($acc = muladd($xa, $xb, $acc)))
end

# Recomputed folds. A fold the kernel recomputes where it reads it extends the
# tiling by its reduced axis, swept in steps: a product's steps when its body
# is bilinear in that axis, the kernel's own steps when its body recomputes
# folds in turn along that axis (as much work per step as the kernel's
# sweep), `INNER_TILE` lanes otherwise, and one step when it fits. A fold the
# body recomputes that does not move along the axis is computed once, before
# the steps (see `emit_fold!`), and leaves their lanes as they are. A
# bilinear body accumulates as a product of tiles; any other folds
# elementwise.
const INNER_TILE = 128

function fold_context(c::Context, t::Recomputed; lanes = INNER_TILE, chosen = lanes != INNER_TILE)
    base = length(c.g.domain)
    inner = [TileAxis([base + j], e, min(nextpow(2, e), lanes), true) for (j, e) in enumerate(t.extents)]
    s = c.s
    e = Context(GroupView(c.g.kind, (c.g.domain..., t.extents...), c.g.values),
        TileSchedule(s.sketch, [s.tiling; inner], s.splits, s.occupancy, s.swizzle, s.precision), c.held, c.approx, copy(c.offsets))
    chosen && return e
    f = c.g.values[t.value].fold
    if bilinear_over(e, f, t.body, length(s.tiling) + 1) !== nothing
        depth = s.options.inner > 0 ? s.options.inner : product_step(s.precision, term_eltype(product_factor(e, t.body.args[1]), c.g))
        return fold_context(c, t; lanes = depth)
    end
    along(x) = x isa Recomputed && any(j -> mentions(x, base + j), eachindex(t.extents))
    any(along, subterms((t.body,))) && !isempty(swept(s)) && s.tiling[sweep_axis(s)].tile != INNER_TILE || return e
    fold_context(c, t; lanes = s.tiling[sweep_axis(s)].tile)
end

# The shape of a term's tile: the tile along each axis it spans (see
# `tile_spans`), one elsewhere.
function spanned_shape(c::Context, t::Term)
    spans = tile_spans(c, t)
    ntuple(q -> spans[q] ? tile(c)[q] : 1, length(c.s.tiling))
end

# Matrices. A product kernel's term that spans two of its tile axes of more
# than one lane is also computed as a matrix over them (its plane, the two in
# the tiling's order), beside its tile over the whole tiling: tileiras moves a
# matrix product's operand or result through shared memory when it is
# reshaped, even to the same shape and back, so the scores leaving one
# product and the weights entering the next stay matrices from one to the
# other. What reads only the tiles, the matrices beside them unused, compiles
# as before, and the other way round. BFloat16 attention's forward took 36 μs
# so against 50 (1024 positions, 64 features, causal; cuTile's own kernel,
# 37), its sweep rewritten so by hand 34 against 51, identical bits.
struct Planar end

matrix_key(c::Context, t::Term) = Apply(Planar(), (t,), term_eltype(t, c.g))

# The tile axes of more than one lane that `t` spans.
function wide_axes(c::Context, t::Term)
    spans = tile_spans(c, t)
    [q for q in eachindex(c.s.tiling) if tile(c)[q] > 1 && spans[q]]
end

# The plane of a term a product kernel computes as a matrix; nothing for any
# other.
function plane(c::Context, t::Term)
    c.s.sketch === :product || return nothing
    axes = wide_axes(c, t)
    length(axes) == 2 ? (axes[1], axes[2]) : nothing
end

# The shape of `t` over plane `P`: the tile along each of the two it spans,
# one along the other.
plane_shape(c::Context, t::Term, P) = (spans = tile_spans(c, t); map(q -> spans[q] ? tile(c)[q] : 1, P))

# Term `a`, which spans no wide axis outside plane `P`, over it: its matrix,
# a number as it is, or its tile reshaped, a tile of one axis or none.
function in_plane(c::Context, names, a::Term, P)
    x = names[a]
    x isa Number && return x
    key = matrix_key(c, a)
    haskey(names, key) && return names[key]
    :(reshape($(ct.broadcast_to)($(tile_of(x)), $(spanned_shape(c, a))), $(plane_shape(c, a, P))))
end

# Term `x` as a `(u, w)` matrix: its own, where it has one.
function matrix_of(c::Context, names, x::Term, u, w)
    key = matrix_key(c, x)
    haskey(names, key) || return matrix_tile(c, names[x], u, w)
    by_tiling_order(names[key], u, w)
end

# A body that folds elementwise holds a step of itself in the tile, at most
# `RECOMPUTED_ELEMENTS`: causal attention's backward recomputes its sum over
# 64 features at 64 queries a step, 4096 elements, and softcapped attention's
# folds 64 features for every pair of a 128×64 tile, 524288, which tileiras
# lowered to 28 MB of PTX that ptxas had not compiled in 35 minutes (one of
# 128×16 pairs, 131072, compiled in 47 s).
const RECOMPUTED_ELEMENTS = 16384

function fold_expressible(c::Context, t::Recomputed, applies::Vector{Apply}, collect_applies::Bool)
    val = c.g.values[t.value]
    tile_fold(val.fold, term_eltype(t.body, c.g)) && length(t.extents) == 1 || return false
    e = fold_context(c, t)
    bilinear_over(e, val.fold, t.body, length(c.s.tiling) + 1) !== nothing ||
        prod(spanned_shape(e, t.body)) <= RECOMPUTED_ELEMENTS || return false
    collect_expressible!(applies, e, (t.body,), false, collect_applies)
end

# Structural expressibility check for `roots`, appending `Apply` terms to
# `applies` when `collect_applies` is true so all lowering trials run together.
function collect_expressible!(applies::Vector{Apply}, c::Context, roots, stats::Bool, collect_applies::Bool)
    for s in subterms(roots)
        s isa Stat && !stats && return false
        s isa Recomputed && !fold_expressible(c, s, applies, collect_applies) && return false
        s isa Ix && !positional(s) && return false
        s isa Apply && !tile_type(s.eltype) && return false
        s isa Lit && s.value isa Float64 && return false
        s isa Load && !loadable(c, s) && return false
        collect_applies && s isa Apply && push!(applies, s)
    end
    true
end

# Whether the generator can lower every subterm of `roots`.
function terms_expressible(c::Context, roots; stats::Bool = false, check_lowered::Bool = true)
    applies = Apply[]
    collect_expressible!(applies, c, roots, stats, check_lowered) || return false
    check_lowered ? all_lowered(applies, c.g) : true
end

# Recomputed folds of `roots` that do not move along tile axes `along` (the
# swept ones by default) are computed once, before the sweep along them, at
# block indices `indices`, into `scope`: as `positions` counts them, once per
# block along a swept axis they do not mention.
Base.@nospecializeinfer function hoist_folds!(k, st, c::Context, @nospecialize(roots), @nospecialize(scope), @nospecialize(indices), along = swept(c.s))
    axes = reduce(vcat, (c.s.tiling[q].axes for q in along); init = Int[])
    for t in subterms(roots; known = t -> haskey(scope, t))
        t isa Recomputed || continue
        any(q -> mentions(t, q), axes) && continue
        emit_tiles!(k, st, c, [t], scope, indices...)
    end
end

with_offsets(c::Context) = Context(c.g, c.s, c.held, c.approx, copy(c.offsets))

# Block-level dynamic offsets of loads in `roots` (including inside recomputed
# folds) that do not move along tile axes `along` are computed once into `st`
# and recorded only in `c.offsets` (the context of `st`), so a sweep step's
# inner folds and outer loads (such as paged K and V sharing one `block_table`
# lookup) read each offset once without leaking symbols across branches or scopes.
Base.@nospecializeinfer function hoist_offsets!(k, st, c::Context, @nospecialize(roots), @nospecialize(indices), along = (); known = _ -> false)
    axes = reduce(vcat, (c.s.tiling[q].axes for q in along); init = Int[])
    function visit(ctx, ts, idx, skip_tiles, skip_axes, skip_known)
        for s in subterms(ts; known = skip_known)
            if s isa Load
                v = load_view(ctx, s.value, s.index)
                v isa View && v.dynamic !== nothing || continue
                moves = is_local(v) ? any(q -> mentions(v.dynamic, q), skip_tiles) : any(a -> mentions(v.dynamic, a), skip_axes)
                moves && continue
                stepped = in_steps(v.dynamic, v.align)
                key = (is_local(v), stepped)
                haskey(c.offsets, key) && continue
                sym = gensym(:off)
                push!(st, :($sym = $(offset_at(k, ctx, v, idx))))
                c.offsets[key] = sym
            elseif s isa Recomputed
                e = fold_context(ctx, s)
                extra_tiles = (length(ctx.s.tiling) + 1):length(e.s.tiling)
                extra_axes = reduce(vcat, (e.s.tiling[q].axes for q in extra_tiles); init = Int[])
                visit(e, (s.body,), (idx..., ntuple(_ -> :(Int32(1)), length(extra_tiles))...),
                    (skip_tiles..., extra_tiles...), vcat(skip_axes, extra_axes), _ -> false)
            end
        end
    end
    visit(c, roots, indices, along, axes, known)
end

# A recomputed fold at block indices `indices`, as a tile over the tiling. One
# that reads a tile the kernel holds along its reduced axis is unrolled, each
# step reading its piece of the tile, as `extract` takes pieces known when the
# kernel is generated. A fold it recomputes in turn that reads such a tile is
# computed once over all its steps' lanes and held, each step reading its
# piece: as a recurrence's step computes what it reads of its state whole,
# flash-linear-attention's `v_new` (computing it in each step's lanes instead
# runs four times as many products, each a quarter the size, 1.5× slower).
# A fold it recomputes that does not move along its reduced axis is computed
# once, before its steps (see `hoist_folds!`), as the estimate counts it.
Base.@nospecializeinfer function emit_fold!(k, st, c::Context, t::Recomputed, @nospecialize(indices); matrix = nothing)
    e = fold_context(c, t)
    n = length(c.s.tiling)
    p = n + 1
    f = c.g.values[t.value].fold
    A = fold_types(f, term_eltype(t.body, c.g)).accumulator
    T = c.g.values[t.value].eltype
    tp, E = e.s.tiling[p].tile, e.s.tiling[p].extent
    steps = cld(E, tp)
    held(s) = s isa Load && haskey(e.held, s.value)
    inner = steps == 1 ? Recomputed[] :
        [r for r in subterms((t.body,)) if r isa Recomputed && mentions(r, p) && any(held, subterms((r.body,); nested = true))]
    unrolled = steps > 1 && (!isempty(inner) || any(s -> held(s) && mentions(s, p), subterms((t.body,))))
    whole = isempty(inner) ? nothing : fold_context(c, t; lanes = nextpow(2, E), chosen = true)
    hoisted = Dict{Term, Any}(r => emit_fold!(k, st, whole, r, (indices..., Int32(1))) for r in inner)
    j = gensym(:j)
    runs = unrolled ? [(st, Int32(i)) for i in 1:steps] : [(steps == 1 ? st : Any[], steps == 1 ? :(Int32(1)) : j)]
    sums = sweep_sums(e, f, t.body, p)
    roots = unique(step_roots(e, f, t.body, sums))
    once = Dict{Term, Any}()
    hoist_folds!(k, st, e, roots, once, (indices..., Int32(1)), (p,))
    # Hoist block-level dynamic offsets that do not move along the inner fold's
    # axis `p` into `st` and `e.offsets` only (never mutating `c.offsets`).
    if steps > 1 && !unrolled
        hoist_offsets!(k, st, e, roots, (indices..., Int32(1)), (p,); known = s -> haskey(once, s))
    end
    shape = Base.setindex(spanned_shape(e, t.body), tp, p)
    direct = sums === nothing && steps == 1
    acc = sums !== nothing ? sum_accumulators!(st, e, f, t.body, sums, p, gensym(:acc)) : [gensym(:acc) for _ in fold_init(f, A)]
    sums !== nothing || direct || init_state!(st, acc, f, A, shape)
    for (loop, at) in runs
        pieces = Dict{Term, Any}(r => :($(ct.extract)($x, $(ntuple(q -> q == p ? Int(at) : 1, p)), $(spanned_shape(e, r))))
            for (r, x) in hoisted)
        names = emit_tiles!(k, loop, e, roots, merge!(pieces, once), indices..., at)
        valid = gensym(:valid)
        push!(loop, :($valid = $(lanes_inside(tp, E, lane_shape(p, p, tp), at))))
        if sums !== nothing
            sum_step!(k, loop, e, f, t.body, sums, acc, names, valid, (indices..., at), p)
        else
            x = as_accumulator(loop, names[t.body], A, term_eltype(t.body, c.g), shape)
            direct ? (acc = direct_state!(st, f, A, x, valid, p)) : accumulate_elements!(loop, f, A, acc, x, valid)
        end
    end
    steps == 1 || unrolled || push!(st, :(for $j in Int32(1):Int32($steps)
        $(first(only(runs))...)
    end))
    state = sums !== nothing ? sum_state(e, f, t.body, sums, acc, p) : direct ? acc : reduce_state!(st, f, A, acc, p)
    stat = observe!(st, f, A, T, state)
    result = gensym(:stat)
    push!(st, :($result = reshape($stat, $(shape[1:n]))))
    # A sum of one product over the plane of the fold's value is a matrix
    # already: its observation over the product's matrix is the value's.
    single_product = f isa SumFold && sums !== nothing && length(sums) == 1 && sums[1][2] !== nothing
    if matrix !== nothing && single_product
        i, j = sums[1][2][3], sums[1][2][4]
        if plane(c, t) == minmax(i, j)
            matrix[] = observe!(st, f, A, T, Any[by_tiling_order(only(acc), i, j)])
        end
    end
    result
end
