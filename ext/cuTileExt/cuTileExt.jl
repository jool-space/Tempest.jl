# cuTile: one generator for every group a sketch can schedule.
#
# A schedule collapses the group's domain into tile axes: each a group of the
# domain's axes, with an extent, a tile size, and whether it is reduced. Every
# load and store must be a strided view of its buffer over those groups (a
# formula affine in the group's variables, with coefficients that chain within
# each group), except a load whose formula reads an index from a value (a
# gather), which reads element by element. A schedule also picks how the
# reduced axis is swept (resident in one tile, streamed, or split across blocks
# with a merging launch), the grid (plain or swizzled), hints and the precision
# of products. The generator turns any schedule into kernels; a sketch
# contributes parameters, never code.
module cuTileExt

using Tempest
using CUDACore
import cuTile as ct
using BFloat16s: BFloat16
using Republic: @republic
using Tempest: CUDATarget
@republic republic=false inherit=:public using Tempest.Compiler.IR
@republic republic=false inherit=:public import Tempest.Compiler.Implement
using Tempest.Compiler: Plan, group_views

# cuTile's generator, `Tempest.cuTileGenerator`: one implementation for every
# group a sketch can schedule, which can be made once this extension loads.
Implement.loaded(::Type{cuTileGenerator}) = true

# A fold added atomically from a transposed sweep starts from zeros written
# before the sweep reads anything, so its value may not be an argument's
# storage that the sweep reads.
in_place(::cuTileGenerator, claim) = !claim.schedule.options.transposes

# Defaults measured on GB10 (48 SMs, 24 MiB L2) by the earlier cuTile schedules.
const RESIDENT_ROWS = 4096       # columns up to this many rows stay in one tile
const STREAMED_ROWS = 1024       # rows per step of a streamed column
const STREAMED_ROW_TILE = 128    # kept rows per tile of a streamed row reduction
const STREAMED_ROW_COLUMNS = 32  # columns per step of a streamed row reduction: 64 bytes of a half-precision row
const PACKED_ROWS = 128          # columns this short share a tile
const PACKED_ELEMENTS = 512      # values per packed tile
const MINIMUM_BLOCKS = 128
const SPLIT_KEPT_BLOCKS = (32, 64) # kept tiles below which a streamed axis splits
const SPLIT_TARGET_BLOCKS = 256
const FULL_TILE_ELEMENTS = 1024
const POINTWISE_ELEMENTS = 1024
# Blocks the driver takes along the grid's second and third axes; the first
# takes many more (Tile IR allows 2^24 along each).
const GRID_SIDE = 65535

"""
A tile axis: a group of the domain's axes, collapsed, tiled, and reduced (swept)
or kept. A kept axis's `chunk` is how many of its tiles one block covers, one
after another.
"""
struct TileAxis
    axes::Vector{Int}
    extent::Int
    tile::Int
    reduced::Bool
    chunk::Int
end

TileAxis(axes, extent, tile, reduced) = TileAxis(axes, extent, tile, reduced, 1)
with_chunk(ax::TileAxis, chunk) = TileAxis(ax.axes, ax.extent, ax.tile, ax.reduced, chunk)

"""
How a product's sweep is realized beyond its tiles: tileiras's worker warps
(`workers`, a hint, or nothing for tileiras's own choice); whether a fold
whose term reads the sweep's tiles transposed is computed in the sweep's
orientation and added into its value atomically (`transposes`, see
`transposing`); and the depth of each step of the products inside the folds
it recomputes (`inner`, or zero for the class's, `product_step`).
"""
struct ProductOptions
    workers::Union{Nothing, Int}
    transposes::Bool
    inner::Int
end

ProductOptions(workers, transposes) = ProductOptions(workers, transposes, 0)

const PLAIN = ProductOptions(nothing, false)

struct TileSchedule
    sketch::Symbol            # :pointwise, :resident, :streamed, :split, :full
    tiling::Vector{TileAxis}
    splits::Int               # blocks sharing one kept tile
    occupancy::Union{Nothing, Int}
    swizzle::Int              # grouping of the first two kept axes on the grid; 0 for a plain grid
    precision::Symbol         # of products: :full or :tf32
    options::ProductOptions
end

TileSchedule(sketch, tiling, splits, occupancy, swizzle, precision) =
    TileSchedule(sketch, tiling, splits, occupancy, swizzle, precision, PLAIN)

without_hints(s::TileSchedule) = TileSchedule(s.sketch, s.tiling, s.splits, nothing, s.swizzle, s.precision,
    ProductOptions(nothing, s.options.transposes, s.options.inner))

extent(s::TileSchedule) = Tuple(ax.extent for ax in s.tiling)
tiles(s::TileSchedule) = Tuple(ax.tile for ax in s.tiling)
groups(s::TileSchedule) = Tuple(ax.axes for ax in s.tiling)
swept(s::TileSchedule) = findall(ax -> ax.reduced, s.tiling)
function code(s::TileSchedule)
    r = swept(s)
    isempty(r) ? 0 : length(r) == length(s.tiling) ? 3 : sweep_axis(s)
end

"The swept tile axis a schedule tiles; any other it sweeps has tile one, an index per step."
function sweep_axis(s::TileSchedule)
    r = swept(s)
    r[something(findfirst(q -> s.tiling[q].tile > 1, r), 1)]
end

# The steps of a sweep: every tile of the swept axes, unless the schedule
# reduces every axis.
sweeps(s::TileSchedule) = (r = swept(s); length(r) == length(s.tiling) ? 1 :
    prod(q -> cld(s.tiling[q].extent, s.tiling[q].tile), r; init = 1))

"""
The block indices at step `t` of the sweep, an Int32 expression from one: the
swept axis the schedule tiles moves fastest, then each other swept axis.
"""
function step_indices(s::TileSchedule, @nospecialize(indices), t)
    ix = Any[indices...]
    p = sweep_axis(s)
    others = filter(!=(p), swept(s))
    isempty(others) && (ix[p] = t; return Tuple(ix))
    order = [p; others]
    counts = map(q -> cld(s.tiling[q].extent, s.tiling[q].tile), order)
    active = findall(>(1), counts)
    isempty(active) && (foreach(q -> (ix[q] = :(Int32(1))), order); return Tuple(ix))
    last_active = last(active)
    rest = :($t - Int32(1))
    for (j, (q, n)) in enumerate(zip(order, counts))
        if n == 1
            ix[q] = :(Int32(1))
        elseif j == last_active
            ix[q] = :($rest + Int32(1))
        else
            ix[q] = :(rem($rest, Int32($n)) + Int32(1))
            rest = :(div($rest, Int32($n)))
        end
    end
    Tuple(ix)
end

function Base.show(io::IO, s::TileSchedule)
    if s.sketch === :product
        m, k, n = s.tiling[1:3]
        print(io, "product ", m.extent, "×", n.extent, " summing ", k.extent)
        turns = [ax.extent for ax in s.tiling[4:end] if ax.reduced]
        isempty(turns) || print(io, " and ", join(turns, "×"), " in turn")
        batch = [ax.extent for ax in s.tiling[4:end] if !ax.reduced]
        isempty(batch) || print(io, ", batch ", join(batch, "×"))
        print(io, ", tile ", m.tile, "×", n.tile, "×", k.tile, ", ",
            s.precision === :tf32 ? "TF32" : s.precision === :tf32x3 ? "3×TF32" : "full precision")
        s.splits > 1 && print(io, ", summing split ", s.splits, " ways")
        s.options.workers === nothing || print(io, ", ", s.options.workers, " worker warps")
        s.options.transposes && print(io, ", transposed folds added")
        s.options.inner > 0 && print(io, ", inner products ", s.options.inner, " deep")
        s.occupancy === nothing || print(io, ", occupancy ", s.occupancy)
        return
    end
    print(io, s.sketch, " ", join(extent(s), "×"), ", tile ", join(tiles(s), "×"))
    code(s) in (1, 2) && print(io, s.sketch === :scan ? ", scanning axis " : ", reducing axis ", code(s))
    s.splits > 1 && print(io, ", split ", s.splits, " ways")
    for ax in s.tiling
        ax.chunk > 1 && print(io, ", ", ax.chunk, " tiles per block")
    end
    s.occupancy === nothing || print(io, ", occupancy ", s.occupancy)
end

# Which axes of the group's domain collapse into A and B, and which one the
# schedule sweeps: the group's primary axes (those of its first fold not by
# key), one run of axes wherever they lie, or none where its folds are by key.
# A row reduction's kept axes after the swept ones, C, are bound by the grid;
# nothing when the primary axes are not a run.
function collapse_axes(g::GroupView)
    r = length(g.domain)
    R = sort!(collect(g.primary_axes))
    if g.kind === :pointwise || isempty(R)
        return (1:min(r, 1), 2:r, 0, 1:0)
    elseif R == collect(1:r)
        return (1:min(r, 1), 2:r, 3, 1:0)
    elseif R == collect(1:length(R))
        return (1:length(R), (length(R) + 1):r, 1, 1:0)
    elseif R == collect(first(R):last(R))
        return (1:(first(R) - 1), R, 2, (last(R) + 1):r)
    end
    nothing
end

"""
One factor of a view along a tile axis: `extent` positions stepping by `stride`
buffer elements (zero where broadcast along this factor). For a whole-group
view (`!v.tile_local`), `extent` is the group's bound (clamped where the view
ends early; see `view_limits`), indexed across blocks (`blocks == 1`); for a
tile-at-a-time view (`v.tile_local`), `extent` is the factor's lane count
inside a tile, stepping directly across `blocks` tiles along its tile axis when
`blocks > 1` (buffer extent `extent * blocks`), or indexed at `1` while the
block's offset is carried by `v.dynamic` when `blocks == 1`.

Note: `blocks == 1` carries two meanings here (a whole-group bound when
`!v.tile_local`, or an unpromoted single-tile factor when `v.tile_local`); a
single unified `Factor` form that removes `tile_local` is left as a follow-up.
"""
struct Factor
    extent::Int
    stride::Int
    blocks::Int
end

Factor(extent::Int, stride::Int) = Factor(extent, stride, 1)

"""
A load or store: a value's buffer as a strided view over tile axes, each tile
axis a chain of `Factor`s (innermost first) with strides, plus an optional
offset computed per block (`dynamic`, below `reach`, aligned to `align`). A
whole-group view (`!tile_local`) has one factor per tile axis, where a group
the grid binds may run backward through the buffer (`reversed`, their number,
zero for a group read forward). A tile-at-a-time view (`tile_local`) has
tile-local factors with `dynamic` over the groups' block numbers counted from
zero.
"""
struct View
    value::Int
    offset::Int
    axes::Tuple{Vararg{Tuple{Vararg{Factor}}}}
    spans::Tuple{Vararg{Bool}} # whether the view extends along each tile axis
    dynamic::Union{Nothing, Affine}
    reach::Int
    align::Int
    reversed::Tuple{Vararg{Int}}
    tile_local::Bool
end

function View(value::Int, offset::Int, @nospecialize(axes), @nospecialize(dynamic), reach::Int, @nospecialize(reversed); tile_local::Bool = false)
    spans = map(ax -> any(f -> f.stride != 0, ax), axes)
    align = dynamic === nothing ? 1 : offset_align(dynamic)
    View(value, offset, axes, spans, dynamic, reach, align, reversed, tile_local)
end

# Whether `v` loads a tile at a time (factors indexed at 1, block offset in `dynamic`).
is_local(v::View) = v.tile_local

"""
    view_limits(g, v, index, groups) -> limits or nothing

Where value `v`, read or kept at `index`, would be addressed past its own
extent along an axis, as a fold over fewer positions than its group's domain
is at the domain's others (see `own_domain`): the positions it has along each
group, zero where it has all of them. Each such axis is a group of its own,
read at its position plus a constant, so that the view ends at the value's
extent: a load reads padding past it, and a store drops what lies there.
Nothing when an axis read past the extent is not so.
"""
Base.@nospecializeinfer function view_limits(g::GroupView, v, @nospecialize(index), @nospecialize(groups))
    limits = zeros(Int, length(groups))
    val = g.values[v]
    (val.scalar || isempty(val.dims)) && return limits
    domain = Domain(g.domain)
    for (p, x) in enumerate(index)
        lo, hi = affine_range(x, domain)
        0 <= lo && hi < val.dims[p] && continue
        length(x.terms) == 1 && x.terms[1].first isa Var && x.terms[1].second == 1 && 0 <= x.constant < val.dims[p] ||
            return nothing
        k = x.terms[1].first.n
        i = findfirst(grp -> k in grp, groups)
        i !== nothing && collect(groups[i]) == [k] || return nothing
        n = val.dims[p] - x.constant
        limits[i] = limits[i] == 0 ? n : min(limits[i], n)
    end
    limits
end

# The view of value `v` read at `index` over the groups of axes; nothing when the
# address does not chain within a group, depends on an axis outside the
# groups, or is not affine. The groups numbered in `scalar` are bound by the
# grid, one index per block: the address may depend on them through any
# formula, an index read at them among them, which becomes the view's offset
# per block, as does the part of the address over such a group that does not
# chain. So a block of slots bucketed by expert reads its expert's weights as
# a strided tile a matrix product takes, where a gather read them lane by lane.
Base.@nospecializeinfer function view_of(g::GroupView, v, @nospecialize(index), @nospecialize(groups...); scalar = ())
    domain = Domain(g.domain)
    limits = view_limits(g, v, index, groups)
    limits === nothing && return nothing
    e = address(g.values[v], index, domain)
    rest = [t for t in e.terms if !(t.first isa Var)]
    e = Affine(e.constant, Tuple(t for t in e.terms if t.first isa Var))
    reversed = zeros(Int, length(groups))
    for i in scalar
        s = group_stride(e, groups[i], g.domain)
        s !== nothing && s >= 0 && continue
        if s !== nothing
            # Counted from the end, forward: a reversed axis, a recurrence's
            # derivative stepping back through the steps.
            n = prod(k -> g.domain[k], groups[i]; init = 1)
            e = Affine(e.constant + s * (n - 1), Tuple(t.first.n in groups[i] ? t.first => -t.second : t for t in e.terms))
            reversed[i] = n
            continue
        end
        append!(rest, [t for t in e.terms if t.first.n in groups[i]])
        e = Affine(e.constant, Tuple(t for t in e.terms if !(t.first.n in groups[i])))
    end
    dynamic = nothing
    reach = 0
    if !isempty(rest)
        dynamic = Affine(0, Tuple(rest))
        bound = reduce(vcat, (groups[i] for i in scalar); init = Int[])
        all(a -> read_per_block(g, a), indirect_atoms(dynamic)) || return nothing
        all(k -> k in bound || g.domain[k] == 1 || !mentions(dynamic, k), eachindex(g.domain)) || return nothing
        lo, hi = affine_range(dynamic, domain)
        # A formula that falls below zero, a position counted back from the
        # end as a reversed axis's, takes the address's constant with it, as
        # does a formula past a constant below zero, a one-based index's.
        if (lo < 0 || e.constant < 0) && lo + e.constant >= 0
            lo, hi = lo + e.constant, hi + e.constant
            dynamic = Affine(e.constant, dynamic.terms)
            e = Affine(0, e.terms)
        end
        lo >= 0 && hi < typemax(Int32) || return nothing
        reach = hi + 1
    end
    for k in 1:length(g.domain)
        g.domain[k] > 1 && coefficient(e, k) != 0 && !any(grp -> k in grp, groups) && return nothing
    end
    strides = map(grp -> group_stride(e, grp, g.domain), groups)
    any(s -> s === nothing || s < 0, strides) && return nothing
    e.constant >= 0 || return nothing
    # A group the view ends early along is read forward, at a stride.
    all(i -> limits[i] == 0 || reversed[i] == 0 && strides[i] > 0, eachindex(limits)) || return nothing
    axes = ntuple(length(groups)) do i
        n = prod(k -> g.domain[k], groups[i]; init = 1)
        bound = limits[i] == 0 ? n : min(n, limits[i])
        (Factor(bound, strides[i]),)
    end
    View(v, e.constant, axes, dynamic, reach, Tuple(reversed))
end

# The step an offset per block moves in: every offset is a multiple of it,
# which the view states as its last axis's stride, so that the compiler knows
# each tile's alignment. Inkling's experts bucketed in blocks at 16 tokens,
# each block's expert a 2304×2304 BFloat16 matrix, took 11.1 ms for their
# gate and up products with the offset at a stride of one element, and 4.4
# at its alignment.
offset_align(e::Affine) = max(1, gcd(e.constant, map(t -> t.second, e.terms)...))

# An index a block reads once from its buffer, at a formula of the axes the
# grid binds (see `block_scalar`), into an Int32 offset.
read_per_block(g::GroupView, a::Indirect) =
    g.values[a.value].stored && g.values[a.value].eltype <: Integer && storage_length(g.values[a.value]) < typemax(Int32) &&
    typemin(Int32) <= a.lo && a.hi <= typemax(Int32) && all(b -> read_per_block(g, b), indirect_atoms(a.index))

# Walk a `Div`/`Mod` atom mentioning raw lane variables `(G + 1):(2G)`
# bottom-up, collecting cumulative interior breakpoints `1 < r < tiling[i].tile`
# into `breaks[i]`. Returns `(i, radix)` where `i` is the unique tile axis
# whose lane variable appears in `atom` and `radix` is the step in lanes of
# axis `i` at which `atom` advances, or `nothing` if the atom mixes lane axes,
# uses an unsupported operation, or does not divide `tiling[i].tile`.
function lane_breakpoints!(breaks, atom, G, tiling)
    lane_vars = (G + 1):(2G)
    if atom isa Var
        atom.n in lane_vars || return nothing
        return (atom.n - G, 1)
    elseif atom isa Union{Div, Mod}
        found = nothing
        for (sub, k) in atom.e.terms
            any(j -> mentions(sub, j), lane_vars) || continue
            found === nothing || return nothing
            got = lane_breakpoints!(breaks, sub, G, tiling)
            got === nothing && return nothing
            found = (got[1], got[2], k)
        end
        found === nothing && return nothing
        i, r0, k = found
        step = atom.d ÷ gcd(abs(k), atom.d)
        r = r0 * step
        t = tiling[i].tile
        r <= t && t % r == 0 || return nothing
        1 < r < t && push!(breaks[i], r)
        return (i, atom isa Div ? r : r0)
    end
    nothing
end

# The view of value `v` read at `index` a tile at a time, as a `View` whose
# factors have `bound == 0`; nothing when some group's tiles do not cover it
# exactly, as a lane past its extent would read outside the buffer, or the
# address is no chain of strided factors per lane plus an offset per block.
#
# Single-pass divisor-chain rule (no fixpoint):
# 1. Substitute `position_i = Var(i) * T_i + Var(G + i)` once into the address.
# 2. Walk every `Div`/`Mod` atom mentioning a lane variable bottom-up once to
#    collect cumulative breakpoints `1 < r_1 < ... < r_k < T_i` per tile axis.
# 3. Verify the divisibility chain `r_1 | r_2 | ... | r_k | T_i` so factor
#    extents are consecutive ratios `(r_1, r_2 ÷ r_1, ..., T_i ÷ r_k)`.
# 4. Substitute `Var(G + i) = Σ r_{q-1} l_{i,q}` once via `IR.substitute` and
#    verify no `Div`/`Mod` remains on any lane variable.
function local_view(g::GroupView, v, index, tiling)
    # Nor one that would read past the value's extent (see `view_limits`).
    limits = view_limits(g, v, index, [ax.axes for ax in tiling])
    limits !== nothing && all(==(0), limits) || return nothing
    e0 = address(g.values[v], index, Domain(g.domain))
    all(a -> read_per_block(g, a), indirect_atoms(e0)) || return nothing
    all(k -> g.domain[k] == 1 || !mentions(e0, k) || any(ax -> k in ax.axes, tiling), eachindex(g.domain)) || return nothing
    all(ax -> ax.extent % ax.tile == 0 || !any(k -> mentions(e0, k), ax.axes), tiling) || return nothing

    G = length(tiling)
    block_extents = Int[cld(ax.extent, ax.tile) for ax in tiling]
    d0 = Domain(Tuple([block_extents; Int[ax.tile for ax in tiling]]))
    positions = map(enumerate(tiling)) do (i, ax)
        Affine(0, (Var(i) => ax.tile, Var(G + i) => 1))
    end
    at = map(eachindex(g.domain)) do k
        i = findfirst(ax -> k in ax.axes, tiling)
        i === nothing && return Affine(0, ())
        ax = tiling[i]
        q = findfirst(==(k), ax.axes)
        below = prod(j -> g.domain[j], ax.axes[1:(q - 1)]; init = 1)
        y = IR.fdiv(positions[i], below, d0)
        q < length(ax.axes) ? IR.fmod(y, g.domain[k], d0) : y
    end
    e = IR.substitute(e0, Tuple(at), d0)

    lane_vars0 = (G + 1):(2G)
    breaks = [Int[] for _ in 1:G]
    for (atom, _) in e.terms
        atom isa Var && atom.n in lane_vars0 && continue
        any(j -> mentions(atom, j), lane_vars0) || continue
        atom isa Union{Div, Mod} || return nothing
        lane_breakpoints!(breaks, atom, G, tiling) === nothing && return nothing
    end

    parts = Vector{Vector{Int}}(undef, G)
    for i in 1:G
        rs = sort!(unique!(breaks[i]))
        prev = 1
        for r in rs
            r % prev == 0 || return nothing
            prev = r
        end
        tiling[i].tile % prev == 0 || return nothing
        bounds = [1; rs; tiling[i].tile]
        parts[i] = [bounds[q + 1] ÷ bounds[q] for q in 1:(length(bounds) - 1)]
    end

    if any(p -> length(p) > 1, parts)
        extents = copy(block_extents)
        lane_specs = Tuple{Int, Int}[]
        sub = Affine[var(i) for i in 1:G]
        for i in 1:G
            terms = Pair{Any, Int}[]
            scale = 1
            for p in parts[i]
                push!(extents, p)
                push!(lane_specs, (i, p))
                push!(terms, Var(length(extents)) => scale)
                scale *= p
            end
            push!(sub, Affine(0, Tuple(terms)))
        end
        d = Domain(Tuple(extents))
        e = IR.substitute(e, Tuple(sub), d)
    else
        d = d0
        lane_specs = [(i, tiling[i].tile) for i in 1:G]
    end

    lane_vars = (G + 1):(G + length(lane_specs))
    strides = zeros(Int, length(lane_specs))
    rest = Pair{Any, Int}[]
    for (atom, c) in e.terms
        if atom isa Var && atom.n in lane_vars
            strides[atom.n - G] += c
        elseif any(j -> mentions(atom, j), lane_vars)
            return nothing
        else
            push!(rest, atom => c)
        end
    end
    any(<(0), strides) && return nothing
    # When a tile spans whole blocks along axis `i` (block step `Var(i) => p * s`
    # matches a unique nonzero-stride factor `(p, s)` on axis `i`), promote that
    # factor to step across blocks directly instead of through `v.dynamic`.
    blocks = ones(Int, length(lane_specs))
    kept = Pair{Any, Int}[]
    for (atom, c) in rest
        if atom isa Var && 1 <= atom.n <= G && block_extents[atom.n] > 1 && c > 0
            matches = [idx for (idx, (grp, p)) in enumerate(lane_specs)
                       if grp == atom.n && strides[idx] > 0 && p * strides[idx] == c]
            if length(matches) == 1 && blocks[only(matches)] == 1
                blocks[only(matches)] = block_extents[atom.n]
                continue
            end
        end
        push!(kept, atom => c)
    end
    if isempty(kept) && e.constant >= 0
        offset, dynamic, reach = e.constant, nothing, 0
    else
        dynamic = Affine(e.constant, Tuple(kept))
        lo, hi = affine_range(dynamic, d)
        lo >= 0 && hi < typemax(Int32) || return nothing
        offset, reach = 0, hi + 1
    end
    axes = ntuple(G) do i
        Tuple(Factor(p, strides[idx], blocks[idx]) for (idx, (grp, p)) in enumerate(lane_specs) if grp == i)
    end
    View(v, offset, axes, dynamic, reach, ntuple(_ -> 0, G); tile_local = true)
end

const TILE_TYPES = Union{Float32, Float16, BFloat16, Bool, Int32, Int64}

# A floating-point type narrower than cuTile's compute types (e.g. Float8_* or
# Float4_*): loadable from memory (byte-wide directly, sub-byte through a
# UInt8 tile reinterpreted when its value is packed at `ct.bitwidth(T)` bits
# and `8 % bits == 0`) and converted to a compute type where the target lowers
# the cast.
narrow_float(T) = T <: AbstractFloat && !(T <: TILE_TYPES) && sizeof(T) == 1
value_packed(v::ValueView) = v.bits < 8 * sizeof(v.eltype)
value_elem_bytes(v::ValueView) = v.bits / 8
function tile_loadable_value(v::ValueView)
    if v.eltype <: TILE_TYPES
        return !value_packed(v)
    elseif narrow_float(v.eltype)
        b = ct.bitwidth(v.eltype)
        return v.bits == b && (b == 8 || (b < 8 && 8 % b == 0))
    end
    false
end

# Tile types, and tuples of them: a fold's element of several components.
tile_type(T) = T <: TILE_TYPES || T <: Tuple && all(tile_type, fieldtypes(T))

# Positions computed from a formula without gathers.
positional(t::Ix) = isempty(indirect_values(t.expr)) && term_eltype(t, nothing) <: TILE_TYPES

# A fold by key the generator realizes: a sum of 32-bit floats or integers
# (atomic add), a maximum of 32- or 64-bit integers (atomic max), or a write
# (scatter); its positions Int32 lanes, and the contents it starts from a
# constant or a value it copies, laid out as its own.
function keyed_expressible(g::GroupView, r)
    val = g.values[r]
    val.fold isa SumFold && val.eltype in (Float32, Int32) ||
        val.fold isa MaxFold && val.eltype in (Int32, Int64) ||
        val.fold isa Overwrite || return false
    storage_length(val) < typemax(Int32) || return false
    t = val.into
    t === nothing || t isa Lit || t isa Load && copied(g, r, t)
end

function copied(g::GroupView, r, t::Load)
    val, from = g.values[r], g.values[t.value]
    d = Domain(val.dims)
    storage_length(from) == storage_length(val) && from.eltype === val.eltype &&
        address(from, t.index, d) == address(val, ntuple(k -> Affine(0, (Var(k) => 1,)), length(val.dims)), d)
end

# Whether the generator can express a group: tile-typed values, supported
# folds, scalar functions it lowers, and positions without gathers; its loads
# are checked with a schedule.
function expressible(g::GroupView)
    collapse_axes(g) === nothing && return false
    applies = Apply[]
    for m in members(g)
        val = g.values[m]
        val.eltype <: TILE_TYPES || return false
        m in g.reductions && !tile_fold(val.fold, term_eltype(g.terms[m], g)) && return false
        val.keyed && !keyed_expressible(g, m) && return false
        for t in subterms(member_terms(g, m))
            t isa Ix && !positional(t) && return false
            t isa Apply && !tile_type(t.eltype) && return false
            t isa Lit && t.value isa Float64 && return false
            t isa Load && !tile_loadable_value(g.values[t.value]) && return false
            t isa Apply && push!(applies, t)
        end
    end
    all_lowered(applies, g)
end

function resident_tile(rows, columns)
    r = nextpow(2, rows)
    r > PACKED_ROWS && return (r, 1)
    packed = max(1, PACKED_ELEMENTS ÷ r)
    spread = max(1, prevpow(2, max(1, columns ÷ MINIMUM_BLOCKS)))
    (r, min(packed, spread))
end

function streamed_row_tile(rows)
    fitting = prevpow(2, max(1, rows ÷ SPLIT_KEPT_BLOCKS[2]))
    min(STREAMED_ROW_TILE, nextpow(2, rows), max(32, fitting))
end

function split_count(extent, tile_extent, kept)
    reduced = cld(extent, tile_extent)
    reduced >= 4 || return 1
    min(prevpow(2, reduced), nextpow(2, cld(SPLIT_TARGET_BLOCKS, kept)))
end

"""
The default schedule of a group whose domain collapses into A and B, with the
kept axes C bound by the grid: the tiles of the collapsed domain, A's within
its own extent.
"""
function default_schedule(g::GroupView, A, B, C, reduced)
    n(axes) = prod(k -> g.domain[k], axes; init = 1)
    a_axes, a_others = reduced == 1 ? first(swept_modes(g, A)) : (collect(A), Vector{Int}[])
    b_axes, b_others = reduced == 2 ? first(swept_modes(g, B)) : (collect(B), Vector{Int}[])
    swept_others = reduced == 1 ? a_others : b_others
    outer = prod(n, swept_others; init = 1)
    t = default_tiles((n(a_axes) * n(C), n(b_axes)), reduced; outer)
    tiling = [TileAxis(a_axes, n(a_axes), min(t.tile[1], nextpow(2, n(a_axes))), reduced in (1, 3)),
        TileAxis(b_axes, n(b_axes), t.tile[2], reduced in (2, 3))]
    isempty(C) || push!(tiling, TileAxis(collect(C), n(C), 1, false))
    for ax in swept_others
        push!(tiling, TileAxis(ax, n(ax), 1, true))
    end
    TileSchedule(t.sketch, tiling, t.splits, t.occupancy, 0, :full)
end

# The addresses of the group's views: every load (except gathers unless asked),
# also in the folds it recomputes, and every value it stores. Built on
# `scoped_loads` so the subterm walk is written once.
function view_addresses(g::GroupView; include_gathers::Bool = false)
    found = Affine[address(g.values[sl.load.value], sl.load.index, sl.domain)
        for sl in scoped_loads([t for m in members(g) for t in member_terms(g, m)], g.domain)
        if include_gathers || !gathers(sl.load)]
    for m in members(g)
        g.values[m].stored && !g.values[m].keyed && push!(found, address(g.values[m], g.placement[m], Domain(g.domain)))
    end
    found
end

"""
A schedule whose kept tile axes are cut where a view does not chain from one
axis to the next, or a fold over other axes than the swept ones begins or
ends. Each kept tile axis keeps its tile on its longest piece, among those
every view reads affinely; the other pieces are bound by the grid, one index
per block, where a view's formula is an offset per block. Then a fold over
part of a collapsed axis, or a value broadcast along part of it, is
generated.
"""
function refined(c)
    g, s = c.g, c.s
    addresses = view_addresses(g)
    folds = [g.values[r].reduced for r in partial_folds(c)]
    tiling = TileAxis[]
    for ax in s.tiling
        ax.reduced && (push!(tiling, ax); continue)
        found, main = pieces(ax.axes, addresses, g.domain, folds)
        for (i, piece) in enumerate(found)
            n = prod(k -> g.domain[k], piece; init = 1)
            push!(tiling, TileAxis(piece, n, i == main ? min(ax.tile, nextpow(2, n)) : 1, false))
        end
    end
    TileSchedule(s.sketch, tiling, s.splits, s.occupancy, s.swizzle, s.precision)
end

"""
    pieces(axes, addresses, domain, folds = ()) -> (pieces, main)

A run of axes cut where an address does not chain from one axis to the next,
or the axes of a fold in `folds` begin or end; and the longest piece every
address reads affinely, or zero when none does.
"""
function pieces(axes, addresses, domain, folds = ())
    affine(k) = all(e -> coefficient(e, k) !== nothing, addresses)
    chains(k, l) = affine(k) && affine(l) &&
        all(e -> coefficient(e, l) == coefficient(e, k) * domain[k], addresses)
    joined(k, l) = chains(k, l) && all(S -> (k in S) == (l in S), folds)
    found = Vector{Int}[]
    for k in axes
        !isempty(found) && joined(last(last(found)), k) ? push!(last(found), k) : push!(found, [k])
    end
    n(piece) = prod(k -> domain[k], piece; init = 1)
    eligible = [i for (i, piece) in enumerate(found) if all(affine, piece)]
    (found, isempty(eligible) ? 0 : eligible[argmax(map(i -> n(found[i]), eligible))])
end

# Split a run of swept axes where a gathered load is affine along some axes and
# gathered along others (such as a paged KV cache's `(slot, page)` axes): the
# longest affine piece is tiled, and the rest are swept at tile one so `view_of`
# emits block-offset strided tile loads instead of lane-by-lane gathers.
# Gathered loads non-affine along every axis of `axes` (such as a clamped
# relative-distance lookup) cannot benefit from splitting `axes` and are ignored.
function split_gathered_axes(g::GroupView, axes)
    length(axes) > 1 || return nothing
    addrs = filter(e -> any(k -> coefficient(e, k) !== nothing, axes), view_addresses(g; include_gathers = true))
    found, main = pieces(axes, addrs, g.domain)
    main > 0 && length(found) > 1 && any(k -> any(e -> coefficient(e, k) === nothing, addrs), axes) || return nothing
    (found[main], found[1:end .!= main])
end

# Candidate `(tiled, outer)` splits for a run of swept axes. A gathered split
# comes first because leaving the gathered axis collapsed still passes
# `loadable` via lane-by-lane gathers, whereas sweeping the gathered piece at
# tile one emits block-offset strided tile loads (`View.dynamic`). Non-gathered
# `pieces` come after keeping `axes` whole, as a fallback when collapsed axes
# do not chain as one view.
function swept_modes(g::GroupView, axes)
    all_axes = collect(axes)
    split = split_gathered_axes(g, all_axes)
    split !== nothing && return [split, (all_axes, Vector{Int}[])]
    found, main = pieces(all_axes, view_addresses(g), g.domain)
    main > 0 && length(found) > 1 && return [(all_axes, Vector{Int}[]), (found[main], found[1:end .!= main])]
    [(all_axes, Vector{Int}[])]
end

# Whether the generator can load every load of the group under a schedule,
# and the indices the keys of its folds by key read; each fold over other
# axes than the swept ones reduces whole tile axes; and what the kernel
# stores it can store (`storable`). The loads of a fold the group recomputes
# are over the tiling it extends (`recomputing_fits`). And a sweep's step
# holds what it loads (see `step_loads`).
fits(c) = held_bytes(c) <= HELD_BYTES && (recomputing(c.g) ? recomputing_fits(c) :
    all(l -> loadable(c, l), (l for m in members(c.g) for t in member_terms(c.g, m) for l in loads(t))) &&
    all(a -> loadable(c, Load(a.value, a.index); index = true), key_atoms(c.g)) &&
    all(r -> fold_tiles(c, r) !== nothing, partial_folds(c)) && storable(c))

# Of a schedule and its refinement (see `refined`), the one the generator
# takes, as a context: the schedule where it fits, but its refinement where
# that fits and views what the schedule reads backward element by element,
# along a piece the refinement's grid binds and counts from the end; nothing
# when neither fits.
function preferred(c, fits = fits)
    fitting = fits(c)
    by_element = fitting && reads_backward_by_element(c)
    fitting && !by_element && return c
    r = Context(c.g, refined(c))
    fits(r) && !(by_element && reads_backward_by_element(r)) ? r : by_element ? c : nothing
end

# The values a kernel of the group stores through a view (see
# `store_values!`): its outputs and the folds it keeps, but no fold by key,
# which is stored at its keys; of a recurrence, the outputs something else
# reads, its folds, the sums riding its steps, being a stepped run's to
# store (see `Tempest.Compiler.build_stepped`).
function written(g::GroupView)
    g.kind === :recurrence && return [m for m in g.outputs if g.values[m].stored]
    [m for m in members(g) if m in g.outputs || g.values[m].stored && !g.values[m].keyed]
end

# Whether a kernel under the schedule can store what it writes, each such
# value a view of whole groups (see `view_of`): what every claim is asked,
# whichever kind of kernel it is of. A fold kept for a backward that spans
# fewer axes than the kept axes collapsed into one group, as the maximum and
# the sum an online softmax leaves beside its weighted sum, has no view
# there, and has one where the group is cut (`refined`).
storable(c) = all(m -> output_view(c, m) !== nothing, written(c.g))

"""
What a block of a sweep holds of what a step loads: each load of the
group's terms (not of the folds it recomputes, which sweep tiles of their
own) with the bytes it reads in one run, contiguous (see `run_bytes`, and
`gathered_run_bytes` for a load that gathers), and its tile's bytes; none
for a schedule that does not sweep in steps.
"""
function step_loads(c)
    found = Tuple{Load, Pair{Float64, Float64}}[]
    c.s.sketch in (:streamed, :split) || return found
    for t in subterms(group_terms(c.g))
        t isa Load && mentions_within(t, length(c.g.domain)) || continue
        v = load_view(c, t.value, t.index)
        if v === nothing && gathers(t)
            lanes = prod(spanned_shape(c, t); init = 1)
            push!(found, (t, gathered_run_bytes(c, t) => Float64(lanes * value_elem_bytes(c.g.values[t.value]))))
            continue
        end
        lanes = v === nothing ? 0 :
            prod(i -> prod(f -> f.stride != 0 ? factor_lanes(v, c, i, f) : 1, v.axes[i]; init = 1), eachindex(v.axes); init = 1)
        push!(found, (t, run_bytes(c, t, v) => Float64(lanes * value_elem_bytes(c.g.values[t.value]))))
    end
    found
end

# The bytes a block holds of a step's loads (see `step_loads`).
held_bytes(c) = sum(((_, p),) -> last(p), step_loads(c); init = 0.0)

# The lanes of factor `f` of tile axis `i` inside a tile.
factor_lanes(v::View, c, i, f::Factor) = is_local(v) ? f.extent : min(c.s.tiling[i].tile, f.extent)

# The bytes a load of view `v` reads at a time, contiguous: along the factor
# it steps one element at a time, its lanes, and where they cover that factor
# whole (a tile-local factor, or a whole-group factor whose tile covers its
# bound), on along the factor whose stride the run so far is. A step of 32
# columns of a half-precision matrix stored along its sum reads each of its
# rows in runs of 64 bytes. Unbounded where the view does not span the value's
# elements side by side, bound by the grid, a position per block, whose
# neighbours the blocks beside it read, and where there is no view.
function run_bytes(c, t::Load, v)
    v isa View || return Inf
    any(ax -> any(f -> f.stride == 1, ax), v.axes) || return Inf
    run, grown = 1, true
    while grown
        grown = false
        for (i, ax) in enumerate(v.axes)
            matched = false
            for f in ax
                f.stride == run || continue
                n = factor_lanes(v, c, i, f)
                run *= n
                grown = n > 1 && (is_local(v) && f.blocks == 1 || n == f.extent)
                matched = true
                break
            end
            matched && break
        end
    end
    Float64(run * value_elem_bytes(c.g.values[t.value]))
end

# The bytes a load that gathers reads at a time, contiguous: lane by lane,
# along the tile axis whose innermost axis its address steps one element at
# a time, the index it reads held there, as a gathered expert's weights are
# along their sum; one element where none does. A gathered sweep's steps
# were priced as reading nothing, and Inkling's expert products, a step of
# 128 rows by 32 of the sum, 64 bytes of each row, estimated best of their
# tiles and took 1.28 times as long as 16 rows by 256.
function gathered_run_bytes(c, t::Load)
    e = address(c.g.values[t.value], t.index, Domain(c.g.domain))
    unit = findfirst(ax -> coefficient(e, first(ax.axes)) == 1, c.s.tiling)
    lanes = unit === nothing ? 1 : min(c.s.tiling[unit].tile, c.g.domain[first(c.s.tiling[unit].axes)])
    Float64(lanes * value_elem_bytes(c.g.values[t.value]))
end

# Pre-build filter for what a block holds of a streamed sweep's step loads:
# half of a default 4-warp CTA's register file (~128 KB), leaving room for the
# sweep's accumulators. Past this, tileiras spills; built kernels are also
# checked directly via `local_bytes` in `launch_kernels`.
const HELD_BYTES = 65536

key_atoms(g::GroupView) = [a for r in g.reductions if g.values[r].keyed for e in g.placement[r] for a in indirect_atoms(e)]

function default_tiles(extent, reduced; outer::Int = 1)
    a, b = extent
    if reduced == 0
        ta = min(nextpow(2, a), POINTWISE_ELEMENTS)
        tb = max(1, min(nextpow(2, b), POINTWISE_ELEMENTS ÷ ta))
        return (sketch = :pointwise, tile = (ta, tb), splits = 1, occupancy = nothing)
    elseif reduced == 3
        ta = min(FULL_TILE_ELEMENTS, nextpow(2, a))
        tb = min(max(1, FULL_TILE_ELEMENTS ÷ ta), nextpow(2, b))
        return (sketch = :full, tile = (ta, tb), splits = 1, occupancy = 8)
    elseif reduced == 1
        if a <= RESIDENT_ROWS && outer == 1
            tile = resident_tile(a, b)
            values = prod(tile)
            occupancy = values <= PACKED_ELEMENTS ? 8 : values < RESIDENT_ROWS ? 4 : nothing
            return (sketch = :resident, tile, splits = 1, occupancy)
        end
        tile = (min(STREAMED_ROWS, nextpow(2, a)), 1)
        kept = b
        if kept < SPLIT_KEPT_BLOCKS[1]
            steps = cld(a, tile[1]) * outer
            splits = split_count(steps, 1, kept)
            while kept * splits < MINIMUM_BLOCKS && tile[1] > 256
                tile = (tile[1] ÷ 2, 1)
                steps = cld(a, tile[1]) * outer
                splits = split_count(steps, 1, kept)
            end
            splits > 1 && return (sketch = :split, tile, splits, occupancy = 8)
        end
        return (sketch = :streamed, tile, splits = 1, occupancy = nothing)
    else
        tile = (streamed_row_tile(a), min(STREAMED_ROW_COLUMNS, nextpow(2, b)))
        kept = cld(a, tile[1])
        if kept < SPLIT_KEPT_BLOCKS[2]
            tile = (min(32, nextpow(2, a)), min(32, nextpow(2, b)))
            kept = cld(a, tile[1])
            splits = split_count(cld(b, tile[2]) * outer, 1, kept)
            splits > 1 && return (sketch = :split, tile, splits, occupancy = 8)
            tile = (streamed_row_tile(a), min(STREAMED_ROW_COLUMNS, nextpow(2, b)))
        end
        return (sketch = cld(b, tile[2]) * outer == 1 ? :resident : :streamed, tile, splits = 1, occupancy = nothing)
    end
end

struct Claim
    schedule::TileSchedule
end

# Blocks aim for this many when a fold over other than the swept axis keeps the
# swept axis: each block covers several kept tiles, so its partial states stay
# small.
const PARTIAL_BLOCKS = 256

recomputes_folds(::cuTileGenerator, target) = target isa CUDATarget

# A scan's group sweeps its scanned axes as one tile axis, the scans' linear
# order, a block per tile of the kept axes (see `scan_kernel`). Its tiles
# group the elements and pad with the identity, which needs associativity
# and an identity: the builtin folds have them and a `GenericFold` claims
# them. An `InSequence` fold, Base's `accumulate` by a function of the
# user's, claims neither, and stays on the floor, a thread per line; so does
# an exclusive scan, which only derivatives make, until a tile's prefixes
# can shift by a lane. A long scanned axis with few kept tiles has few
# blocks: it could split as the `:split` sketch does, a launch folding each
# chunk to its total, a scan of the totals giving each chunk its carry, and
# a launch scanning the chunks again from it, where Futhark and CUB scan in
# one pass by a look-back between blocks, which needs flags cuTile does not
# have.
const SCAN_ELEMENTS = 1024
const SCAN_KEPT_TILE = 64

function scan_claims(g::GroupView)
    R = sort!(collect(g.primary_axes))
    # A scan along an axis of one element, which the index level narrows
    # away, folds along none: no axis to sweep, and the floor's line of one
    # element is all it does.
    isempty(R) && return Claim[]
    R == collect(first(R):last(R)) || return Claim[]
    for r in g.reductions
        v = g.values[r]
        v.keyed && return Claim[]
        v.fold isa InSequence && return Claim[]
        v.scan === nothing && v.reduced != g.primary_axes && return Claim[]
        v.scan !== nothing && v.scan.exclusive && return Claim[]
    end
    all(m -> g.values[m].dims == g.domain, g.outputs) || return Claim[]
    expressible(g) && !recomputing(g) || return Claim[]
    n(axes) = prod(k -> g.domain[k], axes; init = 1)
    maximum(n, (R, 1:(first(R) - 1), (last(R) + 1):length(g.domain))) < typemax(Int32) ÷ 2 || return Claim[]
    c = preferred(Context(g, scan_schedule(g, R)))
    c === nothing ? Claim[] : [Claim(c.s)]
end

# The scanned axes one tile axis, swept; the axes before them, which vary
# fastest in memory, a kept tile axis, and those after them bound by the grid,
# or the axes after them kept when none come before. The kept tile is small
# enough to give the grid blocks, and the swept tile fills the rest of a
# tile's elements.
function scan_schedule(g::GroupView, R)
    n(axes) = prod(k -> g.domain[k], axes; init = 1)
    before, after = collect(1:(first(R) - 1)), collect((last(R) + 1):length(g.domain))
    kept = isempty(before) ? after : before
    tk = min(nextpow(2, n(kept)), prevpow(2, max(1, n(kept) ÷ MINIMUM_BLOCKS)), SCAN_KEPT_TILE)
    swept = TileAxis(R, n(R), min(nextpow(2, n(R)), SCAN_ELEMENTS ÷ tk), true)
    tiling = isempty(before) ? [swept, TileAxis(after, n(after), tk, false)] :
        [TileAxis(before, n(before), tk, false), swept]
    isempty(before) || isempty(after) || push!(tiling, TileAxis(after, n(after), 1, false))
    TileSchedule(:scan, tiling, 1, nothing, 0, :full)
end

# A fold whose term recomputes a product, as the log-sum-exp over keys of the
# scores a training step's backward recomputes, does a product's work at each
# step of its sweep: its kept tile takes a product's columns and its steps a
# product's depth, so the fold it recomputes is a product of tiles (see
# `fold_context`). The generator claims it under each such tile, and the cover
# measures them.
const RECOMPUTING_TILES = ((32, 64), (64, 64), (32, 128), (64, 128))

recomputing(g::GroupView) = any(m -> any(t -> t isa Recomputed, subterms(member_terms(g, m))), members(g))

# Whether a group's reductions over `swept` may be split among blocks: every
# reduction merges across splits (plain sums and exponential online-softmax
# folds at phase 1) and no member recomputes a fold invariant along `swept`
# (which every split would repeat, or post-sweep writes would recompute after
# a separate merge launch).
splittable(g::GroupView, swept) =
    all(r -> g.phase[r] == 1 && g.values[r].fold isa Union{SumFold, Relative{Exponential}}, g.reductions) &&
    !any(m -> any(s -> s isa Recomputed && !any(a -> mentions(s, a), swept), subterms(member_terms(g, m))), members(g))

function recomputing_claims(target, g::GroupView, A, B, C, reduced)
    reduced in (1, 2) || return Claim[]
    n(axes) = prod(k -> g.domain[k], axes; init = 1)
    swept, kept = reduced == 1 ? (A, B) : (B, A)
    may_split = splittable(g, swept)
    for (swept_main, swept_others) in swept_modes(g, swept)
        other_steps = prod(n, swept_others; init = 1)
        found = Claim[]
        for (ts, tk) in unique((min(ts, nextpow(2, n(swept_main))), min(tk, nextpow(2, n(kept)))) for (ts, tk) in RECOMPUTING_TILES)
            axes = [TileAxis(swept_main, n(swept_main), ts, true), TileAxis(collect(kept), n(kept), tk, false)]
            tiling = reduced == 1 ? axes : reverse(axes)
            isempty(C) || push!(tiling, TileAxis(collect(C), n(C), 1, false))
            for ax in swept_others
                push!(tiling, TileAxis(ax, n(ax), 1, true))
            end
            total_steps = cld(n(swept_main), ts) * other_steps
            kept_blocks = cld(n(kept), tk) * n(C)
            splits = may_split && total_steps >= 4 && kept_blocks < SPLIT_KEPT_BLOCKS[2] ? split_count(total_steps, 1, kept_blocks) : 1
            c = splits > 1 ? preferred(Context(g, TileSchedule(:split, tiling, splits, nothing, 0, target.precision)), recomputing_fits) : nothing
            c === nothing && (c = preferred(Context(g, TileSchedule(total_steps == 1 ? :resident : :streamed, tiling, 1, nothing, 0, target.precision)), recomputing_fits))
            c === nothing || push!(found, Claim(c.s))
        end
        isempty(found) || return found
    end
    Claim[]
end

# Whether the generator can lower every term under a schedule, the folds it
# recomputes over the tiling they extend, and the indices the keys of its folds
# by key read; each fold over other axes than the swept ones reduces whole
# tile axes; and what the kernel stores it can store (`storable`).
recomputing_fits(c) = all(a -> loadable(c, Load(a.value, a.index); index = true), key_atoms(c.g)) &&
    all(r -> fold_tiles(c, r) !== nothing, partial_folds(c)) && storable(c) &&
    terms_expressible(c, [t for m in members(c.g) for t in member_terms(c.g, m)]; stats = true)

# Candidates: of a kernel that is not a product's, its product folds, the
# most that split the axes alike, apart from its other folds, and apart from
# each other but where they share a read or a fold recomputed. Products the
# generator groups by a value they read in parts, chunks of a sequence say,
# stream as one kernel while one fold among them, a product by a constant, is
# not one; and one product's kernel steps each of its sums in every block, so
# products that share nothing gain nothing there and hold many sums at once.
function candidates(::cuTileGenerator, target::CUDATarget, p::Plan, groups)
    found = []
    for g in group_views(p, [k for k in groups if length(p.groups[k].reductions) > 1])
        g.kind === :reduction && product_axes(g) === nothing || continue
        alike = Dict{Any, Vector{Int}}()
        for r in g.reductions
            axes = product_axes(g, r)
            axes === nothing || push!(get!(() -> Int[], alike, min(axes, (axes[2], axes[1], axes[3], axes[4]))), r)
        end
        isempty(alike) && continue
        parts = Tuple{Vector{Int}, Vector{Term}}[]
        for r in argmax(length, values(alike))
            shared = Term[t for t in subterms((g.terms[r],); nested = true) if t isa Union{Load, Recomputed}]
            sharing = [k for (k, (_, ts)) in enumerate(parts) if any(t -> t in ts, shared)]
            joined = (vcat([r], (parts[k][1] for k in sharing)...), vcat(shared, (parts[k][2] for k in sharing)...))
            deleteat!(parts, sharing)
            push!(parts, joined)
        end
        sets = sort!([sort!(first(x)) for x in parts])
        length(sets) > 1 ? push!(found, sets) : length(only(sets)) > 1 && push!(found, only(sets))
    end
    found
end

# A recurrence: a block per tile of the axes along which no step reads what
# it computes at another position, stepping through the steps with the
# state's tile on chip, as flash-linear-attention's chunk_fwd_h holds its
# state; each step computes its members over the other axes whole, their
# products the kernel's recomputed folds (see `recurrence_kernel`). The tiled
# axis's tile is searched; each member's tile stays within
# `RECURRENCE_STATE` lanes, past which a Float32 state crowds the registers
# (flash-linear-attention's state at 128×16 took 0.51 ms, 128×32 0.79 ms and
# 128×64 13 ms).
const RECURRENCE_TILES = (16, 32, 64)
const RECURRENCE_STATE = 2048

# Whether load `l` reads a state as the kernel holds it, each axis of the
# state at its own position (see `held_tile`). A state read elsewhere, as a
# stencil reads its neighbours, would be read from the storage the kernel
# writes the step's state to only after the step: such a step runs a step
# at a time instead.
reads_held(g::GroupView, l::Load) = g.values[l.value].carried === nothing || allunique(l.index) && all(plain_variable, l.index)

# Whether `e` is one variable, of the domain or of a fold within it.
plain_variable(e) = length(e.terms) == 1 && only(e.terms).first isa Var && e == var(only(e.terms).first.n)

function recurrence_claims(target, g::GroupView)
    all(m -> all(l -> reads_held(g, l), loads(g.terms[m])), g.outputs) || return Claim[]
    (; axis, parallel, inner) = recurrence_axes(g)
    D = g.domain
    spans(m) = [k for k in eachindex(D) if any(e -> mentions(e, k), g.placement[m])]
    tiled = isempty(parallel) ? 0 : first(parallel)
    found = Claim[]
    for tile in (tiled == 0 ? (1,) : RECURRENCE_TILES)
        t = tiled == 0 ? 1 : min(tile, nextpow(2, D[tiled]))
        lanes(m) = prod(k -> k == tiled ? t : k in inner ? nextpow(2, D[k]) : 1, spans(m); init = 1)
        all(m -> lanes(m) <= RECURRENCE_STATE, g.outputs) || continue
        tiling = map(eachindex(D)) do k
            k == axis ? TileAxis([k], D[k], 1, true) : k in inner ? TileAxis([k], D[k], nextpow(2, D[k]), false) :
                TileAxis([k], D[k], k == tiled ? t : 1, false)
        end
        c = Context(g, TileSchedule(:recurrence, tiling, 1, nothing, 0, target.precision))
        all(m -> g.values[m].eltype <: TILE_TYPES, g.outputs) && storable(c) &&
            terms_expressible(c, [g.terms[m] for m in g.outputs]) || continue
        any(cl -> cl.schedule.tiling == c.s.tiling, found) || push!(found, Claim(c.s))
    end
    found
end

"""
What the generator says of a group, kept by what it was derived from of the
group (`derived`): its claims, and each claim's variants and estimate. A
claim names the domain's axes and no value, so groups alike, as a model's
layers are, ask once.
"""
const SAID = Tempest.Compiler.SessionTable{Tuple{Symbol, cuTileGenerator, Any, Vector{Any}, Union{Nothing, Vector{Any}}}, Any}()

# The settings of the environment the generator reads as it claims, estimates
# and emits: a product's tile and options forced, and whether a sweep skips
# the tiles its masks rule out.
settings() = (get(ENV, "TEMPEST_PRODUCT_TILE", ""), get(ENV, "TEMPEST_PRODUCT_OPTIONS", ""), get(ENV, "TEMPEST_SKIP_MASKED", "1"))

"""
What the generator's answers of `g` are derived from, beyond the claim asked
of and the target, as the keys of the tables it keeps them in hold it (see
`Tempest.Compiler.SessionTable`): the group but for the numbers of its values
(`structure`); the code its functions, folds and element types are where no
package's (`Tempest.Compiler.definitions`), which a redefinition changes; and
whether the preparation compiles, the architecture of the device it compiles
for where it does, and the environment's `settings`, which `lowered`, asked
as the generator claims and emits, reads. One type whatever the group, so
that what looks a key up compiles once.
"""
function derived(g::GroupView)
    s = structure(g)
    compiling = Implement.compiling()
    Any[s, Tempest.Compiler.definitions(Implement.code(s)), compiling, compiling ? ct.device_sm_arch() : nothing, settings()]
end

# A claim's every field, as a key: its schedule's tiling is an array, which is
# equal to another only by identity. A key is of one type whatever the
# schedule's tiling, so that what looks it up compiles once.
schedule_key(c::Claim) = schedule_key(c.schedule)
schedule_key(s::TileSchedule) = Any[s.sketch, Any[(Tuple(ax.axes), ax.extent, ax.tile, ax.reduced, ax.chunk) for ax in s.tiling], s.splits,
    s.occupancy, s.swizzle, s.precision, s.options]

# What the generator says of `g` (and of `claim`, unless nothing), found by
# `f` where `SAID` holds none.
answered(f, what, generator, target, g, claim) =
    get!(f, SAID, (what, generator, target, derived(g), claim === nothing ? nothing : schedule_key(claim)))

claims(generator::cuTileGenerator, target::CUDATarget, g::GroupView) =
    Claim[c for c in answered(() -> claimed(generator, target, g), :claims, generator, target, g, nothing)]

function claimed(generator::cuTileGenerator, target::CUDATarget, g::GroupView)
    g.kind === :scan && return scan_claims(g)
    g.kind === :recurrence && return recurrence_claims(target, g)
    g.kind in (:pointwise, :reduction) || return Claim[]
    # A fold over fewer positions than the domain (see `own_domain`) is read
    # past its own elsewhere: a view ends at what it reads (`view_limits`),
    # but an address a gather or a wrapped read computes has no such end.
    any(r -> own_domain(g, r) != g.domain && any(addressed, subterms(member_terms(g, r); nested = true)), g.reductions) &&
        return Claim[]
    products = product_claims(target, g)
    isempty(products) || return products
    expressible(g) || return Claim[]
    A, B, reduced, C = collapse_axes(g)
    maximum(axes -> prod(k -> g.domain[k], axes; init = 1), (A, B, C)) < typemax(Int32) ÷ 2 || return Claim[]
    recomputing(g) && return recomputing_claims(target, g, A, B, C, reduced)
    s = default_schedule(g, A, B, C, reduced)
    c = preferred(Context(g, s))
    c === nothing && return Claim[]
    # A schedule that reads a value a tile at a time reads again, from tile to
    # tile, what a view of whole axes reads once: its refinement, which cuts
    # the kept axes where a view does not chain, is a claim too. The two
    # compute alike; the first moves the fewer bytes, rereads counted.
    schedules = c.s !== s ? [c.s] : tile_at_a_time(c) ? [s, refined(c)] : [s]
    tiles(x) = [(ax.axes, ax.tile) for ax in x.tiling]
    schedules = [x for (i, x) in enumerate(schedules) if (x === c.s || fits(Context(g, x))) && !any(y -> tiles(y) == tiles(x), schedules[1:(i - 1)])]
    isempty(schedules) && return Claim[]
    # A pointwise kernel writes its outputs and scatters its folds by key; a
    # group with another fold, one over no axes say, is not one.
    s.sketch === :pointwise && any(r -> !g.values[r].keyed, g.reductions) && return Claim[]
    moved(claim) = sum(w -> w.bytes + sum(x -> x.bytes, w.rereads; init = 0.0) + w.passed, estimate(generator, claim, target, g); init = 0.0)
    sort!([Claim(chunked(Context(g, x))) for x in schedules]; by = moved)
end

# Whether a schedule reads some value a tile at a time (see `local_view`).
tile_at_a_time(c) = any(l -> !gathers(l) && (v = load_view(c, l.value, l.index); v isa View && is_local(v)),
    (l for m in members(c.g) for t in member_terms(c.g, m) for l in loads(t)))

# A resident kernel with folds that keep the swept axis covers several kept
# tiles per block; each such fold reduces every kept axis.
function chunked(c)
    s, partial = c.s, partial_folds(c)
    s.sketch === :resident && any(r -> !(sweep_axis(s) in fold_tiles(c, r)), partial) || return s
    kept = findfirst(ax -> !ax.reduced, s.tiling)
    kept !== nothing && all(r -> kept in fold_tiles(c, r), partial) || return s
    chunk = max(1, cld(cld(s.tiling[kept].extent, s.tiling[kept].tile), PARTIAL_BLOCKS))
    tiling = copy(s.tiling)
    tiling[kept] = with_chunk(tiling[kept], chunk)
    TileSchedule(s.sketch, tiling, s.splits, s.occupancy, s.swizzle, s.precision)
end

"""
The variants of a product claim, its other depths and its split (see
`product_variants`); of a sweep in steps, its other rows and steps (see
`stepped_variants`); of a streamed column, its longer steps (see
`column_variants`).
"""
variants(generator::cuTileGenerator, target::CUDATarget, g::GroupView, c::Claim) =
    collect(answered(() -> [product_variants(target, g, c); stepped_variants(g, c); column_variants(g, c)], :variants, generator, target, g, c))

# A streamed column, a block per column, whose kernel sweeps the column again
# after its folds to write what reads them, as a softmax's gradient reads its
# log-sum-exp, reads the column twice: from L2 the second time only while the
# columns of the blocks resident at once fit there. Longer steps hold more
# of each block on chip, and fewer blocks are resident: the cross-entropy
# over GPT-2's 50257 logits, 4096 columns, took 12.4 ms stepping 1024 rows,
# 11.7 stepping 4096, 9.1 stepping 8192 and 9.0 stepping 16384, against 7.2
# for one read and one write at the memory's rate. The longer steps are
# offered for measurement, as a matrix-vector product's are.
const COLUMN_STEPS = (4096, 8192, 16384)

function column_variants(g::GroupView, c::Claim)
    s = c.schedule
    s.sketch === :streamed && !recomputing(g) || return Claim[]
    p = sweep_axis(s)
    ax = s.tiling[p]
    ax.tile == STREAMED_ROWS && all(k -> s.tiling[k].reduced || s.tiling[k].tile == 1, eachindex(s.tiling)) || return Claim[]
    # An output along the column, beside the folds, is what sweeps it again.
    along(m) = !(m in g.reductions) && g.placement[m] !== nothing && any(e -> any(a -> mentions(e, a), ax.axes), g.placement[m])
    any(along, g.outputs) || return Claim[]
    found = Claim[]
    for step in COLUMN_STEPS
        cld(ax.extent, step) > 1 || continue
        tiling = copy(s.tiling)
        tiling[p] = TileAxis(ax.axes, ax.extent, step, true, ax.chunk)
        x = TileSchedule(s.sketch, tiling, s.splits, s.occupancy, s.swizzle, s.precision)
        fits(Context(g, x)) && push!(found, Claim(x))
    end
    found
end

# The positions at which a kernel of schedule `s` computes term `t`: every
# position of the tiles it moves along, once per tile of the kept axes it does
# not (every block computes it for its tile), and once per block along the
# swept ones (before the sweep).
positions(s::TileSchedule, t) = prod(s.tiling; init = 1.0) do ax
    tiles = cld(ax.extent, ax.tile)
    any(a -> mentions(t, a), ax.axes) ? tiles * ax.tile : ax.reduced && s.sketch !== :full ? 1 : tiles
end

# The multiply-adds of the folds that `roots` recompute, at the positions of
# their bodies over the tiling the fold extends (see `fold_context`), and of
# the folds inside them.
recomputed_flops(c, roots) = sum(subterms(roots); init = 0.0) do t
    t isa Recomputed || return 0.0
    e = fold_context(c, t)
    2 * positions(e.s, t.body) + recomputed_flops(e, (t.body,))
end

# The scalar functions `roots` apply, each with the positions it is applied
# at: those of its term over the tiling, and inside recomputed folds over the
# tiling the fold extends. A tuple is no work; a product's own multiply is
# priced as flops, not here; a shifted sum's weight is an exponential.
function applied!(counts, c, @nospecialize(roots); inner = counts)
    for t in subterms(roots)
        if t isa Recomputed
            # A recomputed product's multiply is its flops, priced as such; its
            # factors are applied, inside the fold's sweep.
            e = fold_context(c, t)
            body = t.body
            bilinear = c.g.values[t.value].fold isa SumFold && body isa Apply && body.f === (*) && length(body.args) == 2
            applied!(inner, e, bilinear ? map_elements(x -> product_factor(e, x), body.args) : (body,); inner)
        elseif t isa Apply && t.f !== tuple && !(t.f isa Weight)
            counts[t.f] = get(counts, t.f, 0.0) + positions(c.s, t)
        end
    end
    counts
end

# The functions a schedule's kernels apply, streamed, and those applied inside
# a product's sweep: the factors of its sums, without the multiply that the
# tensor cores do, and the exponential of each element an exponential fold
# weighs. Any other schedule streams everything.
Base.@nospecializeinfer function applied(c, @nospecialize(roots))
    sorted(counts) = sort!(collect(counts); by = p -> string(p.first))
    streaming, swept, inner = Dict{Any, Float64}(), Dict{Any, Float64}(), Dict{Any, Float64}()
    if c.s.sketch !== :product
        applied!(streaming, c, roots; inner)
        return (sorted(streaming), Pair{Any, Float64}[], sorted(inner))
    end
    factors = Term[]
    added = added_folds(c)
    for r in c.g.reductions
        # A fold the sweep adds into its value is a product over its own
        # tile axis (see `add_step!`).
        sums = r in added ? SweptSum[(c.g.terms[r], bilinear_over(c, SumFold(), c.g.terms[r], only(fold_tiles(c, r))))] : fold_sums(c, r)
        if sums === nothing
            append!(factors, member_terms(c.g, r))
        else
            for (term, product) in sums
                product === nothing ? (term.f isa Weight || push!(factors, term)) :
                    append!(factors, [product_factor(c, product[1]), product_factor(c, product[2])])
            end
        end
        f = fold_of(c, r)
        if f isa Relative{Exponential}
            y = first(shifted_parts(c, c.g.terms[r]))
            push!(factors, y)
            swept[exp] = get(swept, exp, 0.0) + positions(c.s, y)
        end
    end
    applied!(swept, c, unique(factors); inner)
    applied!(streaming, c, [c.g.terms[m] for m in c.g.outputs]; inner)
    # A product that recomputes a fold sweeps the fold's tiles, which hide
    # a stall differently from a product's: all its swept work is inner.
    any(t -> t isa Recomputed, subterms(unique(factors))) && (mergewith!(+, inner, swept); empty!(swept))
    (sorted(streaming), sorted(swept), sorted(inner))
end

# The times loads `ts` of value `val` read each element they reach: through a
# gather, each block reads its key apart from the others that do.
function reads_apart(ts::AbstractVector{ScopedLoad}, val)
    any(sl -> gathers(sl.load), ts) || return 1.0
    run = sector_elements(val.bits)
    reached = reached_elements(ts, val.dims; run)
    iszero(reached) ? 1.0 : reached_elements(ts, val.dims; run, shared = false) / reached
end

# Whether load `t` gathers by keys that only `axes` of an `n`-axis domain
# move: every index it gathers through mentions no other axis.
keyed_along(t, axes, n) = gathers(t) &&
    all(e -> isempty(indirect_values(e)) || all(a -> a in axes || !mentions(e, a), 1:n), t.index)

# The blocks along kept tile axis `ax` that read what one of them reads
# through load `t`: those that differ only in axes `t` does not mention. A
# tile covering the innermost of several axes and part of the next leaves
# blocks along that axis's rest and the axes above; a tile that does not
# divide them is priced as if it covered every axis the load mentions.
function reading_blocks(t, ax, domain)
    rest, n = ax.tile, 1
    for a in ax.axes
        e = domain[a]
        if rest > 1 && rest % e == 0
            rest ÷= e
        elseif rest == 1 || e % rest == 0
            mentions(t, a) || (n *= e ÷ rest)
            rest = 1
        else
            return any(a -> mentions(t, a), ax.axes) ? 1 : cld(ax.extent, ax.tile)
        end
    end
    n
end

# The steps a block of schedule `c.s` takes one after another: the sweep's
# steps, its share of the swept axes' tiles where a split sweep divides them,
# each applying, once, every function in the terms `roots` that mentions a
# swept axis, as a step computes its tile of them side by side, those
# functions each with the number of steps it is applied in; and the steps of
# each fold the terms recompute, over its own axes in the tiles
# `fold_context` sweeps them in, inside every step of the sweep where the
# fold moves along it and once before the sweep where not: a fold whose body
# is bilinear along its axis steps as a product does, among the sweep's
# steps, and any other apart (see `Work`). A product's sweep states none of
# its own, nor the products it recomputes: its line, fitted on products,
# prices them.
function sweep_steps(c, roots)
    product = c.s.sketch === :product
    counts = Dict{Any, Float64}()
    axes = [a for ax in c.s.tiling if ax.reduced for a in ax.axes]
    n = Float64(cld(sweeps(c.s), c.s.splits))
    folds = stepped!(product ? nothing : counts, c, roots, axes, n, 1.0)
    (product ? 0.0 : (n > 1 ? n : 0.0) + folds.bilinear, sort!(collect(counts); by = p -> string(p.first)), folds.elementwise)
end

# The steps of the folds `roots` recompute along a sweep over `axes` of `n`
# steps, taken `runs` times, and of the folds inside them, those whose body
# is bilinear along their axis and the others; the functions applied along
# the sweep counted into `counts`, unless it is `nothing`.
function stepped!(counts, c, roots, axes, n, runs)
    bilinear = elementwise = 0.0
    for t in subterms(roots)
        along = any(a -> mentions(t, a), axes)
        if t isa Recomputed
            e = fold_context(c, t)
            own = length(c.s.tiling)+1:length(e.s.tiling)
            m = Float64(prod(q -> cld(e.s.tiling[q].extent, e.s.tiling[q].tile), own; init = 1))
            r = along ? runs * n : runs
            steps = m > 1 ? r * m : 0.0
            bilinear_over(e, c.g.values[t.value].fold, t.body, length(c.s.tiling) + 1) === nothing ? (elementwise += steps) : (bilinear += steps)
            inner = stepped!(counts, e, (t.body,), [a for q in own for a in e.s.tiling[q].axes], m, r)
            bilinear += inner.bilinear
            elementwise += inner.elementwise
        elseif counts !== nothing && t isa Apply && t.f !== tuple && !(t.f isa Weight) && along && n > 1
            counts[t.f] = get(counts, t.f, 0.0) + runs * n
        end
    end
    (; bilinear, elementwise)
end

# A schedule's launches: each of its kernels, moving the bytes of its
# arguments over the blocks of its grid, and passing what its workspaces hold
# (a split sum's parts, a fold's value a later phase reads) to a later one.
# The first after the folds by key's initial states computes the group's
# products and the folds it recomputes.
# A fold by key that starts from contents in storage is priced in place, as
# the plan's bytes are: no launch copies the contents, and a kernel moves the
# elements it combines, a sum reading them too. A value another group folded
# by key is read as any value is.
estimate(generator::cuTileGenerator, claim::Claim, target, g::GroupView) =
    answered(() -> estimated(generator, claim, target, g), :estimate, generator, target, g, claim)

function estimated(::cuTileGenerator, claim::Claim, target, g::GroupView)
    s = claim.schedule
    # A transposed fold is priced as the kernel computes it, in the sweep's
    # orientation, sharing what the sweep recomputes.
    plain = Context(g, s)
    c = transposing(plain)
    g = c.g
    workspaces = Dict{Any, Workspace}()
    kernels = schedule_kernels(plain, workspaces; held = Int[r for r in keyed_folds(c) if g.values[r].into isa Load])
    roots = group_terms(g)
    # A fold whose mask skips steps of its sweep (`live_steps`) does its sums,
    # and the folds it recomputes, and loads what it reads along the sweep, in
    # the share of the steps it takes; folds alike in their masks share what
    # they recompute.
    live = Dict(r => live_fraction(c, r) for r in g.reductions)
    classes = Dict{String, Vector{Int}}()
    foreach(r -> push!(get!(classes, string(mask_condition(c, r)), Int[]), r), g.reductions)
    recomputed = recomputed_flops(c, [g.terms[m] for m in members(g) if haskey(g.terms, m) && !(m in g.reductions)]) +
        sum(rs -> live[first(rs)] * recomputed_flops(c, [t for r in rs for t in member_terms(g, r)]), values(classes); init = 0.0)
    swept_axes = [a for ax in s.tiling if ax.reduced for a in ax.axes]
    # Each value's loads, with the member that loads it, found once: asked of
    # each buffer of each kernel, a pass over every load of the group each, a
    # group that sums many values priced in their number squared.
    loading = Dict{Int, Vector{Tuple{Int, ScopedLoad}}}()
    for m in members(g), sl in scoped_loads(member_terms(g, m), g.domain)
        push!(get!(() -> Tuple{Int, ScopedLoad}[], loading, sl.load.value), (m, sl))
    end
    loads_of(v) = get(loading, v, Tuple{Int, ScopedLoad}[])
    recomputed_loads = Set{Load}(l for t in subterms(group_terms(g); nested = true) if t isa Recomputed
        for l in loads(t.body))
    function share(v)
        f = 0.0
        for (m, sl) in loads_of(v)
            f = max(f, m in g.reductions && any(a -> mentions(sl.load, a), swept_axes) ? live[m] : 1.0)
        end
        f == 0.0 ? 1.0 : f
    end
    flops, factor = if s.sketch === :product
        m, k, n = (ax.extent for ax in s.tiling[1:3])
        b = prod((ax.extent for ax in s.tiling[4:end]); init = 1) # the batch, and M and N axes on the grid
        r = g.reductions[findfirst(r -> product_factors(g.values[r].fold, g.terms[r]) !== nothing, g.reductions)]
        2.0 * m * n * k * b * sum(r -> live[r], g.reductions), product_eltype(c, product_factors(g.values[r].fold, g.terms[r]))
    else
        0.0, Float32
    end
    # A load is read again by every tile along a kept axis its index does not
    # mention, and by every block a split sweep gives a part of the swept axes
    # when it mentions none of them: a value is read as often as its most
    # read load is. A product's tiles reuse what they read of its factors
    # through the cache, by design, and are priced on their line; a fold it
    # recomputes, each block sweeps for its own tile, reading its operands
    # again: Inkling's experts at 512 tokens, the gate and up product
    # recomputed inside the down product by each of its 18 blocks of rows,
    # were priced at 16.8 ms for reading the experts once and took 348, and
    # so priced were chosen over storing the gate and up product, 24.0.
    kept = [ax for ax in s.tiling if !ax.reduced]
    rereading_loads(v) = s.sketch === :product ? [sl for (_, sl) in loads_of(v) if sl.load in recomputed_loads] : [sl for (_, sl) in loads_of(v)]
    # The blocks that read what one block reads through load `t`.
    function readers(t)
        along = prod(ax -> reading_blocks(t, ax, g.domain), kept; init = 1)
        split = s.splits > 1 && !any(a -> mentions(t, a), swept_axes) ? s.splits : 1
        along * split
    end
    function times_read(v)
        # Its own: the product's `n` above is a variable of `estimated`, and
        # assigned here it would be shared, and boxed.
        local n = 1
        for sl in rereading_loads(v)
            n = max(n, readers(sl.load))
        end
        n
    end
    # What the blocks read again of value `v`: each load of it reads again,
    # in every further block that reads what it reads, the positions its
    # index reaches, a border's row where a shifted read's index is held at
    # the edge; at most the whole value as often as its most read load is.
    # The whole value each time, a stencil's step was priced at 66.6 μs for
    # the 6.1 it took.
    reached_at(sl::ScopedLoad) = reached_elements(ScopedLoad[sl], g.values[sl.load.value].dims; run = sector_elements(g.values[sl.load.value].bits))
    function rereads(v)
        local n = prod(g.values[v].dims; init = 1)
        again = 0.0
        for sl in unique(rereading_loads(v))
            again += reached_at(sl) / n * (readers(sl.load) - 1)
        end
        min(again, times_read(v) - 1)
    end
    elem_bytes(a) = a.buffer isa Int ? value_elem_bytes(g.values[a.buffer]) : Float64(sizeof(workspaces[a.buffer].eltype))
    streaming, swept, inner = applied(c, roots)
    steps, stepped, refold_steps = sweep_steps(c, roots)
    # What a block loads at each step: the loads along the sweep.
    step_runs = steps > 1 ? [p for (t, p) in step_loads(c) if any(a -> mentions(t, a), swept_axes)] : Pair{Float64, Float64}[]
    prior = [b for k in kernels for (_, (_, b)) in k.before]
    main = findfirst(k -> k.name != INITIAL_STATES && !any(b -> b === k, prior), kernels)
    # The elements a fold by key of the group combines, along the axes of the
    # domain it reduces.
    keyed = keyed_folds(c)
    combined(r) = (g.values[r].fold isa Overwrite ? 1 : 2) * prod(k -> g.domain[k], g.values[r].reduced; init = 1)
    # A view reaches no more of a value than its loads do: a gather's view
    # is of the whole buffer, a step's slice of a value along the steps of
    # which it reads.
    function reach_of(v)
        ts = ScopedLoad[sl for (_, sl) in loads_of(v)]
        isempty(ts) ? typemax(Int) : reached_elements(ts, g.values[v].dims; run = sector_elements(g.values[v].bits))
    end
    # Through a gather, each block reads its key's elements apart from the
    # others that do: Inkling's experts at 64 tokens, each (token, expert)
    # pair's rows a streamed sweep's blocks, read 512 experts of 128 and took
    # 35.6 ms, priced at 11.5 for reading each expert once and at 33.9 for
    # each pair's. A product's tiles share what they read through the cache
    # within one position of the axes its grid binds a position per block,
    # and only there: keyed at those axes, its blocks read their keys apart
    # too. Inkling's experts' gate and up rows, 160 blocks of 16 slots each
    # reading the expert its key names, 160 keys drawn alike, took 8.0 ms,
    # priced at 3.7 for the 91 experts they reach and at 6.3 for each
    # block's. The visits past the keys reached are read again, and any block
    # may come back to any key: from memory where the keys' rows do not fit
    # the cache, as the experts' do not, and from the cache where they do, as
    # 64 rows of 4 KiB that 65536 keys visit, which took 322 μs and were
    # priced at 987 when every visit came from memory.
    per_block = s.sketch === :product ? [a for ax in s.tiling[4:end] if !ax.reduced for a in ax.axes] : nothing
    keyed_apart(t) = per_block === nothing || keyed_along(t, per_block, length(g.domain))
    apart(v) = reads_apart(ScopedLoad[sl for (_, sl) in loads_of(v) if length(sl.domain) == length(g.domain) && keyed_apart(sl.load)], g.values[v])
    elements(k, a) = k.name != INITIAL_STATES && a.buffer isa Int && a.buffer in keyed ? combined(a.buffer) :
        a.buffer isa Int ? min(reachable(a, sector_elements(g.values[a.buffer].bits)), reach_of(a.buffer)) : reachable(a)
    map(enumerate(kernels)) do (i, kernel)
        moved(a) = elements(kernel, a) * elem_bytes(a) * (i == main && a.buffer isa Int ? share(a.buffer) : 1.0)
        visited(a) = moved(a) * apart(a.buffer)
        blocks = prod(kernel.grid; init = 1)
        stored = [a for a in kernel.args if a.buffer isa Int]
        bytes = sum(moved, stored; init = 0.0)
        passed = sum(a -> a.buffer isa Int ? 0.0 : moved(a), kernel.args; init = 0.0)
        keyed_visits = [Reread(visited(a) - moved(a), moved(a), 1.0) for a in stored if apart(a.buffer) > 1]
        i == main || return Work(bytes; rereads = keyed_visits, passed, blocks)
        along_grid = [a for a in stored if rereads(a.buffer) > 0]
        rereads_all = isempty(along_grid) ? keyed_visits :
            [keyed_visits; Reread(sum(a -> visited(a) * rereads(a.buffer), along_grid; init = 0.0), sum(moved, along_grid; init = 0.0), blocks)]
        Work(bytes; rereads = rereads_all, passed, flops, recomputed, factor, blocks, split = s.splits > 1, applied = streaming, swept, inner,
            steps, step_runs, stepped, refold_steps)
    end
end

include("emit.jl")
include("cache.jl")
include("mask.jl")
include("transpose.jl")
include("build.jl")
include("contract.jl")
include("lowers.jl")

include("precompile.jl")

end
