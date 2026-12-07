# The steps of a sweep a mask rules out. A fold whose body is a mask over its
# positions, `ifelse(cond, x, identity)` with the fold's identity where the
# condition fails, sees nothing at a step whose whole tile fails it: the step
# may be skipped. When each comparison of the condition is between two
# formulas over the kept axes and the swept one, the steps that may pass it
# are an interval of the sweep, bounded from the block's indices by interval
# arithmetic on the formulas, as FlexAttention's block mask skips the key
# blocks a causal mask rules out, found here from the mask's formula rather
# than by evaluating it on block corners. A formula may read an integer the
# block shares, a sequence's length say, which the bound loads once, as
# FlashAttention's decode bounds its keys by `cache_seqlens`. The mask may sit
# in the fold's own term or in a value it loads, computed and stored by an
# earlier kernel, as attention's masked scores are for its backward pass: a
# stored value's definition is read through to the formula.

# The mask a term is a condition for, when it conjoins comparisons of index
# formulas: those of them that are, when others are not (see
# `Tempest.Compiler.masked`).
function mask_of(c::Context, t, d::Domain)
    t isa Apply || return nothing
    if t.f === (&)
        parts = Any[]
        for a in t.args
            m = mask_of(c, a, d)
            m === nothing || push!(parts, m)
        end
        return isempty(parts) ? nothing : reduce(vcat, parts)
    end
    t.f in (<=, <, >=, >) && length(t.args) == 2 && any_element(a -> a isa Ix, t.args) || return nothing
    a, b = compared(c, t.args[1], d), compared(c, t.args[2], d)
    a === nothing || b === nothing ? nothing : IR.comparison_mask(t.f, a, b, d)
end

# A side of a comparison with a position, as a formula: a position, an
# integer loaded from a value (see `Tempest.Compiler.IR.held_formula`), or an
# integer.
compared(c::Context, t::Ix, d) = t.expr
compared(c::Context, t::Lit{<:Integer}, d) = Affine(Int(t.value), ())
compared(c::Context, t::Load, d) = IR.held_formula(t.value, t.index, c.g.values[t.value].eltype, d)
compared(c::Context, t, d) = nothing

# A loaded value's mask, over the kernel's axes: the view's, through the
# load's formula.
function load_mask(c::Context, t::Load, d::Domain)
    m = c.g.values[t.value].masked
    m === nothing ? nothing : (map(e -> IR.substitute(e, t.index, d), m[1]), m[2])
end

# The test of whether a value is fold `f`'s identity, which a mask's literal may
# stand for; nothing for a fold with no such identity.
function identity_test(f)
    f isa Relative{Exponential} && return v -> v == -Inf
    f isa SumFold && return iszero
    f isa MaxFold && return v -> v == typemin(typeof(v))
    f isa MinFold && return v -> v == typemax(typeof(v))
    nothing
end

# The condition a fold's body is masked by: an `ifelse` in it, or a value it
# loads that is masked, with a literal where the condition fails, under which
# the body is the fold's identity. An exponential fold's maximum and weights
# see nothing of a position at minus infinity; a sum nothing of a zero, which
# a product with a zero factor is.
function mask_condition(c::Context, r)
    f, body = fold_of(c, r), c.g.terms[r]
    f isa Relative{Exponential} && ((body, _) = shifted_parts(c, body))
    identity = identity_test(f)
    identity === nothing && return nothing
    d = Domain(c.g.domain)
    found = Vector{Affine}[]
    for t in subterms((body,))
        if t isa Apply && t.f === ifelse && length(t.args) == 3 && t.args[3] isa Lit
            m = mask_of(c, t.args[1], d)
            m === nothing || push!(found, m)
        elseif t isa Load
            m = load_mask(c, t, d)
            m === nothing || push!(found, m[1])
        end
    end
    for mask in unique(found)
        v = masked_value(c, body, mask, d)
        v isa Number && identity(v) && return mask
    end
    nothing
end

# What a term is where `mask` fails, when the mask's literal decides it: a
# number; `:finite` for an index, a statistic, a fold or an unmasked load;
# nothing when unknown. Each subterm is asked once (`known`), as a term
# reaches one along many paths, a loop's gradient along a number of them
# that multiplies with each step (see `view_addresses`).
function masked_value(c::Context, t, mask, d::Domain, known = Dict{Term, Any}())
    haskey(known, t) && return known[t]
    known[t] = masked_value_of(c, t, mask, d, known)
end

function masked_value_of(c::Context, t, mask, d::Domain, known)
    t isa Lit && return t.value
    t isa Union{Ix, Stat, Recomputed} && return :finite
    if t isa Load
        m = load_mask(c, t, d)
        return m !== nothing && m[1] == mask ? m[2] : :finite
    end
    t isa Apply || return nothing
    t.f === ifelse && length(t.args) == 3 && mask_of(c, t.args[1], d) == mask && return masked_value(c, t.args[3], mask, d, known)
    IR.masked_result(t.f, t.eltype, map_elements(a -> masked_value(c, a, mask, d, known), t.args))
end

"""
    live_steps(k, c, phase, p, indices, n) -> (lo, hi) or nothing

Int32 expressions over the block's indices bounding the steps of the sweep
along axis `p`, of `n` steps, at which some fold of `phase` sees a position
its mask does not rule out: the union over the folds of the steps each is
live at, each the intersection of what its mask's comparisons allow. Nothing
when a fold of the phase has no mask the generator can bound. An integer a
formula reads is an argument of kernel `k`.
"""
function live_steps(k, c::Context, phase, p, @nospecialize(indices), n)
    # `TEMPEST_SKIP_MASKED=0` runs every step, for telling a wrong answer's cause.
    get(ENV, "TEMPEST_SKIP_MASKED", "1") == "0" && return nothing
    los, his = Any[], Any[]
    for r in phase
        mask = mask_condition(c, r)
        mask === nothing && return nothing
        lo, hi = Any[:(Int32(1))], Any[:(Int32($n))]
        bounded = false
        for e in mask
            bounds = step_bounds(k, c, e, p, indices)
            # A comparison the block cannot bound leaves its steps live, and
            # the others rule out theirs: the mask is their conjunction.
            bounds === nothing && continue
            bounded = true
            α, β = bounds
            # Live where α·(t − 1) + β ≤ 0.
            if α > 0
                push!(hi, :(Int32(1) + fld(-$β, Int32($α))))
            elseif α < 0
                push!(lo, :(Int32(1) + cld($β, Int32($(-α)))))
            else
                push!(hi, :(ifelse($β <= Int32(0), Int32($n), Int32(0))))
            end
        end
        bounded || return nothing
        push!(los, :(max($(lo...)))); push!(his, :(min($(hi...))))
    end
    (:(min($(los...))), :(max($(his...))))
end

# Whether each pair of tiles along `axes` that a fold's mask leaves live, at
# the tiles' lowest of its formulas: the tile axes its comparisons of
# positions mention, the swept one among them, and a Bool for each pair of
# their tiles. Nothing when the fold has no such mask, a variable shares its
# tile axis or lies on another swept one, or there are too many tiles.
function live_tiles(c::Context, r)
    mask = mask_condition(c, r)
    mask === nothing && return nothing
    mask = filter(e -> all(((atom, _),) -> atom isa Var, e.terms), mask)
    isempty(mask) && return nothing
    p = sweep_axis(c.s)
    axes = Int[]
    for e in mask, (atom, _) in e.terms
        i = tile_axis_of(c, atom.n)
        i === nothing && continue
        ax = c.s.tiling[i]
        ax.axes == [atom.n] && (i == p || !ax.reduced) || return nothing
        i in axes || push!(axes, i)
    end
    counts = tile_counts(c, axes)
    prod(counts; init = 1) <= 1 << 20 || return nothing
    # The lowest of formula `e` over the tiles at `at`, one per axis of `axes`.
    function lowest(e, at)
        x = e.constant
        for (atom, coefficient) in e.terms
            i = tile_axis_of(c, atom.n)
            i === nothing && continue
            tile = c.s.tiling[i].tile
            x += coefficient * tile * (at[findfirst(==(i), axes)] - 1) + min(coefficient, 0) * (tile - 1)
        end
        x
    end
    axes, [all(e -> lowest(e, Tuple(at)) <= 0, mask) for at in CartesianIndices(Tuple(counts))]
end

"""
    live_fraction(c, r) -> Float64

The share of the pairs of a block and a step of the sweep that fold `r`
takes, each tile's lowest of its mask's formulas bounding it as `live_steps`
does: what an estimate prices of a sweep whose masked steps are skipped. One
when the fold has no such mask, its tile is resident, a variable shares its
tile axis or lies on another swept one. A formula that reads an integer the
device holds rules out nothing here, as a kernel is timed at the far end of
it (`held_integers`).
"""
function live_fraction(c::Context, r)
    sweeps(c.s) > 1 || return 1.0
    live = live_tiles(c, r)
    live === nothing ? 1.0 : sum(last(live)) / length(last(live))
end

"""
    heavy_axis(c, folds) -> (i, reversed) or nothing

The kept tile axis along which the steps the masks of `folds` leave a block
differ, as a causal mask leaves a block of later queries more keys: its
blocks vary slowest in the grid, so that the block scheduler starts the
heaviest first, those of its later tiles when `reversed`, as FlashAttention
3 orders causal blocks. Causal attention's blocks of 128 queries over 1024
positions, 8 heads and a batch of 2, in the grid's order, kept the busiest
of the GB10's 48 SMs sweeping 68 steps against 48 on average: 121.7 μs,
96.6 heaviest first (TF32, 64 features). Nothing when the masks leave every
block alike, or mention more than one kept axis.
"""
function heavy_axis(c::Context, folds)
    sweeps(c.s) > 1 || return nothing
    p = sweep_axis(c.s)
    axis, work = nothing, nothing
    for r in folds
        live = live_tiles(c, r)
        live === nothing && continue
        axes, tiles = live
        kept = filter(!=(p), axes)
        length(kept) == 1 && p in axes || return nothing
        axis === nothing || axis == only(kept) || return nothing
        axis = only(kept)
        w = vec(sum(tiles; dims = findfirst(==(p), axes)))
        work = work === nothing ? w : max.(work, w)
    end
    (work === nothing || maximum(work) < 1.25 * minimum(work)) && return nothing
    (axis, last(work) > first(work))
end

"""
    ruled_out(k, c, stored, indices) -> Expr or nothing

An Int32 expression over the block's indices, above zero when each value of
`stored` is its mask's literal across the block's whole tile, or what it
holds there is observed nowhere, so that the block's sweep may be skipped: a
decoding step's scores past the length the device holds are minus infinity
whatever the keys there, or, stored bare, read only where the length's mask
holds (`Tempest.Compiler.observed`), and the sweep over the features reads
every key. A tile is ruled out when some formula of a value's mask, or of
where it is observed, is above zero at its lowest over the tile
(`step_bounds`). Only sums are skipped: a sum over nothing is zero, a finite
statistic, as a mask's literal takes a fold to be
(`Tempest.Compiler.masked`), where an exponential fold over nothing is not.
Nothing when a stored value has no such formulas, or the kernel keeps
partial states.
"""
function ruled_out(k, c::Context, stored, @nospecialize(indices))
    isempty(partial_folds(c)) && isempty(keyed_folds(c)) || return nothing
    all(r -> fold_of(c, r) isa SumFold, c.g.reductions) || return nothing
    get(ENV, "TEMPEST_SKIP_MASKED", "1") == "0" && return nothing
    p = sweep_axis(c.s)
    d = Domain(c.g.domain)
    # The least over the values of each one's highest formula at its lowest
    # over the tile: the tile is ruled out where it is above zero.
    highest = Any[]
    for m in stored
        mask, place = c.g.values[m].masked, c.g.placement[m]
        formulas = [mask === nothing ? Affine[] : first(mask); something(c.g.values[m].observed, Affine[])]
        (place === nothing || isempty(formulas)) && return nothing
        lowest = Any[]
        for e in formulas
            bounds = step_bounds(k, c, IR.substitute(e, place, d), p, indices)
            # A formula that moves along the sweep is not one tile's.
            (bounds === nothing || first(bounds) != 0) && return nothing
            push!(lowest, last(bounds))
        end
        push!(highest, reduce((a, b) -> :(max($a, $b)), lowest))
    end
    isempty(highest) ? nothing : reduce((a, b) -> :(min($a, $b)), highest)
end

# The lowest value of formula `e` over a tile at step `t` of the sweep along
# `p`, as `α·(t − 1) + β`: α a number, β an Int32 expression over the
# block's indices. Nothing when a variable of `e` is not alone on its tile
# axis, or lies on another swept axis, or an integer it reads differs between
# the block's lanes.
function step_bounds(k, c::Context, e::Affine, p, @nospecialize(indices))
    order = [p; filter(!=(p), swept(c.s))]
    counts = [cld(c.s.tiling[q].extent, c.s.tiling[q].tile) for q in order]
    swept_coeff = Dict{Int, Int}()
    β = Any[:(Int32($(e.constant)))]
    for (atom, coefficient) in e.terms
        if atom isa Indirect
            held = block_read(k, c, atom, indices, coefficient)
            held === nothing && return nothing
            push!(β, :(Int32($coefficient) * $held))
            continue
        end
        atom isa Var || return nothing
        i = tile_axis_of(c, atom.n)
        i === nothing && continue
        ax = c.s.tiling[i]
        ax.axes == [atom.n] || return nothing
        if ax.reduced
            swept_coeff[i] = get(swept_coeff, i, 0) + coefficient
        else
            push!(β, :(Int32($(coefficient * ax.tile)) * ($(indices[i]) - Int32(1))))
        end
        # The lowest over the tile's lanes, 0 to tile − 1.
        coefficient < 0 && push!(β, :(Int32($(coefficient * (ax.tile - 1)))))
    end
    # Combine swept axes into one linear slope `α` along the flattened sweep
    # order `[p; others]`: at step `t`, `block_q` is the mixed-radix digit of
    # `t - 1` with stride `stride_q`, so `Σ (coeff_q * tile_q) * block_q` equals
    # `α * (t - 1)` iff every active (`count_q > 1`) swept axis satisfies
    # `coeff_q * tile_q == α * stride_q`.
    α = nothing
    stride = 1
    for (q, cnt) in zip(order, counts)
        if cnt > 1
            step_delta = get(swept_coeff, q, 0) * c.s.tiling[q].tile
            if α === nothing
                α = step_delta
            elseif step_delta != α * stride
                return nothing
            end
        end
        stride *= cnt
    end
    (something(α, 0), :(+($(β...))))
end

# An integer read at an index the grid binds, as an Int32 the block loads
# once: every variable of the index on a kept tile axis, so that the sweep
# does not move it. Where the lanes of the block's tile move it, as each
# query's document starts at a key of its own, the integer at which
# `coefficient` times it is lowest over them, the least for a positive
# coefficient and the greatest for a negative one: a launch before the
# kernel finds it for every tile and the block reads its own (see
# `lanes_extreme`). Nothing otherwise, when the integer is not stored, or the
# group does not read it, or when it may not fit an Int32. A group reads the
# inputs a mask's formulas read (`Tempest.Compiler.mask_reads`), and no value
# computed: the blocks of Inkling's experts bucketed by hand, masked past the
# end of the last expert's slots, which a scan computes, are swept whole.
function block_read(k, c::Context, a::Indirect, @nospecialize(indices), coefficient)
    haskey(c.g.values, a.value) && c.g.values[a.value].stored || return nothing
    T = c.g.values[a.value].eltype
    typemin(Int32) <= typemin(T) && typemax(T) <= typemax(Int32) || return nothing
    axes, lanes = Int[], false
    for e in a.index, (atom, _) in e.terms
        atom isa Var || return nothing
        i = tile_axis_of(c, atom.n)
        i === nothing && continue
        c.s.tiling[i].reduced && return nothing
        i in axes || push!(axes, i)
        lanes |= c.s.tiling[i].tile > 1
    end
    lanes || return block_scalar(k, c, a, indices)
    sort!(axes)
    counts = tile_counts(c, axes)
    key = (:extreme, a, coefficient > 0, axes, counts)
    flat = before!(() -> lanes_extreme(c, a, coefficient > 0, axes, counts, key), k, key, Workspace(key, T, prod(counts)))
    at = foldl(eachindex(axes); init = :(Int32(1))) do x, j
        :($x + ($(indices[axes[j]]) - Int32(1)) * Int32($(prod(counts[1:(j - 1)]; init = 1))))
    end
    :(Int32($flat[$at]))
end

# The least (`least`) or greatest of integer `a` over the lanes of each tile
# of tile axes `axes`, one block a tile, into the workspace under `key` in
# the order of the tiles. The tile's in-kernel reduction would make the
# kernel that reads it spill its registers. Lanes past the extent load zeros,
# which only widen what the extreme bounds.
function lanes_extreme(c::Context, a::Indirect, least, axes, counts, key)
    k = TileKernel(least ? "least of a mask's integer" : "greatest of a mask's integer", (prod(counts),))
    c = Context(c.g, c.s; approx = c.approx)
    indices = Vector{Any}(fill(:(Int32(1)), length(c.s.tiling)))
    indices[axes] = linear_indices!(k.body, counts, :tile_)
    names, t = Dict{Term, Any}(), Load(a.value, a.index)
    emit_tiles!(k, k.body, c, [t], names, indices...)
    n = length(c.s.tiling)
    extreme = :($(least ? minimum : maximum)($(names[t]); dims = $(Tuple(1:n))))
    flat = argument!(k, ArgSpec(key, 0, (prod(counts),), (1,)))
    push!(k.body, :($(tile_store)($flat; index = ($(ct.bid)(1),), tile = reshape($extreme, (1,)))))
    k
end
