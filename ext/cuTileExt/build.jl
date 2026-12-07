# The launches of a schedule, and building them on device buffers.

function pointwise_kernel(c::Context)
    k = TileKernel("pointwise", (); uses_occupancy = true)
    indices, k.grid, _, _ = block_indices!(k.body, c)
    names = emit_tiles!(k, k.body, c, terms_of(c, c.g.outputs), Dict{Term, Any}(), indices...)
    store_values!(k, k.body, c, c.g.outputs, names, indices...)
    scatter_tiles!(k, k.body, c, keyed_folds(c), names, indices)
    [k]
end

# The values of folds by key set to the contents they start from, copied, or
# their folds' initial state: a launch before any element combines into them.
function initial_states_kernel(c::Context, r)
    val = c.g.values[r]
    flat = val.stored ? flat_spec(c, r) : ArgSpec(fold_key(r), 0, (storage_length(val),), (1,))
    k = TileKernel(INITIAL_STATES, (cld(storage_length(val), POINTWISE_ELEMENTS),))
    index = :(($(ct.bid)(1),))
    t = val.into
    contents = if t isa Load
        :($(tile_load)($(argument!(k, ArgSpec(t.value, 0, (storage_length(val),), (1,)))); index = $index,
            shape = ($POINTWISE_ELEMENTS,), padding_mode = $(ct.PaddingMode.Zero)))
    else
        init = t isa Lit ? convert(val.eltype, t.value) : only(fold_init(fold_of(c, r), val.eltype))
        :($(ct.broadcast_to)($(ct.Tile)($init), ($POINTWISE_ELEMENTS,)))
    end
    push!(k.body, :($(tile_store)($(argument!(k, flat)); index = $index, tile = $contents)))
    k
end

const INITIAL_STATES = "initial states"

# 1-based block id to 1-based tiles of two kept axes, grouping the first's tiles
# so that neighbouring blocks share operand tiles in L2.
function swizzle(m, n, tm, tn, group, bid)
    blocks_m = cld(m, tm)
    blocks_n = cld(n, tn)
    in_group = group * blocks_n
    b0 = bid - Int32(1)
    first_m = fld(b0, in_group) * group
    size_m = min(blocks_m - first_m, group)
    (first_m + rem(b0, size_m) + Int32(1), fld(rem(b0, in_group), size_m) + Int32(1))
end

# The block index of each kept tile axis, from the grid: the first two kept
# axes through the swizzle when the schedule asks for one, the rest one grid
# dimension each, those beyond the grid's `limit` of dimensions sharing its
# last. A kept axis whose blocks cover several tiles (its `chunk`) indexes them
# in a loop: `chunks` lists (axis, loop variable, chunk), and `bases` the block
# index of each kept axis before chunking. The `heavy` axis, with whether it
# is reversed (see `heavy_axis`), varies slowest of all, outside the swizzle.
function block_indices!(st, c::Context; limit = 3, heavy = nothing, swizzled = c.s.swizzle > 0)
    s = c.s
    body = Expr[]
    kept = kept_axes(c)
    heavy === nothing || (kept = [filter(!=(first(heavy)), kept); first(heavy)])
    blocks(i) = cld(cld(s.tiling[i].extent, s.tiling[i].tile), s.tiling[i].chunk)
    indices = Vector{Any}(fill(:(Int32(1)), length(s.tiling)))
    grid = Int[]
    chunks = Tuple{Int, Symbol, Int}[]
    rest = kept
    if swizzled && length(kept) >= 2 && (heavy === nothing || length(kept) > 2)
        i, j = kept[1], kept[2]
        ti, tj = s.tiling[i], s.tiling[j]
        push!(body, :((block_i, block_j) = $swizzle(Int32($(ti.extent)), Int32($(tj.extent)), Int32($(ti.tile)),
            Int32($(tj.tile)), Int32($(s.swizzle)), $(ct.bid)(1))))
        indices[i], indices[j] = :block_i, :block_j
        push!(grid, blocks(i) * blocks(j))
        rest = kept[3:end]
    end
    own = length(grid) + length(rest) <= limit ? length(rest) : max(0, limit - length(grid) - 1)
    for i in rest[1:own]
        name = Symbol(:block_, i)
        push!(body, :($name = $(ct.bid)($(length(grid) + 1))))
        indices[i] = name
        push!(grid, blocks(i))
    end
    shared = rest[(own + 1):end]
    if !isempty(shared)
        push!(body, :(remaining = $(ct.bid)($(length(grid) + 1)) - Int32(1)))
        for i in shared
            name = Symbol(:block_, i)
            push!(body, :($name = rem(remaining, Int32($(blocks(i)))) + Int32(1)), :(remaining = div(remaining, Int32($(blocks(i))))))
            indices[i] = name
        end
        push!(grid, prod(blocks, shared))
    end
    if heavy !== nothing && last(heavy)
        i = first(heavy)
        push!(body, :($(indices[i]) = Int32($(blocks(i)) + 1) - $(indices[i])))
    end
    bases = copy(indices)
    for i in kept
        chunk = s.tiling[i].chunk
        chunk > 1 || continue
        j = Symbol(:within_, i)
        push!(chunks, (i, j, chunk))
        indices[i] = :(($(bases[i]) - Int32(1)) * Int32($chunk) + $j)
    end
    # The driver takes few blocks along the grid's second and third axes
    # (`GRID_SIDE`): a layout that would put more there is laid along the
    # first alone, every kept axis a digit of the one block index, the first
    # varying fastest as before.
    any(k -> grid[k] > GRID_SIDE, 2:length(grid)) && return block_indices!(st, c; limit = 1, heavy, swizzled = false)
    append!(st, body)
    indices, isempty(grid) ? (1,) : Tuple(grid), chunks, bases
end

block_counts(c::Context, axes) = [cld(cld(c.s.tiling[i].extent, c.s.tiling[i].tile), c.s.tiling[i].chunk) for i in axes]
tile_counts(c::Context, axes) = [cld(c.s.tiling[i].extent, c.s.tiling[i].tile) for i in axes]

# Every tile on its own block, from a linear grid: one index per tile axis.
function tile_indices!(st, c::Context)
    counts = tile_counts(c, eachindex(c.s.tiling))
    linear_indices!(st, counts, :tile_), (prod(counts; init = 1),)
end

# Indices of `counts` tiles from the linear block id, named `prefix` and the
# axis; an axis of one tile has index one.
function linear_indices!(st, counts, prefix)
    many = findall(>(1), counts)
    isempty(many) || push!(st, :(rest = $(ct.bid)(1) - Int32(1)))
    map(eachindex(counts)) do i
        counts[i] == 1 && return :(Int32(1))
        name = Symbol(prefix, i)
        push!(st, :($name = rem(rest, Int32($(counts[i]))) + Int32(1)))
        i == last(many) || push!(st, :(rest = div(rest, Int32($(counts[i])))))
        name
    end
end

# Folds along one swept tile axis, each tile of the kept axes in one block (or
# several in turn). Resident when one tile spans the swept axis, streamed
# otherwise. A sum of a bilinear product accumulates with `muladd`; every other
# fold elementwise. Folds over other axes leave partial states: held across
# the kernel's loops when they reduce what the loops run over, stored per
# sweep otherwise.
function unsplit_kernel(c::Context, workspaces, slots)
    k = TileKernel(string(c.s.sketch), (); uses_occupancy = true, uses_workers = true)
    st = k.body
    heavy = heavy_axis(c, reduce(vcat, reduction_phases(c); init = Int[]))
    indices, grid, chunks, bases = block_indices!(st, c; heavy)
    heavy === nothing || (k.name *= ", heaviest blocks first")
    k.grid = grid
    p = sweep_axis(c.s)
    at(t) = step_indices(c.s, indices, t)
    n = sweeps(c.s)
    resident = n == 1
    one32 = :(Int32(1))
    # Folds over a kept axis the sweep adds into their values at each step
    # (see `added_folds`), the first phase's; the others leave partial states.
    added = added_folds(c)
    partial = filter(!in(added), partial_folds(c))
    held(r) = resident || all(q -> q in fold_tiles(c, r), swept(c.s))
    # Slots of a fold's partial states: the blocks along the kept axes it reduces.
    kept = kept_axes(c)
    kept_reduced(r) = [i for i in kept if i in fold_tiles(c, r)]
    slot_of(r) = slot_expr(bases, kept_reduced(r), block_counts(c, kept_reduced(r)))
    held_states = Dict{Int, Vector{Symbol}}()
    for r in partial
        held(r) || continue
        f, A = fold_of(c, r), accumulator(c, r)
        held_states[r] = [Symbol(:partial_, r, :_, i) for i in eachindex(fold_init(f, A))]
        init_state!(st, held_states[r], f, A, fold_tile_shape(c, r))
    end
    body = isempty(chunks) ? st : Any[]
    names = Dict{Term, Any}()
    statistics = Dict{Term, Any}()
    statistics_scope() = merge(Dict{Term, Any}(), statistics)
    # Lanes past the swept extent are masked for folds summed elementwise; a
    # product's operands pad with zeros instead.
    valid1 = resident && any(phase -> has_elementwise_fold(c, phase), reduction_phases(c)) ? valid_mask!(body, c, at(one32)[p]) : nothing
    # A block whose tile the masks of everything it stores rule out sweeps
    # nothing, and stores their literals.
    late = late_outputs(c)
    writes = unique([[r for r in c.g.reductions if c.g.values[r].stored]; filter(!in(late), c.g.outputs)])
    ruled = resident || length(reduction_phases(c)) != 1 ? nothing : ruled_out(k, c, writes, indices)
    ruled === nothing || (k.name *= ", masked tiles skipped")
    for (q, phase) in enumerate(reduction_phases(c))
        adding = q == 1 ? added : Int[]
        sums = phase_sums(c, phase)
        # Folds of a resident tile that do not sum fold it directly; folds
        # whose sums another holds are that one's (see `shared_sums`).
        shared = shared_sums(c, phase, sums)
        stepping = filter(r -> !haskey(shared, r), phase)
        accumulators = Dict(r => fold_accumulators!(body, c, r, sums[r]) for r in stepping if !resident || sums[r] !== nothing)
        for (r, (R, places)) in shared
            accumulators[r] = [accumulators[R][1]; accumulators[R][places]]
        end
        loop = resident ? body : Any[]
        t = resident ? one32 : gensym(:t)
        valid = resident ? valid1 : has_elementwise_fold(c, phase) ? valid_mask!(loop, c, at(t)[p]) : nothing
        scope = resident ? names : statistics_scope()
        roots = phase_roots(c, stepping, sums)
        resident || hoist_folds!(k, body, c, roots, scope, at(one32))
        # Folds whose masks rule out different steps each take theirs alone.
        classes = resident ? nothing : mask_classes(k, c, [stepping; adding], p, indices, n)
        classes === nothing || (k.name *= ", folds stepping by their masks")
        states = Dict{Int, Vector{Any}}()
        if classes === nothing
            step_c = with_offsets(c)
            resident || hoist_offsets!(k, loop, step_c, roots, at(t); known = s -> haskey(scope, s))
            emit_tiles!(k, loop, step_c, roots, scope, at(t)...)
            for r in stepping
                if haskey(accumulators, r)
                    fold_step!(k, loop, step_c, r, sums[r], accumulators[r], scope, valid, at(t))
                else
                    f, A = fold_of(c, r), accumulator(c, r)
                    x = as_accumulator(loop, scope[c.g.terms[r]], A, term_eltype(c.g.terms[r], c.g), fold_shape(c, r))
                    dims = fold_tiles(c, r)
                    states[r] = direct_state!(loop, f, A, x, valid1, dims === nothing ? p : Tuple(dims))
                end
            end
            foreach(r -> add_step!(k, loop, step_c, r, scope, at(t)), adding)
        else
            class_steps!(k, loop, c, classes, sums, accumulators, scope, valid, at(t), t)
        end
        isempty(adding) || (k.name *= ", transposed folds added")
        if !resident
            # Steps a mask rules out for every fold of the phase are skipped.
            live = live_steps(k, c, [stepping; adding], p, indices, n)
            lo, hi = live === nothing ? (:(Int32(1)), :(Int32($n))) : live
            live === nothing || (k.name *= ", masked steps skipped")
            sweep = :(for $t in $lo:$hi
                $(loop...)
            end)
            # Guarded rather than counted: with a count the block reads, the
            # kernels of Qwen3.5-4B's decoding step over a cache of 32768
            # positions took 10.1 ms at the whole cache, against 4.7.
            push!(body, ruled === nothing ? sweep : :(if $ruled <= Int32(0)
                $sweep
            end))
        end
        any(r -> fold_of(c, r) isa Relative{Exponential}, phase) && (k.name *= ", online softmax")
        for r in phase
            f, A = fold_of(c, r), accumulator(c, r)
            state = haskey(states, r) ? states[r] : fold_state!(body, c, r, sums[r], accumulators[r])
            stat = observe!(body, f, A, c.g.values[r].eltype, state)
            names[Stat(r)] = stat
            statistics[Stat(r)] = stat
        end
        stored = [r for r in phase if c.g.values[r].stored]
        store_values!(k, body, c, stored, names, at(one32)...)
    end
    scope = resident ? names : statistics_scope()
    ms = filter(!in(late), statistic_outputs(c))
    emit_tiles!(k, body, c, terms_of(c, ms), scope, at(one32)...; planar = false)
    store_values!(k, body, c, ms, scope, at(one32)...)
    outputs = filter(!in(late), full_outputs(c))
    if resident
        emit_tiles!(k, body, c, terms_of(c, outputs), names, at(one32)...; planar = false)
        store_values!(k, body, c, outputs, names, at(one32)...)
        scatter_tiles!(k, body, c, keyed_folds(c), names, at(one32))
        for (r, state) in tile_states!(k, body, c, partial, names, at(one32))
            combine!(body, fold_of(c, r), accumulator(c, r), held_states[r], state)
        end
    elseif !isempty(outputs) || !isempty(partial) || !isempty(keyed_folds(c))
        t = gensym(:t)
        loop = Any[]
        scope = statistics_scope()
        # As before each phase's sweep: recomputed at every step, Inkling's
        # controller norms at 512 tokens, two folds over 2304 rows inside the
        # writes of a sweep of 72 steps, took 62.6 ms where priced at 0.30.
        hoist_folds!(k, body, c, terms_of(c, [outputs; keyed_folds(c); partial]), scope, at(one32))
        emit_tiles!(k, loop, c, terms_of(c, outputs), scope, at(t)...; planar = false)
        store_values!(k, loop, c, outputs, scope, at(t)...)
        scatter_tiles!(k, loop, c, keyed_folds(c), scope, at(t))
        for (r, state) in tile_states!(k, loop, c, partial, scope, at(t))
            if held(r)
                combine!(loop, fold_of(c, r), accumulator(c, r), held_states[r], state)
            else
                slot, slots[r] = slot_of(r)
                store_partial!(k, loop, c, r, state, at(t), slot, slots[r], workspaces)
            end
        end
        push!(body, :(for $t in Int32(1):Int32($n)
            $(loop...)
        end))
    end
    for (i, j, chunk) in reverse(chunks)
        body = Any[:(for $j in Int32(1):Int32($chunk)
            $(body...)
        end)]
    end
    isempty(chunks) || append!(st, body)
    for r in partial
        held(r) || continue
        slot, slots[r] = slot_of(r)
        store_partial!(k, st, c, r, held_states[r], bases, slot, slots[r], workspaces)
    end
    [k]
end

# Whether a fold of the phase sums elementwise rather than as a product.
has_elementwise_fold(c::Context, phase) = any(r -> bilinear(c, r) === nothing, phase)

# The folds of a phase by the steps their masks leave live, when they differ:
# each class of folds, and its first and last step. The sweep runs over the
# steps any class takes, and each class steps only in its own, as a causal
# attention's backward computes the key gradients over the queries after each
# key and the query gradients over the keys before each query in one sweep,
# every step in one of them. Nothing when one class has every fold, or a fold
# has no mask.
function mask_classes(k, c::Context, phase, p, @nospecialize(indices), n)
    length(phase) > 1 || return nothing
    bounds = [live_steps(k, c, [r], p, indices, n) for r in phase]
    any(isnothing, bounds) && return nothing
    found = unique(bounds)
    length(found) > 1 || return nothing
    [([r for (r, b) in zip(phase, bounds) if b == x], x) for x in found]
end

# Step `t` of each class's folds, in the steps the class takes alone: its
# tiles computed in the step, apart from the other classes'. A fold the sweep
# adds into its value (see `added_folds`) has no sums of the phase.
function class_steps!(k, loop, c::Context, classes, sums, accumulators, scope, valid, @nospecialize(indices), t)
    for (rs, (lo, hi)) in classes
        step, inner = Any[], merge(Dict{Term, Any}(), scope)
        class_c = with_offsets(c)
        summed = filter(r -> haskey(sums, r), rs)
        roots = phase_roots(class_c, summed, sums)
        added_roots = [class_c.g.terms[r] for r in rs if !haskey(sums, r)]
        hoist_offsets!(k, step, class_c, [roots; added_roots], indices; known = s -> haskey(inner, s))
        emit_tiles!(k, step, class_c, roots, inner, indices...)
        foreach(r -> fold_step!(k, step, class_c, r, sums[r], accumulators[r], inner, valid, indices), summed)
        foreach(r -> add_step!(k, step, class_c, r, inner, indices), filter(r -> !haskey(sums, r), rs))
        push!(loop, :(if $lo <= $t && $t <= $hi
            $(step...)
        end))
    end
end

# Folds that accumulate as sums of terms along tile axis `p`: a sum of a
# bilinear product, and an exponential fold of `(y, g...)`, whose sums are of each
# `g` times the weight `exp(y - m)` against the running maximum `m` of `y`
# (`Weight` stands for it), in the type the fold accumulates. Each sum is a
# term and its product, or nothing when the term adds elementwise. Nothing for
# other folds, which accumulate elementwise in their state.
struct Weight end

# The parts of an exponential fold's element: `y`, and each `g`; one `g` of one for
# an element that is a number.
function shifted_parts(c::Context, body)
    body isa Apply && body.f === tuple && return (first(body.args), Base.tail(body.args))
    (body, (Lit(one(term_eltype(body, c.g))),))
end

# The type an exponential fold's maximum and sums accumulate in.
shifted_type(c::Context, f, body) = fieldtype(fold_types(f, term_eltype(body, c.g)).state, 1)

function sweep_sums(c::Context, f, body, p)
    if f isa Relative{Exponential}
        y, gs = shifted_parts(c, body)
        W = shifted_type(c, f, body)
        w = Apply(Weight(), (y,), W)
        function summed(g)
            g isa Lit && isone(g.value) && return (w, oriented(bilinear_over(c, SumFold(), w, p)))
            term_eltype(g, c.g) === W || (g = Apply(Cast{W}(), (g,), W))
            term = Apply(*, (g, w), W)
            (term, oriented(bilinear_over(c, SumFold(), term, p)))
        end
        return SweptSum[summed(g) for g in gs]
    end
    product = oriented(bilinear_over(c, f, body, p))
    product === nothing ? nothing : SweptSum[(body, product)]
end

"""
A sum a sweep accumulates: its term, and, where it is a product over the
sweep, its factors and their axes (see `bilinear_over`). One type whatever
kinds of term the sums are of, so that what emits a sweep compiles once
rather than for each kind a program's sums are of.
"""
const SweptSum = Tuple{Term, Union{Nothing, Tuple{Term, Term, Int, Int}}}

# Each fold of a phase's sums (see `sweep_sums`).
phase_sums(c::Context, phase) = Dict{Int, Union{Nothing, Vector{SweptSum}}}(r => fold_sums(c, r) for r in phase)

# A product's matrix over its two axes in the tiling's order, its factors
# swapped where the term names them the other way: a product commutes, and
# its matrix permuted after it, to the plane its value lies in (see `plane`),
# moves through shared memory as a reshaped one does. Naming the queries
# before the keys, BFloat16 attention's forward took 48.6 μs so against 36.2.
oriented(product) = product === nothing || product[3] < product[4] ? product : (product[2], product[1], product[4], product[3])

# The terms a step computes before its sums add: the products' factors but
# the weights, which the step computes, and an exponential fold's `y`; or the term
# of a fold that accumulates elementwise.
function step_roots(c::Context, f, body, sums)
    sums === nothing && return Term[body]
    factors = Term[product_factor(c, x) for (_, product) in sums if product !== nothing for x in product[1:2] if !(x isa Apply && x.f isa Weight)]
    f isa Relative{Exponential} ? [first(shifted_parts(c, body)); factors] : factors
end

# The plane an exponential fold steps in: its `y`'s, when the swept axis is
# one of its two (see `plane`); nothing otherwise. A sum it adds elementwise
# that spans no other wide axis adds in it too.
function step_plane(c::Context, f, body, p)
    f isa Relative{Exponential} || return nothing
    P = plane(c, first(shifted_parts(c, body)))
    P !== nothing && p in P ? P : nothing
end

in_step_plane(c::Context, P, term) = P !== nothing && issubset(wide_axes(c, term), P)

# The shape of what a term sums to along tile axis `p`: over the step's
# plane where it lies in it, else over the tiling.
summed_shape(c::Context, P, term, p) = in_step_plane(c, P, term) ?
    Base.setindex(plane_shape(c, term, P), 1, findfirst(==(p), P)) : Base.setindex(spanned_shape(c, term), 1, p)

# Accumulators of sums, named from `prefix`: an exponential fold's running maximum,
# over the lanes `y` spans but the swept ones, then each sum's, a product's
# matrix or the lanes its term spans.
function sum_accumulators!(st, c::Context, f, body, sums, p, prefix)
    P = step_plane(c, f, body, p)
    starts = Any[product === nothing ? :(fill($(zero(term.eltype)), $(summed_shape(c, P, term, p)))) :
        :(fill(0.0f0, ($(tile(c)[product[3]]), $(tile(c)[product[4]])))) for (term, product) in sums]
    if f isa Relative{Exponential}
        y = first(shifted_parts(c, body))
        pushfirst!(starts, :(fill($(shifted_type(c, f, body)(-Inf)), $(summed_shape(c, P, y, p)))))
    end
    acc = [Symbol(prefix, :_, i) for i in eachindex(starts)]
    foreach((a, x) -> push!(st, :($a = $x)), acc, starts)
    acc
end

# One step of the sums. An exponential fold's running maximum rises to the step's
# first, and its sums scale by how much it rose; lanes past the swept extent
# weigh nothing. Then each sum adds its terms. In its plane, the fold's
# weights and what lies in it are matrices (see `plane`), and the weights
# are also a tile over the tiling for what reads them there.
Base.@nospecializeinfer function sum_step!(k, st, c::Context, @nospecialize(f), @nospecialize(body), @nospecialize(sums), acc, scope, @nospecialize(valid), @nospecialize(indices), p)
    # Tiles that cover the swept axis exactly have no lanes past it.
    c.s.tiling[p].extent % c.s.tiling[p].tile == 0 && (valid = nothing)
    P = step_plane(c, f, body, p)
    d = P === nothing ? p : findfirst(==(p), P)
    lanes = valid
    if P !== nothing && valid !== nothing
        lanes = gensym(:valid)
        push!(st, :($lanes = reshape($valid, $(map(q -> q == p ? tile(c)[p] : 1, P)))))
    end
    rise = nothing
    rise_tiled = nothing
    if f isa Relative{Exponential}
        y = first(shifted_parts(c, body))
        T = shifted_type(c, f, body)
        x = P === nothing ? as_accumulator(st, scope[y], T, term_eltype(y, c.g), spanned_shape(c, y)) :
            as_accumulator(st, in_plane(c, scope, y, P), T, term_eltype(y, c.g), plane_shape(c, y, P))
        m = first(acc)
        masked, top, shift, rise, w = gensym(:y), gensym(:top), gensym(:shift), gensym(:rise), gensym(:weight)
        push!(st, :($masked = $(lanes === nothing ? x : :(ifelse.($lanes, $x, $(T(-Inf)))))))
        push!(st, :($top = max.($m, maximum($masked; dims = $d))))
        push!(st, :($shift = $(lse_shift).($top)))
        # Each weight as 2 to the power of its exponent in bits, denormals
        # flushed: the weights are at most one, the largest one, so a weight
        # flushed lies below the sum's rounding. BFloat16 attention's
        # forward took 37 μs so in cuTile's own kernel, 45 through `exp`
        # (1024 positions, 64 features, causal).
        L = T(log2(ℯ))
        push!(st, :($(ct.Intrinsics.fpmode_begin)(nothing, true)))
        push!(st, :($rise = exp2.(($m .- $shift) .* $L)))
        push!(st, :($w = exp2.(($masked .- $shift) .* $L)))
        push!(st, :($(ct.Intrinsics.fpmode_end)()))
        push!(st, :($m = $top))
        weight = Apply(Weight(), (y,), T)
        rise_tiled = rise
        if P === nothing
            scope[weight] = w
        else
            tiled = gensym(:weight)
            push!(st, :($tiled = reshape($w, $(spanned_shape(c, y)))))
            scope[weight] = tiled
            scope[matrix_key(c, weight)] = w
            rise_tiled = :(reshape($rise, $(Base.setindex(spanned_shape(c, y), 1, p))))
        end
    end
    for ((term, product), a) in zip(sums, acc[(end - length(sums) + 1):end])
        if product === nothing
            emit_tiles!(k, st, c, [term], scope, indices...)
            if in_step_plane(c, P, term)
                x = in_plane(c, scope, term, P)
                x = lanes === nothing ? x : :(ifelse.($lanes, $x, $(zero(term.eltype))))
                push!(st, :($a = $a .* $rise .+ sum($x; dims = $d)))
            else
                x = valid === nothing ? scope[term] : :(ifelse.($valid, $(scope[term]), $(zero(term.eltype))))
                push!(st, :($a = $a .* $rise_tiled .+ sum($x; dims = $p)))
            end
        else
            i, j = product[3], product[4]
            if rise !== nothing
                # The rise spans the plane's other axis alone, a lane of the
                # product's matrix where that is one of its two.
                q = P === nothing ? nothing : P[3 - d]
                scale = q !== nothing && q in (i, j) ? :(reshape($rise, $(map(x -> x == q ? tile(c)[q] : 1, (i, j))))) :
                    matrix_tile(c, rise_tiled, i, j)
                push!(st, :($a = $a .* $scale))
            end
            accumulate_product!(st, c, scope, product, a, indices[p], p)
        end
    end
end

# Exponential folds of a phase whose sums, over the same `y`, another of the
# phase accumulates: each is that fold's running maximum and those of its
# sums, and steps no sums of its own, as a log-sum-exp beside attention's
# weighted sum is the sum's maximum and its sum of the weights. Each such fold
# and the fold whose sums it reads, with their places among its accumulators.
function shared_sums(c::Context, phase, sums)
    shared = Dict{Int, Tuple{Int, Vector{Int}}}()
    for r in phase
        f = fold_of(c, r)
        f isa Relative{Exponential} && sums[r] !== nothing || continue
        y = first(shifted_parts(c, c.g.terms[r]))
        for R in phase
            (R == r || haskey(shared, R)) && continue
            e = fold_of(c, R)
            e isa Relative{Exponential} && sums[R] !== nothing || continue
            first(shifted_parts(c, c.g.terms[R])) == y || continue
            shifted_type(c, f, c.g.terms[r]) === shifted_type(c, e, c.g.terms[R]) || continue
            places = [findfirst(s -> s[1] == term, sums[R]) for (term, _) in sums[r]]
            any(isnothing, places) && continue
            # The running maximum is the first accumulator, the sums after it.
            shared[r] = (R, places .+ 1)
            break
        end
    end
    shared
end

# The state at the end of the sweep: an exponential fold's running maximum, and the
# sums, each over the tiling; those over the step's plane reshaped to it.
function sum_state(c::Context, f, body, sums, acc, p)
    P = step_plane(c, f, body, p)
    k = length(acc)::Int - length(sums)::Int
    tiled(term, a) = in_step_plane(c, P, term) ? :(reshape($a, $(Base.setindex(spanned_shape(c, term), 1, p)))) : a
    head = Any[tiled(first(shifted_parts(c, body)), a) for a in acc[1:k]]
    Any[head; [product === nothing ? tiled(term, a) : from_matrix(c, a, product[3], product[4]) for ((term, product), a) in zip(sums, acc[(k + 1):end])]]
end

# A group's fold in a sweep along the schedule's swept axis: its sums, its
# accumulators, a step, and its state at the end; for folds that do not sum,
# their state's.
fold_sums(c::Context, r) = sweep_sums(c, fold_of(c, r), c.g.terms[r], sweep_axis(c.s))

# The tile shape of fold `r`'s accumulator during a sweep along `p`: wide along
# every axis `r` reduces (preserving multiplicity for non-idempotent folds such as
# `prod` or `GenericFold` even when the term is constant along a reduced axis)
# and along every kept axis `r` spans, and 1 along kept axes `r` is constant on
# so writing a narrower output that reads `Stat(r)` never narrows a wider tile.
function fold_shape(c::Context, r)
    p = sweep_axis(c.s)
    reduced = something(fold_tiles(c, r), Int[])
    spans = fold_tile_spans(c, r)
    ntuple(q -> (q == p || q in reduced || spans[q]) ? tile(c)[q] : 1, length(c.s.tiling))
end

# A fold's state is named by its place among the group's reductions, not by its
# value: value numbers differ between groups that are alike, and a name that
# held one would give each such group a kernel of its own.
function fold_accumulators!(st, c::Context, r, sums)
    f, A, place = fold_of(c, r), accumulator(c, r), findfirst(==(r), c.g.reductions)
    sums === nothing || return sum_accumulators!(st, c, f, c.g.terms[r], sums, sweep_axis(c.s), Symbol(:acc_, place))
    acc = state_symbols(place, f, A)
    init_state!(st, acc, f, A, fold_shape(c, r))
    acc
end

function fold_step!(k, st, c::Context, r, sums, acc, scope, valid, @nospecialize(indices))
    f, A, term = fold_of(c, r), accumulator(c, r), c.g.terms[r]
    sums === nothing || return sum_step!(k, st, c, f, term, sums, acc, scope, valid, indices, sweep_axis(c.s))
    x = as_accumulator(st, scope[term], A, term_eltype(term, c.g), fold_shape(c, r))
    accumulate_elements!(st, f, A, acc, x, valid)
end

function fold_state!(st, c::Context, r, sums, acc)
    sums === nothing || return sum_state(c, fold_of(c, r), c.g.terms[r], sums, acc, sweep_axis(c.s))
    dims = fold_tiles(c, r)
    reduce_state!(st, fold_of(c, r), accumulator(c, r), acc, dims === nothing ? sweep_axis(c.s) : Tuple(dims))
end

phase_roots(c::Context, phase, sums) = unique(Term[x for r in phase for x in step_roots(c, fold_of(c, r), c.g.terms[r], sums[r])])

# Folds whose swept axis is shared among blocks: per phase, a launch of
# partial states (each block summing a chunk of the swept axis; a product's
# sums too, which is split-K) and a merge. A schedule whose folds reduce every
# tile axis has each tile on its own block instead. Then the outputs, and the
# partial states of folds over other axes, one tile per block.
function split_kernels(c::Context, workspaces, slots)
    kernels = TileKernel[]
    full = length(swept(c.s)) == length(c.s.tiling)
    earlier = Int[]
    for phase in reduction_phases(c)
        if full
            k = TileKernel("partial states", (); uses_occupancy = true)
            indices, k.grid = tile_indices!(k.body, c)
            names = Dict{Term, Any}()
            load_folds!(k, k.body, c, earlier, names, indices, workspaces)
            for (r, state) in tile_states!(k, k.body, c, phase, names, indices)
                slot, slots[r] = slot_expr(indices, eachindex(c.s.tiling), tile_counts(c, eachindex(c.s.tiling)))
                store_partial!(k, k.body, c, r, state, indices, slot, slots[r], workspaces)
            end
            push!(kernels, k)
        else
            push!(kernels, split_phase_kernel(c, phase, earlier, workspaces, slots))
        end
        append!(kernels, merge_kernels(c, phase, slots, workspaces))
        append!(earlier, phase)
    end
    ms = statistic_outputs(c)
    if !isempty(ms)
        k = TileKernel("outputs at the folds' positions", ())
        indices, k.grid, _, _ = block_indices!(k.body, c)
        names = Dict{Term, Any}()
        load_folds!(k, k.body, c, earlier, names, indices, workspaces)
        emit_tiles!(k, k.body, c, terms_of(c, ms), names, indices...; planar = false)
        store_values!(k, k.body, c, ms, names, indices...)
        push!(kernels, k)
    end
    outputs = full_outputs(c)
    partial = partial_folds(c)
    if !isempty(outputs) || !isempty(partial) || !isempty(keyed_folds(c))
        k = TileKernel("outputs", ())
        indices, k.grid = tile_indices!(k.body, c)
        names = Dict{Term, Any}()
        load_folds!(k, k.body, c, earlier, names, indices, workspaces)
        emit_tiles!(k, k.body, c, terms_of(c, outputs), names, indices...; planar = false)
        store_values!(k, k.body, c, outputs, names, indices...)
        scatter_tiles!(k, k.body, c, keyed_folds(c), names, indices)
        for (r, state) in tile_states!(k, k.body, c, partial, names, indices)
            axes = fold_tiles(c, r)
            slot, slots[r] = slot_expr(indices, axes, tile_counts(c, axes))
            store_partial!(k, k.body, c, r, state, indices, slot, slots[r], workspaces)
        end
        push!(kernels, k)
    end
    kernels
end

# One phase of a split schedule: blocks over the kept tiles and the splits,
# each summing its chunk of the swept axis into partial states.
function split_phase_kernel(c::Context, phase, earlier, workspaces, slots)
    k = TileKernel("partial states", (); uses_occupancy = true, uses_workers = true)
    st = k.body
    indices, grid, _, _ = block_indices!(st, c; limit = 2)
    push!(st, :(part = $(ct.bid)($(length(grid) + 1))))
    k.grid = (grid..., c.s.splits)
    p = sweep_axis(c.s)
    at(t) = step_indices(c.s, indices, t)
    names = Dict{Term, Any}()
    load_folds!(k, st, c, earlier, names, at(:(Int32(1))), workspaces)
    sums = phase_sums(c, phase)
    shared = shared_sums(c, phase, sums)
    stepping = filter(r -> !haskey(shared, r), phase)
    accumulators = Dict(r => fold_accumulators!(st, c, r, sums[r]) for r in stepping)
    for (r, (R, places)) in shared
        accumulators[r] = [accumulators[R][1]; accumulators[R][places]]
    end
    chunk = cld(sweeps(c.s), c.s.splits)
    t = gensym(:t)
    loop = Any[]
    valid = has_elementwise_fold(c, stepping) ? valid_mask!(loop, c, at(t)[p]) : nothing
    scope = copy(names)
    classes = mask_classes(k, c, stepping, p, indices, sweeps(c.s))
    if classes === nothing
        roots = phase_roots(c, stepping, sums)
        step_c = with_offsets(c)
        hoist_offsets!(k, loop, step_c, roots, at(t); known = s -> haskey(scope, s))
        emit_tiles!(k, loop, step_c, roots, scope, at(t)...)
        foreach(r -> fold_step!(k, loop, step_c, r, sums[r], accumulators[r], scope, valid, at(t)), stepping)
    else
        k.name *= ", folds stepping by their masks"
        class_steps!(k, loop, c, classes, sums, accumulators, scope, valid, at(t), t)
    end
    live = live_steps(k, c, stepping, p, indices, sweeps(c.s))
    lo, hi = live === nothing ? (:(Int32(1)), :(Int32($(sweeps(c.s))))) : live
    live === nothing || (k.name *= ", masked steps skipped")
    any(r -> fold_of(c, r) isa Relative{Exponential}, phase) && (k.name *= ", online softmax")
    push!(st, :(for $t in max($lo, (part - Int32(1)) * Int32($chunk) + Int32(1)):min($hi, part * Int32($chunk), Int32($(sweeps(c.s))))
        $(loop...)
    end))
    for r in phase
        state = fold_state!(st, c, r, sums[r], accumulators[r])
        slots[r] = c.s.splits
        store_partial!(k, st, c, r, state, at(:(Int32(1))), :part, c.s.splits, workspaces)
    end
    k
end

# Complete folds from their partial states: each block merges every slot of a
# tile of the kept extents, all slots in one step where they fit.
function merge_kernel(c::Context, rs, slots, workspaces)
    kept = partial_kept_tiles(c, first(rs))
    extents = [c.s.tiling[q].extent for q in kept]
    width = min(nextpow(2, slots), FULL_TILE_ELEMENTS)
    budget = max(1, 2048 ÷ width)
    tiles_m = map(extents) do e
        m = min(nextpow(2, e), budget)
        budget = max(1, budget ÷ m)
        m
    end
    counts = cld.(extents, tiles_m)
    k = TileKernel("merge", (prod(counts; init = 1),))
    st = k.body
    idx = linear_indices!(st, counts, :merge_)
    shape = (tiles_m..., width)
    lanes = (map(_ -> 1, tiles_m)..., width)
    for r in rs
        f, A = fold_of(c, r), accumulator(c, r)
        acc = state_symbols(findfirst(==(r), c.g.reductions), f, A)
        init_state!(st, acc, f, A, shape)
        t = gensym(:t)
        loop = Any[]
        valid = gensym(:valid)
        push!(loop, :($valid = $(lanes_inside(width, slots, lanes, t))))
        loaded = map(eachindex(acc)) do j
            name = gensym(:part)
            sym = argument!(k, partial_spec!(c, r, j, slots, workspaces))
            push!(loop, :($name = $(tile_load)($sym; index = ($(idx...), $t), shape = $shape, padding_mode = $(ct.PaddingMode.Zero))))
            name
        end
        combine!(loop, f, A, acc, loaded, valid)
        push!(st, :(for $t in Int32(1):Int32($(cld(slots, width)))
            $(loop...)
        end))
        state = reduce_state!(st, f, A, acc, length(shape))
        stat = observe!(st, f, A, c.g.values[r].eltype, state)
        v, spec = fold_spec!(c, r, workspaces)
        full_tiles = ntuple(i -> i in kept ? tiles_m[findfirst(==(i), kept)] : 1, length(c.s.tiling))
        full_index = ntuple(i -> i in kept ? idx[findfirst(==(i), kept)] : :(Int32(1)), length(c.s.tiling))
        push!(st, store_nd(argument!(k, spec), v, full_tiles, full_index, :(reshape($stat, $full_tiles))))
    end
    k
end

# One merge per set of kept tile axes and slot count among `rs`.
function merge_kernels(c::Context, rs, slots, workspaces)
    groups = Dict{Tuple{Vector{Int}, Int}, Vector{Int}}()
    for r in rs
        push!(get!(groups, (partial_kept_tiles(c, r), slots[r]), Int[]), r)
    end
    [merge_kernel(c, groups[key], key[2], workspaces) for key in sort!(collect(keys(groups)))]
end

# A scan's sweep: each block owns a tile of the kept axes and sweeps the
# scanned axis a tile at a step, in the scans' direction, carrying each lane's
# state. At each step every fold of the group, in phase order, lifts its
# elements, the lanes past the extent at the identity. A scan scans them along
# the tile and combines its carry before each prefix (see `scan_state!`), and
# the members after it read the prefixes there; a fold along the scanned axes
# accumulates lane by lane, as a streamed fold does, and is stored after the
# sweep.
function scan_kernel(c::Context)
    g = c.g
    k = TileKernel("scan", (); uses_occupancy = true)
    st = k.body
    indices, k.grid, _, _ = block_indices!(st, c)
    p = sweep_axis(c.s)
    n = sweeps(c.s)
    reverse = any(r -> g.values[r].scan !== nothing && g.values[r].scan.reverse, g.reductions)
    folds = sort(g.reductions; by = r -> (g.phase[r], r))
    scanned(r) = g.values[r].scan !== nothing
    states = Dict(map(folds) do r
        f, A = fold_of(c, r), accumulator(c, r)
        acc = state_symbols(findfirst(==(r), g.reductions), f, A)
        init_state!(st, acc, f, A, scanned(r) ? Base.setindex(tile(c), 1, p) : tile(c))
        r => acc
    end)
    s, t = gensym(:s), gensym(:t)
    loop = Any[reverse ? :($t = Int32($(n + 1)) - $s) : :($t = $s)]
    at = step_indices(c.s, indices, t)
    valid = valid_mask!(loop, c, t)
    names = Dict{Term, Any}()
    for r in folds
        f, A, term = fold_of(c, r), accumulator(c, r), g.terms[r]
        emit_tiles!(k, loop, c, [term], names, at...)
        x = as_accumulator(loop, names[term], A, term_eltype(term, g), tile(c))
        if scanned(r)
            prefixes = scan_state!(loop, f, A, states[r], lift!(loop, f, A, x, valid), p, reverse, tile(c))
            names[Stat(r)] = observe!(loop, f, A, g.values[r].eltype, prefixes)
        else
            accumulate_elements!(loop, f, A, states[r], x, valid)
        end
    end
    emit_tiles!(k, loop, c, terms_of(c, g.outputs), names, at...)
    store_values!(k, loop, c, [m for m in members(g) if g.values[m].stored && (scanned(m) || m in g.outputs)], names, at...)
    push!(st, :(for $s in Int32(1):Int32($n)
        $(loop...)
    end))
    stats = Dict{Term, Any}()
    for r in folds
        scanned(r) && continue
        f, A = fold_of(c, r), accumulator(c, r)
        stats[Stat(r)] = observe!(st, f, A, g.values[r].eltype, reduce_state!(st, f, A, states[r], p))
    end
    store_values!(k, st, c, [r for r in folds if !scanned(r) && g.values[r].stored], stats, step_indices(c.s, indices, :(Int32(1)))...)
    k
end

# A recurrence's group: a block per tile of its parallel axes, stepping
# along the states' axis with each state's tile, from its last position for
# states carried in reverse. Each step computes each member but the states
# as a tile, reading the states and the members before it from the tiles it
# holds; then stores those stored, the states among them where they are,
# and carries the values the states are carried from, the last. A member of
# the last step alone, as the state the steps leave, is computed and stored
# at the last. A step that stores the state before reading it ran 3.4 times
# as long (2.1 ms against 0.63 for chunked gated DeltaNet's at T 1024, H 32),
# its stores waited on.
function recurrence_kernel(c::Context)
    k = TileKernel("recurrence", (); uses_occupancy = true)
    st = k.body
    indices, k.grid, _, _ = block_indices!(st, c)
    states = [m for m in c.g.outputs if c.g.values[m].carried !== nothing]
    from = Dict(m => c.g.values[m].carried.from.value for m in states)
    p = only(swept(c.s))
    n = length(c.g.domain)
    # A member's tile lies along the axes its placement mentions, one step.
    along(m) = [only(q for q in 1:n if mentions(e, q)) for e in c.g.placement[m]]
    shape(m) = ntuple(q -> q != p && q in along(m) ? tile(c)[q] : 1, n)
    as_tile(m, x) = converted_tile(c.g.values[m].eltype, :($(ct.broadcast_to)($(tile_of(x)), $(shape(m)))))
    steps = c.s.tiling[p].extent
    reverse = c.g.values[first(states)].carried.reverse
    first_step = copy(indices)
    first_step[p] = :(Int32($(reverse ? steps : 1)))
    names = emit_tiles!(k, st, c, terms_of(c, states), Dict{Term, Any}(), first_step...)
    # Each value's tile, by the value: states that start alike, as an
    # LSTM's hidden state and cell from one array, have one term.
    held_states = Dict{Int, Tuple{Symbol, Vector{Int}, Tuple}}()
    tiles = Dict{Int, Symbol}()
    for m in states
        s = gensym(:state)
        push!(st, :($s = $(as_tile(m, names[c.g.terms[m]]))))
        held_states[m] = (s, along(m), shape(m))
        tiles[m] = s
    end
    t = gensym(:step)
    at = copy(indices)
    at[p] = t
    loop = Any[]
    held = Context(c.g, c.s, held_states, c.approx)
    members = [m for m in c.g.outputs if !(m in states)]
    # A member along none of the steps is of the last alone, computed and
    # stored there.
    once = [m for m in members if !any(e -> mentions(e, p), c.g.placement[m])]
    last = Any[]
    for m in members
        body = m in once ? last : loop
        names = emit_tiles!(k, body, held, [c.g.terms[m]], Dict{Term, Any}(), at...)
        x = gensym(:member)
        push!(body, :($x = $(as_tile(m, names[c.g.terms[m]]))))
        tiles[m] = x
        m in once || (held.held[m] = (x, along(m), shape(m)))
    end
    stored = [m for m in [members; states] if c.g.values[m].stored]
    foreach(m -> store_values!(k, m in once ? last : loop, c, [m], Dict{Term, Any}(c.g.terms[m] => tiles[m]), at...), stored)
    isempty(last) || push!(loop, :(if $t == Int32($(reverse ? 1 : steps))
        $(last...)
    end))
    foreach(m -> push!(loop, :($(tiles[m]) = $(tiles[from[m]]))), states)
    if reverse
        u = gensym(:count)
        push!(st, :(for $u in Int32(1):Int32($steps)
            $t = Int32($(steps + 1)) - $u
            $(loop...)
        end))
    else
        push!(st, :(for $t in Int32(1):Int32($steps)
            $(loop...)
        end))
    end
    k
end

# The kernels of a schedule; a fold by key in `held` starts from what its
# storage holds, with no launch before its elements. A fold a transposed
# sweep adds into is in a workspace when it is not stored, and what reads it
# is computed after the sweep, in the schedule's own orientation.
function schedule_kernels(c::Context, workspaces; held::Vector{Int} = Int[])
    plain, c = c, transposing(c)
    added = added_folds(c)
    foreach(r -> fold_spec!(c, r, workspaces), added)
    late = late_outputs(c)
    after = isempty(late) ? TileKernel[] : [late_kernel(plain, late, added, workspaces)]
    initial = [initial_states_kernel(c, r) for r in [keyed_folds(c); added] if !(r in held)]
    c.s.sketch === :pointwise && return [initial; pointwise_kernel(c)]
    c.s.sketch === :scan && return [scan_kernel(c)]
    c.s.sketch === :recurrence && return [recurrence_kernel(c)]
    slots = Dict{Int, Int}()
    kernels = c.s.sketch in (:resident, :streamed) || (c.s.sketch === :product && c.s.splits == 1) ?
        unsplit_kernel(c, workspaces, slots) : split_kernels(c, workspaces, slots)
    with_before([initial; kernels; merge_kernels(c, filter(!in(added), partial_folds(c)), slots, workspaces); after], workspaces)
end

function tile_array(buffer::CuArray{T}, spec::ArgSpec) where {T}
    if spec.pack > 1
        r = spec.pack
        ptr = reinterpret(Ptr{UInt8}, pointer(buffer)) + spec.offset ÷ r
        sizes = (spec.sizes[1] ÷ r, spec.sizes[2:end]...)
        strides = (1, (spec.strides[2:end] .÷ r)...)
        return ct.TileArray(ptr, Int32.(sizes), Int32.(strides))
    end
    S = kernel_eltype(T)
    ptr = reinterpret(Ptr{S}, pointer(buffer)) + spec.offset * sizeof(S)
    ct.TileArray(ptr, Int32.(spec.sizes), Int32.(spec.strides))
end

struct BuiltTiles
    schedule::Any
    kernels::Vector{TileKernel}
end

function Base.show(io::IO, b::BuiltTiles)
    print(io, "cuTile ", b.schedule, ": ", join((string(k.name, " grid ", k.grid) for k in b.kernels), "; "))
end

"""
A claim's kernels as emitted for a group, with their functions, and the
group's values by their number in its structure (see
`Tempest.Compiler.Implement.numbering`): the ids its kernels' arguments name.
"""
struct Emitted
    kernels::Vector{TileKernel}
    workspaces::Dict{Any, Workspace}
    functions::Vector{Any}
    numbers::Dict{Int, Int}
end

"""
The kernels of each claim emitted, by what emitting reads: what the group's
are derived from (`derived`), the claim, and the folds by key that start
where their contents are. Groups alike, as a model's layers are, emit and
define their kernels once, each launching them on its own values. A kernel's
function is defined once, for its key: its compiled kernel (`FUNCTIONS`) is
kept by it, the code it calls named in the key it was emitted for.
"""
const EMITTED = Tempest.Compiler.SessionTable{Tuple{Vector{Any}, Vector{Any}, Vector{Int}, Bool}, Emitted}()

# Schedule key stripped of compiler hints (`occupancy` and `options.workers`),
# which are passed to `cuTile.tile_job` so variants differing only in hints
# share one generated Julia function and one inferred `MethodInstance`.
emitted_key(s::TileSchedule) = schedule_key(without_hints(s))

# Schedules that spilled to local memory in this session, keyed by group
# structure and non-tile schedule parameters (including occupancy): each entry
# is `(tiles, workers)`, ruling out any schedule with the same parameters whose
# tiles are strictly larger and with no more worker warps.
struct SpillList
    lock::ReentrantLock
    entries::Vector{Tuple{Vector{Int}, Int}}
end

SpillList() = SpillList(ReentrantLock(), Tuple{Vector{Int}, Int}[])

const SPILLED = Tempest.Compiler.SessionTable{Vector{Any}, SpillList}()

function spill_key(g::GroupView, s::TileSchedule)
    Any[derived(g), s.sketch, Any[(Tuple(ax.axes), ax.extent, ax.reduced, ax.chunk) for ax in s.tiling],
        s.splits, s.occupancy, s.swizzle, s.precision, s.options.transposes, s.options.inner]
end

spill_entry(s::TileSchedule) = (Int[ax.tile for ax in s.tiling], something(s.options.workers, DEFAULT_WORKERS))

function spilled_already(g::GroupView, s::TileSchedule)
    list = get(SPILLED, spill_key(g, s), nothing)
    list === nothing && return false
    tiles, workers = spill_entry(s)
    # Only dominate strictly larger tiles (so the exact same schedule can still
    # supply its cached `built` as a least-spilling fallback if every claim
    # spills). For a product, a depth below 32 (e.g. K=16) can lower to a
    # different pipeline schedule than K>=32, so only dominate larger K when
    # stiles[2] >= 32.
    product = s.sketch === :product
    @lock list.lock any(list.entries) do (stiles, sworkers)
        length(tiles) == length(stiles) &&
            workers <= sworkers &&
            any(i -> tiles[i] > stiles[i], eachindex(tiles)) &&
            all(eachindex(tiles)) do i
                product && i == 2 && stiles[i] < 32 ? tiles[i] == stiles[i] : tiles[i] >= stiles[i]
            end
    end
end

# Local-memory bytes/thread above which a built kernel is refused as a register
# spill. Small frames (≤ 96 B/thread, e.g. 32–72 B from tileiras scratch slots,
# sin/gather ABI, or minor prologue/epilogue spills) are common on small tiles
# and often run faster than forcing a smaller tile or extra worker warps
# (Float32 full-precision 64×128×16 at 72 B is 1.6× faster on 1024³ than
# zero-spill 64×64×16); true inner-loop register spills are ≥ 120–1672 B/thread.
const SPILL_THRESHOLD = 96

# Minimum product output tile area (M×N lanes) whose spill monotonically implies
# strictly larger tiles will spill: below 1024 lanes (e.g. 8×32 or 16×16),
# tileiras can unroll aggressively and spill where larger tiles do not.
const SPILL_MONOTONE_AREA = 1024

function record_spill!(g::GroupView, s::TileSchedule)
    s.sketch === :product && s.tiling[1].tile * s.tiling[3].tile < SPILL_MONOTONE_AREA && return nothing
    list = get!(() -> SpillList(), SPILLED, spill_key(g, s))
    entry = spill_entry(s)
    @lock list.lock (entry in list.entries || push!(list.entries, entry))
    nothing
end

# A fold by key in the storage of the contents it starts from (see
# `Tempest.Compiler.storage`) starts from them there.
function build_claim(::cuTileGenerator, claim::Claim, target, g::GroupView, buffers, _)
    check_spill = !(claim.schedule.sketch === :product && named_tile() !== nothing)
    check_spill && spilled_already(g, claim.schedule) &&
        throw(Implement.SpillFallback("cuTile kernel ruled out: a smaller tile of this schedule spilled to local memory", nothing, 0))
    approx = Tempest.Compiler.permits_rewrites(target)
    c = Context(g, claim.schedule; approx)
    held = filter(r -> g.values[r].into isa Load && Tempest.Compiler.same_storage(buffers[g.values[r].into.value], buffers[r]), keyed_folds(c))
    order = numbering(g)
    numbers = Dict(v => k for (k, v) in enumerate(order))
    key = (derived(g), emitted_key(claim.schedule), sort!([numbers[r] for r in held]), approx)
    asked = Tempest.Compiler.session()
    e = get(EMITTED, key, nothing)
    if e === nothing
        workspaces = Dict{Any, Workspace}()
        kernels = schedule_kernels(c, workspaces; held)
        e = get!(EMITTED, key, Emitted(kernels, workspaces, Any[Tempest.Compiler.GeneratedSource(source(k)) for k in kernels], numbers), asked)
    end
    try
        launch_kernels(e, order, buffers, claim.schedule, target; check_spill,
            recomputing = claim.schedule.sketch === :product && has_recomputed_sweep(c))
    catch err
        err isa Implement.SpillFallback && record_spill!(g, claim.schedule)
        rethrow()
    end
end

# The kernels of `e` launched on the values of a group whose `numbering` is
# `order`.
function launch_kernels(e::Emitted, order, buffers, schedule, target; check_spill::Bool = true, recomputing::Bool = false)
    value(v) = order[e.numbers[v]]
    # Of each workspace's element type: a table of `Any`, filled by a loop, so
    # that it is made by code compiled once whatever the types.
    scratch = Dict{Any, Any}()
    for (key, w) in e.workspaces
        scratch[key] = CuArray{w.eltype}(undef, w.length)
    end
    built = Tempest.Compiler.concurrently(eachindex(e.kernels), target) do i
        k, f = e.kernels[i], e.functions[i]
        # Of whatever type each one's spec makes it (see `field_at`).
        arrays = Any[tile_array(spec.buffer isa Int ? buffers[value(spec.buffer)] : scratch[spec.buffer], spec) for spec in k.args]
        occupancy, workers = kernel_hints(k, schedule)
        launch = tile_launch(f, arrays, k.grid, occupancy, workers)
        spilled = check_spill ? local_bytes(launch.fun) : 0
        # A non-product schedule's heuristic occupancy hint (e.g. resident
        # occupancy 8 capping threads to 32 registers) can force spills;
        # step it down before refusing the schedule.
        while spilled > 0 && k.uses_occupancy && schedule.sketch !== :product && occupancy !== nothing
            occupancy = occupancy > 1 ? occupancy ÷ 2 : nothing
            launch = tile_launch(f, arrays, k.grid, occupancy, workers)
            spilled = local_bytes(launch.fun)
        end
        # A recomputing product at default worker warps (4) that spills past
        # `SPILL_THRESHOLD` can often fit cleanly in 8 worker warps (doubling
        # the CTA register file) without architecture-fitted static budget
        # constants; try 8 before refusing the schedule.
        widened = false
        if spilled > SPILL_THRESHOLD && k.uses_workers && recomputing &&
                occupancy === nothing && workers === nothing && named_options() === nothing
            launch8 = tile_launch(f, arrays, k.grid, occupancy, 8)
            spilled8 = local_bytes(launch8.fun)
            if spilled8 < spilled
                launch, spilled, widened = launch8, spilled8, true
            end
        end
        # Where each value's array starts among the parameters: after the
        # kernel function's captured values and the arrays before it.
        at = length(flatten!(Any[], f))
        places = Place[]
        for (spec, a) in zip(k.args, arrays)
            if spec.buffer isa Int
                v = value(spec.buffer)
                ptr = UInt(getfield(a, :ptr))
                push!(places, Place(at + 1, v, ptr - reinterpret(UInt, pointer(buffers[v])), UInt(1) << min(7, trailing_zeros(ptr))))
            end
            at += length(flatten!(Any[], a))
        end
        (launch, places, spilled, widened)
    end
    shown = any(b -> b[4], built) ?
        TileSchedule(schedule.sketch, schedule.tiling, schedule.splits, schedule.occupancy, schedule.swizzle, schedule.precision,
            ProductOptions(8, schedule.options.transposes, schedule.options.inner)) :
        schedule
    result = (TileRun(first.(built), getindex.(built, 2), (scratch, buffers)), BuiltTiles(shown, e.kernels))
    max_spill = maximum(b -> b[3], built; init = 0)
    if max_spill > SPILL_THRESHOLD
        worst = argmax(b -> b[3], built)
        regs = register_count(worst[1].fun)
        throw(Implement.SpillFallback("cuTile kernel spilled $max_spill bytes/thread to local memory ($regs registers/thread)", result, max_spill))
    end
    result
end

"""
An array's address among a launch's parameters: its box, its value, its
offset in bytes, and the alignment of the address it was built on, which
its kernel was compiled for (cuTile's arrays state it in their type).
"""
struct Place
    box::Int
    value::Int
    offset::UInt
    align::UInt
end

"The launches of a claim's kernels, in order, the places of the values' arrays among each one's parameters, and what they read kept alive."
struct TileRun
    launches::Vector{TileLaunch}
    places::Vector{Vector{Place}}
    keep::Any
end

(r::TileRun)() = (foreach(l -> l(), r.launches); nothing)

Tempest.Compiler.Implement.repoints(::TileRun) = true

function Tempest.Compiler.Implement.repoint!(r::TileRun, value, buffer)
    for (l, places) in zip(r.launches, r.places), p in places
        p.value == value || continue
        box = l.boxes[p.box]
        to = reinterpret(UInt, pointer(buffer)) + p.offset
        to % p.align == 0 || error("a cuTile kernel built for $(Int(p.align))-byte aligned storage of %$value was pointed at an address aligned less")
        box[] = reinterpret(typeof(box[]), to)
    end
    r
end
