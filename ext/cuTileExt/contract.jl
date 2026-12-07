# The product sketch: reduction groups whose sums are of bilinear products
# (`Tempest.Compiler.Implement.product_axes`), tiled in the order M, K, N,
# batch, so that each factor's tile is in matrix order and the fold algebra's
# product rule applies.

# The depth of each step of a product's sum, measured best for the class; a
# schedule's options may name another for the products inside a recomputed
# fold (`product_variants`).
product_step(precision, T) = T === Float32 && precision === :full ? 16 : 32

full_precision(target, T) = T === Float32 && target.precision === :full

# The tiles searched. The tile is found on the device in stages, tinygrad's
# BEAM search at width one (each output tile at the class's depth, then the
# best one's variants), and kept in the tuning record. Full-precision Float32
# products run far below the tensor cores' rates and favour small tiles,
# TF32 and half ones large; a decoding step's projection, of few columns,
# steps 128 deep, as Vallmo's kernel does; a product whose factor recomputes
# a fold, attention's scores, does that work once per step and block, so it
# keeps its rows in one tile.
product_outputs(target, T; recomputing) = recomputing ? (full_precision(target, T) ? ((64, 64), (64, 128), (32, 64), (32, 32)) : ((128, 128), (64, 128), (64, 64))) :
    full_precision(target, T) ? ((64, 64), (128, 64), (64, 128), (32, 64)) : ((128, 128), (128, 64), (64, 128), (64, 64))
product_depths(target, T; recomputing) = full_precision(target, T) ? (16, 32) : recomputing ? (16, 32, 64) : (32, 64, 128)

# A tile within a product's extents.
fitted((tm, tn, tk), m, n, k) = (min(tm, nextpow(2, m)), min(tn, nextpow(2, n)), min(tk, nextpow(2, k)))

# The tiles the search begins with: every output tile at the default depth.
function product_tiles(target, T, m, n, k; recomputing)
    named = named_tile()
    tiles = named === nothing ? [(tm, tn, product_step(target.precision, T)) for (tm, tn) in product_outputs(target, T; recomputing)] : [named]
    unique(fitted(t, m, n, k) for t in tiles)
end

# What the product sketch needs of a group beyond its axes: the type of its
# factors, the folds recomputed inside its sum, and whether every fold's partial
# states merge across splits (plain sums and exponential online-softmax folds);
# nothing when the group is no product.
function product_facts(target, g::GroupView)
    target isa CUDATarget && g.kind === :reduction || return nothing
    folds = [g.values[r].fold for r in g.reductions]
    all(r -> g.phase[r] == 1, g.reductions) && all(f -> f isa Union{SumFold, Relative}, folds) || return nothing
    # The factors of the first fold that is a product: a fold of weights
    # alone, such as a log-sum-exp beside attention's weighted sum, has none.
    first_product = findfirst(r -> product_factors(g.values[r].fold, g.terms[r]) !== nothing, g.reductions)
    first_product === nothing && return nothing
    with_product = g.reductions[first_product]
    c = Context(g, TileSchedule(:product, TileAxis[], 1, nothing, 0, :full))
    recomputed = [s for r in g.reductions for s in subterms((g.terms[r],)) if s isa Recomputed]
    (T = product_eltype(c, product_factors(g.values[with_product].fold, g.terms[with_product])), recomputed)
end

# The type a product of factors `x` and `y` runs in: a half type when either
# is one, read through its conversion to Float32, since the other then rounds
# to it (see `accumulate_product!`). Priced and tiled by its first factor
# alone, BFloat16 attention's backward at full precision, whose first product
# weighs a Float32 probability, was estimated at 3570 μs and measured at 320.
function product_eltype(c::Context, (x, y))
    Tx, Ty = term_eltype(product_factor(c, x), c.g), term_eltype(product_factor(c, y), c.g)
    Tx <: HalfFloat || !(Ty <: HalfFloat) ? Tx : Ty
end

# How many ways the sum of tile `(tm, tn, tk)` over `tiling` (M, K and N, then
# the grid's axes and those swept in turn) splits among blocks: a grid of few
# output tiles leaves the device idle, so the summed axis is split among
# blocks (split-K), merging the partial sums in a second launch.
function product_split(tiling, tm, tn, tk, splittable)
    M, K, N = tiling[1:3]
    blocks = cld(M.extent, tm) * cld(N.extent, tn) * prod((ax.extent for ax in tiling[4:end] if !ax.reduced); init = 1)
    k = K.extent * prod((ax.extent for ax in tiling[4:end] if ax.reduced); init = 1)
    splittable && blocks < SPLIT_KEPT_BLOCKS[1] ? split_count(k, tk, blocks) : 1
end

# Per-block register-file capacity of a cuTile CTA: each thread has at most
# 255 32-bit registers in PTX (1020 bytes), and tileiras assigns `workers`
# warps of 32 threads (defaulting to 4 worker warps = 128 threads ≈ 128 KB;
# 8 worker warps = 256 threads ≈ 255 KB). Used as a pre-build filter to skip
# tiles sure to spill before invoking tileiras; the built kernel's driver
# local-memory attribute (`local_bytes`) is the exact check.
const DEFAULT_WORKERS = 4
const PRODUCER_WARPS = 4
const WARP_SIZE = 32
const MAX_REGS_PER_THREAD = 255
const SM_REGISTER_BYTES = 65536 * 4
cta_register_bytes(workers) = something(workers, DEFAULT_WORKERS) * WARP_SIZE * MAX_REGS_PER_THREAD * 4

# A gathered load materializes extra per-lane address state: an elementwise
# gather holds both an Int32 lane index and a 64-bit pointer per lane, while a
# dynamic-offset `View` (such as a paged KV block whose base offset is loaded
# from a table at runtime) keeps live index/base registers alongside the tile.
load_lane_bytes(c::Context, t::Load) =
    value_elem_bytes(c.g.values[t.value]) + (gathers(t) ? (load_view(c, t.value, t.index) === nothing ? sizeof(Int32) + sizeof(Ptr{Cvoid}) : sizeof(Int32)) : 0)

# Whether a product schedule lowers its main product to full-precision Float32
# CUDA-core FFMA (rather than Tensor Core MMA for half types or TF32).
function product_full_precision(c::Context)
    c.s.precision === :full || return false
    g = c.g
    first_product = findfirst(r -> product_factors(g.values[r].fold, g.terms[r]) !== nothing, g.reductions)
    first_product === nothing && return false
    r = g.reductions[first_product]
    product_eltype(c, product_factors(g.values[r].fold, g.terms[r])) === Float32
end

is_pre_hopper(target::CUDATarget) =
    CUDACore.functional() && CUDACore.capability(target.device === nothing ? CUDACore.device() : CUDACore.CuDevice(target.device)) < v"9.0"

has_recomputed_sweep(c::Context) =
    any(r -> any(t -> t isa Recomputed, subterms((c.g.terms[r],))), c.g.reductions)

# Effective CTA register budget for a product schedule:
# - Scales down when `occupancy > 1` splits the SM's 65,536 registers across
#   resident CTAs (each carrying `workers` worker warps plus producer warps).
# - Full-precision Float32 sweeps lower `muladd` to CUDA-core FFMA instead of
#   Tensor Core MMA, holding operand fragments in registers (~3/8 of the CTA
#   register file at K ≤ 16, and 1/4 when K > 16 unrolls FFMA operands across
#   the accumulator).
# - Narrow half/TF32 recomputing sweeps (`min(M, N) < 16` with `K > 16`, such
#   as GQA decode) pad both inner and outer `muladd` tiles to 16 and keep their
#   operands in registers, tightening the sweep budget to 3/16 of the CTA file.
# - On pre-Hopper architectures (Ampere/Ada, < sm_90, without TMA/WGMMA),
#   `mma.sync` holds fragments in thread registers: sweeps recomputing a fold
#   take the 3/8 sweep budget, and fused epilogues take half the CTA budget.
function product_register_limit(c::Context; sweep::Bool = true, pre_hopper::Bool = false)
    w = something(c.s.options.workers, DEFAULT_WORKERS)
    occ = something(c.s.occupancy, 1)
    raw = cta_register_bytes(w)
    limit = occ > 1 ? min(raw ÷ occ, SM_REGISTER_BYTES * w ÷ ((w + PRODUCER_WARPS) * occ)) : raw
    if sweep && product_full_precision(c)
        limit = c.s.tiling[2].tile > 16 ? limit ÷ 4 : (limit * 3) ÷ 8
    elseif sweep && has_recomputed_sweep(c) && min(c.s.tiling[1].tile, c.s.tiling[3].tile) < 16 && c.s.tiling[2].tile > 16
        limit = (limit * 3) ÷ 16
    elseif pre_hopper
        if sweep && has_recomputed_sweep(c)
            limit = (limit * 3) ÷ 8
        elseif !sweep
            limit = limit ÷ 2
        end
    end
    limit
end

# Lanes of reduction `r`'s accumulator tile: the kept tile axes its term spans.
function stat_lanes(c::Context, r)
    spans = tile_spans(c, c.g.terms[r])
    prod(q -> spans[q] && !c.s.tiling[q].reduced ? tile(c)[q] : 1, eachindex(c.s.tiling); init = 1)
end

# Bytes of reduction `r`'s accumulator tiles as `sum_accumulators!` emits them:
# an exponential fold's running maximum and sum of weights span only the axes
# they depend on (e.g. queries), not the full M×N matrix tile. Each `muladd`
# accumulator occupies at least a 16×16 register tile in `tileiras`.
function accumulator_bytes(c::Context, r)
    f, body = fold_of(c, r), c.g.terms[r]
    sums = fold_sums(c, r)
    sums === nothing && return Float64(stat_lanes(c, r) * sizeof(accumulator(c, r)))
    p = sweep_axis(c.s)
    P = step_plane(c, f, body, p)
    bytes = sum(sums; init = 0.0) do (term, product)
        product === nothing ? Float64(prod(summed_shape(c, P, term, p); init = 1) * sizeof(term.eltype)) :
            Float64(max(tile(c)[product[3]], 16) * max(tile(c)[product[4]], 16) * sizeof(Float32))
    end
    if f isa Relative{Exponential}
        y = first(shifted_parts(c, body))
        bytes += prod(summed_shape(c, P, y, p); init = 1) * sizeof(shifted_type(c, f, body))
    end
    bytes
end

# Bytes of a recomputed fold's output tile: when the inner fold accumulates a
# bilinear product (`muladd`), its accumulator occupies at least a 16×16
# register tile in `tileiras`, matching `accumulator_bytes`.
function recomputed_output_bytes(c::Context, t::Recomputed)
    e = fold_context(c, t)
    product = bilinear_over(e, c.g.values[t.value].fold, t.body, length(c.s.tiling) + 1)
    if product !== nothing
        return Float64(max(tile(e)[product[3]], 16) * max(tile(e)[product[4]], 16) * sizeof(Float32))
    end
    lanes = prod((any(k -> mentions(t, k), ax.axes) ? ax.tile : 1 for ax in c.s.tiling); init = 1)
    Float64(lanes * sizeof(c.g.values[t.value].eltype))
end

function recomputed_inner_bytes(c::Context, t::Recomputed, seen_loads::Set{Any}, seen_recomp::Set{Any})
    e = fold_context(c, t)
    bytes = 0.0
    for u in subterms((t.body,))
        if u isa Load
            key = (u.value, u.index, length(e.s.tiling))
            key in seen_loads && continue
            push!(seen_loads, key)
            lanes = prod((any(k -> mentions(u, k), ax.axes) ? ax.tile : 1 for ax in e.s.tiling); init = 1)
            bytes += lanes * load_lane_bytes(e, u)
        elseif u isa Recomputed
            rkey = (u.value, u.extents, length(e.s.tiling))
            rkey in seen_recomp && continue
            push!(seen_recomp, rkey)
            bytes += recomputed_output_bytes(e, u)
            bytes += recomputed_inner_bytes(e, u, seen_loads, seen_recomp)
        end
    end
    bytes
end

function product_sweep_bytes(c::Context)
    c = transposing(c)
    g, s = c.g, c.s
    n = length(g.domain)
    swept_axes = [a for ax in s.tiling if ax.reduced for a in ax.axes]
    acc = sum(g.reductions; init = 0.0) do r
        accumulator_bytes(c, r)
    end
    sweep_loads = 0.0
    hoisted_outputs = 0.0
    hoisted_inner = 0.0
    seen_recomp_loads = Set{Any}()
    seen_recomp = Set{Any}()
    for t in subterms([g.terms[r] for r in g.reductions])
        if t isa Load && mentions_within(t, n)
            sweep_loads += prod(spanned_shape(c, t); init = 1) * load_lane_bytes(c, t)
        elseif t isa Recomputed
            out_bytes = recomputed_output_bytes(c, t)
            if any(a -> mentions(t, a), swept_axes)
                sweep_loads += out_bytes + recomputed_inner_bytes(c, t, seen_recomp_loads, seen_recomp)
            else
                # A fold that does not move along the swept axis is hoisted
                # before the sweep loop: its result stays live across the sweep,
                # while hoisted inner sweeps run sequentially before it.
                hoisted_outputs += out_bytes
                hoisted_inner = max(hoisted_inner, recomputed_inner_bytes(c, t, Set{Any}(), Set{Any}()))
            end
        end
    end
    acc + hoisted_outputs + max(sweep_loads, hoisted_inner)
end

function product_epilogue_bytes(c::Context)
    outs = [m for m in c.g.outputs if !(m in c.g.reductions)]
    isempty(outs) && return 0.0
    bytes = 0.0
    seen_loads = Set{Any}()
    seen_recomp = Set{Any}()
    for s in subterms([c.g.terms[m] for m in outs])
        if s isa Stat
            bytes += stat_lanes(c, s.value) * sizeof(c.g.values[s.value].eltype)
        elseif s isa Load && mentions_within(s, length(c.g.domain))
            bytes += prod(spanned_shape(c, s); init = 1) * load_lane_bytes(c, s)
        elseif s isa Recomputed
            bytes += recomputed_output_bytes(c, s) + recomputed_inner_bytes(c, s, seen_loads, seen_recomp)
        end
    end
    bytes
end

product_fits(c::Context; pre_hopper::Bool = false) =
    product_sweep_bytes(c) <= product_register_limit(c; sweep = true, pre_hopper) &&
    product_epilogue_bytes(c) <= product_register_limit(c; sweep = false, pre_hopper)
product_footprint(c::Context) = max(product_sweep_bytes(c), product_epilogue_bytes(c))

# The claim under tile `(tm, tn, tk)`, its sum split `split` ways, over
# `tiling`; nothing when the generator cannot express the group over it.
function product_claim(g::GroupView, tiling, tm, tn, tk, split, precision; options = PLAIN, occupancy = nothing)
    M, K, N = tiling[1:3]
    t = [TileAxis(M.axes, M.extent, tm, false), TileAxis(K.axes, K.extent, tk, true), TileAxis(N.axes, N.extent, tn, false), tiling[4:end]...]
    s = TileSchedule(:product, t, split, occupancy, 8, precision, options)
    c = Context(g, s)
    all(r -> products_of(c, r), g.reductions) && any(r -> has_product(c, r), g.reductions) && expressible_over(c) ? Claim(s) : nothing
end

# A product commutes, so which factor's axes are the tile's rows is the
# schedule's: the claims of both orientations, the factors' order in the term
# deciding neither. The orientations differ in what a sweep can do: softcapped
# attention's backward (16 features, 70 positions, causal) adds its
# transposed folds keeping the keys as rows, 29.8 μs, and steps its folds by
# their masks keeping the queries, 61.3.
function product_claims(target, g::GroupView)
    facts = product_facts(target, g)
    facts === nothing && return Claim[]
    found = product_axes(g)
    found === nothing && return Claim[]
    M, N, K, B = found
    orientations = [(M, N), (N, M)]
    named = named_tile()
    if named !== nothing
        fits_as_named((R, C)) = fitted(named, axes_extent(g, R), axes_extent(g, C), axes_extent(g, K)) == named
        as_named = filter(fits_as_named, orientations)
        isempty(as_named) || (orientations = as_named)
    end
    reduce(vcat, [oriented_claims(target, g, facts, R, C, K, B) for (R, C) in orientations])
end

# `TEMPEST_PRODUCT_TILE=m,n,k`, for experiments: that one tile, with no
# variants.
function named_tile()
    text = get(ENV, "TEMPEST_PRODUCT_TILE", "")
    isempty(text) ? nothing : Tuple(parse.(Int, split(text, ",")))
end

axes_extent(g::GroupView, axes) = prod(k -> g.domain[k], axes; init = 1)

# The claims of a product whose tile rows are `M` and columns `N`.
function oriented_claims(target, g::GroupView, facts, M, N, K, B)
    m, n, k, b = axes_extent(g, M), axes_extent(g, N), axes_extent(g, K), axes_extent(g, B)
    max(m, n, k, b) < typemax(Int32) ÷ 2 || return Claim[]
    longest(axes) = axes[argmax(map(a -> g.domain[a], axes))]
    recomputing = !isempty(facts.recomputed)
    may_split = splittable(g, K)
    # The first tiling that yields claims: M, N and the batch collapsed into a
    # tile axis each, or the longest axis of M and of N tiled and every other
    # kept axis a grid axis. Summed axes the factors do not read as one
    # strided axis are swept in turn, the longest piece that is one tiled and
    # every other piece an index per step, as attention's backward sweeps
    # grouped heads.
    plain_found, plain_main = pieces(K, view_addresses(g), g.domain)
    split_k = split_gathered_axes(g, K)
    split_m = split_gathered_axes(g, M)
    split_n = split_gathered_axes(g, N)
    has_mn_gather = split_m !== nothing || split_n !== nothing
    mn_modes = has_mn_gather ? (:gathered, :collapsed, :uncollapsed) : (:collapsed, :uncollapsed)
    k_modes = if split_k !== nothing
        # Summed axes carrying a gather (such as a paged KV cache's page axis)
        # swept in turn at tile 1 let `view_of` emit block-offset strided tile
        # loads over the affine inner piece instead of lane-by-lane gathers.
        [split_k, (K, Vector{Int}[])]
    elseif plain_main == 0 || length(plain_found) == 1
        [(K, Vector{Int}[])]
    else
        [(K, Vector{Int}[]), (plain_found[plain_main], plain_found[1:end .!= plain_main])]
    end
    for (Kt, others) in k_modes, mode in mn_modes
        Mt, Nt, grid = if mode === :collapsed
            (M, N, isempty(B) ? Vector{Int}[] : [B])
        elseif mode === :gathered
            mt_axes = split_m === nothing ? M : first(split_m)
            nt_axes = split_n === nothing ? N : first(split_n)
            extra = vcat(split_m === nothing ? Vector{Int}[] : last(split_m), split_n === nothing ? Vector{Int}[] : last(split_n))
            g_axes = isempty(B) ? extra : vcat(extra, [B])
            (mt_axes, nt_axes, g_axes)
        else
            mt_axes, nt_axes = [longest(M)], [longest(N)]
            (mt_axes, nt_axes, [[a] for a in sort!([setdiff(M, mt_axes); setdiff(N, nt_axes); B])])
        end
        mt, nt, kt = axes_extent(g, Mt), axes_extent(g, Nt), axes_extent(g, Kt)
        tiling = [TileAxis(Mt, mt, 1, false), TileAxis(Kt, kt, 1, true), TileAxis(Nt, nt, 1, false)]
        append!(tiling, [TileAxis(a, axes_extent(g, a), 1, false) for a in grid])
        append!(tiling, [TileAxis(a, axes_extent(g, a), 1, true) for a in others])
        found = Claim[]
        opts = something(named_options(), PLAIN)
        for (tm, tn, tk) in product_tiles(target, facts.T, mt, nt, kt; recomputing)
            c = product_claim(g, tiling, tm, tn, tk, product_split(tiling, tm, tn, tk, may_split), target.precision;
                options = opts)
            c === nothing || push!(found, c)
        end
        if !isempty(found)
            if named_tile() === nothing
                pre_hopper = is_pre_hopper(target)
                fitting = filter(x -> product_fits(Context(g, x.schedule); pre_hopper), found)
                if isempty(fitting) && named_options() === nothing
                    # When no tile fits in default 4 worker warps, widen to 8
                    # worker warps (doubling the CTA register budget) before
                    # returning an oversized 4-warp tile that would spill.
                    widened = [Claim(TileSchedule(s.sketch, s.tiling, s.splits, s.occupancy, s.swizzle, s.precision,
                        ProductOptions(8, s.options.transposes, s.options.inner))) for s in (x.schedule for x in found)]
                    fitting = filter(x -> product_fits(Context(g, x.schedule); pre_hopper), widened)
                end
                return isempty(fitting) ? (pre_hopper ? Claim[] : [argmin(x -> product_footprint(Context(g, x.schedule)), found)]) : fitting
            end
            return found
        end
    end
    Claim[]
end

# The variants of a product claim, offered once it measures best: its other
# depths, split as it is, and its sum split the other way.
function product_variants(target, g::GroupView, c::Claim)
    s = c.schedule
    s.sketch === :product && named_tile() === nothing || return Claim[]
    facts = product_facts(target, g)
    facts === nothing && return Claim[]
    pre_hopper = is_pre_hopper(target)
    M, K, N = s.tiling[1:3]
    may_split = splittable(g, [K.axes; [a for ax in s.tiling[4:end] if ax.reduced for a in ax.axes]])
    natural(tk) = product_split(s.tiling, M.tile, N.tile, tk, may_split)
    depths = unique(min(tk, nextpow(2, K.extent)) for tk in product_depths(target, facts.T; recomputing = !isempty(facts.recomputed)))
    tiles = [(K.tile, s.splits > 1 ? 1 : natural(K.tile)); [(tk, s.splits > 1 ? natural(tk) : 1) for tk in depths]]
    found = Claim[]
    for (tk, split) in unique(tiles)
        (tk, split) == (K.tile, s.splits) && continue
        # A split sum transposes nothing.
        options = split > 1 ? ProductOptions(s.options.workers, false, s.options.inner) : s.options
        x = product_claim(g, s.tiling, M.tile, N.tile, tk, split, s.precision; options, s.occupancy)
        x !== nothing && product_fits(Context(g, x.schedule); pre_hopper) && push!(found, x)
    end
    # A product that recomputes a fold also takes its other options
    # (`product_options`), and the products inside what it recomputes twice as
    # deep as the class's steps, or back at them: transposed with eight worker
    # warps, attention's backward took 395 μs with its scores' products 64
    # deep against 418 at 32 (1024 positions, 64 features, causal, TF32), and
    # plainly 603 against 594.
    !isempty(facts.recomputed) && named_options() === nothing || return found
    o = s.options
    step = product_step(s.precision, facts.T)
    deeper = any(t -> any(>(step), t.extents), facts.recomputed) ? [ProductOptions(o.workers, o.transposes, o.inner > 0 ? 0 : 2step)] : ProductOptions[]
    for options in [[ProductOptions(x.workers, x.transposes, o.inner) for x in product_options(target, g, s)]; deeper]
        options == o && continue
        x = product_claim(g, s.tiling, M.tile, N.tile, K.tile, s.splits, s.precision; options, s.occupancy)
        x !== nothing && product_fits(Context(g, x.schedule); pre_hopper) && push!(found, x)
    end
    # Two blocks a multiprocessor, as cuTile's own attention kernel asks:
    # BFloat16 attention's forward took 50 μs so against 62 at tileiras's
    # choice (1024 positions, 64 features, causal).
    for occupancy in (nothing, 2)
        occupancy == s.occupancy && continue
        x = product_claim(g, s.tiling, M.tile, N.tile, K.tile, s.splits, s.precision; options = o, occupancy)
        x !== nothing && product_fits(Context(g, x.schedule); pre_hopper) && push!(found, x)
    end
    found
end

# Include the row/column axes of a product schedule in its tuning-record name
# so square products (`m == n`) do not collide across orientations `(M, N)` and
# `(N, M)`.
function record_name(::cuTileGenerator, c::Claim)
    s = c.schedule
    s.sketch === :product || return string("cuTileGenerator ", c)
    string("cuTileGenerator ", c, " axes ", s.tiling[1].axes, "×", s.tiling[3].axes)
end

# `TEMPEST_PRODUCT_OPTIONS` names every product's options instead, with no
# variants of them, for experiments: its worker warps or `default`, then
# `transposed` to add its transposed folds, and the depth of the products
# inside what it recomputes, as `8,transposed,64`.
function named_options()
    text = get(ENV, "TEMPEST_PRODUCT_OPTIONS", "")
    isempty(text) && return nothing
    parts = split(text, ",")
    depth = something(findfirst(x -> tryparse(Int, x) !== nothing, parts[2:end]), 0)
    ProductOptions(parts[1] == "default" ? nothing : parse(Int, parts[1]), "transposed" in parts,
        depth == 0 ? 0 : parse(Int, parts[depth + 1]))
end

# Tileiras's worker warps or eight, each also with its transposed folds added
# (`transposing`), which reorders a sum's additions, so not on a
# deterministic target. Offered together, since they pay only together:
# attention's backward (1024 positions, 64 features, causal, TF32) took
# 594 μs plainly, 808 with eight worker warps, 1180 transposed (spilling 1728
# bytes a thread), and 418 with both.
function product_options(target, g::GroupView, s::TileSchedule)
    options = [ProductOptions(w, false) for w in (nothing, 8)]
    s.splits == 1 && !Tempest.Compiler.deterministic(target) || return options
    transposed = TileSchedule(s.sketch, s.tiling, s.splits, s.occupancy, s.swizzle, s.precision, ProductOptions(nothing, true))
    isempty(added_folds(transposing(Context(g, transposed)))) && return options
    [options; [ProductOptions(w, true) for w in (8, nothing)]]
end

# A matrix-vector product is no product (`product_axes`) but a streamed
# reduction, a tile of rows stepping along the sum. Timed alone on the 4B's
# projections and two Float32 ones, its first claim (`STREAMED_ROW_TILE`
# rows stepping `STREAMED_ROW_COLUMNS`) took 1.1 to 1.2 times the best
# tile's time on GB10 and about twice on the RTX 6000 Ada; the best tiles
# keep 16 or 32 rows and step 64 to 1024 on both.
const STEPPED_ROWS = (16, 32)
const STEPPED_STEP = 256
const STEPPED_STEPS = (64, 128, 256, 512, 1024)

# Whether each fold the group recomputes reaches none of its axes.
recomputed_apart(g::GroupView) = all(m -> all(t -> !(t isa Recomputed) || !any(k -> mentions(t, k), eachindex(g.domain)),
    subterms(member_terms(g, m))), members(g))

# A sweep's variants, in two stages as a product's tiles are, which reach
# each projection's best within 1.4% of the 28 tiles the generator expresses.
# A fold the sweep recomputes that reaches none of the group's axes, the
# norm of the column a projection reads, is recomputed in steps of its own
# once a block whatever the tile (`fold_context`); one that reaches them, a
# log-sum-exp of a product's scores, is a product's, tiled by
# `RECOMPUTING_TILES`.
function stepped_variants(g::GroupView, c::Claim)
    s = c.schedule
    s.sketch in (:streamed, :split) && recomputed_apart(g) || return Claim[]
    p = sweep_axis(s)
    k = findfirst(ax -> !ax.reduced && ax.tile > 1, s.tiling)
    k === nothing && return Claim[]
    rows, step, whole = s.tiling[k].tile, s.tiling[p].tile, s.sketch === :streamed
    second_stage = whole && rows in STEPPED_ROWS && step in STEPPED_STEPS
    tiles = if second_stage
        [(rows, w) for w in STEPPED_STEPS if w != step]
    else
        [(r, STEPPED_STEP) for r in STEPPED_ROWS if r != rows || step != STEPPED_STEP || !whole]
    end
    found = Claim[]
    for (r, w) in tiles
        r <= nextpow(2, s.tiling[k].extent) && cld(s.tiling[p].extent, w) > 1 || continue
        tiling = copy(s.tiling)
        tiling[k] = TileAxis(s.tiling[k].axes, s.tiling[k].extent, r, false, s.tiling[k].chunk)
        tiling[p] = TileAxis(s.tiling[p].axes, s.tiling[p].extent, w, true, s.tiling[p].chunk)
        x = TileSchedule(:streamed, tiling, 1, whole ? s.occupancy : nothing, s.swizzle, s.precision)
        fits(Context(g, x)) && push!(found, Claim(x))
    end
    found
end

# Whether a fold accumulates in a product's sweep: a sum of a bilinear
# product, or an exponential fold whose sums are products or sums of its
# weights alone; and whether it has a product among them.
function products_of(c::Context, r)
    sums = fold_sums(c, r)
    sums !== nothing && all(((term, product),) -> product !== nothing || term.f isa Weight, sums)
end
has_product(c::Context, r) = (sums = fold_sums(c, r); sums !== nothing && any(s -> s[2] !== nothing, sums))

# Every load a view over the tiling, nothing the generator cannot lower, and
# what the kernel stores storable (see `storable`).
function expressible_over(c::Context)
    g = c.g
    applies = Apply[]
    for m in members(g)
        val = g.values[m]
        val.eltype <: TILE_TYPES || return false
        m in g.reductions && !tile_fold(val.fold, term_eltype(g.terms[m], g)) && return false
        m in g.outputs && val.dims == g.domain && return false
        collect_expressible!(applies, c, member_terms(g, m), true, true) || return false
    end
    storable(c) && all_lowered(applies, g)
end
