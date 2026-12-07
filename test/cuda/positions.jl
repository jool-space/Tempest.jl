# Positions on cuTile's tiles, read by masks, pointwise work and folds, and
# hashed as dropout draws.

# Positions on tiles, and formulas of the axes the grid binds computed per
# block: a causal mask after a product, positions in pointwise work and in a
# fold, and key heads shared among query heads, spelled as a broadcast that
# reads key head h ÷ G.
causal_scores(a, b) = (s = a' * b; ifelse.((1:size(s, 1)) .<= (1:size(s, 2))', s, -Inf32))
function grouped_scores(q, k)
    D, H, S, B = size(q)
    G = H ÷ size(k, 2)
    shared = reshape(reshape(k, D, 1, size(k, 2), S, B) .* ones(Float32, 1, G, 1, 1, 1), D, H, S, B)
    C.contract(shared, q, (1, 2, 3, 4), (1, 2, 5, 4), (3, 5, 2, 4))
end

const POSITIONAL = [
    ("causal mask after a product", (a, b) -> exp.(causal_scores(a, b) .- T.logsumexp(causal_scores(a, b); dims = 1)),
     (data(24, 70; scale = 0.1), data(24, 70; scale = 0.2))),
    ("positions in pointwise work", x -> x .* reshape(1:size(x, 2), 1, :) .+ reshape(1:length(x), size(x)), (data(50, 30, 3),)),
    ("positions with arithmetic", x -> x .* fld.(reshape(1:size(x, 2), 1, :) .- 1, 4) .+ (2 .* reshape(Int32(1):Int32(size(x, 1)), :, 1)), (data(50, 30, 3),)),
    ("positions in a fold", x -> sum(ifelse.((1:size(x, 1)) .<= (1:size(x, 2))', x, 0.0f0); dims = 1), (data(300, 200),)),
    ("grouped heads by division", grouped_scores, (data(16, 6, 40, 2; scale = 0.1), data(16, 2, 40, 2; scale = 0.2))),
    ("shared columns by division in a fold",
     x -> sum(reshape(reshape(x, 64, 1, 3, 10) .* ones(Float32, 1, 2, 1, 1), 64, 6, 10); dims = 1), (data(64, 3, 10),)),
]

@testset "positions and per-block formulas on cuTile" begin
    @testset "$name" for (name, f, args) in POSITIONAL
        args = map(single, args)
        p = trace(f, args...)
        ex = prepare(p, map(CuArray, args)...; target = T.CUDATarget(T.cuTileGenerator()))
        @test all(d -> !(d isa C.FloorKernels), ex.kernels)
        @test agree(C.leaves(outputs(execute!(ex))), C.leaves(interpret(p, args...)); rtol = 2.0e-4)
    end
end

function swizzled_weight_product(W, S, X, B)
    unsw = reshape(permutedims(S, (1, 4, 3, 2, 5)), 4 * size(S, 4), 128 * size(S, 5))[1:(size(W, 1) ÷ B), 1:size(W, 2)]
    scales = reshape(reshape(unsw, 1, size(W, 1) ÷ B, size(W, 2)) .* ones(Float32, B, 1, 1), size(W, 1), size(W, 2))
    transpose(W .* scales) * X
end

function swizzled_moe_product(W, S, X, expert, B)
    K, M, E = size(W)
    unsw = reshape(permutedims(S, (1, 4, 3, 2, 5, 6)), 4 * size(S, 4), 128 * size(S, 5), E)[1:(K ÷ B), 1:M, :]
    scales = reshape(reshape(unsw, 1, K ÷ B, M, E) .* ones(Float32, B, 1, 1, 1), K, M, E)
    We = (W .* scales)[:, :, expert]
    C.contract(We, X, (1, 2, 4), (1, 3, 4), (2, 3, 4))
end

# Reads through the remainder and quotient of a position by a divisor of its
# tile load a tile at a time, at an offset per block, and gather nothing: a
# sequence's chunks as a batch, chunks back into a sequence, slices
# concatenated, and 5-D swizzled block scales with an unmentioned ragged axis
# (`N = 70`), a multi-divisor chain (`B = 16`), or per-block expert indirection.
const CHUNKED = [
    ("chunks as a batch", x -> sum(abs2, reshape(permutedims(reshape(x, 8, 64, 16, 4), (1, 2, 4, 3)), 8, 64, 64) .* 2),
     (data(8, 1024, 4),)),
    ("chunks into a sequence", x -> reshape(permutedims(reshape(x .* 2, 64, 16, 32), (1, 3, 2)), 64 * 32, 16), (data(64, 16, 32),)),
    ("slices concatenated", x -> vcat([x[:, :, t] for t in 1:16]...) .+ 1, (data(64, 256, 16),)),
    ("swizzled scales with unmentioned ragged axis", (W, S, X) -> swizzled_weight_product(W, S, X, 32),
     (data(128, 128; scale = 0.1), data(4, 4, 32, 1, 1; scale = 0.5), data(128, 70; scale = 0.1))),
    ("swizzled scales with multi-divisor chain", (W, S, X) -> swizzled_weight_product(W, S, X, 16),
     (data(512, 256; scale = 0.1), data(4, 4, 32, 8, 2; scale = 0.5), data(512, 1; scale = 0.1))),
    ("swizzled scales with per-block expert index", (W, S, X, e) -> swizzled_moe_product(W, S, X, e, 32),
     (data(128, 128, 4; scale = 0.1), data(4, 4, 32, 1, 1, 4; scale = 0.5), data(128, 16, 6; scale = 0.1), Int32.(mod1.(1:6, 4)))),
]

@testset "reads of chunks on cuTile" begin
    ext = Base.get_extension(Tempest, :cuTileExt)
    @testset "$name" for (name, f, args) in CHUNKED
        args = map(single, args)
        p = trace(f, args...)
        ex = prepare(p, map(CuArray, args)...; target = T.CUDATarget(T.cuTileGenerator()))
        @test all(d -> d isa ext.BuiltTiles, ex.kernels)
        @test !any(d -> any(t -> occursin("tile_gather", string(ext.source(t))), d.kernels), ex.kernels)
        @test agree(C.leaves(outputs(execute!(ex))), C.leaves(interpret(p, args...)); rtol = 1.0e-5)
    end
end

# Reads backward along an axis a tile spans load element by element, at
# addresses counted down lane by lane: a lag sum with its taps reversed, as a
# short convolution's, reversals along either axis, a read stepped down by
# two and one counted back from an offset, a sum along the axis read
# reversed, and a product with a factor reversed along its sum. A sum along
# another axis than the reversed one views it, the reversed axis bound by the
# grid and counted from the end, and gathers nothing (`gathered` false).
const BACKWARD = [
    ("a lag sum with its taps reversed", (taps, w) -> sum(taps[:, end:-1:1] .* w; dims = 2), (data(64, 4), data(64, 4, 16)), true),
    ("reversed along the first axis", x -> reverse(x; dims = 1) .* 2, (data(64, 16),), true),
    ("reversed along the second axis", x -> reverse(x; dims = 2) .* 2, (data(64, 16),), true),
    ("stepped down by two", x -> x[end:-2:1, :] .* 2, (data(64, 16),), true),
    ("counted back from an offset", x -> x[(end - 1):-1:2, :] .* 2, (data(66, 16),), true),
    ("a sum along the axis read reversed", (x, y) -> sum(reverse(x; dims = 1) .* y; dims = 1), (data(64, 16), data(64, 16)), true),
    ("a product with a factor reversed along its sum", (a, b) -> reverse(a; dims = 2) * b, (data(128, 64; scale = 0.1), data(64, 96; scale = 0.1)), true),
    ("a sum along another axis than the reversed one", (x, y) -> sum(reverse(x; dims = 2) .* y; dims = 1), (data(64, 16), data(64, 16)), false),
]

@testset "reads backward on cuTile" begin
    ext = Base.get_extension(Tempest, :cuTileExt)
    @testset "$name" for (name, f, args, gathered) in BACKWARD
        args = map(single, args)
        p = trace(f, args...)
        ex = prepare(p, map(CuArray, args)...; target = T.CUDATarget(T.cuTileGenerator()))
        @test all(d -> d isa ext.BuiltTiles, ex.kernels)
        @test any(d -> any(t -> occursin("tile_gather", string(ext.source(t))), d.kernels), ex.kernels) == gathered
        @test agree(C.leaves(outputs(execute!(ex))), C.leaves(interpret(p, args...)); rtol = 1.0e-4)
    end
end

# The dropout fixture's hash, wrapping Int32 multiplies and logical shifts on
# tiles, is one tile kernel: cuTile emits bytecode the assembler takes.
@testset "an integer hash (wrapping multiplies, logical shifts) on Int32 tiles" begin
    x, s = single(data(64, 48)), Int32[7]
    p = trace((x, s) -> Ops.dropout(x, s; rate = 0.25), x, s)
    ex = prepare(p, CuArray(x), CuArray(s); target = T.CUDATarget(T.cuTileGenerator()))
    @test !(only(ex.kernels) isa C.FloorKernels)
    @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, x, s)])
end

# A pointwise tiling of 1024×1 over a domain whose second axis has more tiles
# than the driver takes along the grid's second axis (65535) is laid along
# the first axis alone: a stored product's elements, (1024, 1024, 1024), had
# a million blocks refused at launch while the cover measured it.
@testset "more blocks than the grid's second axis takes" begin
    ext = Base.get_extension(Tempest, :cuTileExt)
    a, b = single(data(1024, 1)), single(data(1, 70000; scale = 0.3))
    p = trace((a, b) -> a .* b, a, b)
    ex = prepare(p, CuArray(a), CuArray(b); target = T.CUDATarget(T.cuTileGenerator()))
    tiles = only(ex.kernels)
    @test tiles isa ext.BuiltTiles
    @test all(k -> all(<=(ext.GRID_SIDE), k.grid[2:end]), tiles.kernels)
    @test prod(only(tiles.kernels).grid) >= 70000
    @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, a, b)])
end
