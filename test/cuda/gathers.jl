# Embeddings on the device: gathers by runtime indices inside the kernels that
# read them, folds and broadcasts over part of the axes a schedule collapses,
# and a gather's adjoint, a scatter that sums by key, on cuTile and the floor.

# A layer norm in Float32, as cuda/folds.jl has it.
function layernorm32(x, w)
    m = sum(x; dims = 1) ./ size(x, 1)
    (x .- m) ./ sqrt.(sum(abs2, x .- m; dims = 1) ./ size(x, 1) .+ 1.0f-5) .* w
end

# Gathers by runtime indices, element by element inside the kernels that read
# them and never stored: an embedding lookup with pointwise work and a sum; a
# lookup with a layer norm, where the embedding plus a bias, read three times,
# joins the kernel that reads it (a proposal of the planner's own); a long sum
# over gathered columns; and a product with a gathered factor.
tokens = Int32.(mod1.(37 .* (1:240), 1000))
const GATHERS = [
    ("embedding, pointwise work and a sum", (E, t) -> sum(abs2, tanh.(E[:, t]); dims = 1),
     (data(64, 1000; scale = 0.01), reshape(tokens, 80, 3)), 1),
    ("embedding and layer norm", (E, t, b, w) -> layernorm32(E[:, t] .+ b, w),
     (data(64, 1000; scale = 0.01), reshape(tokens, 80, 3), data(64; scale = 0.3), data(64; scale = 0.1)), 1),
    ("long sum over gathered columns", (E, t) -> sum(E[:, t]; dims = 2), (data(64, 1000; scale = 0.01), tokens), 1),
    ("product with a gathered factor", (W, E, t) -> W * E[:, t], (data(96, 64; scale = 0.02), data(64, 1000; scale = 0.01), tokens), 1),
]

@testset "gathers on cuTile" begin
    @testset "$name" for (name, f, args, kernels) in GATHERS
        args = map(single, args)
        p = trace(f, args...)
        ex = prepare(p, map(CuArray, args)...; target = T.CUDATarget(T.cuTileGenerator()))
        @test length(ex.kernels) == kernels && all(d -> !(d isa C.FloorKernels), ex.kernels)
        @test agree(C.leaves(outputs(execute!(ex))), C.leaves(interpret(p, args...)); rtol = 1.0e-3)
    end
end

# Folds and broadcasts over part of the axes a schedule collapses into one
# tile axis: a sum over the middle axis of an array, spelled directly and
# through `permutedims`, and a long one that splits; a positional embedding
# broadcast over the batch; a table broadcast over heads and batch, as rotary
# positions read it. The gradient of the embedding and layer norm sums over
# the batch alone, and its scatter sums by key in the same kernel.
const PARTIAL_COLLAPSE = [
    ("sum over the middle axis", x -> sum(x; dims = 2), (data(8, 64, 6),), false),
    ("sum over the middle axis, permuted", x -> sum(permutedims(x, (2, 1, 3)); dims = 1), (data(64, 8, 6),), false),
    ("long sum over the middle axis", x -> sum(abs2, x; dims = 2), (data(40, 3000, 7),), false),
    ("positional embedding", (E, t, P) -> E[:, t] .+ P, (data(64, 1000; scale = 0.01), reshape(tokens, 80, 3), data(64, 80)), false),
    ("a table broadcast over heads and batch", (x, c) -> x .* c, (data(32, 4, 64, 16), data(32, 1, 64)), false),
    ("positional embedding and layer norm, training", (E, t, P, w) -> sum(abs2, layernorm32(E[:, t] .+ P, w)),
     (data(64, 1000; scale = 0.01), reshape(tokens, 80, 3), data(64, 80; scale = 0.2), data(64; scale = 0.1)), true),
]

@testset "folds over part of a collapsed axis on cuTile" begin
    @testset "$name" for (name, f, args, training) in PARTIAL_COLLAPSE
        args = map(single, args)
        p = training ? differentiate(trace(f, args...)) : trace(f, args...)
        ex = prepare(p, map(CuArray, args)...; target = T.CUDATarget(T.cuTileGenerator()))
        @test !any(k -> k isa C.FloorKernels, ex.kernels)
        @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(p, args...))); rtol = 1.0e-4)
    end
end

# A gather's adjoint scatters on the device, a sum by key in the kernel that
# computes its elements, on cuTile and on the floor alike: each element adds
# atomically, or on cuTile each box of a row's elements, so the sums at an
# index selected more than once come in no fixed order and differ from the
# interpreter's by rounding, which is the order every kernel is held to. With
# rows narrower than a tile and fewer tokens than one, repeated indices, two
# index arrays, and ranges and integers beside an index array.
const SCATTERS = [
    ("embedding", (E, t, g) -> sum(E[:, t] .* g), (data(64, 109), Int32.(mod1.(37 .* (1:1024) .^ 2, 109)), data(64, 1024; scale = 0.37))),
    ("embedding of short rows", (E, t, g) -> sum(E[:, t] .* g), (data(4, 5), Int32[2, 5, 1, 2, 3, 5, 5], data(4, 7))),
    ("repeated indices in two arrays", (x, i, j) -> sum(abs2, x[i, j]), (data(8, 6), [3, 1, 3, 8, 3], Int32[6, 6, 1])),
    ("a strided range and an integer beside index arrays", x -> sum(abs2, x[2:2:8, [1, 4, 4]]) + sum(abs2, x[3, [2, 2]]), (data(8, 6),)),
    ("a reversed range", x -> sum(abs2, x[8:-3:1, [2, 2, 5]]), (data(8, 6),)),
]

@testset "scatters on the device" begin
    @testset "$name, $where" for (name, f, args) in SCATTERS, (where, target) in (("cuTile", T.CUDATarget(T.cuTileGenerator())), ("the floor", T.CUDATarget(:full, true, ())))
        args = map(single, args)
        p = differentiate(trace(f, args...))
        ex = prepare(p, map(CuArray, args)...; target)
        scatters = [k for (k, g) in enumerate(ex.plan.groups) if any(r -> ex.plan.graph.values[r].definition isa C.Keyed, g.reductions)]
        @test !isempty(scatters) && all(k -> (ex.kernels[k] isa C.FloorKernels) == (where == "the floor"), scatters)
        # A fold by key is stored at its keys: what a schedule must be able
        # to store through views (`written`) leaves it out, and where its
        # keys are read from an index array, as an embedding's are, it has no
        # view of whole groups and the scatter's claim is cuTile's all the
        # same.
        if where == "cuTile"
            ext = Base.get_extension(Tempest, :cuTileExt)
            for gv in C.group_views(ex.plan)[scatters]
                keyed = [r for r in gv.reductions if gv.values[r].keyed]
                @test all(r -> gv.values[r].stored && !(r in ext.written(gv)), keyed)
                name == "embedding" && @test all(claim -> all(r -> ext.output_view(ext.Context(gv, claim.schedule), r) === nothing, keyed),
                    ext.claims(C.cuTileGenerator(), target, gv))
            end
        end
        # An embedding's rows add on cuTile as boxes, a TMA reduction each.
        if where == "cuTile" && name == "embedding"
            ext = Base.get_extension(Tempest, :cuTileExt)
            @test all(k -> any(t -> occursin("atomic_store_add", string(ext.source(t))), ex.kernels[k].kernels), scatters)
        end
        reference = C.leaves(interpret(p, args...))[2:2]
        @test agree(C.leaves(outputs(execute!(ex)))[2:2], reference; rtol = 1.0e-5)
        # A scatter runs on the device, so the program can be captured.
        capture!(ex)
        @test agree(C.leaves(outputs(replay!(ex)))[2:2], reference; rtol = 1.0e-5)
    end
end

# A sum by key that a later kernel reads: a gather's adjoint, to which the
# rest of the gathered vector's gradient is added. Seed 10 of the randomized
# checker as drawn, whose gradient did not prepare on CUDA with cuTile, and
# shrunk: a vector gathered by a matrix of indices, its sum by key over two
# axes read by a kernel over one.
function seed_10(x, y, i1)
    v1 = reshape(x, 1, 32)
    v2 = v1 .+ 0.1f0 .* mod.(Int32(3) .* reshape(Int32(1):Int32(32), 1, :) .+ reshape(Int32(1):Int32(1), :, 1), Int32(5))
    v3 = ifelse.(reshape(1:1, :, 1) .<= reshape(1:32, 1, :), v1, 0.0f0)
    v4 = v2 * transpose(v3)
    v5 = v3[i1, :]
    sum(v5 .* 0.3f0) + sum(abs2, v3) * 0.1f0
end
const KEYED_READS = [
    ("seed 10 of the randomized checker", seed_10, (data(32), data(32), ones(Int32, 4, 1))),
    ("a vector gathered by a matrix of indices", (x, i) -> sum(x[i] .* 0.3f0) + sum(abs2, x) * 0.1f0,
     (data(32), Int32.(reshape(mod1.(7 .* (1:12), 32), 4, 3)))),
]

@testset "a sum by key read by a later kernel" begin
    @testset "$name, $where" for (name, f, args) in KEYED_READS, (where, target) in (("cuTile", T.CUDATarget(T.cuTileGenerator())), ("every implementation", T.CUDATarget()))
        args = map(single, args)
        p = differentiate(trace(f, args...))
        ex = prepare(p, map(CuArray, args)...; target)
        keyed(v) = ex.plan.graph.values[v].definition isa C.Keyed
        @test any(g -> any(keyed, C.group_reads(ex.plan.graph, g)), ex.plan.groups)
        @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(p, args...))); rtol = 1.0e-5)
    end
end

# An operand selected by an index the grid binds, one key per block: the
# weights of each block of slots bucketed by expert, or of each request's
# adapter. A block reads the index once and its operand as a strided tile at
# the key's offset, which a matrix product takes, where a gather would load
# it lane by lane. The keys repeat, skip, and one is the last.
chosen = Int32[3, 1, 3, 5, 2, 5]
const KEYED_VIEWS = [
    ("a product per block of slots, its expert's weights", (W, X, k) -> @einsum(W[:, :, k], X, "i o b, i m b -> o m b"),
     (data(64, 48, 5; scale = 0.1), data(64, 32, 6), chosen), true),
    ("a product per request, its adapter's matrix", (A, x, k) -> @einsum(A[:, :, k], x, "i o b, i b -> o b"),
     (data(256, 48, 5; scale = 0.1), data(256, 6), chosen), false),
]

@testset "views keyed per block on cuTile" begin
    ext = Base.get_extension(Tempest, :cuTileExt)
    @testset "$name" for (name, f, args, product) in KEYED_VIEWS
        args = map(single, args)
        p = trace(f, args...)
        ex = prepare(p, map(CuArray, args)...; target = T.CUDATarget(T.cuTileGenerator()))
        built = only(ex.kernels)
        @test !(built isa C.FloorKernels) && (built.schedule.sketch === :product) == product
        @test !any(t -> occursin("gather", string(ext.source(t))), built.kernels)
        @test agree(C.leaves(outputs(execute!(ex))), C.leaves(interpret(p, args...)); rtol = 1.0e-4)
    end
end

# Pairs bucketed by expert into blocks of slots, those past the last
# expert's masked: the mask's integer, the end of the last expert's slots, is
# computed by a scan, which the kernels of the products do not read, so it
# bounds no sweep. Its integers in Int32, whose formulas a mask may hold.
function bucketed(W1, W2, X, chosen, bm)
    E, key = size(W1, 3), vec(chosen)
    P = length(key)
    NB = cld(P, bm) + E
    hits = Int32.(key .== reshape(Int32.(1:E), 1, :))
    padded = cld.(vec(reduce(+, hits; dims = 1)), Int32(bm)) .* Int32(bm)
    ends = accumulate(+, padded)
    slot = (ends .- padded)[key] .+ getindex.(Ref(accumulate(+, hits; dims = 1)), 1:P, key)
    pair_of = fill!(similar(slot, NB * bm), 0)
    pair_of[slot] = Int32(1):Int32(P)
    block_key = min.(1 .+ vec(sum(ends .<= reshape((0:(NB - 1)) .* bm, 1, :); dims = 1)), E)
    live = reshape((0:(NB - 1)) .* bm, 1, 1, NB) .< reshape(ends[E:E], 1, 1, 1)
    slots = reshape(ifelse.(reshape(pair_of, 1, :) .> 0, X[:, cld.(max.(pair_of, 1), size(chosen, 1))], 0.0f0), size(X, 1), bm, NB)
    h = tanh.(@einsum(W1[:, :, block_key], ifelse.(live, slots, 0.0f0), "i o b, i m b -> o m b"))
    y = @einsum(W2[:, :, block_key], ifelse.(live, h, 0.0f0), "o i b, o m b -> i m b")
    reshape(y, size(y, 1), NB * bm)[:, slot]
end

@testset "blocks masked by an integer a scan computes on cuTile" begin
    chosen = Int32[3 1 3 2 3 3 1 2; 1 3 2 3 1 2 3 3]
    args = (single(data(64, 48, 4; scale = 0.1)), single(data(48, 64, 4; scale = 0.1)), single(data(64, 8)), chosen)
    p = trace((W1, W2, X, c) -> bucketed(W1, W2, X, c, 16), args...)
    ex = prepare(p, map(CuArray, args)...; target = T.CUDATarget(T.cuTileGenerator()))
    @test !any(k -> k isa C.FloorKernels, ex.kernels)
    @test agree(C.leaves(outputs(execute!(ex))), C.leaves(interpret(p, args...)); rtol = 1.0e-4)
end

@testset "opposite-order keyed writes do not fuse into a kernel cycle on CUDA" begin
    function plain!(A, B, x, y, idx, idx2)
        A[idx] = x; A[idx2] = y
        B[idx2] = y; B[idx] = x
        sum(A) + sum(B)
    end
    fresh() = (Float32[1, 2, 3, 4, 5, 6], Float32[6, 5, 4, 3, 2, 1], Float32[10, 20, 30], Float32[40, 50, 60], Int32[2, 4, 5], Int32[4, 5, 6])
    ref_args = fresh()
    want = plain!(ref_args...)
    args = map(CuArray, fresh())
    got = compile(plain!, args...; target = T.CUDATarget())(args...)
    @test got == want
    @test Array(args[1]) == ref_args[1]
    @test Array(args[2]) == ref_args[2]
end
