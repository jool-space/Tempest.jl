# Attention on cuTile: generated from its reference as one kernel, its
# gradient as FlashAttention's backward, also with other features for the
# values than the queries and keys, and decode over a cache read up to
# lengths the device holds; a layer's gradient whose sums recompute the
# product they read; and a projection of attention's output that recomputes
# its softmax.

# Attention generated from its reference: one kernel, a fold over keys whose
# scores and logsumexp are recomputed in it, online or in two passes.
const GENERATED_ATTENTION = [
    ("causal", (16, 2, 2, 200, 2), true),
    ("causal, grouped heads", (16, 4, 2, 200, 2), true),
    ("grouped heads", (16, 4, 2, 200, 2), false),
    ("causal, odd sizes", (32, 3, 1, 70, 3), true),
    ("one head", (8, 1, 1, 133, 1), false),
]

# The folds a program's streaming plan recomputes where they are read, as
# numbered in the graph `prepare` plans for `target`.
streaming(p, target) = C.recomputable_folds(C.permits_rewrites(target) ? C.rewrite(C.lower(p); rounded = C.rounded_backward(target)) : C.lower(p))

@testset "attention generated on cuTile" begin
    @testset "$name" for (name, (D, H, KV, S, B), causal) in GENERATED_ATTENTION
        q, k, v = single(data(D, H, S, B; scale = 0.1)), single(data(D, KV, S, B; scale = 0.2)), single(data(D, KV, S, B; scale = 0.3))
        p = trace((q, k, v) -> Ops.attention(q, k, v; causal), q, k, v)
        for online in (true, false)
            target = T.CUDATarget(T.cuTileGenerator(); online)
            ex = prepare(p, map(CuArray, (q, k, v))...; target, recompute = streaming(p, target))
            kernel = only(ex.kernels)
            @test !(kernel isa C.FloorKernels)
            @test occursin("online softmax", string(kernel)) == online
            # A causal mask is a formula: the steps it rules out are
            # skipped, where the queries have a tile axis of their own,
            # and the blocks of later queries, which sweep more of them,
            # start first. Grouped heads may share it with the group,
            # which the formula's bound over a tile cannot see through.
            (!causal || H == KV) && @test occursin("masked steps skipped", string(kernel)) == causal
            (!causal || H == KV) && @test occursin("heaviest blocks first", string(kernel)) == causal
            @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q, k, v)]; rtol = 1.0e-4)
        end
    end
    # Softmax spelled with a maximum and a sum: rewritten into the same one
    # kernel, at full precision and in TF32.
    q, k, v = single(data(16, 2, 70, 2; scale = 0.1)), single(data(16, 2, 70, 2; scale = 0.2)), single(data(16, 2, 70, 2; scale = 0.3))
    p = trace(q, k, v) do q, k, v
        s = C.contract(k, q, (1, 2, 3, 4), (1, 2, 5, 4), (3, 2, 5, 4)) .* 0.25f0
        s = ifelse.(reshape(1:size(s, 1), :, 1, 1) .<= reshape(1:size(s, 3), 1, 1, :), s, -Inf32)
        e = exp.(s .- maximum(s; dims = 1))
        C.contract(v, e ./ sum(e; dims = 1), (1, 2, 3, 4), (3, 2, 5, 4), (1, 2, 5, 4))
    end
    for precision in (:full, :tf32)
        target = T.CUDATarget(T.cuTileGenerator(); precision)
        ex = prepare(p, map(CuArray, (q, k, v))...; target, recompute = streaming(p, target))
        @test occursin("online softmax", string(only(ex.kernels)))
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q, k, v)]; rtol = precision === :tf32 ? 1.0e-2 : 1.0e-4)
    end
    # In half precision the rewrite reads the exponential through the
    # product's conversion to Float32: one kernel, online, the weights
    # rounded to BFloat16 for the tensor cores.
    qh, kh, vh = map(x -> BFloat16.(single(x)), (data(16, 2, 70, 2; scale = 0.1), data(16, 2, 70, 2; scale = 0.2), data(16, 2, 70, 2; scale = 0.3)))
    p = trace((q, k, v) -> Ops.attention(q, k, v; causal = true), qh, kh, vh)
    ex = prepare(p, map(CuArray, (qh, kh, vh))...; target = T.CUDATarget(T.cuTileGenerator()), recompute = streaming(p, T.CUDATarget(T.cuTileGenerator())))
    @test occursin("online softmax", string(only(ex.kernels)))
    @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, qh, kh, vh)]; rtol = 1.0e-2)
    # The reference's gradient: every product generated, also those that
    # sum over key heads shared by one query head each.
    q, k, v = single(data(16, 2, 70, 2; scale = 0.1)), single(data(16, 2, 70, 2; scale = 0.2)), single(data(16, 2, 70, 2; scale = 0.3))
    d = differentiate(trace((q, k, v) -> sum(abs2, Ops.attention(q, k, v; causal = true)), q, k, v))
    ex = prepare(d, map(CuArray, (q, k, v))...; target = T.CUDATarget(T.cuTileGenerator()))
    @test all(d -> !(d isa C.FloorKernels), ex.kernels)
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(d, q, k, v))); rtol = 1.0e-4)
    # Its streaming plan, as FlashAttention's backward: the scores and
    # their gradient recomputed in every kernel that reads them, the
    # log-sum-exp in a sweep over keys of its own, and nothing the size of
    # the scores stored. The key gradients sum over the queries after each
    # key and the query gradients over the keys before each query, in one
    # sweep: each fold stepping where its mask leaves it work, on a
    # deterministic target. Another may transpose the query gradients
    # instead (below), as the search finds faster.
    strict = T.CUDATarget(T.cuTileGenerator(); deterministic = true)
    ex = prepare(d, map(CuArray, (q, k, v))...; target = strict, recompute = streaming(d, strict))
    @test all(d -> !(d isa C.FloorKernels), ex.kernels)
    @test all(v -> !ex.plan.stored[v] || prod(ex.plan.graph.values[v].dims) < 70 * 70, eachindex(ex.plan.graph.values))
    @test any(d -> occursin("folds stepping by their masks", string(d)), ex.kernels)
    @test !any(d -> occursin("transposed folds added", string(d)), ex.kernels)
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(d, q, k, v))); rtol = 1.0e-4)
    ex = prepare(d, map(CuArray, (q, k, v))...; target = T.CUDATarget(T.cuTileGenerator()), recompute = streaming(d, T.CUDATarget(T.cuTileGenerator())))
    @test any(d -> occursin("folds stepping by their masks", string(d)) || occursin("transposed folds added", string(d)), ex.kernels)
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(d, q, k, v))); rtol = 1.0e-4)
    # Transposed, as FlashAttention-2's backward: the query gradients, their
    # kept and summed positions exchanged, read the tiles the key gradients
    # do, and each step adds its product over the block's keys into them,
    # also at a step past the last query and a block past the last key.
    for tile in ("64,16,32", "32,16,64")
        ex = withenv("TEMPEST_PRODUCT_OPTIONS" => "8,transposed", "TEMPEST_PRODUCT_TILE" => tile) do
            prepare(d, map(CuArray, (q, k, v))...; target = T.CUDATarget(T.cuTileGenerator()), recompute = streaming(d, T.CUDATarget(T.cuTileGenerator())))
        end
        @test any(d -> occursin("transposed folds added", string(d)), ex.kernels)
        @test !any(d -> occursin("folds stepping by their masks", string(d)), ex.kernels)
        @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(d, q, k, v))); rtol = 1.0e-4)
    end
    # Softcapped scores, cap·tanh(s/cap): their gradient divides by the cap,
    # which leaves it zero where the mask fails, so the transposed sweep
    # skips the steps the mask rules out, as plain attention's does.
    function softcapped(q, k, v)
        s = 30.0f0 .* tanh.(C.contract(k, q, (1, 2, 3, 4), (1, 2, 5, 4), (3, 2, 5, 4)) .* 0.25f0 ./ 30.0f0)
        s = ifelse.(reshape(1:size(s, 1), :, 1, 1) .<= reshape(1:size(s, 3), 1, 1, :), s, -Inf32)
        C.contract(v, exp.(s .- T.logsumexp(s; dims = 1)), (1, 2, 3, 4), (3, 2, 5, 4), (1, 2, 5, 4))
    end
    dc = differentiate(trace((q, k, v) -> sum(abs2, softcapped(q, k, v)), q, k, v))
    ex = withenv("TEMPEST_PRODUCT_OPTIONS" => "8,transposed", "TEMPEST_PRODUCT_TILE" => "64,16,32") do
        prepare(dc, map(CuArray, (q, k, v))...; target = T.CUDATarget(T.cuTileGenerator()), recompute = streaming(dc, T.CUDATarget(T.cuTileGenerator())))
    end
    @test any(d -> occursin("transposed folds added, masked steps skipped", string(d)), ex.kernels)
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(dc, q, k, v))); rtol = 1.0e-4)
    # In BFloat16 the query gradients are the rounding of a sum no kernel
    # stores: the sweep adds into a Float32 workspace, and a launch after it
    # rounds the sums into the gradients, as the plain sweep's are but for
    # the order of the additions.
    qb, kb, vb = map(x -> BFloat16.(x), (q, k, v))
    db = differentiate(trace((q, k, v) -> sum(abs2, Float32.(Ops.attention(q, k, v; causal = true))), qb, kb, vb))
    widened(xs) = [Float32.(on_host(x)) for x in filter(!isnothing, C.leaves(xs))]
    strict = T.CUDATarget(T.cuTileGenerator(); deterministic = true)
    plain = widened(outputs(execute!(prepare(db, map(CuArray, (qb, kb, vb))...; target = strict, recompute = streaming(db, strict)))))
    for tile in ("64,16,32", "32,16,64")
        ex = withenv("TEMPEST_PRODUCT_OPTIONS" => "8,transposed", "TEMPEST_PRODUCT_TILE" => tile) do
            prepare(db, map(CuArray, (qb, kb, vb))...; target = T.CUDATarget(T.cuTileGenerator()), recompute = streaming(db, T.CUDATarget(T.cuTileGenerator())))
        end
        @test any(d -> occursin("transposed folds added", string(d)) && occursin("outputs of the folds added", string(d)), ex.kernels)
        @test agree(widened(outputs(execute!(ex))), plain; rtol = 1.0e-2)
    end
    # With grouped heads, the products into the key and value gradients sum
    # over the query heads of a group and the queries, which no strided
    # axis spans: the queries are tiled and the heads swept in turn.
    g = single(data(16, 4, 70, 2; scale = 0.1))
    d = differentiate(trace((q, k, v) -> sum(abs2, Ops.attention(q, k, v; causal = true)), g, k, v))
    ex = prepare(d, map(CuArray, (g, k, v))...; target = T.CUDATarget(T.cuTileGenerator()))
    @test all(d -> !(d isa C.FloorKernels), ex.kernels)
    @test any(d -> occursin("in turn", string(d)), ex.kernels)
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(d, g, k, v))); rtol = 1.0e-4)
    # A residual is part of the one kernel, also with a key head per query
    # head, where the reference groups heads along an axis of extent one.
    x = single(data(16, 2, 70, 2; scale = 0.5))
    p = trace((q, k, v, x) -> Ops.attention(q, k, v; causal = true) .+ x, q, k, v, x)
    ex = prepare(p, map(CuArray, (q, k, v, x))...; target = T.CUDATarget(T.cuTileGenerator()), recompute = streaming(p, T.CUDATarget(T.cuTileGenerator())))
    @test length(ex.kernels) == 1 && !(only(ex.kernels) isa C.FloorKernels)
    @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q, k, v, x)]; rtol = 1.0e-4)
end

# Values with other features than the queries and keys, as MLA's: the
# gradients of the values, the keys and the queries are one kernel, which
# recomputes the scores once, over the larger features, the gradients over
# fewer computed and stored at their own (see `own_domain`). Stepping by the
# masks on a deterministic target; transposed on another, the query
# gradients added from the sweep whichever features they have, the features
# in one tile or in two, the second past the fewer features.
@testset "attention's gradient with other features for the values" begin
    for (dqk, dv) in ((24, 16), (16, 24))
        q, k, v = single(data(dqk, 2, 70, 2; scale = 0.1)), single(data(dqk, 2, 70, 2; scale = 0.2)), single(data(dv, 2, 70, 2; scale = 0.3))
        d = differentiate(trace((q, k, v) -> sum(abs2, Ops.attention(q, k, v; causal = true)), q, k, v))
        want = filter(!isnothing, C.leaves(interpret(d, q, k, v)))
        mixed(ex) = any(g -> any(r -> C.restricted(ex.plan.graph, g, r), g.reductions), ex.plan.groups)
        strict = T.CUDATarget(T.cuTileGenerator(); deterministic = true)
        ex = prepare(d, map(CuArray, (q, k, v))...; target = strict, recompute = streaming(d, strict))
        @test all(d -> !(d isa C.FloorKernels), ex.kernels)
        @test mixed(ex)
        @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), want; rtol = 1.0e-4)
        for tile in ("64,16,32", "64,32,32")
            target = T.CUDATarget(T.cuTileGenerator())
            ex = withenv("TEMPEST_PRODUCT_OPTIONS" => "8,transposed", "TEMPEST_PRODUCT_TILE" => tile) do
                prepare(d, map(CuArray, (q, k, v))...; target, recompute = streaming(d, target))
            end
            @test mixed(ex)
            @test any(d -> occursin("transposed folds added", string(d)), ex.kernels)
            @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), want; rtol = 1.0e-4)
        end
    end
end

# Attention written by its formulas over a cache, as Vallmo's is, the
# softmax's maximum and sum taken apart: its backward reads both, so the
# kernel of the weighted sum keeps them beside it, values over fewer axes
# than the kernel keeps. Where the kept axes are one group they have no view
# to be stored through, and where the group is cut they have one: a schedule
# that cannot store what its kernel writes is no claim, and the cut one is.
# At 16 and 64 positions the claim offered was the first, refused in the
# cover as a view that is nothing.
@testset "an online softmax's maximum and sum, kept for its backward" begin
    for S in (6, 16, 64)
        K, V, q = single(data(64, 2, S, 3; scale = 0.1)), single(data(64, 2, S, 3; scale = 0.2)), single(data(64, 4, S, 3; scale = 0.3))
        positions = repeat(Int32.(1:S), 1, 3)
        function weighted(K, V, q)
            scores = @einsum(K, q, "d h c b, d (g h) t b -> c g h t b") ./ 8.0f0
            scores = ifelse.(axes(K, 3) .<= @rearrange(positions, "t b -> 1 1 1 t b"), scores, typemin(eltype(scores)))
            p = exp.(scores .- maximum(scores; dims = 1))
            p = p ./ sum(p; dims = 1)
            sum(abs2, @einsum(V, p, "d h c b, c g h t b -> d (g h) t b"))
        end
        g(K, V, q) = T.gradient(weighted, K, V, q)
        want = T.compile(g, K, V, q; target = T.CPUTarget(), capture = false)(K, V, q)
        device = map(CuArray, (K, V, q))
        @test agree(T.compile(g, device...)(device...), want; rtol = 1.0e-4)
    end
end

# A streamed sweep whose bare maximum fold does not vary along a kept feature
# axis that a sibling online-softmax fold spans, while a narrower output writes
# that maximum (as Inkling-2's sink gate reads `m + log(Z)` alongside `V * p`
# with relative bias recomputed): the maximum's accumulator stays narrow along
# the unspanned feature axis so `store_nd` never narrows a wide tile in Tile IR.
@testset "narrow fold output beside a wide streamed online softmax" begin
    function with_sink(q, k, v, r, proj, sink, pos)
        dist = reshape(pos, 1, 1) .- axes(k, 3)
        profiles = proj[clamp.(dist, 0, size(proj, 1) - 1) .+ 1, :]
        bias = Einops.@einsum(profiles, r, "c t e, e g h t -> c g h t")
        bias = ifelse.(reshape(dist .< size(proj, 1), :, 1, 1, 1), bias, 0.0f0)
        s = Einops.@einsum(k, q, "d h c, d (g h) t -> c g h t", h = size(k, 2)) ./ sqrt(Float32(size(q, 1))) .+ bias
        s = ifelse.(axes(k, 3) .<= reshape(pos, 1, 1, 1, 1), s, -Inf32)
        m = maximum(s; dims = 1)
        e = exp.(s .- m)
        z = sum(e; dims = 1)
        o = Einops.@einsum(v, e ./ z, "d h c, c g h t -> d (g h) t")
        lse = reshape(m .+ log.(z), 1, :, 1)
        o ./ (1.0f0 .+ exp.(reshape(sink, 1, :, 1) .- lse))
    end
    args = (single(data(128, 24, 1; scale = 0.2)), single(data(128, 8, 512; scale = 0.2)),
        single(data(128, 8, 512; scale = 0.2)), single(data(64, 3, 8, 1; scale = 0.2)),
        single(data(64, 64; scale = 0.2)), single(data(1, 3, 8, 1; scale = 0.2)), Int32[100])
    p = trace(with_sink, args...)
    target = T.CUDATarget(T.cuTileGenerator())
    ex = prepare(p, map(CuArray, args)...; target)
    @test all(k -> !(k isa C.FloorKernels), ex.kernels)
    @test all(d -> d === nothing || isempty(d.failed), ex.decisions)
    @test agree(C.leaves(outputs(execute!(ex))), C.leaves(interpret(p, args...)); rtol = 1.0e-4)
end

# A layer's gradient whose sums recompute the hidden product they read:
# generated as folds that recompute it, stepping at a product's depths.
@testset "sums that recompute a product, generated" begin
    x, w1, b1 = single(data(64, 256; scale = 0.5)), single(data(256, 64; scale = 0.05)), single(data(256; scale = 0.1))
    w2, b2 = single(data(64, 256; scale = 0.05)), single(data(64; scale = 0.1))
    d = differentiate(trace((x, w1, b1, w2, b2) -> sum(abs2, w2 * tanh.(w1 * x .+ b1) .+ b2), x, w1, b1, w2, b2))
    target = T.CUDATarget(T.cuTileGenerator())
    ex = prepare(d, map(CuArray, (x, w1, b1, w2, b2))...; target, recompute = streaming(d, target))
    @test all(k -> !(k isa C.FloorKernels), ex.kernels)
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(d, x, w1, b1, w2, b2))); rtol = 1.0e-4)
end

# Documents packed in sequences, as FlashAttention's variable-length
# batches give them: each query sees the keys from where its document
# starts, which the device holds, up to itself. A block of queries sweeps
# the keys from the least of their documents' starts, which a launch before
# it finds, and their mask rules out the rest lane by lane.
@testset "attention over packed documents" begin
    function packed(q, k, v, start)
        s = C.contract(k, q, (1, 2, 3, 4), (1, 2, 5, 4), (3, 2, 5, 4)) .* 0.25f0
        i, j = reshape(1:size(s, 1), :, 1, 1), reshape(1:size(s, 3), 1, 1, :)
        s = ifelse.((i .<= j) .& (i .>= reshape(start, 1, 1, size(start)...)), s, -Inf32)
        C.contract(v, exp.(s .- T.logsumexp(s; dims = 1)), (1, 2, 3, 4), (3, 2, 5, 4), (1, 2, 5, 4))
    end
    n = 300
    q, k, v = single(data(16, 2, n, 2; scale = 0.1)), single(data(16, 2, n, 2; scale = 0.2)), single(data(16, 2, n, 2; scale = 0.3))
    starts(lengths) = Int32[sum(lengths[1:(i - 1)]) + 1 for i in eachindex(lengths) for _ in 1:lengths[i]]
    start = hcat(starts([90, 1, 130, 40, 39]), starts([7, 200, 93]))
    p = trace(packed, q, k, v, start)
    target = T.CUDATarget(T.cuTileGenerator())
    ex = prepare(p, map(CuArray, (q, k, v, start))...; target, recompute = streaming(p, target))
    @test occursin("masked steps skipped", string(only(ex.kernels)))
    # One document a sequence, and one a position.
    for s in (start, ones(Int32, n, 2), Int32.(repeat(1:n, 1, 2)))
        bind!(ex, 4 => CuArray(s))
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q, k, v, s)]; rtol = 1.0e-4)
    end
    d = differentiate(trace((q, k, v, start) -> sum(abs2, packed(q, k, v, start)), q, k, v, start))
    ex = prepare(d, map(CuArray, (q, k, v, start))...; target)
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), filter(!isnothing, C.leaves(interpret(d, q, k, v, start))); rtol = 1.0e-4)
end

# Decode attention: one query per head over a cache of keys, each
# sequence's read up to a length the device holds, with query heads
# grouped over key heads as Vallmo's cache holds them, (features,
# positions, key heads, sequences). The length is a mask whose formula
# reads it, and the sweep over keys stops where it ends, whether the
# scores are recomputed in it or stored before.
@testset "attention up to lengths the device holds" begin
    function decode(q, k, v, len)
        s = Einops.@einsum(k, q, "d n h b, d (g h) b -> n g h b", h = size(k, 3)) .* 0.25f0
        s = ifelse.((Int32(1):Int32(size(k, 2))) .<= reshape(len, 1, 1, 1, :), s, -Inf32)
        Einops.@einsum(v, exp.(s .- T.logsumexp(s; dims = 1)), "d n h b, n g h b -> d (g h) b")
    end
    q, k, v = single(data(16, 8, 3; scale = 0.1)), single(data(16, 200, 2, 3; scale = 0.2)), single(data(16, 200, 2, 3; scale = 0.3))
    n = Int32[37, 200, 1]
    p = trace(decode, q, k, v, n)
    target = T.CUDATarget(T.cuTileGenerator())
    for recompute in ((), streaming(p, target))
        ex = prepare(p, map(CuArray, (q, k, v, n))...; target, recompute)
        @test any(k -> occursin("masked steps skipped", string(k)), ex.kernels)
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q, k, v, n)]; rtol = 1.0e-4)
        # Another length is the same program.
        bind!(ex, 4 => CuArray(Int32[200, 5, 64]))
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q, k, v, Int32[200, 5, 64])]; rtol = 1.0e-4)
    end
    # Its claims are timed at the cache's length, so that the sweep runs
    # whole, as it is priced, whatever lengths it is prepared with.
    graph = C.lower(p)
    planned = C.plan(graph)
    d = C.Decider(target, graph; measure = false)
    foreach(g -> C.buffers!(d, planned, g), planned.groups)
    @test Array(d.buffers[only(i for i in graph.arguments if graph.values[i].eltype === Int32)]) == fill(Int32(200), 3)
    # Scores stored with their mask, as a step whose layers share one mask
    # stores them: a block whose positions all lie past the length sweeps
    # no features and stores minus infinity.
    scored(q, k, v, len) = (s = Einops.@einsum(k, q, "d n h b, d (g h) b -> n g h b", h = size(k, 3)) .* 0.25f0;
        s = ifelse.((Int32(1):Int32(size(k, 2))) .<= reshape(len, 1, 1, 1, :), s, -Inf32);
        (Einops.@einsum(v, exp.(s .- T.logsumexp(s; dims = 1)), "d n h b, n g h b -> d (g h) b"), s))
    q3, k3, v3 = single(data(64, 8, 3; scale = 0.1)), single(data(64, 200, 2, 3; scale = 0.2)), single(data(64, 200, 2, 3; scale = 0.3))
    p = trace(scored, q3, k3, v3, n)
    # Four queries by eight keys a tile, which only the scores' orientation
    # with the queries as rows fits: blocks many enough that their sum is not
    # split, which a block ruled out could not skip.
    ex = withenv(() -> prepare(p, map(CuArray, (q3, k3, v3, n))...; target), "TEMPEST_PRODUCT_TILE" => "4,8,16")
    @test any(k -> occursin("masked tiles skipped", string(k)), ex.kernels)
    for m in (n, Int32[200, 5, 64])
        bind!(ex, 4 => CuArray(m))
        (o, s), (o′, s′) = map(Array, C.leaves(outputs(execute!(ex)))), interpret(p, q3, k3, v3, m)
        @test agree([o], [o′]; rtol = 1.0e-4)
        @test isinf.(s) == isinf.(s′) && agree([s[isfinite.(s)]], [s′[isfinite.(s′)]]; rtol = 1.0e-4)
    end
    # The mask as an additive bias two layers share, stored once: the sums
    # over keys read the length only through it, and are built with it among
    # their buffers, as their claims are to be measured. Before, a sum's
    # build found a buffer for the length only where a kernel decided before
    # it had read the length, and otherwise fell to the floor's kernels.
    function biased(q, k, v, len)
        b = ifelse.((Int32(1):Int32(size(k, 2))) .<= reshape(len, 1, 1, 1, :), 0.0f0, -Inf32)
        attend(x) = (s = Einops.@einsum(k, x, "d n h b, d (g h) b -> n g h b", h = size(k, 3)) .* 0.25f0 .+ b;
            Einops.@einsum(v, exp.(s .- T.logsumexp(s; dims = 1)), "d n h b, n g h b -> d (g h) b"))
        attend(sin.(attend(q)))
    end
    p = trace(biased, q3, k3, v3, n)
    graph = C.lower(p)
    planned = C.plan(graph)
    for g in planned.groups
        any(v -> C.masked(graph, v) !== nothing, C.group_reads(graph, g)) || continue
        @test C.buffers!(C.Decider(target, graph; measure = false), planned, g)[graph.arguments[4]] !== nothing
    end
    ex = withenv(() -> prepare(p, map(CuArray, (q3, k3, v3, n))...; target), "TEMPEST_MEASURE" => "all")
    @test !any(k -> k isa C.FloorKernels, ex.kernels)
    @test count(k -> occursin("masked steps skipped", string(k)), ex.kernels) == 2
    for m in (n, Int32[200, 5, 64])
        bind!(ex, 4 => CuArray(m))
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q3, k3, v3, m)]; rtol = 1.0e-4)
    end
    # The mask as a condition two layers share, stored once, each choosing
    # its scores by it: a sum over keys that loads it finds its formula, the
    # condition being false where it fails, and stops at the length; and the
    # scores, stored bare and read only where it holds, are computed only in
    # the tiles it leaves. The results are those of every step and tile run,
    # to within how the tile compiler rounds a step's products, which it
    # chooses kernel by kernel: the steps a mask leaves are the same sums in
    # the same order either way, and a step skipped adds the sum's identity.
    # tileiras 13.4 rounded each product and the two kernels agreed bit for
    # bit; 13.5 fuses them into the sum except four of the last step's in the
    # kernel whose step count it knows, 0.02 eps apart normwise, where one
    # key dropped is 18,000.
    function chosen(q, k, v, len)
        seen = axes(k, 2) .<= reshape(len, 1, 1, 1, :)
        attend(x) = (s = ifelse.(seen, Einops.@einsum(k, x, "d n h b, d (g h) b -> n g h b", h = size(k, 3)) .* 0.25f0, -Inf32);
            Einops.@einsum(v, exp.(s .- T.logsumexp(s; dims = 1)), "d n h b, n g h b -> d (g h) b"))
        attend(sin.(attend(q)))
    end
    # Over 512 keys, split-K online softmax fuses `Q·Kᵀ` into the sweep over
    # keys so both layers skip masked steps without materialising scores.
    k5, v5, n5 = single(data(64, 512, 2, 3; scale = 0.2)), single(data(64, 512, 2, 3; scale = 0.3)), Int32[37, 512, 1]
    p = trace(chosen, q3, k5, v5, n5)
    prepared(prog, skip) = withenv(() -> prepare(prog, map(CuArray, (q3, k5, v5, n5))...; target), "TEMPEST_SKIP_MASKED" => skip)
    ex, every = prepared(p, "1"), prepared(p, "0")
    @test count(k -> occursin("masked steps skipped", string(k)) && occursin("online softmax", string(k)), ex.kernels) == 2
    for m in (n5, Int32[512, 5, 130])
        bind!(ex, 4 => CuArray(m))
        bind!(every, 4 => CuArray(m))
        o = Array(only(C.leaves(outputs(execute!(ex)))))
        @test agree([o], [Array(only(C.leaves(outputs(execute!(every)))))]; rtol = 1.0e-6)
        @test agree([o], [interpret(p, q3, k5, v5, m)]; rtol = 1.0e-4)
    end
    # When bare scores stay stored (read by two reductions, both only where
    # `seen` holds), their product skips masked tiles and the reductions skip
    # masked steps.
    function chosen_stored(q, k, v, len)
        seen = axes(k, 2) .<= reshape(len, 1, 1, 1, :)
        function attend(x)
            qk = Einops.@einsum(k, x, "d n h b, d (g h) b -> n g h b", h = size(k, 3)) .* 0.25f0
            s = ifelse.(seen, qk, -Inf32)
            o = Einops.@einsum(v, exp.(s .- T.logsumexp(s; dims = 1)), "d n h b, n g h b -> d (g h) b")
            (o, sum(ifelse.(seen, qk, 0.0f0); dims = 1))
        end
        o1, t1 = attend(q)
        o2, t2 = attend(sin.(o1))
        (o2, t1 .+ t2)
    end
    ps_bare = trace(chosen_stored, q3, k5, v5, n5)
    ex_b, every_b = prepared(ps_bare, "1"), prepared(ps_bare, "0")
    @test count(k -> occursin("masked steps skipped", string(k)), ex_b.kernels) >= 2
    @test count(k -> occursin("masked tiles skipped", string(k)), ex_b.kernels) == 2
    for m in (n5, Int32[512, 5, 130])
        bind!(ex_b, 4 => CuArray(m))
        bind!(every_b, 4 => CuArray(m))
        got = map(Array, C.leaves(outputs(execute!(ex_b))))
        @test agree(got, map(Array, C.leaves(outputs(execute!(every_b)))); rtol = 1.0e-6)
        @test agree(got, C.leaves(interpret(ps_bare, q3, k5, v5, m)); rtol = 1.0e-4)
    end
    # Over a BFloat16s.BFloat16 cache, the probabilities rounded to it
    # before their product, as Vallmo's decode rounds them: the product
    # reads the length only through their mask.
    half(q, k, v, len) = (s = Einops.@einsum(k, q, "d n h b, d (g h) b -> n g h b", h = size(k, 3)) .* 0.25f0;
        s = ifelse.((Int32(1):Int32(size(k, 2))) .<= reshape(len, 1, 1, 1, :), s, -Inf32);
        Einops.@einsum(v, BFloat16s.BFloat16.(exp.(s .- T.logsumexp(s; dims = 1))), "d n h b, n g h b -> d (g h) b"))
    qh, kh, vh = BFloat16s.BFloat16.(q), BFloat16s.BFloat16.(k), BFloat16s.BFloat16.(v)
    p = trace(half, qh, kh, vh, n)
    ex = prepare(p, map(CuArray, (qh, kh, vh, n))...; target)
    @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, qh, kh, vh, n)]; rtol = 1.0e-2)
    # Scores whose query a mask in memory chooses lane by lane, as a
    # rotation's stored mask does, stepping 128 deep along the features:
    # tileiras 13.4 gets the product wrong when the mask is loaded as Bool,
    # so it is loaded as bytes.
    chosen(q, k, m) = Einops.@einsum(k, BFloat16s.BFloat16.(ifelse.(m, q, -q)), "d n h b, d (g h) b -> n g h b", h = size(k, 3))
    q2, k2 = single(data(256, 8, 1; scale = 0.1)), BFloat16s.BFloat16.(single(data(256, 128, 2, 1; scale = 0.2)))
    m = isodd.(reshape(1:length(q2), size(q2)) .÷ 3)
    p = trace(chosen, q2, k2, m)
    ex = withenv(() -> prepare(p, map(CuArray, (q2, k2, m))...; target), "TEMPEST_PRODUCT_TILE" => "128,4,128")
    @test occursin("tile 128×4×128", string(only(ex.kernels)))
    @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q2, k2, m)]; rtol = 1.0e-2)
    # With a key head per query head, the scores of one query are a product
    # of one row, no product of tiles: its sweep over keys is a fold that
    # recomputes them, generated as one.
    k1, v1 = single(data(16, 200, 8, 3; scale = 0.2)), single(data(16, 200, 8, 3; scale = 0.3))
    p = trace(decode, q, k1, v1, n)
    ex = prepare(p, map(CuArray, (q, k1, v1, n))...; target, recompute = streaming(p, target))
    @test !(only(ex.kernels) isa C.FloorKernels)
    @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q, k1, v1, n)]; rtol = 1.0e-4)

    # Decode over a long cache with few query heads per KV head and a shared
    # log-sum-exp beside the weighted sum (as Inkling-2's sink gate reads):
    # splitting the online-softmax product across keys (`summing split N ways`)
    # merges both the (D, G, H) weighted sum and the narrower (G, H) log-sum-exp
    # partials cleanly, including empty split chunks when `pos` is short or 0.
    function decode_with_lse(q, k, v, len)
        s = Einops.@einsum(k, q, "d h c, d (g h) -> c g h", h = size(k, 2)) ./ sqrt(Float32(size(q, 1)))
        s = ifelse.(axes(k, 3) .<= reshape(len, 1, 1, 1), s, -Inf32)
        lse = T.logsumexp(s; dims = 1)
        o = Einops.@einsum(v, exp.(s .- lse), "d h c, c g h -> d (g h)")
        (ifelse.(reshape(len .> 0, 1, 1), o, 0.0f0), lse)
    end
    qs = single(data(128, 24; scale = 0.1))
    ks = single(data(128, 8, 2048; scale = 0.1))
    vs = single(data(128, 8, 2048; scale = 0.1))
    len_s = Int32[100]
    ps = trace(decode_with_lse, qs, ks, vs, len_s)
    exs = prepare(ps, map(CuArray, (qs, ks, vs, len_s))...; target)
    @test all(k -> !(k isa C.FloorKernels), exs.kernels)
    @test any(k -> occursin("summing split", string(k)) && occursin("online softmax", string(k)) && occursin("masked steps skipped", string(k)), exs.kernels)
    for m in (Int32[0], Int32[1], Int32[100], Int32[1000], Int32[2048])
        bind!(exs, 4 => CuArray(m))
        got = map(Array, C.leaves(outputs(execute!(exs))))
        if m[1] == 0
            @test all(iszero, got[1]) && all(isfinite, got[1])
        else
            want = C.leaves(interpret(ps, qs, ks, vs, m))
            @test agree(got, want; rtol = 1.0e-4)
        end
    end
    # Transposed split-K orientation (`3×128`, tile `4×64×16`) where `lse` is
    # unstored and read by a narrower post-fold output (as Inkling-2's sink
    # gate reads reshaped `lse`): the unstored fold's partial and fold
    # workspaces must omit the unspanned `Dh` axis so `outputs at the folds'
    # positions` does not try to broadcast a wider tile into a narrower output.
    function decode_with_unstored_lse(q, k, v, len)
        s = Einops.@einsum(k, q, "d h c, d (g h) -> c g h", h = size(k, 2)) ./ sqrt(Float32(size(q, 1)))
        s = ifelse.(axes(k, 3) .<= reshape(len, 1, 1, 1), s, -Inf32)
        lse = T.logsumexp(s; dims = 1)
        o = Einops.@einsum(v, exp.(s .- lse), "d h c, c g h -> d (g h)")
        gate = exp.(.-abs.(reshape(lse, 1, 24)))
        ifelse.(reshape(len .> 0, 1, 1), o .* gate, 0.0f0)
    end
    pu = trace(decode_with_unstored_lse, qs, ks, vs, len_s)
    exu = withenv(() -> prepare(pu, map(CuArray, (qs, ks, vs, len_s))...; target), "TEMPEST_PRODUCT_TILE" => "4,64,16")
    @test all(k -> !(k isa C.FloorKernels), exu.kernels)
    @test any(k -> occursin("tile 4×64×16", string(k)) && occursin("summing split", string(k)) && occursin("online softmax", string(k)), exu.kernels)
    for m in (Int32[0], Int32[1], Int32[100], Int32[2048])
        bind!(exu, 4 => CuArray(m))
        got = Array(only(C.leaves(outputs(execute!(exu)))))
        if m[1] == 0
            @test all(iszero, got) && all(isfinite, got)
        else
            want = Array(only(C.leaves(interpret(pu, qs, ks, vs, m))))
            @test agree([got], [want]; rtol = 1.0e-4)
        end
    end
end

# Attention's online softmax recomputed inside a projection of its output, as
# a layer's output projection may read it, its scores stored, as attention
# over a cache the call writes keeps them. A head's scores are the same
# across a tile of the head's features, which the projection sums over: its
# product's sum of the softmax's weights reads them as a matrix of positions
# and queries. Before, the weights' tile was shaped by the axes the scores'
# index mentions, the features among them, and no claim on the projection
# built (tileiras refused to broadcast 32 features to one): Qwen3.5-4B's
# output projection, 2560 by 4 queries summing 4096 features, at T = 4.
@testset "attention's online softmax recomputed inside a projection of its output" begin
    function projected(w, k, v, q, len)
        s = Einops.@einsum(k, q, "d n h, d (g h) t -> n g h t", h = size(k, 3)) .* 0.125f0
        s = ifelse.(axes(k, 2) .<= reshape(len, 1, 1, 1, :), s, -Inf32)
        e = exp.(s .- maximum(s; dims = 1))
        o = Einops.@einsum(v, e ./ sum(e; dims = 1), "d n h, n g h t -> d (g h) t")
        (transpose(w) * reshape(o, :, size(o, 3)), s)
    end
    w, k, v = single(data(256, 32; scale = 0.1)), single(data(64, 64, 2; scale = 0.2)), single(data(64, 64, 2; scale = 0.3))
    q, len = single(data(64, 4, 4; scale = 0.1)), Int32[61, 62, 63, 64]
    p = trace(projected, w, k, v, q, len)
    target = T.CUDATarget(T.cuTileGenerator())
    graph = C.rewrite(C.lower(p); rounded = C.rounded_backward(target))
    online = only(v for (v, x) in enumerate(graph.values) if x.definition isa C.Reduction && x.definition.fold isa C.IR.Relative)
    ex = prepare(p, map(CuArray, (w, k, v, q, len))...; target, recompute = [online])
    projection = only(k for (k, g) in enumerate(ex.plan.groups) if online in C.recomputed_in(g))
    @test ex.decisions[projection].choice.implementation isa T.cuTileGenerator && ex.decisions[projection].how !== :instead
    @test all(d -> d === nothing || isempty(d.failed), ex.decisions)
    (y, s), (y′, s′) = map(Array, C.leaves(outputs(execute!(ex)))), interpret(p, w, k, v, q, len)
    @test agree([y], [y′]; rtol = 1.0e-4)
    @test isinf.(s) == isinf.(s′) && agree([s[isfinite.(s)]], [s′[isfinite.(s′)]]; rtol = 1.0e-4)
end

# Dense recomputing sweep with few kept blocks splits along the swept key axis
# (#47), matching the interpreter across runtime sequence lengths.
@testset "dense recomputing sweep splits when kept blocks are few" begin
    function mha_decode(q, k, v, len)
        s = Einops.@einsum(k, eltype(k).(q), "d h c b, d h t b -> c h t b") ./ sqrt(Float32(size(k, 1)))
        s = ifelse.(axes(k, 3) .<= reshape(len, 1, 1, 1, :), s, typemin(eltype(s)))
        Einops.@einsum(v, exp.(s .- T.logsumexp(s; dims = 1)), "d h c b, c h t b -> d h t b")
    end
    q = BFloat16.(single(data(64, 4, 1, 1; scale = 0.1)))
    k = BFloat16.(single(data(64, 4, 512, 1; scale = 0.2)))
    v = BFloat16.(single(data(64, 4, 512, 1; scale = 0.2)))
    len = Int32[137]
    p = trace(mha_decode, q, k, v, len)
    target = T.CUDATarget(T.cuTileGenerator())
    ex = prepare(p, map(CuArray, (q, k, v, len))...; target, recompute = streaming(p, target))
    @test all(k -> !(k isa C.FloorKernels), ex.kernels)
    @test any(k -> occursin("split", string(k)) && occursin("online softmax", string(k)) && occursin("masked steps skipped", string(k)), ex.kernels)
    for m in (Int32[137], Int32[512], Int32[1])
        bind!(ex, 4 => CuArray(m))
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, q, k, v, m)]; rtol = 2.0e-2)
    end
end

# Paged KV attention over a shared 3D physical pool `(Dh, P * Np, Hkv)` reshaped
# to `(Dh, P, Np, Hkv)` on read and indexed through `block_table::(Mp, B)`.
# Splitting the gathered page axis out of `(s, p)` lets `view_of` emit block-
# offset strided tile loads (`View.dynamic`) with `masked steps skipped` and
# `online softmax`, donating the physical pool in place across GQA decode,
# prefill, MHA (`G = 1`), and relative-bias + sink (Inkling-2) attention.
@testset "paged KV attention on cuTile" begin
    Dh, P, Mp, Np, B = 64, 32, 16, 128, 4
    scratch_slot = Int32((Np - 1) * P + 1)
    bt_h = reshape(Int32.(mod1.((1:(Mp * B)) .* 7 .+ 3, Np - 1)), Mp, B)
    slots_for(pos_h, bt = bt_h) = [pos_h[t, b] > 0 ? Int32((bt[fld1(pos_h[t, b], P), b] - 1) * P + mod1(pos_h[t, b], P)) : scratch_slot
        for t in axes(pos_h, 1), b in axes(pos_h, 2)]

    for (label, dh, Hq, Hkv, pos_h) in (
        ("GQA decode", Dh, 8, 2, Int32[37 128 0 490]),
        ("GQA decode Dh=128", 128, 8, 2, Int32[37 128 0 490]),
        ("GQA prefill", Dh, 8, 2, hcat(Int32.(1:64), Int32.(1:64), vcat(Int32.(1:25), zeros(Int32, 39)), zeros(Int32, 64))),
        ("MHA decode", Dh, 2, 2, Int32[37 128 0 490]),
    )
        @testset "$label" begin
            Tlen = size(pos_h, 1)
            K0 = BFloat16.(single(data(dh, P * Np, Hkv; scale = 0.2)))
            V0 = BFloat16.(single(data(dh, P * Np, Hkv; scale = 0.2)))
            q = BFloat16.(single(data(dh, Hq, Tlen, B; scale = 0.1)))
            k = BFloat16.(single(data(dh, Hkv, Tlen, B; scale = 0.2)))
            v = BFloat16.(single(data(dh, Hkv, Tlen, B; scale = 0.2)))
            sl_h = slots_for(pos_h)
            K_ref, V_ref = Float32.(K0), Float32.(V0)
            want = Ops.paged_attention!(K_ref, V_ref, Float32.(q), Float32.(k), Float32.(v), bt_h, sl_h, pos_h, P)
            K_ref_bf, V_ref_bf = copy(K0), copy(V0)
            Ops.write_paged_kv!(K_ref_bf, k, sl_h)
            Ops.write_paged_kv!(V_ref_bf, v, sl_h)

            Kd, Vd = CuArray(K0), CuArray(V0)
            qd, kd, vd, btd, sld, posd = map(CuArray, (q, k, v, bt_h, sl_h, pos_h))
            prog = T.compile((K, V, q, k, v, bt, sl, pos) -> Ops.paged_attention!(K, V, q, k, v, bt, sl, pos, P),
                Kd, Vd, qd, kd, vd, btd, sld, posd)
            ex = prog.executable
            @test length(ex.storage.donated) == 2 && isempty(ex.storage.staged)
            @test all(k -> !(k isa C.FloorKernels), ex.kernels)
            if dh == 128
                # 128×4×32 at 4 warps spills past SPILL_THRESHOLD (168 B) and
                # falls back via SpillFallback; flips once #148 lands.
                @test_broken all(d -> d === nothing || isempty(d.failed), ex.decisions)
            else
                @test all(d -> d === nothing || isempty(d.failed), ex.decisions)
            end
            @test any(k -> occursin("online softmax", string(k)) && occursin("masked steps skipped", string(k)), ex.kernels)
            got = Array(prog(Kd, Vd, qd, kd, vd, btd, sld, posd))
            @test all(isfinite, got)
            @test agree([got], [want]; rtol = 2.0e-2)
            # Active slots written match reference; unused pool pages untouched.
            @test Array(Kd)[:, 1:(P * (Np - 1)), :] == K_ref_bf[:, 1:(P * (Np - 1)), :]
            @test Array(Vd)[:, 1:(P * (Np - 1)), :] == V_ref_bf[:, 1:(P * (Np - 1)), :]
        end
    end

    # Single-page context (Mp = 1, P = 32): every swept axis has one tile
    # (`step_indices` with no active swept axis) and still produces exact output.
    @testset "single-page context" begin
        Hq, Hkv = 8, 2
        bt1 = bt_h[1:1, :]
        pos_h = Int32[5 32 0 17]
        sl_h = slots_for(pos_h, bt1)
        K0 = BFloat16.(single(data(Dh, P * Np, Hkv; scale = 0.2)))
        V0 = BFloat16.(single(data(Dh, P * Np, Hkv; scale = 0.2)))
        q = BFloat16.(single(data(Dh, Hq, 1, B; scale = 0.1)))
        k = BFloat16.(single(data(Dh, Hkv, 1, B; scale = 0.2)))
        v = BFloat16.(single(data(Dh, Hkv, 1, B; scale = 0.2)))
        want = Ops.paged_attention!(Float32.(K0), Float32.(V0), Float32.(q), Float32.(k), Float32.(v), bt1, sl_h, pos_h, P)
        Kd, Vd = CuArray(K0), CuArray(V0)
        args = map(CuArray, (q, k, v, bt1, sl_h, pos_h))
        prog = T.compile((K, V, q, k, v, bt, sl, pos) -> Ops.paged_attention!(K, V, q, k, v, bt, sl, pos, P), Kd, Vd, args...)
        @test all(k -> !(k isa C.FloorKernels), prog.executable.kernels)
        @test agree([Array(prog(Kd, Vd, args...))], [want]; rtol = 2.0e-2)
    end

    @testset "relative bias + sink decode" begin
        Hq, Hkv, d_rel, ext = 8, 2, 16, 32
        pos_h = Int32[37 128 0 490]
        sl_h = slots_for(pos_h)
        K0 = BFloat16.(single(data(Dh, P * Np, Hkv; scale = 0.2)))
        V0 = BFloat16.(single(data(Dh, P * Np, Hkv; scale = 0.2)))
        q = BFloat16.(single(data(Dh, Hq, 1, B; scale = 0.1)))
        k = BFloat16.(single(data(Dh, Hkv, 1, B; scale = 0.2)))
        v = BFloat16.(single(data(Dh, Hkv, 1, B; scale = 0.2)))
        r = BFloat16.(single(data(d_rel, Hq, 1, B; scale = 0.1)))
        proj = BFloat16.(single(data(ext, d_rel; scale = 0.1)))
        sink = single(data(1, Hq, 1, B; scale = 0.5))
        K_ref, V_ref = Float32.(K0), Float32.(V0)
        want = Ops.paged_attention_rel!(K_ref, V_ref, Float32.(q), Float32.(k), Float32.(v), Float32.(r), Float32.(proj), sink, bt_h, sl_h, pos_h, P)

        Kd, Vd = CuArray(K0), CuArray(V0)
        args = map(CuArray, (q, k, v, r, proj, sink, bt_h, sl_h, pos_h))
        prog = T.compile((K, V, q, k, v, r, proj, sink, bt, sl, pos) -> Ops.paged_attention_rel!(K, V, q, k, v, r, proj, sink, bt, sl, pos, P),
            Kd, Vd, args...)
        ex = prog.executable
        @test length(ex.storage.donated) == 2 && isempty(ex.storage.staged)
        @test all(k -> !(k isa C.FloorKernels), ex.kernels)
        @test all(d -> d === nothing || isempty(d.failed), ex.decisions)
        @test any(k -> occursin("online softmax", string(k)) && occursin("masked steps skipped", string(k)), ex.kernels)
        got = Array(prog(Kd, Vd, args...))
        @test all(isfinite, got)
        @test agree([got], [want]; rtol = 2.0e-2)
    end

    # Two mask classes in one sweep (`class_steps!`) recomputing over the same
    # paged KV pool: hoisted dynamic offsets stay scoped to each class's branch
    # and never leak into sibling branches or post-loop code.
    @testset "paged KV with multiple mask classes" begin
        Hq, Hkv = 8, 2
        function two_classes(K_pool, V_pool, q, bt, lo, hi)
            Dh, total, Hkv = size(K_pool)
            Np = total ÷ P
            Mp = size(bt, 1)
            K = reshape(K_pool, Dh, P, Np, Hkv)[:, :, bt, :]
            V = reshape(V_pool, Dh, P, Np, Hkv)[:, :, bt, :]
            kp = reshape(1:(P * Mp), P, Mp, 1, 1, 1)
            s = C.contract(K, reshape(eltype(K).(q), Dh, Hq ÷ Hkv, Hkv, B),
                (1, 2, 3, 4, 5), (1, 6, 5, 4), (2, 3, 6, 5, 4)) ./ sqrt(Float32(Dh))
            s1 = ifelse.(kp .<= reshape(hi, 1, 1, 1, 1, B), s, typemin(eltype(s)))
            s2 = ifelse.(kp .>= reshape(lo, 1, 1, 1, 1, B), s, typemin(eltype(s)))
            o1 = C.contract(V, exp.(s1 .- T.logsumexp(s1; dims = (1, 2))),
                (1, 2, 3, 4, 5), (2, 3, 6, 5, 4), (1, 6, 5, 4))
            o2 = C.contract(V, exp.(s2 .- T.logsumexp(s2; dims = (1, 2))),
                (1, 2, 3, 4, 5), (2, 3, 6, 5, 4), (1, 6, 5, 4))
            reshape(o1 .+ o2, Dh, Hq, B)
        end
        K0 = BFloat16.(single(data(Dh, P * Np, Hkv; scale = 0.2)))
        V0 = BFloat16.(single(data(Dh, P * Np, Hkv; scale = 0.2)))
        q = BFloat16.(single(data(Dh, Hq, B; scale = 0.1)))
        lo_h = Int32[200, 100, 300, 64]
        hi_h = Int32[300, 400, 500, 256]
        p = trace(two_classes, K0, V0, q, bt_h, lo_h, hi_h)
        target = T.CUDATarget(T.cuTileGenerator())
        ex = prepare(p, map(CuArray, (K0, V0, q, bt_h, lo_h, hi_h))...; target, recompute = streaming(p, target))
        @test all(k -> !(k isa C.FloorKernels), ex.kernels)
        @test any(k -> occursin("folds stepping by their masks", string(k)), ex.kernels)
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, K0, V0, q, bt_h, lo_h, hi_h)]; rtol = 2.0e-2)
    end
end
