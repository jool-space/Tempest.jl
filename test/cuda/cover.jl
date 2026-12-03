# The cover on CUDA: claims timed on buffers of their own, choices measured and
# kept in the tuning record, a search that tries the variants of the option
# that measures best, unmeasured a claim's step as the estimate ranks it, a
# comparison measured where the record refutes an estimate, what a kernel's
# tiles read again, of a value and of a shifted read's border, and what a view
# reaches, products proposed apart from a fold among them that is not one, a
# claim of an element a block priced by its blocks, a step's map measured on
# the floor beside its claim, and the implementations a target names.
include("../fixtures/programs.jl")

# Claims are timed on buffers of their own, which a kernel reads as data:
# an integer array is an index there, and zero is outside every axis. The
# buffers hold integers spread over the axes they index, so that timing
# every option of a gather (the floor too, with bounds checked as under
# `Pkg.test`) reads in bounds, and a gather or a scatter reads or writes
# as many places as it has indices: the arguments here are indices, and
# no two of an argument's entries are alike.
@testset "timed on trial buffers, a gather reads in bounds" begin
    @testset "$name" for (name, f, args) in filter(((_, _, args),) -> any(a -> a isa AbstractArray{<:Integer}, args), PROGRAMS)
        for p in (trace(f, args...), differentiate(trace(f, args...)))
            graph = C.lower(p)
            planned = C.plan(graph)
            d = C.Decider(T.CUDATarget(), graph; measure = false)
            foreach(g -> C.buffers!(d, planned, g), planned.groups)
            indices = [b for (v, b) in zip(graph.values, d.buffers) if b !== nothing && v.eltype <: Integer && !(v.definition isa C.ConstantArray)]
            @test !isempty(indices) && all(b -> all(>=(1), Array(b)), indices)
            held = [d.buffers[a] for a in graph.arguments if graph.values[a].eltype <: Integer && d.buffers[a] !== nothing]
            @test !isempty(held) && all(b -> allunique(Array(b)), held)
            reference = filter(!isnothing, C.leaves(interpret(p, args...)))
            ex = prepare(p, map(x -> x isa AbstractArray ? CuArray(x) : x, args)...; target = T.CUDATarget(), measure = :all)
            @test agree(filter(!isnothing, C.leaves(outputs(execute!(ex)))), reference)
        end
    end
end

@testset "rates from elsewhere price a plan, and make none wrong" begin
    # The device's own, where Tempest ships them: those the suite prices on.
    C.device_name(T.CUDATarget()) == "NVIDIA GB10" && @test !isempty(C.shipped_rates(T.CUDATarget()))
    # The rates a decider reads, shipped for the device or fitted on another
    # version of a package, whose kernels are faster or slower than they
    # say, only price the options: with one package's products priced a
    # thousand times slower, the plan takes the other's, and agrees with the
    # interpreter as the first does.
    a, b = single(data(512, 256; scale = 0.1)), single(data(256, 384))
    p = trace((a, b) -> a * b, a, b)
    target = T.CUDATarget()
    rates = C.Decider(target, C.lower(p)).calibration
    reference = interpret(p, a, b)
    function package_with(slow)
        dir = mktempdir()
        withenv("TEMPEST_CACHE" => dir) do
            for (k, v) in rates
                C.save_record(C.rates_path(target), k, startswith(k, "$slow ") && occursin(r" (rate|split|recompute)$", k) ? 1.0e-3 * v : v)
            end
            ex = prepare(p, CuArray(a), CuArray(b); target, measure = :none)
            @test agree(C.leaves(outputs(execute!(ex))), [reference]; rtol = 1.0e-4)
            C.package_of(only(ex.decisions).choice.implementation)
        end
    end
    @test package_with(:cuBLAS) === :cuTile
    @test package_with(:cuTile) === :cuBLAS
end

@testset "choosing between claims" begin
    # Half-precision products cuBLAS claims and cuTile claims under each
    # of its tiles, every option measured at preparation and kept in the
    # tuning record.
    a, b = Float16.(data(1024, 256; scale = 0.1)), Float16.(data(256, 1024))
    p = trace((a, b) -> a * b, a, b)
    target = T.CUDATarget()
    prepared() = prepare(p, CuArray(a), CuArray(b); target, measure = :all)
    ex = prepared()
    x = only(ex.decisions)
    @test x.how === :measured && length(x.options) >= 2
    @test length(unique(C.package_of(o.implementation) for o in x.options)) == 2
    @test occursin("chosen by measurement", sprint(explain, ex))
    path = C.record_path(target)
    lines = readlines(path)
    @test length(lines) >= 2
    # Given the record, preparing again measures nothing and chooses alike.
    again = prepared()
    @test readlines(path) == lines && only(again.decisions).choice.key == x.choice.key
    # A measurement overrides the estimate only beyond the noise margin.
    rewrite(f) = write(path, join((string(k, '\t', f(k, parse(Float64, t))) for (k, t) in split.(lines, '\t')), '\n') * '\n')
    other = first(o for o in x.options if o.key != x.choice.key)
    rewrite((k, t) -> k == other.key ? 1.0e-7 : 1.0e-5)
    @test only(prepared().decisions).choice.key == other.key
    rewrite((k, t) -> 1.0e-5)
    @test only(prepared().decisions).choice.key == first(x.options).key
    @test isapprox(Array(only(C.leaves(outputs(execute!(prepared()))))), interpret(p, a, b); rtol = 2 * eps(Float16))
end

# A proposal is compared by measurement where the record refutes an estimate
# on either side: here every claim on the kernel that recomputes `q` takes a
# second by the record, far past its estimate, and recomputing it is
# measured, and loses, however far apart the estimates are.
@testset "a comparison the record refutes is measured" begin
    x, w = single(data(64, 48)), single(data(64, 64))
    function f(x, w)
        q = C.contract(w, x, (1, 2), (1, 3), (2, 3))
        s = C.contract(q, q, (1, 2), (1, 3), (2, 3))
        T.logsumexp(s; dims = 1)
    end
    graph = C.lower(trace(f, x, w))
    q = only(C.recomputable_folds(graph))
    d = C.Decider(T.CUDATarget(), graph; measure = :close)
    base = C.generator_plan(d)
    trial = C.plan(graph; recompute = [q])
    recomputing = [g for g in trial.groups if q in C.recomputed_in(g)]
    @test !isempty(recomputing)
    # The options a decision chooses among are the searched ones, whose keys
    # differ from the unsearched options' where the search grew variants.
    foreach(g -> foreach(o -> d.record[o.key] = 1.0, C.decide(d, trial, g).options), recomputing)
    c = C.compare(d, trial, base)
    @test c.how === :measured
    @test !C.cheaper(c)
end

# Attention's scores and their gradient, each the size of every pair of
# positions, are proposed for recomputing in a training step whose update
# replaces the projections' weights in place: the projections stay stored,
# and the cover proposes the folds that read them. Whether a proposal is
# taken is the device's. By estimate it rests on the calibration, measured in
# each process, which tips the call either way: one GB10 stored both scores,
# in 15 kernels, where another recomputed them, in 10, and a smaller fold
# there by 247 μs against 249. Measured, at TF32, it rests on the device's
# times: the GB10 recomputes both, which pays by three times or so, and an
# RTX 6000 Ada one. Measured, a comparison is decided by its times where
# they part beyond the noise and by its estimates where they do not: on an
# H100 the gradient's fold recomputed was timed at 73.1 μs against 70.3
# stored, a tie, and taken on estimates of 31.9 against 61.6. So what is
# asserted holds on any device: both proposals are made; with every option
# measured, since measuring close calls alone keeps an estimate that is no
# close call, as the forward's 337 μs against 1020 was on the GB10, each
# comparison is decided by measurement exactly where its sides' times part,
# and each proposal is taken or refused as its comparison decides; a fold
# taken is not stored, and with both taken nothing the size of the scores
# is; and the plan agrees with the interpreter.
@testset "attention's scores are proposed for recomputing in a step that replaces its weights" begin
    function step(x, wq, wk, wv)
        heads(w) = reshape(w * x, 64, 4, 1024, 2)
        loss(wq, wk, wv) = sum(abs2, Ops.attention(heads(wq), heads(wk), heads(wv); causal = true))
        l, (gq, gk, gv) = T.withgradient(loss, wq, wk, wv)
        (l, wq .- 0.01f0 .* gq, wk .- 0.01f0 .* gk, wv .- 0.01f0 .* gv)
    end
    args = (single(data(256, 2048)), (single(data(256, 256; scale = 0.1)) for _ in 1:3)...)
    p = trace(step, args...)
    target = T.CUDATarget(; precision = :tf32)
    reference = filter(!isnothing, C.leaves(interpret(p, args...)))
    prepared(measure) = prepare(p, map(CuArray, args)...; target, measure, replaces = (2 => 2, 3 => 3, 4 => 4))
    pairs(ex, v) = ex.plan.graph.values[v].dims == (1024, 4, 1024, 2)
    recomputes(ex) = [c for c in ex.considered if c.proposal isa C.Recompute && pairs(ex, c.proposal.value)]
    estimated = prepared(:none)
    @test length(unique(c.proposal.value for c in recomputes(estimated))) == 2
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(estimated)))), reference; rtol = 1.0e-2)
    measured = prepared(:all)
    @test length(unique(c.proposal.value for c in recomputes(measured))) == 2
    took(side) = sum(x -> x[3].measured, side; init = 0.0)
    parted(c) = C.past(maximum(took, c.sides), minimum(took, c.sides), C.NOISE)
    @test all(c -> (c.comparison.how === :measured) == parted(c.comparison) && c.accepted == C.cheaper(c.comparison), recomputes(measured))
    recomputed = unique(c.proposal.value for c in recomputes(measured) if c.accepted)
    @test !any(v -> measured.plan.stored[v], recomputed)
    @test length(recomputed) < 2 || !any(v -> measured.plan.stored[v] && pairs(measured, v), eachindex(measured.plan.graph.values))
    @test agree(filter(!isnothing, C.leaves(outputs(execute!(measured)))), reference; rtol = 1.0e-2)
end

# In inference, projections have no in-place weight update keeping them out of
# `recomputable_folds`, so the first wave proposes the projection and holds
# back the attention scores that read it. Once the projection stays stored, a
# later wave proposes the scores; and `revisited_maps` walks into recomputed
# folds so a map computed over the query (such as a normalization) can be
# stored apart rather than recomputed across every key block, while pure maps
# of positions (such as a causal mask) are not proposed for storage.
@testset "attention's scores are proposed in inference after projections stay stored" begin
    function infer(wq, x, k, v)
        q0 = reshape(wq * x, 64, 4, 256, 2)
        q = q0 ./ sqrt.(sum(abs2, q0; dims = 1) .+ 1.0f-6)
        Ops.attention(q, k, v; causal = true)
    end
    wq = single(data(256, 256; scale = 0.1))
    x = single(data(256, 512; scale = 0.1))
    k = single(data(64, 4, 256, 2; scale = 0.2))
    v = single(data(64, 4, 256, 2; scale = 0.3))
    p = trace(infer, wq, x, k, v)
    graph = C.rewrite(C.lower(p))
    scores_ids = findall(x -> x.definition isa C.Reduction && x.dims == (256, 4, 256, 2), graph.values)
    @test length(scores_ids) == 1
    scores = only(scores_ids)
    # First wave alone proposes the projection, holding back the scores.
    @test !(scores in C.recomputable_folds(graph))
    # With scores recomputed, `revisited_maps` finds the normalized query map
    # through the recomputed fold, and does not propose the causal position mask.
    recomp_plan = C.plan(graph; recompute = [scores])
    rev = C.revisited_maps(recomp_plan)
    @test any(u -> graph.values[u].dims == (64, 4, 256, 2), rev)
    @test !any(u -> C.of_positions(graph.values, u), rev)
    # The cover proposes and recomputes the scores without storing them.
    ex = prepare(p, map(CuArray, (wq, x, k, v))...; target = T.CUDATarget(), measure = :none)
    @test any(c -> c.proposal == C.Recompute(scores), ex.considered)
    @test !ex.plan.stored[scores]
    @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, wq, x, k, v)]; rtol = 1.0e-3)
    # Storing an intermediate map between a fold and its consumer does not let a
    # stale `Recompute` of the fold slip into an unclaimed `floor` kernel.
    function gated(w1, w2, x, y)
        s = w1 * x
        m = 1.0f0 ./ (1.0f0 .+ exp.(.-s))
        g = BFloat16.(y .* m)
        w2 * g
    end
    gargs = (single(data(256, 256; scale = 0.1)), BFloat16.(data(256, 256; scale = 0.1)),
        single(data(256, 256; scale = 0.1)), single(data(256, 256; scale = 0.1)))
    gp = trace(gated, gargs...)
    gex = prepare(gp, map(CuArray, gargs)...; target = T.CUDATarget(), measure = :none)
    @test !any(k -> k isa C.FloorKernels, gex.kernels)
    @test agree(C.leaves(outputs(execute!(gex))), [interpret(gp, gargs...)]; rtol = 2.0e-2)
end

@testset "the search is staged" begin
    # The generator claims a product under every output tile at the
    # default depth, and the cover tries the variants of the one that
    # measures best: its other depths, and its sum split the other way. A
    # close-call search tries fewer tiles than measuring every option
    # does, and chooses alike each time from the record. A product with
    # an epilogue, on a target of cuTile alone, at full precision:
    # depths 16 and 32, and a grid of few output tiles, so that the sum
    # splits.
    a, b, c = single(data(256, 4096; scale = 0.1)), single(data(4096, 256)), single(data(256))
    p = trace((a, b, c) -> gelu.(a * b .+ c), a, b, c)
    target = T.CUDATarget(T.cuTileGenerator())
    dir = mktempdir()
    rates = C.rates_path(target)
    isfile(rates) && (mkpath(joinpath(dir, "tuning")); cp(rates, joinpath(dir, "tuning", basename(rates))))
    ext = Base.get_extension(Tempest, :cuTileExt)
    tile(o) = (s = o.claim.schedule; (s.tiling[1].tile, s.tiling[3].tile, s.tiling[2].tile, s.splits))
    withenv("TEMPEST_CACHE" => dir) do
        prepared(measure) = only(x for x in prepare(p, CuArray(a), CuArray(b), CuArray(c); target, measure).decisions
            if x !== nothing && x.choice.implementation isa ext.cuTileGenerator && x.choice.claim.schedule.sketch === :product)
        staged = prepared(:close)
        tiles = map(tile, staged.options)
        @test staged.how === :measured
        # Every non-spilling output tile at depth 16, the default, and the
        # variants of the best: at least its other depth and its split, fewer
        # than all.
        @test length(unique(t[1:2] for t in tiles if t[3] == 16)) >= 2
        @test length(tiles) >= 4
        again = prepared(:close)
        @test again.choice.key == staged.choice.key && length(again.options) == length(staged.options)
        # Every option, in both orientations, the product commuting: each
        # orientation's non-spilling output tiles at the default depth, and the
        # variants of those measured best.
        every = prepared(:all)
        @test length(staged.options) < length(every.options)
        rows(o) = o.claim.schedule.tiling[1].axes
        orientations = unique(map(rows, every.options))
        @test length(orientations) == 2
        @test all(r -> length(unique(tile(o)[1:2] for o in every.options if rows(o) == r && tile(o)[3] == 16)) >= 2, orientations)
        @test all(t -> t[1:3] in [(tm, tn, tk) for (tm, tn) in ((64, 64), (128, 64), (64, 128), (32, 64)) for tk in (16, 32)],
            map(tile, every.options))
    end
end

@testset "a matrix-vector product searches its step along the sum" begin
    # A matrix stored along its sum times one column is the streamed
    # reduction of the sum, and the cover tries the tiles the generator
    # offers in stages: 16 or 32 rows stepping 256, then the other steps of
    # the best of those rows. Rows
    # enough for 64 blocks, so that the sum streams rather than splits.
    w, x = single(data(512, 4096; scale = 0.1)), single(data(512, 1))
    p = trace((w, x) -> Einops.@einsum(w, x, "k m, k n -> m n"), w, x)
    target = T.CUDATarget(T.cuTileGenerator())
    dir = mktempdir()
    rates = C.rates_path(target)
    isfile(rates) && (mkpath(joinpath(dir, "tuning")); cp(rates, joinpath(dir, "tuning", basename(rates))))
    ext = Base.get_extension(Tempest, :cuTileExt)
    step(o) = (s = o.claim.schedule; s.tiling[ext.sweep_axis(s)].tile)
    withenv("TEMPEST_CACHE" => dir) do
        ex = prepare(p, CuArray(w), CuArray(x); target, measure = :close)
        d = only(d for d in ex.decisions if d !== nothing && d.choice.implementation isa ext.cuTileGenerator)
        rows(o) = (s = o.claim.schedule; s.tiling[findfirst(ax -> !ax.reduced, s.tiling)].tile)
        tried = Set((rows(o), step(o)) for o in d.options if o.implementation isa ext.cuTileGenerator)
        @test issubset([(64, 32), (16, 256), (32, 256)], tried)
        @test all(((r, _),) -> r in (16, 32, 64), tried)
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, w, x)]; rtol = 1.0e-4)
    end
end

@testset "unmeasured, a matrix-vector product steps as its estimate ranks" begin
    # A decoding step's down projection: 2560 outputs of weights in
    # BFloat16 kept 32 rows to a block, summing 9216 of the gate's silu
    # times the up projection, which the cover stores apart or each step
    # computes, as it prices them (see `revisited_maps`). Measuring nothing,
    # the first claim steps 32 along the sum, and the tile of the
    # generator's offer estimated best stands beside it among the options:
    # no variant the generator offers of it is estimated below it by more
    # than the error of the form that prices both.
    w = BFloat16s.BFloat16.(data(9216, 2560; scale = 0.01))
    gate, up = single(data(9216, 1)), single(data(9216, 1))
    p = trace((w, gate, up) -> Einops.@einsum(w, gate ./ (1 .+ exp.(-gate)) .* up, "k m, k n -> m n"), w, gate, up)
    target = T.CUDATarget(T.cuTileGenerator())
    dir = mktempdir()
    rates = C.rates_path(target)
    isfile(rates) && (mkpath(joinpath(dir, "tuning")); cp(rates, joinpath(dir, "tuning", basename(rates))))
    ext = Base.get_extension(Tempest, :cuTileExt)
    step(o) = (s = o.claim.schedule; s.tiling[ext.sweep_axis(s)].tile)
    withenv("TEMPEST_CACHE" => dir) do
        ex = prepare(p, CuArray(w), CuArray(gate), CuArray(up); target, measure = :none)
        product(k, d) = d !== nothing && d.choice.implementation isa ext.cuTileGenerator && !isempty(ex.plan.groups[k].reductions)
        k = only(k for (k, d) in enumerate(ex.decisions) if product(k, d))
        d = ex.decisions[k]
        claim = only(o for o in d.options if o.implementation isa ext.cuTileGenerator && o.order == 1 && o !== d.choice)
        @test d.how === :estimated && d.choice.order == 1
        @test step(claim) == 32 && step(d.choice) > 32 && d.choice.estimate < claim.estimate
        decider = C.Decider(target, ex.plan.graph; measure = :none)
        g, view = ex.plan.groups[k], C.group_view(ex.plan, ex.plan.groups[k])
        work(c) = C.said(target, d.choice.implementation, c, view).work
        @test all(d.choice.variants) do c
            C.choice(decider, ex.plan, g, view, d.choice.implementation, c).estimate *
                C.estimate_error(decider, d.choice.implementation, work(d.choice.claim), work(c)) >= d.choice.estimate
        end
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, w, gate, up)]; rtol = 1.0e-2)
    end
end

@testset "unmeasured, a gathered matrix-vector product steps as its estimate ranks" begin
    # A mixture of experts' gate and up products for one token: each chosen
    # expert's weights in BFloat16, gathered by its index, times the token.
    # A gather's steps are priced by the runs and the tile it reads, as a
    # view's are, so the first claim's 32 columns, 64 bytes of each row, do
    # not estimate best, and a longer step is chosen.
    w = BFloat16s.BFloat16.(data(2560, 1152, 12; scale = 0.01))
    experts, x = [3, 9, 1, 12, 5, 7, 11, 2], single(data(2560, 1))
    p = trace((w, e, x) -> Einops.@einsum(w[:, :, e], x, "i o k, i t -> o k t"), w, experts, x)
    target = T.CUDATarget(T.cuTileGenerator())
    dir = mktempdir()
    rates = C.rates_path(target)
    isfile(rates) && (mkpath(joinpath(dir, "tuning")); cp(rates, joinpath(dir, "tuning", basename(rates))))
    ext = Base.get_extension(Tempest, :cuTileExt)
    step(o) = (s = o.claim.schedule; s.tiling[ext.sweep_axis(s)].tile)
    withenv("TEMPEST_CACHE" => dir) do
        ex = prepare(p, CuArray(w), CuArray(experts), CuArray(x); target, measure = :none)
        d = only(d for d in ex.decisions if d !== nothing && d.choice.implementation isa ext.cuTileGenerator)
        @test d.how === :estimated && step(d.choice) > 32
        @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, w, experts, x)]; rtol = 1.0e-2)
    end
end

@testset "a streamed column swept again searches its step" begin
    # A softmax over columns longer than a tile holds writes each column
    # after the log-sum-exp it reads, sweeping the column again, and the
    # cover tries the longer steps that keep the second read in L2; a fold
    # alone sweeps once and has none.
    x = single(data(9000, 64))
    target = T.CUDATarget(T.cuTileGenerator())
    dir = mktempdir()
    rates = C.rates_path(target)
    isfile(rates) && (mkpath(joinpath(dir, "tuning")); cp(rates, joinpath(dir, "tuning", basename(rates))))
    ext = Base.get_extension(Tempest, :cuTileExt)
    step(o) = (s = o.claim.schedule; s.tiling[ext.sweep_axis(s)].tile)
    withenv("TEMPEST_CACHE" => dir) do
        for (f, steps) in ((softmax_columns, [1024, 4096, 8192]), (x -> sum(x; dims = 1), [1024]))
            p = trace(f, x)
            ex = prepare(p, CuArray(x); target, measure = :close)
            d = only(d for d in ex.decisions if d !== nothing && d.choice.claim.schedule.sketch === :streamed)
            @test sort([step(o) for o in d.options if o.implementation isa ext.cuTileGenerator]) == steps
            @test agree(C.leaves(outputs(execute!(ex))), [interpret(p, x)]; rtol = 1.0e-4)
        end
    end
end

@testset "products grouped with a product by a constant" begin
    # Products of one factor with several, grouped as one kernel and the
    # first by a constant zero, which no product claim takes, are a streamed
    # reduction in the generator's plan: a tile per row of the first factor
    # and head, each reading every other factor of its head whole, a tile at
    # a time, the first factor read by 64 tiles, and the estimate counts the
    # 63 reads after the first. Its refinement, a tile of two columns, rows
    # and all, each reading the first factor's head whole, would hold more
    # than 64 KB of what its steps load, past what a block holds (see
    # `held_bytes`): it took 274 μs where the claim takes 93, and is not
    # offered.
    q = single(data(64, 128, 16; scale = 0.1))
    states = [single(data(128, 128, 16; scale = 0.01 * k)) for k in 1:4]
    head(q, s) = C.contract(q, s, (1, 4, 3), (4, 2, 3), (1, 2, 3))
    p = trace((q, s...) -> (head(q, fill!(similar(first(s)), 0)), map(x -> head(q, x), s)...), q, states...)
    target = T.CUDATarget(T.cuTileGenerator())
    d = C.Decider(target, C.lower(p); measure = :none)
    base = C.generator_plan(d)
    g = only(base.groups)
    x = C.decide(d, base, g)
    @test all(o -> o.claim.schedule.sketch === :streamed, x.options)
    reread(o) = maximum(w -> sum(x -> x.bytes, w.rereads; init = 0.0), C.estimate(o.implementation, o.claim, target, C.group_view(base, g)))
    @test all(o -> reread(o) == 63 * sizeof(q), x.options)
    # cuTile proposes the four products as one group, a product's, the
    # product by zero a kernel of its own. Whether the cover takes it is a
    # tie: timed, the two kernels take 82 to 86 μs and the streamed group 88,
    # and the estimates call it either way within twice the device's
    # bandwidth.
    plan, considered = C.cover(d)
    @test count(k -> k.proposal isa C.Candidate && length(k.proposal.sets) == 1 && length(C.fixes(k.proposal)) == 4 && C.fixes(k.proposal) ⊆ g.reductions, considered) == 1
    ex = prepare(p, CuArray(q), map(CuArray, states)...; target)
    @test agree(C.leaves(outputs(execute!(ex))), C.leaves(interpret(p, q, states...)); rtol = 1.0e-5)
    # Products of parts of one value, which the generator groups by that
    # value with a product by zero, share no read: cuTile proposes them
    # apart, each a kernel. Of one factor with each state, they share it, and
    # are proposed as one group.
    proposed(p) = (d = C.Decider(target, C.lower(p); measure = :none); (p = C.generator_plan(d); C.candidates(T.cuTileGenerator(), target, p, eachindex(p.groups))))
    a = single(data(64, 4 * 128; scale = 0.1))
    parts(a, s...) = (a[:, 1:128] * fill!(similar(s[1][:, :, 1]), 0), ntuple(k -> a[:, (128k - 127):128k] * s[k][:, :, 1], 4)...)
    found = proposed(trace(parts, a, states...))
    @test length(only(found)) == 4 && all(set -> length(set) == 1, only(found))
    found = proposed(p)
    @test only(found) isa Vector{Int} && length(only(found)) == 4
end

@testset "what a view at a head's offset reaches" begin
    # The gradient of chunks of a sequence sums each chunk's into its place:
    # each is read at its head's offset, a view whose last axis steps one
    # element at a time over the offsets of every head but the last. Its
    # bytes are the value's, not that axis's extent times the others'.
    x, w, m = single(data(64, 64, 512; scale = 0.1)), single(data(64, 64, 32; scale = 0.2)), single(data(64, 64; scale = 0.3))
    chunk(x, n) = reshape(x, 64, 64, 16, 32)[:, :, n, :]
    loss(x, w, m) = sum(n -> sum(abs2, C.contract(chunk(x, n) .* m, w, (1, 4, 3), (4, 2, 3), (1, 2, 3))), 1:16)
    target = T.CUDATarget(T.cuTileGenerator())
    d = C.Decider(target, C.lower(differentiate(trace(loss, x, w, m))); measure = :none)
    base = C.generator_plan(d)
    g = only(g for g in base.groups if g.domain == size(x))
    chosen = C.decide(d, base, g).choice
    moved = sum(v -> C.value_bytes(base.graph.values[v]), [collect(C.group_reads(base.graph, g)); filter(v -> base.stored[v], C.members(g))])
    @test only(C.estimate(chosen.implementation, chosen.claim, target, C.group_view(base, g))).bytes == moved
end

# A kernel reading a sum by key that another kernel computes moves what it
# reads of the sum, as of any value it reads; the elements a sum by key
# combines are moved by the kernel that sums them. Priced as the summing
# kernel, by the sum's reduced axes taken as axes of the reader's domain, a
# reader over fewer axes than the sum reduces threw, as seed 10 of the
# randomized checker did, and one over as many was priced for twice its
# domain: 768 bytes where a kernel over 8×6 that reads the matrix and the
# gather's adjoint and writes the gradient moves 576.
@testset "what a kernel reading a sum by key moves" begin
    target = T.CUDATarget(T.cuTileGenerator())
    @testset "$name" for (name, f, args) in [
        ("a vector gathered by a matrix of indices", (x, i) -> sum(x[i] .* 0.3f0) + sum(abs2, x) * 0.1f0,
         (data(32), Int32.(reshape(mod1.(7 .* (1:12), 32), 4, 3)))),
        ("a matrix gathered by two vectors", (x, i, j) -> sum(abs2, x[i, j]) + sum(abs2, x) * 0.1f0,
         (data(8, 6), Int32[3, 1, 3, 8, 3], Int32[6, 6, 1])),
    ]
        args = map(single, args)
        d = C.Decider(target, C.lower(differentiate(trace(f, args...))); measure = :none)
        base = C.generator_plan(d)
        g = only(g for g in base.groups if any(v -> base.graph.values[v].definition isa C.Keyed, C.group_reads(base.graph, g)))
        chosen = C.decide(d, base, g).choice
        @test chosen.implementation isa T.cuTileGenerator
        moved = sum(v -> C.value_bytes(base.graph.values[v]), [collect(C.group_reads(base.graph, g)); filter(v -> base.stored[v], C.members(g))])
        @test only(C.estimate(chosen.implementation, chosen.claim, target, C.group_view(base, g))).bytes == moved
    end
end

# A stencil's step reads its grid at each neighbour, the index held at the
# border where a shift runs off it: the loads at the border read a row or a
# column, and only what a column load reads is read again by every tile of
# 256×4 along the second axis. The estimate counts those columns, not the
# whole grid each time.
@testset "what a shifted read reads again" begin
    u = single(data(256, 256; scale = 0.1))
    shifted(u) = vcat(u[1:1, :], u[1:(end - 1), :]) .+ vcat(u[2:end, :], u[end:end, :]) .+
        hcat(u[:, 1:1], u[:, 1:(end - 1)]) .+ hcat(u[:, 2:end], u[:, end:end])
    target = T.CUDATarget(T.cuTileGenerator())
    d = C.Decider(target, C.lower(trace(shifted, u)); measure = :none)
    base = C.generator_plan(d)
    g = only(base.groups)
    chosen = C.decide(d, base, g).choice
    work = only(C.estimate(chosen.implementation, chosen.claim, target, C.group_view(base, g)))
    @test 0 < sum(x -> x.bytes, work.rereads) < sizeof(u)
end

# A gather visits its keys' rows apart, block by block; the visits past the
# rows the keys reach come back to those rows, which any block may visit,
# and are read again from the cache where they all fit it: 64 rows of 4 KiB
# that 65536 keys visit took 322 μs on GB10, priced at 987 when every visit
# came from memory.
@testset "what a gather's keys visit again" begin
    gathered_sums(W, idx) = sum(W[:, idx]; dims = 1)
    W, idx = single(data(1024, 64)), Int32.(rand(Xoshiro(3), 1:64, 4096))
    target = T.CUDATarget(T.cuTileGenerator())
    d = C.Decider(target, C.lower(trace(gathered_sums, W, idx)); measure = :none)
    base = C.generator_plan(d)
    g = only(base.groups)
    chosen = C.decide(d, base, g).choice
    work = only(C.estimate(chosen.implementation, chosen.claim, target, C.group_view(base, g)))
    visits = only(x for x in work.rereads if x.among == 1)
    @test visits.held <= sizeof(W)
    @test visits.held + visits.bytes ≈ 4096 * 1024 * sizeof(Float32) rtol = 0.05
end

# A matrix repeated along its first axis is read through a remainder, and
# the generator claims it a tile a block and an element a block. Unmeasured,
# the second is priced by its blocks' starts and the first is chosen: the
# two were estimated alike, and on the GB10 the second took 98 μs where the
# first took under one.
@testset "a claim of an element a block is priced by its blocks" begin
    x = single(data(512, 16))
    target = T.CUDATarget(T.cuTileGenerator())
    ext = Base.get_extension(Tempest, :cuTileExt)
    d = C.Decider(target, C.lower(trace(x -> repeat(x, 16, 1), x)); measure = :none)
    base = C.generator_plan(d)
    g = only(base.groups)
    view = C.group_view(base, g)
    decision = C.decide(d, base, g)
    blocks(o) = only(C.said(target, o.implementation, o.claim, view).work).blocks
    by_element = only(o for o in decision.options if o.implementation isa ext.cuTileGenerator && blocks(o) == 16 * length(x))
    start = C.memory!(d, :cuTile).start
    @test start > 0
    @test blocks(decision.choice) == 16 * length(x) / 1024
    @test by_element.estimate > blocks(by_element) * start > decision.choice.estimate
end

# A map whose kernel runs once per step of a recurrence is offered to the
# floor beside its claim, and both are measured: the floor compiles once per
# shape, and a stencil's step, which cuTile reads through gathers, ran
# faster there. A program's map run once is not.
@testset "a step's map measures the floor beside its claim" begin
    u = single(data(256, 256; scale = 0.1))
    graph = C.lower(trace(u -> exp.(u) .* 2, u))
    target = T.CUDATarget(T.cuTileGenerator())
    for steps in (1, 100)
        d = C.Decider(target, graph; measure = :none, steps)
        base = C.generator_plan(d)
        os = C.options(d, base, only(base.groups))
        floor = findfirst(o -> o.implementation === nothing, os)
        @test (floor !== nothing) == (steps > 1)
        steps > 1 && @test sort(C.measured_ranks(d, os)) == eachindex(os)
    end
end

# An implementation of a package not loaded.
struct NotLoaded <: C.Implementation end
C.Implement.loaded(::Type{NotLoaded}) = false

@testset "implementation sets" begin
    w, x, b = Float32.(data(96, 80; scale = 0.1)), Float32.(data(80, 112)), Float32.(data(96))
    p = trace((w, x, b) -> gelu.(w * x .+ b), w, x, b)
    # A target holds the implementations it uses, by default Tempest's own
    # whose packages are loaded, as every worker loads them; the floor is
    # always there.
    @test C.implementations(T.CUDATarget()) == (T.cuBLASProducts(), T.cuDNNAttention(), T.cuTileGenerator())
    ex = prepare(p, CuArray(w), CuArray(x), CuArray(b); target = T.CUDATarget(T.cuTileGenerator()))
    @test C.implementations(ex.target) == (T.cuTileGenerator(),)
    @test occursin("implementations cuTileGenerator() and the floor", sprint(explain, ex))
    @test sprint(show, T.CUDATarget(T.cuTileGenerator(); precision = :tf32)) == "CUDATarget(cuTileGenerator(); precision = :tf32)"
    # One of Tempest's own cannot be made before its package loads.
    @test occursin("needs Nothing loaded", message(() -> C.Implement.needs(NotLoaded(), :Nothing)))
end

@testset "cuTile compiler hints share one generated function" begin
    Ext = Base.get_extension(Tempest, :cuTileExt)
    a, b = Float32.(data(128, 64; scale = 0.1)), Float32.(data(64, 128; scale = 0.1))
    p = C.plan(C.lower(trace((a, b) -> a * b, a, b)))
    g = only(p.groups)
    gv = C.group_view(p, g)
    target = T.CUDATarget(T.cuTileGenerator(); precision = :tf32)
    base = first(Ext.product_claims(target, gv))
    s = base.schedule
    with_occ = Ext.Claim(Ext.TileSchedule(s.sketch, s.tiling, s.splits, 2, s.swizzle, s.precision, s.options))
    with_workers = Ext.Claim(Ext.TileSchedule(s.sketch, s.tiling, s.splits, s.occupancy, s.swizzle, s.precision,
        Ext.ProductOptions(8, s.options.transposes, s.options.inner)))
    # Occupancy and worker-warp hints share one emitted key derived from
    # schedule_key with blanked hints, while schedule_key and compiled
    # CuFunctions remain distinct.
    @test Ext.emitted_key(s) == Ext.schedule_key(Ext.without_hints(s))
    @test Ext.emitted_key(s) == Ext.emitted_key(with_occ.schedule) == Ext.emitted_key(with_workers.schedule)
    @test Ext.schedule_key(base) != Ext.schedule_key(with_occ)
    @test Ext.schedule_key(base) != Ext.schedule_key(with_workers)
    @test !hasfield(Ext.TileKernel, :occupancy) && !hasfield(Ext.TileKernel, :workers)
    d = C.Decider(target, p.graph; measure = :none)
    bufs = C.buffers!(d, p, g)
    r = C.Resources(target)
    run_base, _ = C.Implement.build_claim(T.cuTileGenerator(), base, target, gv, bufs, C.resources!(r, T.cuTileGenerator()))
    emitted_count = length(Ext.EMITTED.table)
    emitted_entry = get(Ext.EMITTED, (Ext.derived(gv), Ext.emitted_key(s), Int[], C.permits_rewrites(target)), nothing)
    @test emitted_entry !== nothing
    @test Ext.kernel_hints(only(emitted_entry.kernels), with_occ.schedule) == (2, with_occ.schedule.options.workers)
    @test Ext.kernel_hints(only(emitted_entry.kernels), with_workers.schedule) == (with_workers.schedule.occupancy, 8)
    @test Ext.kernel_hints(Ext.TileKernel("plain", ()), with_occ.schedule) == (nothing, nothing)
    run_workers, _ = C.Implement.build_claim(T.cuTileGenerator(), with_workers, target, gv, bufs, C.resources!(r, T.cuTileGenerator()))
    run_occ, _ = C.Implement.build_claim(T.cuTileGenerator(), with_occ, target, gv, bufs, C.resources!(r, T.cuTileGenerator()))
    @test length(Ext.EMITTED.table) == emitted_count
    @test get(Ext.EMITTED, (Ext.derived(gv), Ext.emitted_key(with_workers.schedule), Int[], C.permits_rewrites(target)), nothing) === emitted_entry
    @test only(run_base.launches).fun !== only(run_workers.launches).fun
    @test only(run_base.launches).fun !== only(run_occ.launches).fun
    run_workers()
end

@testset "square product orientations have distinct record names and choice keys" begin
    Ext = Base.get_extension(Tempest, :cuTileExt)
    a, b = Float32.(data(128, 64; scale = 0.1)), Float32.(data(64, 128; scale = 0.1))
    p = C.plan(C.lower(trace((a, b) -> a * b, a, b)))
    g = only(p.groups)
    gv = C.group_view(p, g)
    target = T.CUDATarget(T.cuTileGenerator(); precision = :tf32)
    cs = Ext.product_claims(target, gv)
    # Both orientations (M, N) and (N, M) are offered for the 128×128 product;
    # without the row/column axes in `record_name`, the two orientations print
    # identically and collide in `d.record` and `d.built`.
    orientations = unique((c.schedule.tiling[1].axes, c.schedule.tiling[3].axes) for c in cs)
    @test length(orientations) == 2
    @test length(cs) == 2 * length(unique(string(c) for c in cs))
    names = [C.Implement.record_name(T.cuTileGenerator(), c) for c in cs]
    @test allunique(names)
    d = C.Decider(target, p.graph; measure = :none)
    keys = [C.choice_key(d, p, g, T.cuTileGenerator(), c) for c in cs]
    @test allunique(keys)
end
