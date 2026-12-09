# Implementations propose and claim, and the cover takes by cost: candidates
# of an implementation's own in place of the generator's groups, recomputing
# a fold where it is read, priced where an implementation claims every kernel
# that recomputes it, recomputing maps read shifted in the kernel that reads
# them, and storing a map apart from a kernel that applies a function an
# implementation cannot lower, or whose claim failed to build, or that a
# product recomputes for each block of its rows.

# An implementation that proposes each product alone, grown from its fold, in
# place of the generator's product with the work after it; it claims a lone
# product as free, so the cover takes it. A candidate over several domains
# (the product and a sum over its result) does not form a group.
struct HostProducts <: C.Implementation end
lone_product(g) = g.kind === :reduction && all(in(g.reductions), C.members(g)) && C.product_axes(g) !== nothing
C.candidates(::HostProducts, ::T.CPUTarget, p, groups) = [C.grow(p.graph, r, set -> length(set) <= 1)
    for g in C.group_views(p, groups) if g.kind === :reduction && C.product_axes(g) !== nothing for r in g.reductions]
C.claims(::HostProducts, ::T.CPUTarget, g) = lone_product(g) ? [:host] : []
C.estimate(::HostProducts, claim, target, g) = [C.Work(0.0)]
C.build_claim(::HostProducts, claim, target, g, buffers, _) = g.reference(target, buffers)

@testset "candidates from implementations" begin
    a, b = data(6, 5; scale = 0.3), data(5, 4)
    p = trace((a, b) -> tanh.(a * b), a, b)
    @test length(C.plan(C.lower(p)).groups) == 1 # the generator fuses the tanh
    ex = prepare(p, a, b; target = T.CPUTarget(HostProducts()))
    @test length(C.fixes(only(taken(ex)))) == 1
    @test length(ex.plan.groups) == 2
    @test isapprox(only(C.leaves(outputs(execute!(ex)))), interpret(p, a, b); rtol = 1.0e-12)
    @test occursin("from HostProducts replaces", sprint(explain, ex))
    # The product, the tanh and a sum over the result span two domains.
    graph = C.lower(trace((a, b) -> sum(tanh.(a * b); dims = 2), a, b))
    planned = C.plan(graph)
    r = only(g.reductions[1] for g in planned.groups if C.product_axes(C.group_view(planned, g)) !== nothing)
    @test_throws C.NotAGroup C.plan(graph; fixed = [C.grow(graph, r, set -> length(set) <= 3)])
end

# What an executable's launches share is made once per executable, as the
# first claim that needs it is built, and given to every claim of its
# implementation the executable builds; another executable has its own, and
# one whose claims it builds none of has none made. It goes with the
# executable.
struct SharingProducts <: C.Implementation end
mutable struct Shared
    made::Int
end
struct SharingLaunch
    launch::Any
    shared::Shared
end
(l::SharingLaunch)() = l.launch()
const SHARED = Ref(0)
C.candidates(::SharingProducts, target::T.CPUTarget, p, groups) = C.candidates(HostProducts(), target, p, groups)
C.claims(::SharingProducts, target::T.CPUTarget, g) = C.claims(HostProducts(), target, g)
C.estimate(::SharingProducts, claim, target, g) = [C.Work(0.0)]
C.resources(::SharingProducts, ::T.CPUTarget) = Shared(SHARED[] += 1)
C.build_claim(::SharingProducts, claim, target, g, buffers, shared) =
    ((launch, description) -> (SharingLaunch(launch, shared), description))(g.reference(target, buffers)...)

@testset "what an executable's launches share" begin
    a, b, c = data(6, 5; scale = 0.3), data(5, 4), data(4, 3)
    p = trace((a, b, c) -> tanh.((a * b) * c), a, b, c)
    target = T.CPUTarget(SharingProducts())
    shared(ex) = unique(l.shared for l in ex.launches if l isa SharingLaunch)
    exs = [prepare(p, a, b, c; target) for _ in 1:2]
    @test count(l -> l isa SharingLaunch, exs[1].launches) == 2 && length(shared(exs[1])) == 1
    @test only(shared(exs[1])) !== only(shared(exs[2]))
    @test isapprox(only(C.leaves(outputs(execute!(exs[1])))), interpret(p, a, b, c); rtol = 1.0e-12)
    made = SHARED[]
    prepare(trace(a -> tanh.(a), a), a; target)
    @test SHARED[] == made
    # Prepared in a function of its own: code at the top level keeps what it
    # computed alive until it ends.
    prepared_and_let_go() = WeakRef(only(shared(prepare(p, a, b, c; target))))
    gone = prepared_and_let_go()
    foreach(_ -> GC.gc(true), 1:3)
    @test gone.value === nothing
end

# Recomputing a fold where it is read is a proposal: priced only where an
# implementation that recomputes folds claims every kernel that recomputes
# it, and taken by cost. These implementations claim groups over three axes,
# or that recompute nothing; one finds recomputing slow, the other cheap.
# Recomputing `q` in the product of `s`, over three axes, is proposed and
# priced; recomputing `s` in the logsumexp, over two axes, is never priced,
# since nothing claims that kernel, and `s` reads `q` inside its sweep.
struct RecomputesOverThree{Cheap} <: C.Implementation end
C.recomputes_folds(::RecomputesOverThree, target) = true
C.claims(::RecomputesOverThree, target, g) = isempty(C.recomputed_in(g)) || length(g.domain) >= 3 ? (:claim,) : ()
C.estimate(::RecomputesOverThree{Cheap}, claim, target, g) where {Cheap} =
    [C.Work(0.0; flops = isempty(C.recomputed_in(g)) == Cheap ? 1.0 : 1.0e-6)]

@testset "recomputing a fold is a proposal, priced where its kernels are claimed" begin
    x, w = data(8, 6), data(8, 8)
    function f(x, w)
        q = C.contract(w, x, (1, 2), (1, 3), (2, 3))
        s = C.contract(q, q, (1, 2), (1, 3), (2, 3))
        T.logsumexp(s; dims = 1)
    end
    graph = C.lower(trace(f, x, w))
    q = only(C.recomputable_folds(graph))
    @test graph.values[q].definition isa C.Reduction && graph.values[q].dims == (8, 6)
    for cheap in (false, true)
        d = C.Decider(T.CPUTarget(RecomputesOverThree{cheap}()), graph; measure = false)
        p, considered = C.cover(d)
        proposed = filter(c -> c.proposal isa C.Recompute, considered)
        @test map(c -> c.proposal.value, proposed) == [q]
        @test only(proposed).accepted == cheap
        @test (q in reduce(union, map(C.recomputed_in, p.groups); init = Set{Int}())) == cheap
        @test all(g -> !isempty(C.claims(RecomputesOverThree{cheap}(), d.target, C.group_view(p, g))), p.groups)
    end
end

# A map read at several positions is stored, and the kernel that reads it
# shifted, as a stencil reads its neighbours, reads it from memory: the cover
# proposes recomputing the maps of the kernel that stores it there, and one
# kernel is cheaper than two.
@testset "a kernel of maps read shifted is recomputed in the kernel that reads them" begin
    u = data(8, 8; scale = 0.1)
    neighbours(w) = vcat(w[1:1, :], w[1:(end - 1), :]) .+ vcat(w[2:end, :], w[end:end, :])
    p = trace(u -> (w = exp.(u) .* 2; w .+ neighbours(w)), u)
    d = C.Decider(T.CPUTarget(), C.lower(p); measure = :none)
    base = C.generator_plan(d)
    @test length(base.groups) == 2
    proposed = only(C.shifted_maps(base))
    @test proposed.values == [v for v in eachindex(base.stored) if base.stored[v] && base.owner[v] == base.owner[first(proposed.values)]]
    ex = prepare(p, u)
    @test length(ex.kernels) == 1
    @test any(c -> c.proposal isa C.RecomputeMaps && c.accepted, ex.considered)
    @test isapprox(only(C.leaves(outputs(execute!(ex)))), interpret(p, u); rtol = 1.0e-12)
end

# A map read once is recomputed where it is read, and a product recomputes
# its operand's activation for each block of the rows it writes: the cover
# proposes storing the activation, and each conversion it reads through, and
# takes the cheapest. Stored, the gate and up products write it, and the
# down product reads it and its weights alone, where it read both products
# and the sigmoid's pieces.
@testset "a map a product recomputes for each block of its rows is stored when that is cheaper" begin
    wg, wu, wd, x = data(16, 48; scale = 0.1), data(16, 48; scale = 0.2), data(48, 16; scale = 0.3), data(16, 8; scale = 0.4)
    swish(z) = z / (1 + exp(-z))
    p = trace((wg, wu, wd, x) -> wd' * (swish.(wg' * x) .* (wu' * x)), wg, wu, wd, x)
    ex = prepare(p, wg, wu, wd, x)
    stored = only(c.proposal for c in ex.considered if c.accepted)
    @test stored isa C.Store
    @test length(ex.plan.groups) == 2
    down = only(g for g in ex.plan.groups if !(stored.value in g.outputs))
    @test C.group_reads(ex.plan.graph, down) == Set([3, stored.value])
    @test isapprox(only(C.leaves(outputs(execute!(ex)))), interpret(p, wg, wu, wd, x); rtol = 1.0e-12)
    narrowed = C.plan(C.lower(trace((wg, wd, x) -> wd' * Float64.(Float32.(swish.(wg' * x))), wg, wd, x)))
    proposed = C.revisited_maps(narrowed)
    @test count(v -> narrowed.graph.values[v].definition.f isa C.Cast, proposed) == 2 && length(proposed) == 3
end

@testset "the floor reads a value loaded at several positions once" begin
    u = data(8, 8)
    bytes(f) = (p = C.plan(C.lower(trace(f, u))); only(C.floor_estimate(p, only(p.groups))).bytes)
    @test bytes(u -> u .+ vcat(u[2:end, :], u[end:end, :])) == bytes(u -> 2 .* u)
end

# An element that recomputes its column's sum reads the column at each of
# the sum's positions, once for the lanes side by side along the column
# where its index does not move with them: Inkling 2 Mini's controller
# norms, recomputed so at each of 2304×512 elements, took 8.8 ms a kernel
# where the floor priced reading each value once.
@testset "the floor reads a fold recomputed at each element at its extent" begin
    u = data(64, 8)
    unit(x) = x ./ sqrt.(sum(abs2, x; dims = 1))
    g = C.lower(trace(unit, u))
    p = C.plan(g; recompute = [v for v in eachindex(g.values) if g.values[v].definition isa C.Reduction])
    rereads(lanes) = sum(w -> sum(x -> x.bytes, w.rereads; init = 0.0), C.floor_estimate(p, only(p.groups), (items, positions, adjacent) -> nothing, lanes))
    @test rereads(1) == 64 * 8 * 63 * sizeof(Float64)
    @test rereads(32) == 64 * 8 * (64 / 32 - 1) * sizeof(Float64)
    @test only(only(C.floor_estimate(p, only(p.groups))).rereads).held == sizeof(u)
end

# Folds recomputed one inside another multiply their extents in the floor's
# bytes: six products of 1024 columns inside a recurrence's step are past
# what an Int holds, and the floor is priced by them all the same.
@testset "a recurrence's floor counts folds recomputed one inside another" begin
    function chained(W, x, h)
        for t in axes(x, 2)
            h = tanh.(h .+ W * (W * (W * (W * (W * (W * x[:, t]))))))
        end
        h
    end
    function bytes(n)
        g = C.lower(trace(chained, fill(0.001, n, n), fill(0.1, n, 3), fill(0.0, n)))
        p = C.plan(g; recompute = [v for v in eachindex(g.values) if g.values[v].definition isa C.Reduction])
        only(C.floor_estimate(p, only(k for k in p.groups if k.kind isa C.RecurrenceKind))).bytes
    end
    @test bytes(1024) > 1.0e19
    @test isapprox(bytes(1024) / bytes(64), 16.0^7; rtol = 0.05)
end

# A claim that fails to build is no option once it has, and the program is
# planned again: each map of the group it claimed is proposed to be stored
# apart. This implementation claims products and maps alike as free, and
# fails to build a group that applies `log10`, as cuTile does: the map is
# stored apart, run on the floor, and the product claimed. `explain` names
# the claim that failed.
struct NoLog10 <: C.Implementation end
applies_log10(g) = any(t -> t isa C.Apply && t.f === log10, C.subterms([g.terms[m] for m in C.members(g)]))
C.claims(::NoLog10, ::T.CPUTarget, g) = g.kind === :pointwise || lone_product(g) ? [:host] : []
C.estimate(::NoLog10, claim, target, g) = [C.Work(0.0)]
C.build_claim(::NoLog10, claim, target, g, buffers, _) = applies_log10(g) ? error("log10 has no lowering") : g.reference(target, buffers)

@testset "a map stored apart from a kernel whose claim failed to build" begin
    a, b = data(6, 5; scale = 0.3), abs.(data(5, 4)) .+ 1
    p = trace((a, b) -> a * log10.(b .^ 2), a, b)
    ex = @test_logs (:warn, r"failed to build") match_mode = :any prepare(p, a, b; target = T.CPUTarget(NoLog10()))
    @test isapprox(only(C.leaves(outputs(execute!(ex)))), interpret(p, a, b); rtol = 1.0e-12)
    stored = only(c.proposal for c in ex.considered if c.accepted)
    @test stored isa C.Store && ex.plan.stored[stored.value]
    floor, product = ex.decisions
    @test floor.choice.implementation === nothing && !isempty(floor.failed)
    @test product.choice.implementation isa NoLog10 && isempty(product.failed)
    text = sprint(explain, ex)
    @test occursin("is stored apart", text) && occursin("a claim of NoLog10 failed to build: log10 has no lowering", text)
end

# The same implementation, declaring what it cannot lower (`lowers`) rather
# than failing to build it: it claims no group that applies `log10`, and the
# map is stored apart without a build failing first.
struct DeclinesLog10 <: C.Implementation end
C.claims(::DeclinesLog10, ::T.CPUTarget, g) = (g.kind === :pointwise || lone_product(g)) && !applies_log10(g) ? [:host] : []
C.lowers(::DeclinesLog10, ::T.CPUTarget, t, g) = t.f !== log10
C.estimate(::DeclinesLog10, claim, target, g) = [C.Work(0.0)]
C.build_claim(::DeclinesLog10, claim, target, g, buffers, _) = g.reference(target, buffers)

@testset "a map stored apart from a kernel that applies a function an implementation cannot lower" begin
    a, b = data(6, 5; scale = 0.3), abs.(data(5, 4)) .+ 1
    p = trace((a, b) -> a * log10.(b .^ 2), a, b)
    ex = @test_nowarn prepare(p, a, b; target = T.CPUTarget(DeclinesLog10()))
    @test isapprox(only(C.leaves(outputs(execute!(ex)))), interpret(p, a, b); rtol = 1.0e-12)
    stored = only(c.proposal for c in ex.considered if c.accepted)
    @test stored isa C.Store && ex.plan.stored[stored.value]
    floor, product = ex.decisions
    @test floor.choice.implementation === nothing && isempty(floor.failed)
    @test product.choice.implementation isa DeclinesLog10 && isempty(product.failed)
    @test occursin("is stored apart", sprint(explain, ex))
end

# Each map of such a kernel is proposed to be stored apart (the square, the
# sum, the log10 and the product's terms), the one applying the function
# first by its gain; the others, priced in the starting plan against the
# kernel computing everything, are priced again in the plan that storing
# changed. There the maps the log10 map reads (numbered before it) are its
# own kernel's, which storing one apart leaves as it is: the comparison has
# no groups on either side, where the starting plan's had the product
# computing everything against the product reading the map.
@testset "a map stored apart is priced in the plan a storing taken changed" begin
    a, b = data(6, 5; scale = 0.3), data(5, 4)
    p = trace((a, b) -> a * log10.(1 .+ b .^ 2), a, b)
    ex = prepare(p, a, b; target = T.CPUTarget(DeclinesLog10()))
    @test isapprox(only(C.leaves(outputs(execute!(ex)))), interpret(p, a, b); rtol = 1.0e-12)
    stores = filter(c -> c.proposal isa C.Store, ex.considered)
    accepted = only(filter(c -> c.accepted, stores))
    @test ex.plan.graph.values[accepted.proposal.value].definition.f === log10
    @test length(stores) == 4
    for c in filter(c -> !c.accepted, stores)
        @test all(((plan, _, _),) -> plan.stored[accepted.proposal.value], c.comparison.sides[1])
        c.proposal.value < accepted.proposal.value || continue
        @test isempty(c.comparison.sides[1]) && isempty(c.comparison.sides[2])
    end
end

# A variant that fails to build is no option either, though the claim it
# varies, which builds, offers it again whenever the options are searched.
# The record times the variant faster, so it is chosen and fails first.
struct FailingVariant <: C.Implementation end
C.claims(::FailingVariant, ::T.CPUTarget, g) = g.kind === :pointwise ? [:base] : []
C.variants(::FailingVariant, ::T.CPUTarget, g, claim) = claim === :base ? [:variant] : []
C.estimate(::FailingVariant, claim, target, g) = [C.Work(0.0)]
C.build_claim(::FailingVariant, claim, target, g, buffers, _) = claim === :variant ? error("the variant has no lowering") : g.reference(target, buffers)

@testset "a variant that fails to build" begin
    x = data(8, 8)
    p = trace(x -> exp.(x) .+ 1, x)
    withenv("TEMPEST_CACHE" => mktempdir()) do
        target = T.CPUTarget(FailingVariant())
        d = C.Decider(target, C.rewrite(C.lower(p)); measure = :none)
        plan = C.generator_plan(d)
        g = only(plan.groups)
        for (claim, seconds) in ((:base, 2.0e-6), (:variant, 1.0e-6))
            C.save_record(C.record_path(target), C.choice_key(d, plan, g, FailingVariant(), claim), seconds)
        end
        ex = @test_logs (:warn, r"failed to build") match_mode = :any prepare(p, x; target)
        decision = only(ex.decisions)
        @test decision.choice.claim === :base && !isempty(decision.failed)
        @test isapprox(only(C.leaves(outputs(execute!(ex)))), interpret(p, x); rtol = 1.0e-12)
    end
end

# The floor a decider builds to time fails to build where its buffers cannot
# be allocated: here a map of 2^48 elements, as the GPT step's trials asked
# for 36 GiB on a device that had less. It is kept as failed, named as the
# floor, and loses every measurement, its time infinite; it stays its group's
# option of last resort, chosen where it is the only one.
@testset "a floor that fails to build" begin
    n = 2^16
    x, y, z = rand(Float32, n), rand(Float32, 1, n), rand(Float32, 1, 1, n)
    p = trace((x, y, z) -> x .* y .* z, x, y, z)
    withenv("TEMPEST_CACHE" => mktempdir()) do
        d = C.Decider(T.CPUTarget(), C.lower(p); measure = :none)
        plan = C.generator_plan(d)
        g = only(plan.groups)
        floor = C.choice(d, plan, g, C.group_view(plan, g), nothing, nothing)
        @test C.build_option!(d, plan, g, floor) === nothing
        @test d.record[floor.key] == Inf
        failure = only(C.failures(d, plan, g))
        @test failure.implementation == "floor" && occursin("OutOfMemoryError", failure.reason)
        decision = C.decide(d, plan, g)
        @test decision.choice.implementation === nothing && decision.how === :only && decision.measured == Inf
        @test decision.failed == [failure]
    end
end

# An implementation's own claims are measured where the estimate cannot rank
# them, within its error of the best; one estimated past the error only once
# the record refutes the best's estimate, a time past its error.
@testset "claims measured by the estimate's error" begin
    graph = C.lower(trace(x -> sum(x; dims = 1), data(4, 3)))
    d = C.Decider(T.CPUTarget(), graph; measure = :dry)
    option(estimate, key) = C.Choice(HostProducts(), :host, estimate, key, false, 1, Any[])
    os = [option(1.0e-5, "best"), option(1.4e-5, "near"), option(4.0e-5, "split")]
    @test C.measured_ranks(d, os) == [1, 2]
    d.record["best"] = 1.3e-5
    @test C.measured_ranks(d, os) == [1, 2]
    d.record["best"] = 2.0e-5
    @test C.measured_ranks(d, os) == [1, 2, 3]
end

# A side of a comparison is timed only until it has lost: the side known to be
# faster whole, the other no further once the least it can take passes that
# time beyond the noise; it is then decided against by what is known of it.
# Measuring nothing, a decider wants what one measuring close calls would time.
@testset "a comparison's side is timed until it has lost" begin
    graph = C.lower(trace(x -> sum(x; dims = 1), data(4, 3)))
    d = C.Decider(T.CPUTarget(), graph; measure = :none)
    side(groups...) = [(nothing, nothing, C.Decision(C.Choice(nothing, nothing, e, k, false, 0, Any[]), C.Choice[], :estimated, nothing, C.Failure[]))
        for (k, e) in groups]
    old = side("old" => 1.0e-5)
    d.record["old"] = 2.0e-5
    # Where the record refuted an estimate, a kernel priced past the other
    # side's time beyond its error is not begun.
    new = side("cheap" => 1.0e-6, "floor" => 1.0)
    C.measure_sides!(d, old, new, false)
    @test isempty(d.wanted)
    c = C.stopped(d, old, new, false)
    @test c.how === :estimated && c.old == 2.0e-5 && !C.cheaper(c)
    # In a close call, where estimates rank nothing, it is.
    C.measure_sides!(d, old, new, true)
    @test d.wanted == Set(["cheap", "floor"])
    @test C.stopped(d, old, new, true) === nothing
    # One priced within its error of it is begun.
    empty!(d.wanted)
    new = side("cheap" => 1.0e-6, "floor" => 2.5e-5)
    C.measure_sides!(d, old, new, false)
    @test d.wanted == Set(["cheap", "floor"])
    @test C.stopped(d, old, new, false) === nothing
    # Timed past it, the dearest first, the side has lost, and the rest is
    # not timed, in a close call too.
    d.record["floor"] = 3.0e-5
    for close in (false, true)
        empty!(d.wanted)
        C.measure_sides!(d, old, new, close)
        @test isempty(d.wanted)
        c = C.stopped(d, old, new, close)
        @test c.how === :measured && !C.cheaper(c)
    end
end

# A variant expands further only when it improves on the option that introduced
# it beyond the noise, avoiding multi-stage walks across tied options.
struct ChainVariant <: C.Implementation end
C.claims(::ChainVariant, ::T.CPUTarget, g) = g.kind === :pointwise ? [:base] : []
C.variants(::ChainVariant, ::T.CPUTarget, g, claim) =
    claim === :base ? [:tied, :faster] :
    claim === :tied ? [:from_tied] :
    claim === :faster ? [:from_faster] : []
C.estimate(::ChainVariant, claim, target, g) = [C.Work(0.0)]
C.build_claim(::ChainVariant, claim, target, g, buffers, _) = g.reference(target, buffers)

@testset "variant growth stops when a hop does not beat its parent" begin
    x = data(8, 8)
    p = trace(x -> exp.(x) .+ 1, x)
    target = T.CPUTarget(ChainVariant())
    # `:tied` (99 μs) is within noise of `:base` (100 μs) and does not expand
    # `:from_tied`; `:faster` (80 μs) beats `:base` beyond noise and expands
    # `:from_faster`. Under `:all`, both expand.
    function run_search(measure, times)
        dir = mktempdir()
        withenv("TEMPEST_CACHE" => dir) do
            graph = C.rewrite(C.lower(p))
            d = C.decider(target, true, graph, measure, C.rates(target), C.known_rates(target, :none), nothing,
                C.Noted(Dict{String, Float64}()), nothing, Union{Nothing, Int}[C.home_device(target)];
                timer = (_, _) -> 1.0)
            plan = C.generator_plan(d)
            g = only(plan.groups)
            for (claim, sec) in times
                d.record[C.choice_key(d, plan, g, ChainVariant(), claim)] = sec
            end
            C.search!(d, plan)
            Set(o.claim for o in C.options!(d, plan, g) if o.implementation !== nothing)
        end
    end
    # Case 1: neither variant improves beyond noise (100 -> 99, 101) — stops after stage 2.
    plateau = run_search(:close, (:base => 100e-6, :tied => 99e-6, :faster => 101e-6))
    @test plateau == Set([:base, :tied, :faster])
    # Case 2: `:faster` beats `:base` beyond noise (100 -> 80) — expands `:from_faster` alone.
    improved = run_search(:close, (:base => 100e-6, :tied => 99e-6, :faster => 80e-6, :from_faster => 75e-6))
    @test :from_faster in improved && !(:from_tied in improved)
    # Case 3: under `:all`, both variants expand regardless of plateau.
    all_opts = run_search(:all, (:base => 100e-6, :tied => 99e-6, :faster => 101e-6, :from_tied => 99e-6, :from_faster => 101e-6))
    @test :from_tied in all_opts && :from_faster in all_opts
end

# Spill reporting (`spill_bytes`): unmeasured, a spilling claim is refused in
# favor of any clean claim (without spuriously splitting the group), and when
# every claim spills, the least-spilling build runs. Under measurement, time
# decides: every built claim is timed, recorded, and settled without failing.
struct SpillingLaunch
    run::Any
    bytes::Int
    seconds::Float64
end
(s::SpillingLaunch)() = s.run()
C.Implement.spill_bytes(s::SpillingLaunch) = s.bytes

const SPILL_BUILDS = Symbol[]
const SPILL_BYTES_MAP = Dict{Symbol, Int}()

struct SpillChoice{Mode} <: C.Implementation end
C.claims(::SpillChoice, ::T.CPUTarget, g) = g.kind === :pointwise ? [:big, :small] : []
C.estimate(::SpillChoice{Mode}, claim, target, g) where {Mode} =
    Mode === :one_clean_far && claim === :small ? [C.Work(1.0e8)] : [C.Work(0.0)]
function C.build_claim(::SpillChoice{Mode}, claim, target, g, buffers, _) where {Mode}
    push!(SPILL_BUILDS, claim)
    launch, desc = g.reference(target, buffers)
    if Mode === :one_clean || Mode === :one_clean_far
        bytes = claim === :big ? 256 : 0
        return (SpillingLaunch(launch, bytes, 1.0e-5), desc)
    elseif Mode === :all_spill
        # `:big` spills more (256 > 32) yet runs faster (10 μs vs 50 μs).
        bytes = claim === :big ? 256 : 32
        secs = claim === :big ? 1.0e-5 : 5.0e-5
        return (SpillingLaunch(launch, bytes, secs), desc)
    elseif Mode === :first_least_spill
        # `:big` (first by estimate) spills less (32 < 256) than `:small`.
        bytes = claim === :big ? 32 : 256
        secs = claim === :big ? 1.0e-5 : 5.0e-5
        return (SpillingLaunch(launch, bytes, secs), desc)
    elseif Mode === :dynamic
        return (SpillingLaunch(launch, get(SPILL_BYTES_MAP, claim, 0), 1.0e-5), desc)
    else
        error("$claim failed to build")
    end
end

# Stand-in where `choose` selects `base != 1`: `:timed` (`order = 1`) has a
# recorded time so `price_variants!` expands its `order = 2` variant `:fast_var`
# at rank 1 (cheapest estimate, unmeasured), leaving `order = 1` `:base_claim`
# at rank 2 (`base = 2`).
struct BaseNotRankOne{Mode} <: C.Implementation end
C.claims(::BaseNotRankOne, ::T.CPUTarget, g) = g.kind === :pointwise ? [:base_claim, :timed] : []
C.variants(::BaseNotRankOne, ::T.CPUTarget, g, claim) = claim === :timed ? [:fast_var] : []
C.estimate(::BaseNotRankOne, claim, target, g) =
    claim === :fast_var ? [C.Work(1.0e3)] : claim === :base_claim ? [C.Work(1.1e3)] : [C.Work(1.2e3)]
function C.build_claim(::BaseNotRankOne{Mode}, claim, target, g, buffers, _) where {Mode}
    push!(SPILL_BUILDS, claim)
    launch, desc = g.reference(target, buffers)
    bytes = if Mode === :var_clean
        claim === :fast_var ? 0 : claim === :base_claim ? 256 : 128
    else
        claim === :base_claim ? 256 : claim === :fast_var ? 64 : 32
    end
    (SpillingLaunch(launch, bytes, 1.0e-5), desc)
end

@testset "spill_bytes picks clean or least-spilling unmeasured, and fastest measured" begin
    x = data(8, 8)
    p = trace(x -> exp.(x) .+ 1, x)
    ref = interpret(p, x)
    graph = C.rewrite(C.lower(p))
    # 1 & 2. Unmeasured spill is an outcome, not a build failure:
    # - `:one_clean`: `:big` spills 256, `:small` is clean -> `:small` wins.
    # - `:all_spill`: `:big` spills 256, `:small` spills 32 -> `:small` wins.
    # - `:first_least_spill`: `:big` spills 32, `:small` spills 256 -> `:big` wins.
    # Each prepares with zero warnings and empty `failed`, settles on its
    # recorded spills, and replays in a fresh decider without building the loser.
    for (mode, winner, loser) in ((:one_clean, :small, :big), (:all_spill, :small, :big), (:first_least_spill, :big, :small))
        target = T.CPUTarget(SpillChoice{mode}())
        withenv("TEMPEST_CACHE" => mktempdir()) do
            empty!(SPILL_BUILDS)
            ex1 = @test_logs prepare(p, x; target, measure = :none)
            @test length(ex1.plan.groups) == 1
            @test only(ex1.decisions).choice.claim === winner
            @test isempty(only(ex1.decisions).failed)
            @test isapprox(only(C.leaves(outputs(execute!(ex1)))), ref; rtol = 1.0e-12)
            # Second preparation in a fresh cache reader builds only the winner, zero warnings.
            empty!(SPILL_BUILDS)
            ex2 = @test_logs prepare(p, x; target, measure = :none)
            @test only(ex2.decisions).choice.claim === winner
            @test isempty(only(ex2.decisions).failed)
            @test SPILL_BUILDS == [winner] && !(loser in SPILL_BUILDS)
            @test isapprox(only(C.leaves(outputs(execute!(ex2)))), ref; rtol = 1.0e-12)
        end
        # Settling and on-disk replay (`store_reached` -> `replayable` -> `replay`
        # -> `build_group`) with a fresh cache: Pass 1 records spills, Pass 2
        # settles, and a fresh decider replays without covering or building the loser.
        withenv("TEMPEST_CACHE" => mktempdir()) do
            key = "spill-standin-$mode"
            d1 = C.Decider(target, graph; measure = :none)
            bufs = Any[C.allocate_storage(target, v) for v in graph.values]
            dec = C.covered!(d1, key; settle = true)
            before = C.evidence(d1.record)
            _, _, built_dec = @test_logs C.build_group(d1, dec.plan, only(dec.plan.groups), only(dec.decisions), bufs, C.Resources(target))
            @test isempty(d1.failed) && !C.holds(d1.record, before)
            if winner === :big
                # Honest decision: planned choice stood, so `how` stays `:estimated` (not `:instead`).
                @test built_dec.how === :estimated
            else
                @test built_dec.how === :instead
                @test occursin("spilled registers", sprint(show, built_dec)) && !occursin("failed to build", sprint(show, built_dec))
            end
            # Pass 2 settles on the spills written in Pass 1 and builds only the winner.
            C.forget_decisions!(d1)
            empty!(SPILL_BUILDS)
            dec2 = C.covered!(d1, key; settle = true)
            before2 = C.evidence(d1.record)
            @test only(dec2.decisions).choice.claim === winner
            _, _, built_dec2 = @test_logs C.build_group(d1, dec2.plan, only(dec2.plan.groups), only(dec2.decisions), bufs, C.Resources(target))
            @test built_dec2.choice.claim === winner && built_dec2.how === :estimated && C.holds(d1.record, before2)
            @test SPILL_BUILDS == [winner] && isempty(d1.failed)
            kept = C.settled(dec2.reached, d1)
            @test kept.settled
            C.store_reached(kept)
            # Fresh decider replays from disk without covering, matches crosscheck,
            # and builds only the winner (zero builds of the loser, zero warnings).
            d2 = C.Decider(target, graph; measure = :none)
            stored = C.load_reached(key)
            @test stored !== nothing && stored.settled && C.holds(d2.record, stored.record) && C.holds(d2.calibration, stored.calibration)
            replayed = C.replay(d2, stored)
            @test replayed !== nothing && only(replayed.decisions).choice.claim === winner
            empty!(SPILL_BUILDS)
            _, _, built_rep = @test_logs C.build_group(d2, replayed.plan, only(replayed.plan.groups), only(replayed.decisions), bufs, C.Resources(target))
            @test built_rep.choice.claim === winner && built_rep.how === :estimated
            @test SPILL_BUILDS == [winner] && !(loser in SPILL_BUILDS)
            @test !C.written(d2.record) && isempty(d2.failed) && C.holds(d2.record, stored.record)
            # Crosscheck agrees with the replayed decision.
            d3 = C.Decider(target, graph; measure = :none)
            @test C.differs(stored, C.covered!(d3, key; settle = true).reached) === nothing
        end
    end
    # 2b. Unmeasured spill when `base != 1` (record holds a time for `:timed`,
    #     leaving its `order = 2` variant `:fast_var` at rank 1 without a time
    #     and `order = 1` `:base_claim` at rank 2): settles and replays without
    #     building any loser.
    for (mode, winner) in ((:var_clean, :fast_var), (:all_spill, :timed))
        target_b = T.CPUTarget(BaseNotRankOne{mode}())
        withenv("TEMPEST_CACHE" => mktempdir()) do
            d0 = C.Decider(target_b, graph; measure = :none)
            p0 = C.plan(graph)
            g0 = only(p0.groups)
            o_timed = only(o for o in C.options!(d0, p0, g0) if o.claim === :timed)
            C.save_record(C.record_path(target_b), o_timed.key, 1.0e-5)
            # Confirm initial choice is `base = 2` (`:base_claim`, not rank 1 `:fast_var`).
            d_chk = C.Decider(target_b, graph; measure = :none)
            dec_chk = C.decide(d_chk, p0, g0)
            os_chk = dec_chk.options
            @test os_chk[1].claim === :fast_var && os_chk[1].order > 1 && os_chk[2].claim === :base_claim && os_chk[2].order == 1
            @test findfirst(o -> o.order <= 1, os_chk) == 2
            @test dec_chk.choice.claim === :base_claim
            # End-to-end prepare settles, and second prepare builds only the winner.
            empty!(SPILL_BUILDS)
            ex_b1 = @test_logs prepare(p, x; target = target_b, measure = :none)
            @test only(ex_b1.decisions).choice.claim === winner && isempty(only(ex_b1.decisions).failed)
            @test isapprox(only(C.leaves(outputs(execute!(ex_b1)))), ref; rtol = 1.0e-12)
            empty!(SPILL_BUILDS)
            ex_b2 = @test_logs prepare(p, x; target = target_b, measure = :none)
            @test only(ex_b2.decisions).choice.claim === winner && isempty(only(ex_b2.decisions).failed)
            @test SPILL_BUILDS == [winner]
            # Verify on-disk `Reached` settling, replay, and crosscheck agreement.
            key = "spill-base-not-rank1-$mode"
            d1 = C.Decider(target_b, graph; measure = :none)
            bufs = Any[C.allocate_storage(target_b, v) for v in graph.values]
            dec = C.covered!(d1, key; settle = true)
            @test only(dec.decisions).choice.claim === winner
            empty!(SPILL_BUILDS)
            _, _, built = @test_logs C.build_group(d1, dec.plan, only(dec.plan.groups), only(dec.decisions), bufs, C.Resources(target_b))
            @test built.choice.claim === winner && built.how === :estimated && SPILL_BUILDS == [winner]
            kept = C.settled(dec.reached, d1)
            @test kept.settled
            C.store_reached(kept)
            d2 = C.Decider(target_b, graph; measure = :none)
            stored = C.load_reached(key)
            @test stored !== nothing && stored.settled && C.holds(d2.record, stored.record)
            rep = C.replay(d2, stored)
            empty!(SPILL_BUILDS)
            _, _, built_rep = @test_logs C.build_group(d2, rep.plan, only(rep.plan.groups), only(rep.decisions), bufs, C.Resources(target_b))
            @test built_rep.choice.claim === winner && SPILL_BUILDS == [winner] && !C.written(d2.record)
            @test C.differs(stored, C.covered!(C.Decider(target_b, graph; measure = :none), key; settle = true).reached) === nothing
        end
    end
    # 2c. The record says what the last build saw: a clean build clears a stale
    #     recorded spill to `0.0`, and a changed byte count updates it and
    #     re-decides; replaying the same bytes writes nothing.
    target_dyn = T.CPUTarget(SpillChoice{:dynamic}())
    withenv("TEMPEST_CACHE" => mktempdir()) do
        SPILL_BYTES_MAP[:big] = 32
        SPILL_BYTES_MAP[:small] = 256
        ex_init = @test_logs prepare(p, x; target = target_dyn, measure = :none)
        @test only(ex_init.decisions).choice.claim === :big
        # Clean build clears `:big`'s recorded spill (32 -> 0) and writes nothing on replay.
        SPILL_BYTES_MAP[:big] = 0
        empty!(SPILL_BUILDS)
        ex_clean = @test_logs prepare(p, x; target = target_dyn, measure = :none)
        @test only(ex_clean.decisions).choice.claim === :big
        d_after_clean = C.Decider(target_dyn, graph; measure = :none)
        p_dyn = C.plan(graph); g_dyn = only(p_dyn.groups)
        o_big = only(o for o in C.options!(d_after_clean, p_dyn, g_dyn) if o.claim === :big)
        @test d_after_clean.record[C.spill_key(o_big.key)] == 0.0
        dec_clean = C.decide(d_after_clean, p_dyn, g_dyn)
        bufs = Any[C.allocate_storage(target_dyn, v) for v in graph.values]
        empty!(SPILL_BUILDS)
        C.build_group(d_after_clean, p_dyn, g_dyn, dec_clean, bufs, C.Resources(target_dyn))
        @test SPILL_BUILDS == [:big] && !C.written(d_after_clean.record)
        # Changed spill count (`:big` now spills 512 > `:small`'s 256) updates record and flips to `:small`.
        SPILL_BYTES_MAP[:big] = 512
        empty!(SPILL_BUILDS)
        ex_flipped = @test_logs prepare(p, x; target = target_dyn, measure = :none)
        @test only(ex_flipped.decisions).choice.claim === :small && isempty(only(ex_flipped.decisions).failed)
        empty!(SPILL_BUILDS)
        ex_flipped2 = @test_logs prepare(p, x; target = target_dyn, measure = :none)
        @test only(ex_flipped2.decisions).choice.claim === :small && SPILL_BUILDS == [:small]
    end
    # 2d. A decision stands unless its own build failed or changed the record:
    #     an `:estimated` choice that builds clean while the record has gained
    #     times that would make `choose` name another option builds once,
    #     returns `x` unchanged, and triggers no second plan.
    withenv("TEMPEST_CACHE" => mktempdir()) do
        SPILL_BYTES_MAP[:big] = 0
        SPILL_BYTES_MAP[:small] = 0
        s = C.setup(p; target = target_dyn, measure = :none)
        decided = C.decide!(s)
        dec = only(decided.decisions)
        @test dec.choice.claim === :big && dec.how === :estimated
        o_big = only(o for o in dec.options if o.claim === :big)
        o_small = only(o for o in dec.options if o.claim === :small)
        # Advance the record ahead of `decided` (as bounded `SETTLES` can leave it).
        s.decider.record[o_big.key] = 5.0e-5
        s.decider.record[o_small.key] = 1.0e-5
        @test dec.options[first(C.choose(s.decider, dec.options))].claim === :small
        empty!(SPILL_BUILDS)
        counts_before = C.reached_counts()
        ex_stand = @test_logs C.prepared(s, decided, x)
        counts_after = C.reached_counts()
        @test SPILL_BUILDS == [:big]
        @test only(ex_stand.decisions) === dec
        @test counts_after.covered == counts_before.covered
        @test isapprox(only(C.leaves(outputs(execute!(ex_stand)))), ref; rtol = 1.0e-12)
    end
    # 3. Unmeasured: both claims fail to build -> falls back cleanly to floor.
    target_fail = T.CPUTarget(SpillChoice{:all_fail}())
    ex3 = @test_logs (:warn, r"failed to build") match_mode = :any prepare(p, x; target = target_fail)
    @test only(ex3.decisions).choice.implementation === nothing
    @test isapprox(only(C.leaves(outputs(execute!(ex3)))), ref; rtol = 1.0e-12)
    # Direct build_group failure returns `:instead` with "failed to build" in `show`.
    d_fail = C.Decider(target_fail, graph; measure = :none)
    p_fail = C.plan(graph); g_fail = only(p_fail.groups)
    bufs_fail = Any[C.allocate_storage(target_fail, v) for v in graph.values]
    _, _, dec_fail = @test_logs (:warn, r"failed to build") match_mode = :any C.build_group(d_fail, p_fail, g_fail, C.decide(d_fail, p_fail, g_fail), bufs_fail, C.Resources(target_fail))
    @test dec_fail.how === :instead && !isempty(dec_fail.failed) && occursin("failed to build", sprint(show, dec_fail))
    # 4. Measured (`:close`): both spilling claims are timed and recorded; faster
    #    `:big` wins despite higher spill, runs without warning or failure, and
    #    a second decider reading the record settles with no timing call.
    target = T.CPUTarget(SpillChoice{:all_spill}())
    withenv("TEMPEST_CACHE" => mktempdir()) do
        rec_path = C.record_path(target)
        cal_path = C.rates_path(target)
        timed = Int[]
        d1 = C.decider(target, true, graph, :close, C.rates(target), C.Noted(C.load_record(cal_path)), cal_path,
            C.Noted(C.load_record(rec_path)), rec_path, Union{Nothing, Int}[C.home_device(target)];
            timer = (_, launch) -> launch isa SpillingLaunch ? (push!(timed, launch.bytes); launch.seconds) : 1.0e-5)
        dec1 = C.reach!(d1; settle = true)
        @test sort(unique(timed)) == [32, 256]
        @test only(dec1.decisions).choice.claim === :big
        @test only(dec1.decisions).how === :measured
        @test isempty(d1.failed)
        @test isfile(rec_path) && countlines(rec_path) == 2
        # Building the measured winner runs it cleanly with zero warnings and zero failures.
        g = only(dec1.plan.groups)
        bufs = Any[C.allocate_storage(target, v) for v in graph.values]
        launch_win, _, dec_win = @test_logs C.build_group(d1, dec1.plan, g, only(dec1.decisions), bufs, C.Resources(target))
        @test C.Implement.spill_bytes(launch_win) == 256
        @test dec_win.choice.claim === :big && dec_win.how === :measured && isempty(d1.failed)
        # Second decider on the same record & rates reaches the same settled decision without timing.
        d2 = C.decider(target, true, graph, :close, C.rates(target), C.Noted(C.load_record(cal_path)), cal_path,
            C.Noted(C.load_record(rec_path)), rec_path, Union{Nothing, Int}[C.home_device(target)];
            timer = (_, _) -> error("should not time when record holds both claims"))
        dec2 = C.reach!(d2; settle = true)
        @test only(dec2.decisions).choice.claim === :big
        @test only(dec2.decisions).how === :measured
        @test C.settled(dec2.reached, d2).settled
    end
    # 5. Unmeasured (`:none`) with record holding times for both a spilling
    #    best-by-estimate claim and a clean second claim (not a close call):
    #    choose() returns `:estimated` with `measured !== nothing`, and
    #    build_group still enforces the unmeasured spill rule (runs `:small`),
    #    without warnings or failures.
    target_far = T.CPUTarget(SpillChoice{:one_clean_far}())
    withenv("TEMPEST_CACHE" => mktempdir()) do
        d_probe = C.Decider(target_far, graph; measure = :none)
        p_far = C.plan(graph)
        g_far = only(p_far.groups)
        os_far = C.options!(d_probe, p_far, g_far)
        o_big = only(o for o in os_far if o.claim === :big)
        o_small = only(o for o in os_far if o.claim === :small)
        rec_path = C.record_path(target_far)
        C.save_record(rec_path, o_big.key, o_big.estimate)
        C.save_record(rec_path, o_small.key, o_small.estimate)
        d_rec = C.Decider(target_far, graph; measure = :none)
        dec_rec = C.decide(d_rec, p_far, g_far)
        @test dec_rec.choice.claim === :big && dec_rec.how === :estimated && dec_rec.measured !== nothing
        ex_rec = @test_logs prepare(p, x; target = target_far, measure = :none)
        @test only(ex_rec.decisions).choice.claim === :small
        @test isempty(only(ex_rec.decisions).failed)
        @test isapprox(only(C.leaves(outputs(execute!(ex_rec)))), ref; rtol = 1.0e-12)
    end
    # 6. Calibration (`build_reference`) reads `spill_bytes`: skips a spilling
    #    claim when a clean one is offered, and falls back to least-spilling
    #    when every offered claim spills.
    withenv("TEMPEST_CACHE" => mktempdir()) do
        d_cal = C.Decider(T.CPUTarget(), graph; measure = :none)
        ref_clean = C.build_reference(d_cal, [SpillChoice{:one_clean}()], x -> exp.(x) .+ 1, x; offered = true)
        @test length(ref_clean.launches) == 1 && C.Implement.spill_bytes(only(ref_clean.launches)[2]) == 0
        ref_spill = C.build_reference(d_cal, [SpillChoice{:all_spill}()], x -> exp.(x) .+ 1, x; offered = true)
        @test length(ref_spill.launches) == 1 && C.Implement.spill_bytes(only(ref_spill.launches)[2]) == 32
    end
end

@testset "comparison_measured shares compare's measuring rule including :dry" begin
    x = data(16, 16)
    p = trace(x -> sum(exp.(x .+ 1); dims = 1), x)
    graph = C.rewrite(C.lower(p))
    # Two distinct plans: default (fused) vs storing the intermediate pointwise map.
    a = C.plan(graph)
    mid = only(v for (v, val) in enumerate(graph.values) if val.definition isa C.Pointwise && val.definition.f === exp)
    b = C.plan(graph; store = [mid])
    @test length(b.groups) > length(a.groups)
    target = T.CPUTarget()
    make_decider(mode) = C.decider(target, true, graph, mode, C.rates(target), C.known_rates(target, :none), nothing,
        C.Noted(Dict{String, Float64}()), nothing, Union{Nothing, Int}[C.home_device(target)];
        timer = (_, _) -> 1e-5)
    withenv("TEMPEST_CACHE" => mktempdir()) do
        for (mode, expected_nonempty) in ((:dry, false), (:all, true))
            d = make_decider(mode)
            @test !isempty(C.comparison_measured(d, b, a)) == expected_nonempty
        end
        # Under `:close`, `comparison_measured` agrees with `comparison_sides(...).measured`,
        # and refuting an estimate on one side flips a non-close comparison to measured.
        d = make_decider(:close)
        s = C.comparison_sides(d, b, a)
        @test !isempty(C.comparison_measured(d, b, a)) == s.measured
        # Force a refuted estimate on a group of `a` (1000× slower than estimated).
        (_, _, dec) = first(s.da)
        d.record[dec.choice.key] = 1000.0 * max(dec.choice.estimate, 1e-6)
        @test !isempty(C.comparison_measured(d, b, a))
    end
end
