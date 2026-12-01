# The cover weighs each site's forms as it weighs every other proposal (see
# `Tempest.Compiler.cover`): a product of three spelled as two matrices
# multiplied first, and given a second form that multiplies the vector
# first, computes the cheaper. Decisions kept are replayed with no trial,
# the form chosen among the proposals taken.
include("../fixtures/laws.jl")

left(A, B, x) = (A * B) * x
right(A, B, x) = A * (B * x)

# What `f()` returns, with the deciders it replayed and those the cover decided.
function counted(f)
    before = C.reached_counts()
    x = f()
    after = C.reached_counts()
    (x, after.replayed - before.replayed, after.covered - before.covered)
end

@testset "the cover chooses a site's form" begin
    for (n, form) in ((2, 1), (64, 2))
        A, B, x = data(n, n; scale = 0.3), data(n, n; scale = 0.2), data(n)
        formed = C.with_forms(lowered(left, A, B, x), [Respelled(lowered(right, A, B, x))])
        choice = only(C.sites(formed))
        withenv("TEMPEST_CACHE" => mktempdir()) do
            d = C.Decider(T.CPUTarget(), formed)
            decided = C.reach!(d)
            weighed = only(c for c in decided.considered if c.proposal isa C.Choose)
            @test weighed.accepted == (form == 2)
            @test (weighed.comparison.new < weighed.comparison.old) == (form == 2)
            @test form == 1 || choice in decided.reached.taken
            p = decided.plan
            @test agree(C.execute(p, A, B, x), [left(A, B, x)])
            @test all(v -> p.owner[v] == 0 && !p.stored[v], form == 1 ? choice.chosen : choice.unchosen)
            form == 2 && @test occursin("site 1 is computed in form 2 of Respelled", sprint(C.explain, p, weighed))
            C.store_reached(C.settled(decided.reached, d))
            withenv("TEMPEST_CROSSCHECK" => "false") do
                (again, counts, _), replayed, covered = counted(() -> C.tallied(() -> C.reach!(C.Decider(T.CPUTarget(), formed))))
                @test (replayed, covered, counts[:trials]) == (1, 0, 0)
                @test again.reached.taken == decided.reached.taken
                @test [C.canonical(again.plan, g) for g in again.plan.groups] == [C.canonical(p, g) for g in p.groups]
            end
            # Crosschecking, the cover reaches what was replayed.
            withenv("TEMPEST_CROSSCHECK" => "true") do
                _, replayed, covered = counted(() -> C.reach!(C.Decider(T.CPUTarget(), formed)))
                @test (replayed, covered) == (1, 1)
            end
        end
    end
end

@testset "choosing a form bundles storing its revisited maps" begin
    # Form 1 computes `A * act((M * B) * x)` and Form 2 computes
    # `A * act(M * (B * x))`, with the activation narrowed to Float32 before
    # multiplying by `A`. Choosing Form 2 alone recomputes the activation for
    # every row of `A`, whereas the companion `Choose` storing the narrowest
    # map lets the cover take Form 2 with its activation stored in one step
    # and replays cleanly.
    act(z) = 30.0 * tanh(z / 30.0) / (1.0 + exp(-z))
    M, A, B, x = data(64, 64; scale = 0.1), data(64, 64; scale = 0.2), data(64, 16; scale = 0.2), data(16; scale = 0.3)
    form1(M, A, B, x) = A * Float64.(Float32.(act.((M * B) * x)))
    form2(M, A, B, x) = A * Float64.(Float32.(act.(M * (B * x))))
    formed = C.with_forms(lowered(form1, M, A, B, x), [Respelled(lowered(form2, M, A, B, x))])
    chs = C.sites(formed)
    @test length(chs) == 2
    plain = only(q for q in chs if isempty(q.store))
    bundled = only(q for q in chs if !isempty(q.store))
    @test length(bundled.store) == 1
    @test formed.values[only(bundled.store)].eltype === Float32
    withenv("TEMPEST_CACHE" => mktempdir()) do
        d = C.Decider(T.CPUTarget(), formed)
        decided = C.reach!(d)
        @test bundled in decided.reached.taken
        @test !(plain in decided.reached.taken)
        weighed = only(c for c in decided.considered if c.proposal == bundled)
        @test weighed.accepted
        @test occursin("storing %", sprint(C.explain, decided.plan, weighed))
        @test agree(C.execute(decided.plan, M, A, B, x), [form1(M, A, B, x)])
        C.store_reached(C.settled(decided.reached, d))
        withenv("TEMPEST_CROSSCHECK" => "false") do
            (again, counts, _), replayed, covered = counted(() -> C.tallied(() -> C.reach!(C.Decider(T.CPUTarget(), formed))))
            @test (replayed, covered, counts[:trials]) == (1, 0, 0)
            @test again.reached.taken == decided.reached.taken
        end
        withenv("TEMPEST_CROSSCHECK" => "true") do
            _, replayed, covered = counted(() -> C.reach!(C.Decider(T.CPUTarget(), formed)))
            @test (replayed, covered) == (1, 1)
        end
    end
end
