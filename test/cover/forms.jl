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
