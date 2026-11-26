# A law's forms beside the program's own (see `Tempest.Compiler.with_forms`):
# the graph holds every form, numbered once, and the planner is given the
# form computed at each site, the program's own where it is given none. The
# forms not chosen are read by nothing that runs: no kernel computes them
# and nothing stores them.
include("../fixtures/laws.jl")

left(A, B, x) = (A * B) * x
right(A, B, x) = A * (B * x)
canonical_groups(p) = [C.canonical(p, g) for g in p.groups]

# The values only form 2 of site 1 of two forms computes, and those only form 1 does.
function site_values(graph)
    live, some, every = C.form_values(graph, 1, 2)
    (; chosen = findall(live[2] .& .!every), unchosen = findall(some .& .!live[2]))
end

@testset "a site's forms, planned" begin
    A, B, x = data(6, 6; scale = 0.3), data(6, 6; scale = 0.2), data(6)
    graph = lowered(left, A, B, x)
    formed = C.with_forms(graph, [Respelled(lowered(right, A, B, x))])
    site = findfirst(v -> v.definition isa C.OneOf, formed.values)
    @test count(v -> v.definition isa C.OneOf, formed.values) == 1
    @test formed.values[site].definition.site == 1 && length(formed.values[site].definition.forms) == 2
    @test only(formed.results).value == site
    @test C.with_forms(graph, []) === graph && C.resolved(graph, Dict(1 => 2)) === graph
    narrower = Respelled(lowered(right, single(A), single(B), single(x)))
    @test occursin("not a value of the extents (6,) and type Float64", message(() -> C.with_forms(graph, [narrower])))
    @test C.site_forms(formed) == Dict(1 => ("Respelled", 2))
    choice = site_values(formed)
    @test maximum(choice.unchosen) < minimum(choice.chosen) && maximum(choice.chosen) < site
    own = C.plan(graph)
    for (form, unchosen) in ((1, choice.chosen), (2, choice.unchosen))
        p = C.plan(formed; forms = (1 => form,))
        @test agree(C.execute(p, A, B, x), [left(A, B, x)])
        @test all(v -> p.owner[v] == 0 && !p.stored[v], [unchosen; site])
        form == 1 && @test canonical_groups(p) == canonical_groups(own)
        form == 2 && @test canonical_groups(p) == canonical_groups(C.plan(lowered(right, A, B, x)))
    end
    # A change of forms plans whole, as near another plan.
    near = C.Planned(formed, C.Inputs(; recompute = C.recomputable_folds(formed)))
    whole = C.plan(formed; recompute = C.recomputable_folds(formed), forms = (1 => 2,))
    @test canonical_groups(C.replanned(near, C.Inputs(; forms = (1 => 2,))).plan) == canonical_groups(whole)
end

# Sites whose forms share values are one site: both results' forms read one
# vector doubled, computed for both or for neither.
@testset "sites whose forms share values" begin
    A, x = data(5, 5; scale = 0.4), data(5)
    both(A, x) = (A * x, A' * x)
    formed = C.with_forms(lowered(both, A, x), [Doubled([lowered((A, y) -> 0.5 .* (A * y), A, x), lowered((A, y) -> 0.5 .* (A' * y), A, x)])])
    @test [v.definition.site for v in formed.values if v.definition isa C.OneOf] == [1, 1]
    choice = site_values(formed)
    for form in 1:2
        p = C.plan(formed; forms = (1 => form,))
        @test agree(C.execute(p, A, x), collect(both(A, x)))
        @test all(v -> p.owner[v] == 0 && !p.stored[v], form == 1 ? choice.chosen : choice.unchosen)
    end
end

# A site's value and the forms left unchosen read nothing once resolved: a
# product the result reads transposed, given a twin, is computed transposed
# as without forms, where its site, counted a second reader of it, had it
# stored and copied.
include("../fixtures/canonical.jl")

@testset "the forms left unchosen read nothing" begin
    A, B = data(3, 4), data(4, 3)
    graph = lowered((A, B) -> permutedims(A * B), A, B)
    formed = C.with_forms(graph, [Twin(Set(twinnable(graph)))])
    @test canonical_plan(C.plan(formed)) == canonical_plan(C.plan(graph))
    resolved = C.resolved(formed, Dict{Int, Int}())
    users = C.readers(resolved)
    unread = findall(v -> v.definition isa C.Unchosen, resolved.values)
    @test !isempty(unread) && all(v -> isempty(C.operands(resolved.values[v].definition)), unread)
    @test all(u -> isdisjoint(u, unread), users)
    sites = sort!(collect(keys(C.site_forms(formed))))
    p = C.plan(formed; forms = [s => 2 for s in sites])
    @test agree(C.execute(p, A, B), [permutedims(A * B)])
    @test C.recomputable_folds(formed; forms = Dict(s => 2 for s in sites)) ⊆ Set(findall(v -> v.definition isa C.Reduction, C.resolved(formed, Dict(s => 2 for s in sites)).values))
end

# A slice of a fold is kept where the fold keeps it only over the fold's
# whole extent: a gradient's results are the halves of one fold over two
# arguments concatenated, and the first half, kept at the fold's positions,
# was written at all four in the generator's plan, which the verifier
# refused, with forms or without (seeds 1813, 4505 and 4859 of the fuzzer).
@testset "a part of a fold is not kept where the fold is" begin
    halves(x, y, W) = sum((W * vcat(x, y)) .* 0.3)
    x, y, W = data(2), data(2; scale = 0.7), data(1, 4; scale = 0.3)
    program = trace((xs...) -> T.withgradient(halves, xs...), x, y, W)
    reference = filter(!isnothing, C.leaves(C.interpret(program, x, y, W)))
    graph = C.rewrite(C.lower(program))
    formed = C.with_forms(graph, [Twin(Set(twinnable(graph)))])
    sites = sort!(collect(keys(C.site_forms(formed))))
    for p in (C.plan(graph), C.plan(formed), C.plan(formed; forms = [s => 2 for s in sites]))
        @test (C.verify(p); true)
        @test agree(C.execute(p, x, y, W), reference)
    end
    @test canonical_plan(C.plan(formed)) == canonical_plan(C.plan(graph))
end

# A scan's kernel holds a scalar it computes as a scalar, as every other
# kernel does: the twin of a loop's scalar chosen, the twin is stored and
# written by the kernel of the scan it reads, and its reader was handed an
# array of no dimensions on the CPU (seed 385 of the fuzzer); the program's
# own scalar stored fails alike.
@testset "a scan's kernel writes a scalar" begin
    function looped(a1, a2)
        s1, s3 = a1, a1
        for t in 1:1
            z = a2 .* (sum(a2) * 0.1)
            s1 = tanh.(cumsum(z .+ z; dims = 1) .* 0.3)
            s3 = s3 .* tanh(s1[t])
        end
        sum(s3) * 0.3
    end
    a1, a2 = fill(0.4, 1, 1), fill(-0.6, 1, 1)
    program = trace((xs...) -> T.withgradient(looped, xs...), a1, a2)
    reference = filter(!isnothing, C.leaves(C.interpret(program, a1, a2)))
    graph = C.rewrite(C.lower(program))
    scalar = only(id for (id, v) in enumerate(graph.values) if v.scalar && v.definition isa C.Pointwise && v.definition.f === tanh)
    formed = C.with_forms(graph, [Twin(Set(twinnable(graph)))])
    site = only(v.definition.site for v in formed.values if v.definition isa C.OneOf && v.scalar && first(v.definition.forms).value == own_ids(formed, graph)[scalar])
    for p in (C.plan(graph; store = Set([scalar])), C.plan(formed; forms = [site => 2]))
        @test any(g -> g.kind isa C.ScanKind && any(m -> p.graph.values[m].scalar, g.outputs), p.groups)
        @test agree(C.execute(p, a1, a2), reference)
    end
end
