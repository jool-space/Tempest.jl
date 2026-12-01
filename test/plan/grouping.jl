# The grouping law (see `Tempest.Compiler.GroupedByKey`): a product whose
# operand is read through a key the program computes, as a mixture of experts
# reads each (choice, token) pair's expert, is a site whose other forms bucket
# the pairs by key into padded blocks, one form per block size, each equal to
# the program's own, and a graph with no such product is left as it was.
include("../fixtures/canonical.jl")

# Each (choice, token) pair's expert applied to the token, weighed and summed
# over the choices, as Vallmo's `moe` spells it with an index.
function experts(w, x, idx, weights)
    D, O = size(w, 1), size(w, 2)
    k, T = size(idx)
    y = dropdims(sum(w[:, :, idx] .* reshape(x, D, 1, 1, T); dims = 1); dims = 1)
    dropdims(sum(y .* reshape(weights, 1, k, T); dims = 2); dims = 2)
end

const ROUTING = Int32[1 4 2 4 3 1; 3 2 4 1 4 2]
arguments(T) = (data(6, 5, 4; scale = 0.3), data(6, T; scale = 0.2), ROUTING[:, 1:T], data(2, T; scale = 0.7))
lowered(f, args...) = C.rewrite(C.lower(trace(f, args...)))

# The values of `graph` that read argument `a` through a gather reading one
# variable alone: a block's key.
function block_keyed(graph, a)
    input = findfirst(v -> v.definition isa C.Input && v.definition.argument == a, graph.values)
    count(graph.values) do v
        v.definition isa C.Pointwise || return false
        any(C.reads(v.definition)) do r
            r.value == input && any(e -> any(t -> t.first isa IR.Indirect && length(t.first.index) == 1 &&
                IR.is_affine(only(t.first.index)) && length(only(t.first.index).terms) == 1, e.terms), r.index)
        end
    end
end

@testset "a product read through a computed key is a site of grouped forms" begin
    args = arguments(6)
    graph = lowered(experts, args...)
    formed = C.with_forms(graph, C.form_laws(T.CPUTarget()))
    @test C.site_forms(formed) == Dict(1 => ("GroupedByKey", 5))
    # A block size each: the expert read by the block alone.
    @test block_keyed(formed, 1) == 4 && block_keyed(graph, 1) == 0
    want = experts(args...)
    for form in 1:5
        p = C.plan(formed; forms = (1 => form,))
        C.verify(p)
        @test agree(only(C.execute(p, args...)), want)
    end
    @test canonical_plan(C.plan(formed)) == canonical_plan(C.plan(graph))
end

@testset "a graph with no product read through a key has no site" begin
    A, x = data(6, 6; scale = 0.3), data(6)
    plain = lowered((A, x) -> A * x, A, x)
    @test C.with_forms(plain, C.form_laws(T.CPUTarget())) === plain
    # A gather no fold reads saves nothing grouped.
    w, idx = data(6, 4; scale = 0.3), Int32[1, 3, 3, 2, 4]
    gathered = lowered((w, idx) -> w[:, idx] .* 2, w, idx)
    @test C.with_forms(gathered, C.form_laws(T.CPUTarget())) === gathered
    # A gather through a gather (fuzz seed 2000710) is no key of pairs.
    nested = lowered((x, i, j) -> sum(x[i][j] .* 2), data(7), Int16[3, 5], Int8[2, 1])
    @test C.with_forms(nested, C.form_laws(T.CPUTarget())) === nested
end

@testset "a key the program holds as a constant shares tiles only where it repeats" begin
    w, x = data(6, 5, 4; scale = 0.3), data(6, 4; scale = 0.2)
    product(perm) = (w, x) -> dropdims(sum(w[:, :, perm] .* reshape(x, 6, 1, 4); dims = 1); dims = 1)
    distinct = lowered(product(Int32[2, 4, 1, 3]), w, x)
    @test C.with_forms(distinct, C.form_laws(T.CPUTarget())) === distinct
    repeated = lowered(product(Int32[2, 2, 1, 2]), w, x)
    @test C.site_forms(C.with_forms(repeated, C.form_laws(T.CPUTarget()))) == Dict(1 => ("GroupedByKey", 5))
    # A 2D constant key read flattened (`vec`) exercises `distinct_constant` on Mod/Div expressions.
    flat_prod(perm) = (w, x) -> dropdims(sum(w[:, :, vec(perm)] .* reshape(x, 6, 1, 4); dims = 1); dims = 1)
    flat_distinct = lowered(flat_prod(Int32[2 1; 4 3]), w, x)
    @test C.with_forms(flat_distinct, C.form_laws(T.CPUTarget())) === flat_distinct
    flat_repeated = lowered(flat_prod(Int32[2 1; 2 2]), w, x)
    @test C.site_forms(C.with_forms(flat_repeated, C.form_laws(T.CPUTarget()))) == Dict(1 => ("GroupedByKey", 5))
end

@testset "setup plans the graph with forms, and decisions replay" begin
    args = arguments(6)
    program = trace(experts, args...)
    withenv("TEMPEST_CACHE" => mktempdir(), "TEMPEST_CROSSCHECK" => "false") do
        @test C.site_forms(C.setup(program; target = T.CPUTarget(), build = false).decider.graph) == Dict(1 => ("GroupedByKey", 5))
        ex = prepare(program, args...; target = T.CPUTarget())
        execute!(ex)
        @test agree(outputs(ex), experts(args...))
        before = C.reached_counts()
        (again, counts) = C.tallied(() -> prepare(program, args...; target = T.CPUTarget()))
        after = C.reached_counts()
        @test (after.replayed - before.replayed, after.covered - before.covered, counts[:trials]) == (1, 0, 0)
        @test again.reached.taken == ex.reached.taken
    end
end

@testset "grouped forms with a gated activation propose storing the narrowest map" begin
    softcap(v, c) = c * tanh(v / c)
    sigmoid(z) = one(z) / (one(z) + exp(-z))
    function gated_moe(w13, w2, x, idx, weights)
        D, I2, _ = size(w13)
        I = I2 ÷ 2
        k, seq = size(idx)
        gu = dropdims(sum(Float32.(w13[:, :, idx]) .* reshape(Float32.(x), D, 1, 1, seq); dims = 1); dims = 1)
        gate, up = gu[1:I, :, :], gu[(I + 1):(2I), :, :]
        a = BFloat16s.BFloat16.(softcap.(gate, 30.0f0) .* sigmoid.(gate) .* softcap.(up, 30.0f0))
        y = dropdims(sum(Float32.(w2[:, :, idx]) .* reshape(Float32.(a), I, 1, k, seq); dims = 1); dims = 1)
        dropdims(sum(y .* reshape(weights, 1, k, seq); dims = 2); dims = 2)
    end
    D, I, E, k, seq = 16, 8, 4, 2, 6
    w13 = BFloat16s.BFloat16.(data(D, 2I, E; scale = 0.2))
    w2 = BFloat16s.BFloat16.(data(I, D, E; scale = 0.2))
    x = BFloat16s.BFloat16.(data(D, seq; scale = 0.3))
    idx = ROUTING[:, 1:seq]
    wt = Float32.(data(k, seq; scale = 0.5))
    formed = C.with_forms(lowered(gated_moe, w13, w2, x, idx, wt), C.form_laws(T.CPUTarget()))
    chs = C.sites(formed)
    @test count(q -> isempty(q.store), chs) == 4
    bundled = filter(q -> !isempty(q.store), chs)
    @test length(bundled) == 4
    for q in bundled
        @test length(q.store) == 1
        @test formed.values[only(q.store)].eltype === BFloat16s.BFloat16
        p = C.plan(formed; forms = (q.site => q.form,), store = q.store)
        C.verify(p)
        @test p.stored[only(q.store)]
        @test agree(only(C.execute(p, w13, w2, x, idx, wt)), gated_moe(w13, w2, x, idx, wt); rtol = 1.0e-3)
    end
end
