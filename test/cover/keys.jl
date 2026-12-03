# The keys of the cover's proposals (see `Tempest.Compiler.ProposalKey`).

# A proposal's key written out whole: the text of the groups around it, its
# edit and its values' shapes, its values numbered together in the order the
# text first mentions them. Proposals have one key exactly where they have
# one such text.
function whole_key(p, a, q)
    around = Set{Int}()
    foreach(v -> union!(around, C.held(p, a, v)), C.fixes(q))
    io = IOBuffer()
    foreach(j -> print(io, "| ", C.numbered_text(p, p.groups[j])), sort!(collect(around); by = j -> a.places[j]))
    C.key_text(io, p, q)
    print(io, " || ", join(map(v -> "%$v", C.fixes(q)), " "))
    numbers = Dict{Int, Int}()
    text = C.numbered_values(String(take!(io)), v -> get!(numbers, v, length(numbers) + 1))
    string(text, "; ", C.value_shapes(p, numbers))
end

# The proposals, by their positions, in classes of one key.
function classes(keys)
    by = Dict{Any, Vector{Int}}()
    foreach(((n, k),) -> push!(get!(() -> Int[], by, k), n), enumerate(keys))
    sort!(collect(values(by)))
end

# The gradient of two loops stepping by two, unrolled, has many proposals
# around the same groups, a loop's steps among them: each key holds its
# place by number, and the text of each place is written once. Written out
# whole, the keys of a 64-step loop's proposals were 3.6 GB; here the
# proposals' edits together are shorter than the plan's groups' text, where
# their keys written whole are 87 times as long.
@testset "proposals around the same groups share their place's text" begin
    σ(x) = 1 / (1 + exp(-x))
    function f(xs, a, W, U)
        s = a
        for t in 1:2:15
            z = σ.(U * xs[:, :, t])
            s = 0.5 .* s .+ 0.5 .* tanh.(z)
        end
        for t in 1:2:15
            z = (U * xs[:, :, t]) .* (U * xs[:, :, t])
            y = transpose(W) * s
            s = σ.(y) .* s .+ (1 .- σ.(y)) .* tanh.(z)
        end
        sum(abs2, s)
    end
    g = (ys...) -> T.withgradient(f, ys...)
    args = (data(3, 2, 16), data(4, 2; scale = 0.5), data(4, 4; scale = 0.5), data(4, 3; scale = 0.5))
    ready = C.setup(trace(g, args...); target = T.CPUTarget(), build = false)
    C.in_tables(ready.tables) do
        d = ready.decider
        base = C.Planned(d.graph, C.Inputs(d)).plan
        proposed = [q for (q, _) in C.proposals(d, base)]
        a = C.Around(base, C.inputs(d, C.Proposal[]).fixed)
        places = C.Places()
        keys = [C.proposal_key(base, a, q, places) for q in proposed]
        @test classes(keys) == classes([whole_key(base, a, q) for q in proposed])
        @test 4 * length(places.numbers) < length(proposed)
        @test sum(k -> sizeof(k.edit), keys) < sum(g -> sizeof(C.numbered_text(base, g)), base.groups)
    end
end

# `recomputable_folds` guards residual stacks, non-hoisted `Relative` folds,
# and folds read by a downstream `pinned` sweeping fold; and `ProposalKey`
# keeps interior layers of a residual stack in one equivalence class.
@testset "recomputable_folds guards residual stacks, relative folds, and downstream pins" begin
    function res_stack(x, ws)
        for w in ws
            x = x .+ tanh.(w * x)
        end
        sum(abs2, x)
    end
    x = single(data(16, 8; scale = 0.1))
    ws = [single(data(16, 16; scale = 0.1)) for _ in 1:12]
    graph = C.rewrite(C.lower(trace(res_stack, x, ws)))
    base = C.plan(graph)
    a = C.Around(base, Vector{Int}[])
    places = C.Places()
    # Early residual-stream folds fan out past the consumer limit and are not proposed.
    folds = findall(v -> v.definition isa C.Reduction && v.dims == (16, 8), graph.values)
    @test !(first(folds) in C.recomputable_folds(graph; max_consumers = C.MAX_RECOMPUTE_CONSUMERS))
    # Interior layers share one `ProposalKey` (not spanning the whole stack).
    keys = [C.proposal_key(base, a, C.Recompute(f), places) for f in folds[2:end-1]]
    @test length(unique(keys)) == 1
    # A fold read by a downstream `pinned` sweeping fold is held back.
    function chain(x, w1, w2, w3)
        h1 = tanh.(w1 * x)
        h2 = tanh.(w2 * h1)
        sum(abs2, w3 * h2)
    end
    g2 = C.rewrite(C.lower(trace(chain, x, ws[1], ws[2], ws[3])))
    c_folds = findall(v -> v.definition isa C.Reduction && v.dims == (16, 8), g2.values)
    @test length(c_folds) == 3
    @test !(c_folds[1] in C.recomputable_folds(g2; pinned = Set([c_folds[2]])))
    # A non-hoisted `Relative` (online softmax) fold is not proposed even when its
    # scores stay stored.
    function two_attn(q, k, v)
        attend(y) = (s = transpose(k) * y; v * exp.(s .- T.logsumexp(s; dims = 1)))
        attend(sin.(attend(q)))
    end
    qa, ka, va = single(data(16, 4; scale = 0.1)), single(data(16, 32; scale = 0.1)), single(data(16, 32; scale = 0.1))
    g3 = C.rewrite(C.lower(trace(two_attn, qa, ka, va)))
    scores1 = first(findall(v -> v.definition isa C.Reduction && v.dims == (32, 4), g3.values))
    rel1 = first(findall(v -> v.definition isa C.Reduction && v.definition.fold isa C.IR.Relative, g3.values))
    @test !(rel1 in C.recomputable_folds(g3, Set([scores1])))
end
