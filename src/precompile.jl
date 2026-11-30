# Work Tempest does while it precompiles, so that its own code is compiled once
# rather than in every session: small programs of each kind traced,
# differentiated, lowered, planned, explained and prepared for the CPU, and
# prepared again, replaying the decisions the first preparation kept, in a
# store of the workload's own; and compiled by the way in, `compile`, and
# called twice, binding and running, as a session's program is. Development
# sessions skip it, so a test runs `workload` too.

using PrecompileTools: @compile_workload

"Trace, differentiate, interpret, prepare, run and explain small programs of each kind on the CPU, a recurrence among them, prepare each again, replaying, and compile each and its gradient by `compile` and call them twice."
workload() = Compiler.in_own_store(programs_prepared)

function programs_prepared()
    sample(dims...) = Float32.(reshape(sin.(1:prod(dims)), dims))
    gelu(x) = x / (1 + exp(-1.702f0 * x))
    rmsnorm(x, w) = x ./ sqrt.(sum(abs2, x; dims = 1) ./ size(x, 1) .+ 1.0f-5) .* w
    function layernorm(x, w)
        m = sum(x; dims = 1) ./ size(x, 1)
        (x .- m) ./ sqrt.(sum(abs2, x .- m; dims = 1) ./ size(x, 1) .+ 1.0f-5) .* w
    end
    # Causal attention over (features, keys or queries, batch), written out.
    function attention(q, k, v)
        s = Compiler.contract(k, q, (1, 2, 3), (1, 4, 3), (2, 4, 3))
        s = ifelse.((1:size(s, 1)) .<= (1:size(s, 2))', s, -Inf32)
        Compiler.contract(v, exp.(s .- logsumexp(s; dims = 1)), (1, 2, 3), (2, 4, 3), (1, 4, 3))
    end
    # A mask from a counter hash of a seed and the position: a scalar function
    # of integers, with no derivative.
    keep(seed, i) = (h = (UInt32(seed % UInt32) * 0x9e3779b9) ⊻ (UInt32(i % UInt32) * 0xc2b2ae35); h ⊻= h >> 16; h *= 0x7feb352d; (h >> 8) % 10 != 0)
    dropout(x, seed) = x .* ifelse.(keep.(reshape(seed[1:1], 1, 1), reshape(1:length(x), size(x))), 1.25f0, 0.0f0)
    # The same over (features, keys or queries, heads, batch).
    function attention4(q, k, v)
        s = Compiler.contract(k, q, (1, 2, 3, 4), (1, 5, 3, 4), (2, 5, 3, 4))
        s = ifelse.((1:size(s, 1)) .<= (1:size(s, 2))', s, -Inf32)
        Compiler.contract(v, exp.(s .- logsumexp(s; dims = 1)), (1, 2, 3, 4), (2, 5, 3, 4), (1, 5, 3, 4))
    end
    # Grouped queries: two query heads per key head, the queries over five axes.
    function grouped(q, k, v)
        f, h, n, b = size(q)
        q5 = reshape(q, f, h ÷ size(k, 2), size(k, 2), n, b)
        s = Compiler.contract(k, q5, (1, 2, 3, 4), (1, 5, 2, 6, 4), (3, 6, 5, 2, 4))
        s = ifelse.((1:size(s, 1)) .<= (1:size(s, 2))', s, -Inf32)
        Compiler.contract(v, exp.(s .- logsumexp(s; dims = 1)), (1, 2, 3, 4), (3, 6, 5, 2, 4), (1, 6, 5, 2, 4))
    end
    # A recurrence: a cell stepped over a sequence's slices in a plain loop.
    function recurrent(u, w, xs)
        h = tanh.(w * xs[:, :, 1])
        for t in 2:size(xs, 3)
            h = tanh.(u * h .+ w * xs[:, :, t])
        end
        h
    end
    x, w, b, v = sample(8, 6), sample(4, 8), sample(4), sample(8)
    q, k = sample(4, 8, 2), sample(4, 8, 2)
    q4, k4 = sample(4, 8, 2, 2), sample(4, 8, 2, 2)
    losses = [
        ((w, x, b) -> sum(abs2, gelu.(w * x .+ b)), (w, x, b)),
        ((x, v) -> sum(abs2, rmsnorm(x, v)), (x, v)),
        ((x, v) -> sum(abs2, layernorm(x, v)), (x, v)),
        (x -> sum(exp.(x .- logsumexp(x; dims = 1)) .* x), (x,)),
        (x -> sum(exp.(x .- logsumexp(x; dims = 2))) + sum(maximum(x; dims = 1)), (x,)),
        ((q, k) -> sum(abs2, attention(q, k, k) .+ q), (q, k)),
        ((q, k) -> sum(abs2, attention4(q, k, k) .+ q), (q4, k4)),
        ((q, k) -> sum(abs2, grouped(q, k, k)), (sample(4, 4, 8, 2), sample(4, 2, 8, 2))),
        ((x, s) -> sum(abs2, dropout(permutedims(x), s)), (x, Int32[1])),
        (x -> sum(abs2, Float16.(reshape(x, 6, 8))), (x,)),
        (x -> sum(abs2, exp.(cumsum(x; dims = 1)) .- accumulate(max, x; dims = 2)), (x,)),
        (x -> (y = copy(x); y[2:3, :] .= 0; sum(abs2, vcat(y, x))), (x,)),
        ((u, w, xs) -> sum(abs2, recurrent(u, w, xs)), (sample(4, 4), sample(4, 6), sample(6, 2, 5))),
        ((e, w, idx) -> sum(abs2, w * e[:, idx]), (sample(8, 16), sample(4, 8), Int32[1, 3, 2, 1, 4, 2])),
    ]
    for (f, args) in losses
        p = Compiler.trace(f, args...)
        for program in (p, Compiler.differentiate(p))
            Compiler.interpret(program, args...)
            ex = Compiler.prepare(program, args...)
            Compiler.execute!(ex)
            explain(devnull, ex)
            Compiler.prepare(program, args...)
        end
        for g in (f, (xs...) -> withgradient(f, xs...))
            c = compile(g, args...)
            c(args...)
            c(args...)
        end
    end
    nothing
end

@compile_workload workload()
