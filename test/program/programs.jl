# The program level: traced programs agree with plain Julia, and gradients of
# differentiated programs agree with finite differences.
include("../fixtures/programs.jl")

function finite_difference(f, args, k)
    x = args[k]
    if x isa Number
        e = 1.0e-6
        plus = Base.setindex(args, x + e, k)
        minus = Base.setindex(args, x - e, k)
        return (f(plus...) - f(minus...)) / 2e
    end
    g = similar(x)
    for i in eachindex(x)
        e = 1.0e-6 * max(1.0, abs(x[i]))
        xp = copy(x); xp[i] += e
        xm = copy(x); xm[i] -= e
        g[i] = (f(Base.setindex(args, xp, k)...) - f(Base.setindex(args, xm, k)...)) / 2e
    end
    g
end

@testset "program level" begin
    @testset "$name" for (name, f, args) in [PROGRAMS; REPEATED_WRITES]
        p = trace(f, args...)
        @test interpret(p, args...) ≈ f(args...)
        d = differentiate(p)
        # Every node is read by a result, or is an argument.
        read = C.live(d.nodes, d.results)
        @test all(id -> read[id] || id in d.arguments, eachindex(d.nodes))
        loss, gradients... = interpret(d, args...)
        @test loss ≈ f(args...)
        for k in eachindex(args)
            args[k] isa AbstractArray{<:AbstractFloat} || continue
            @test isapprox(gradients[k], finite_difference(f, args, k); rtol = 1.0e-5, atol = 1.0e-7)
        end
    end
    @test any(n -> n.op isa C.Map && n.op.f === leaky, trace(x -> leaky.(x), data(3)).nodes)
    @test !any(n -> n.op isa C.Map && n.op.f === swish, trace(x -> swish.(x), data(3)).nodes)
    # The adjoint of a selection by a constant permutation is a selection by
    # its inverse, not a scatter.
    d = differentiate(trace(x -> sum(abs2, x[[3, 4, 1, 2], :] .* data(4, 1)), data(4, 6)))
    @test !any(n -> n.op isa C.Scatter, d.nodes)
    @test any(n -> n.op isa C.Scatter, differentiate(trace(x -> sum(abs2, x[[3, 4, 1, 1], :]), data(4, 6))).nodes)
    # What a scatter adds at one position is summed as a sum fold sums it: 4096
    # BFloat16 gradients of 0.01 in Float32, rounded once to 41, not 4.
    E, t, g = BFloat16s.BFloat16.(fill(0.5f0, 4, 3)), Int32.(fill(2, 4096)), BFloat16s.BFloat16.(fill(0.01f0, 4, 4096))
    dE = interpret(differentiate(trace((E, t, g) -> sum(E[:, t] .* g), E, t, g)), E, t, g)[2]
    @test dE[:, 2] == fill(BFloat16s.BFloat16(41), 4)
end

# A broadcast of numbers and arrays of no dimensions is a number, as in Julia,
# and with an array of one element it is that array. An array of no
# dimensions written in place stays one, as do Base's arithmetic on it, `map`
# of it and Statistics' variance along a dimension; an input of no dimensions
# is an array, and so is its gradient.
twice(s::Number) = 2s

@testset "broadcasts of no dimensions" begin
    x, y, v = fill(2.0), fill(0.5), [3.0]
    @testset "$name" for (name, f) in [
        ("with a number", (x, y, v) -> x .* 3.0),
        ("of two arrays", (x, y, v) -> x .+ y),
        ("fused", (x, y, v) -> exp.(x .* y) .+ 1.0),
        ("of the identity", (x, y, v) -> identity.(x)),
        ("with an array of one element", (x, y, v) -> x .+ v),
        ("read as a number", (x, y, v) -> (x .* y) isa Number),
        ("taken by a method for numbers", (x, y, v) -> twice(x .* y)),
        ("broadcast with a vector", (x, y, v) -> (s = x .* y; s .* v)),
        ("summed", (x, y, v) -> sum(x .* y)),
        ("written in place", (x, y, v) -> (z = similar(x); z .= x .* y; z)),
        ("mapped", (x, y, v) -> map(abs, x)),
        ("summed along a dimension", (x, y, v) -> sum(abs2, x; dims = 1)),
        ("in Base's arithmetic", (x, y, v) -> (x + y, 2x, -x)),
        ("in a variance", (x, y, v) -> (Statistics.var(x), Statistics.var(x; dims = 1), Statistics.std(x; dims = 1))),
    ]
        expected = f(copy(x), y, v)
        traced = interpret(trace(f, x, y, v), copy(x), y, v)
        @test isequal(traced, expected) && typeof(traced) == typeof(expected)
    end
    @test T.withgradient(x -> x .* 3.0, x) == (val = 6.0, grad = (fill(3.0),))
    @test T.gradient((x, a) -> sum(x .* a), x, 3.0) == (fill(3.0), nothing)
    loss, (g,) = interpret(trace(x -> T.withgradient(x -> exp.(x .* y), x), x), x)
    @test loss ≈ exp(1.0) && g isa Array{Float64, 0} && g[] ≈ 0.5 * exp(1.0)
    # Keeping such a result an array records the broadcast alone, not a
    # number and a copy of it back into an array.
    @test length(trace(x -> map(sin, x), x).nodes) == 2
    @test length(trace(x -> sum(sin, x), x).nodes) == 3
    @test length(trace((x, y) -> x + y, x, y).nodes) == 3
end

# A Julia array broadcast with a traced number is one operation of the
# program reading the array as a constant, as with a traced array, not a
# traced number per element. Inside a broadcast's function a traced number
# stands for an element, a number to the code around it, and its broadcast
# with a Julia array is element by element, as a number's is.
shifted(a, s) = a * s + 1
power_series(a) = sum(a .^ (0:3))

@testset "a Julia array broadcast with a traced number" begin
    x, w = data(4), data(4; scale = 0.3)
    @testset "$name" for (name, f) in [
        ("added", x -> w .+ sum(x)),
        ("multiplied", x -> w .* sum(x)),
        ("by a function of its own", x -> shifted.(w, sum(x))),
        ("fused with a number", x -> sum(x) .* w .+ 1),
        ("fused with a traced array", x -> x .* w .+ sum(x)),
        ("of a range", x -> sum(x) .* (1:4)),
        ("of a range added", x -> (1:4) .+ maximum(x)),
        ("in Base's arithmetic", x -> w * sum(x)),
    ]
        p = trace(f, x)
        @test interpret(p, x) ≈ f(x)
        @test !any(n -> n.op isa C.Map && n.scalar, p.nodes)
        loss, g = interpret(differentiate(trace(x -> sum(abs2, f(x)), x)), x)
        @test g ≈ finite_difference(x -> sum(abs2, f(x)), (x,), 1) rtol = 1.0e-5
    end
    @test any(n -> n.op isa C.Constant && n.op.value == w, trace(x -> w .+ sum(x), x).nodes)
    # Base's arithmetic keeps a result of no dimensions an array, the program's.
    y = interpret(trace(x -> fill(2.0) * sum(x), x), x)
    @test y isa Array{Float64, 0} && y[] ≈ 2 * sum(x)
    @test interpret(trace(x -> power_series.(x), x), x) ≈ power_series.(x)
    @test only(T.gradient(x -> sum(power_series.(x)), x)) ≈ 1 .+ 2 .* x .+ 3 .* x .^ 2
    # A function closing over a traced number and mapped over a Julia array
    # gives `map` no traced value to dispatch on: it runs element by element.
    @testset "gap: a map over a Julia array that sees the traced numbers its function closes over" begin
        @test_broken !any(n -> n.op isa C.Map && n.scalar, trace(x -> (s = sum(x); sum(map(a -> a + s, w))), x).nodes)
    end
end

# A gradient in traced code is the differentiated program inlined where it is
# called; what the function closes over is a constant to it, and an argument
# passed twice gets a gradient for each place.
@testset "gradients in traced code" begin
    same(a, b) = a === nothing ? b === nothing : isapprox(a, b; rtol = 1.0e-12)
    @testset "$name" for (name, f, args) in [PROGRAMS; REPEATED_WRITES]
        expected = C.leaves(interpret(differentiate(trace(f, args...)), args...))
        @test all(map(same, expected, C.leaves(interpret(trace((xs...) -> T.withgradient(f, xs...), args...), args...))))
        @test all(map(same, expected, C.leaves(T.withgradient(f, args...))))
    end
    x, y = data(8, 6), data(8, 6; scale = 0.3)
    loss, (dx,) = interpret(trace((x, y) -> T.withgradient(a -> sum(a .* y .* x), x), x, y), x, y)
    @test loss ≈ sum(x .* y .* x) && dx ≈ y .* x
    loss, (da, db) = interpret(trace(x -> T.withgradient((a, b) -> sum(a .* b .* b), x, x), x), x)
    @test da ≈ x .* x && db ≈ 2 .* x .* x
    # Structured arguments, and Julia arrays among them.
    w, b = data(8, 8; scale = 0.2), data(8)
    loss, (g,) = interpret(trace((w, x) -> T.withgradient(q -> sum(abs2, q.w * x .+ q.b), (; w, b)), w, x), w, x)
    @test g.w ≈ 2 .* (w * x .+ b) * x' && g.b ≈ vec(sum(2 .* (w * x .+ b); dims = 2))
    # Arguments none of which is traced, as a layer without weights has, and a
    # function closing over traced values: the gradient is the program's.
    loss, (g,) = interpret(trace(x -> T.withgradient(p -> p.k * sum(abs2, x), (; k = 2)), x), x)
    @test loss ≈ 2 * sum(abs2, x) && g == (; k = nothing)
    # A loss no argument reaches, run eagerly, is a constant with no gradient.
    @test T.withgradient(a -> 1.5, x) == (val = 1.5, grad = (zero(x),))
end

# A stopped gradient is its input in value and a constant to every derivative:
# the gradient flows through the input's other uses, a straight-through
# rounding is the identity in derivative, a struct is stopped leaf by leaf, a
# derivative of a derivative keeps the stop, and the lowered program holds no
# value for it.
@testset "stopped gradients" begin
    x = data(8, 6)
    @test T.stopgrad(x) === x
    @test last(T.gradient(x -> sum(x .* T.stopgrad(x)), x)) ≈ x
    @test last(T.gradient(x -> sum(T.stopgrad(x)), x)) == zero(x)
    @test last(T.gradient(x -> sum(x) * T.stopgrad(sum(x)), x)) ≈ fill(sum(x), size(x))
    d = differentiate(trace(x -> sum(abs2, x .+ T.stopgrad(round.(x) .- x)), x))
    loss, g = interpret(d, x)
    @test loss ≈ sum(abs2, round.(x)) && g ≈ 2 .* round.(x)
    graph = C.lower(d)
    @test !any(v -> v.definition isa C.Pointwise && v.definition.f === T.stopgrad, graph.values)
    @test agree(C.interpret(graph, x), (loss, g))
    g = only(interpret(trace(x -> T.gradient(a -> sum(a .* T.stopgrad((; s = a)).s), x), x), x))
    @test g ≈ x
    inner(a) = sum(a .^ 3 .* T.stopgrad(a))
    @test last(T.gradient(x -> sum(last(T.gradient(inner, x))), x)) ≈ 6 .* x .^ 2
end

# A shift the loss does not depend on gets no cotangent. The log-sum-exp
# written out is the same for every `m` constant along its sum, so the rule of
# the maximum, which compares each element with it, never runs, and the
# gradient is the named log-sum-exp's; read elsewhere too, the maximum gets
# its cotangent from there. A softmax of `x .+ b` does not depend on `b` at
# all: its gradient is zero, not the rounding of terms that cancel.
@testset "a shift the loss does not depend on" begin
    x, w, b, t = data(8, 6), data(1, 6), data(1, 6; scale = 0.3), data(8, 6; scale = 0.7)
    compares(p) = any(n -> n.op isa C.Map && n.op.f === (==), p.nodes)
    d = differentiate(trace(x -> sum(written_logsumexp(x; dims = 1) .* w), x))
    @test !compares(d)
    @test last(interpret(d, x)) ≈ last(T.gradient(x -> sum(T.logsumexp(x; dims = 1) .* w), x))
    @test compares(differentiate(trace(x -> (m = maximum(x; dims = 1); sum(m .+ log.(sum(exp.(x .- m); dims = 1))) + sum(m)), x)))
    @test T.gradient((x, b) -> sum(softmax_columns(x .+ b) .* t), x, b)[2] == zero(b)
    # The same shift taken inside a compiled function, passed or closed over.
    @test T.compile((x, b) -> T.gradient((a, s) -> sum(softmax_columns(a .+ s) .* t), x, b), x, b)(x, b)[2] == zero(b)
    shifted_softmax(a, s) = (e = exp.(a .- s); sum((e ./ sum(e; dims = 1)) .* t))
    p_closed = trace((x, b) -> T.gradient(a -> shifted_softmax(a, b), x)[1], x, b)
    eager_closed = T.gradient(a -> shifted_softmax(a, b), x)[1]
    @test !any(id -> id in p_closed.backward && p_closed.nodes[id].op isa C.Map && p_closed.nodes[id].op.f === (/), eachindex(p_closed.nodes))
    @test interpret(p_closed, x, b) == eager_closed
    @test T.compile((x, b) -> T.gradient(a -> shifted_softmax(a, b), x)[1], x, b)(x, b) ≈ eager_closed
end

# A Julia array a function closes over is a constant factor of the products it
# enters, and the gradient flows to the traced factor, through writes too.
@testset "products with a Julia matrix closed over" begin
    W, x = data(5, 8; scale = 0.2), data(8, 6)
    dx = W' * ones(5, 6)
    loss, g = interpret(differentiate(trace(p -> sum(W * p), x)), x)
    @test loss ≈ sum(W * x) && g ≈ dx
    written(p) = (y = copy(p); y[1, :] .= 0; sum(W * y))
    masked = dx .* (axes(x, 1) .!= 1)
    @test last(interpret(differentiate(trace(written, x)), x)) ≈ masked
    # Tempest.gradient, eagerly and where it is called in traced code.
    loss, (g,) = T.withgradient(p -> sum(W * p), x)
    @test loss ≈ sum(W * x) && g ≈ dx
    loss, (g,) = interpret(trace(x -> T.withgradient(p -> sum(W * p), x), x), x)
    @test loss ≈ sum(W * x) && g ≈ dx
    @test last(interpret(trace(x -> T.gradient(written, x), x), x)) ≈ masked
end

# `x log y`, zero where `x` is: the branch guards the product against `0 log 0`,
# and its derivative in `x` there, none, is not the function's, `log y`.
xlogy(x, y) = ifelse(iszero(x), zero(x * log(y)), x * log(y))
T.scalar_partials(::typeof(xlogy), z, x, y) = (log(y), x / y)

@testset "stated derivatives" begin
    # A function whose code traces takes a statement of its derivative where
    # it is broadcast, as a primitive takes it for its rule.
    x, y = [0.0, 0.5, 2.0], [0.3, 1.5, 2.0]
    gx, gy = T.gradient((x, y) -> sum(xlogy.(x, y)), x, y)
    @test gx ≈ log.(y) && gy ≈ x ./ y
    @test interpret(trace((x, y) -> xlogy.(x, y), x, y), x, y) == xlogy.(x, y)
    @test only(T.gradient(x -> sum(leaky.(x)), [-1.0, 2.0])) ≈ [0.01, 1.0]
    # A constant partial is in the cotangent's type: `1 / 3` of a quotient by
    # an integer is a Float64, but a Float32 gradient stays one.
    @test only(T.gradient(x -> sum(x ./ 3), Float32[1, 2])) isa Vector{Float32}
    @test all(n -> n.eltype !== Float64, differentiate(trace(x -> sum(x ./ 3), Float32[1, 2])).nodes)
end

# Rounding to an integer type rounds in the mode and converts, as Base does:
# a map of the rounding and one of the conversion, the program's.
@testset "rounding to an integer type" begin
    x = 3 .* data(8, 6)
    @testset "$name" for (name, f) in [
        ("round(Int, x)", x -> round.(Int, x)),
        ("floor(Int32, x)", x -> floor.(Int32, x)),
        ("ceil(Int32, x)", x -> ceil.(Int32, x)),
        ("trunc(Int32, x)", x -> trunc.(Int32, x)),
        ("unsafe_trunc(Int32, x)", x -> unsafe_trunc.(Int32, x)),
        ("round(x, RoundDown)", x -> round.(x, RoundDown)),
    ]
        p = trace(f, x)
        @test all(n -> isempty(n.inputs) || n.op isa C.Map && !(n.op.f isa C.Bound), p.nodes)
        @test isequal(interpret(p, x), f(x))
        @test isequal(outputs(execute!(prepare(p, x))), f(x))
    end
end

# A function that does not run on traced numbers, given a type, is recorded
# whole with the type bound into it, and its element type is what the
# function returns given the type: a branch on its argument picks a number
# of the type.
signed_one(::Type{T}, x) where {T} = x > 0 ? one(T) : -one(T)

@testset "a map recorded whole, given a type" begin
    x = data(8, 6)
    f(x) = signed_one.(Int32, x)
    p = trace(f, x)
    @test any(n -> n.op isa C.Map && n.op.f isa C.Bound, p.nodes)
    @test isequal(interpret(p, x), f(x))
    @test isequal(outputs(execute!(prepare(p, x))), f(x))
end

# Truth values fold as numbers do: a count is a sum of them in the type Base
# counts in, `any` and `all` their largest and smallest, along `dims` too.
@testset "counts, any and all" begin
    x = data(8, 6)
    @testset "$name" for (name, f) in [
        ("count(>(0), x)", x -> count(>(0), x)),
        ("count(x .> 0)", x -> count(x .> 0)),
        ("count(x .> 0; dims = 2)", x -> count(x .> 0; dims = 2)),
        ("count(>(0), x; init = Int32(2))", x -> count(>(0), x; init = Int32(2))),
        ("any(>(1), x)", x -> any(>(1), x)),
        ("any(x .> 3)", x -> any(x .> 3)),
        ("all(x .< 10)", x -> all(x .< 10)),
        ("all(<(1), x; dims = 1)", x -> all(<(1), x; dims = 1)),
        ("any(x .> 1; dims = 2)", x -> any(x .> 1; dims = 2)),
    ]
        p = trace(f, x)
        @test !any(n -> n.op isa C.Map && n.op.f isa C.Bound, p.nodes)
        @test isequal(interpret(p, x), f(x))
        @test isequal(on_host(outputs(execute!(prepare(p, x)))), f(x))
    end
    # The count's type is the one Base adds `init` and a truth value in, which
    # differs between Julia's versions.
    counted = x -> count(>(0), x; init = Int32(2))
    @test interpret(trace(counted, x), x) === counted(x)
end

# Base's sum and product are reductions by `add_sum` and `mul_prod`, of the
# type those return: truth values and small integers widen to `Int` or `UInt`,
# so that the sum of a mask is a count and a sum of Int8 does not overflow
# where an Int8 would. `+` and `*` keep a small integer's type, and `+` of
# truth values is an `Int`. The integers here overflow their own type.
@testset "sums and products in the type of Base's operator" begin
    x = data(8, 6)
    i8 = fill(Int8(100), 8, 6)
    i32 = fill(typemax(Int32) ÷ Int32(2), 8, 6)
    u8 = fill(UInt8(200), 8, 6)
    p8 = fill(Int8(3), 12)
    @testset "$name" for (name, f, a) in [
        ("sum(x .> 0)", x -> sum(x .> 0), x),
        ("sum(>(0), x)", x -> sum(>(0), x), x),
        ("sum(x .> 0; dims = 2)", x -> sum(x .> 0; dims = 2), x),
        ("sum(x .> 0) / length(x)", x -> sum(x .> 0) / length(x), x),
        ("cumsum(vec(x .> 0))", x -> cumsum(vec(x .> 0)), x),
        ("reduce(+, x .> 0)", x -> reduce(+, x .> 0), x),
        ("accumulate(+, vec(x .> 0))", x -> accumulate(+, vec(x .> 0)), x),
        ("prod(x .> -10)", x -> prod(x .> -10), x),
        ("sum(Int32.(round.(x)))", x -> sum(Int32.(round.(x))), x),
        ("sum of Int8", a -> sum(a), i8),
        ("sum of Int8 along dims = 1", a -> sum(a; dims = 1), i8),
        ("cumsum of Int8", a -> cumsum(a; dims = 2), i8),
        ("reduce(+, ·) of Int8, which wraps", a -> reduce(+, a), i8),
        ("accumulate(+, ·) of Int8, which wraps", a -> accumulate(+, vec(a)), i8),
        ("sum of Int32", a -> sum(a), i32),
        ("sum of UInt8", a -> sum(a), u8),
        ("sum of UInt8 from init = 0, an Int", a -> sum(a; init = 0), u8),
        ("prod of Int8", a -> prod(a), p8),
        ("cumprod of Int8", a -> cumprod(a), p8),
    ]
        p = trace(f, a)
        @test interpret(p, a) == f(a)
        @test typeof(interpret(p, a)) == typeof(f(a))
        @test on_host(outputs(execute!(prepare(p, a)))) == f(a)
    end
    # Of an empty array, the identity in the widened type.
    @test interpret(trace(sum, Int8[]), Int8[]) === 0
    # The accuracy beside a loss has no gradient: the loss's alone.
    loss, (g,) = interpret(trace(x -> T.withgradient(x -> sum(x) * (sum(x .> 0) / length(x)), x), x), x)
    @test loss ≈ sum(x) * (sum(x .> 0) / length(x))
    @test g ≈ fill(sum(x .> 0) / length(x), size(x))
end

# A product of arrays is of the type `LinearAlgebra.matprod` returns,
# `x * y + x * y`: of truth values an `Int`, the factors converted before the
# contraction, and of small integers their own type, which wraps as Base's
# does. A mask times numbers is in the numbers' type.
@testset "products in the type of Base's" begin
    x = data(6, 5)
    i8 = fill(Int8(100), 6, 5)
    @testset "$name" for (name, f, a) in [
        ("mask * mask'", x -> (x .> 0) * transpose(x .> 0), x),
        ("mask' * mask", x -> transpose(x .> 0) * (x .> 0), x),
        ("mask * mask'', copied", x -> (x .> 0) * permutedims(x .> 0), x),
        ("mask * mask vector", x -> (x .> 0) * (x[1, :] .> 0), x),
        ("mask * Int8', which wraps", a -> (a .> 50) * transpose(a), i8),
        ("Int8 * Int8', which wraps", a -> a * transpose(a), i8),
        ("mask * numbers'", x -> (x .> 0) * transpose(x), x),
        ("numbers' * mask", x -> transpose(x) * (x .> 0), x),
    ]
        p = trace(f, a)
        @test interpret(p, a) == f(a)
        @test typeof(interpret(p, a)) == typeof(f(a))
        @test on_host(outputs(execute!(prepare(p, a)))) == f(a)
    end
    # A mask's product inside a gradient: the numbers' cotangent is the mask's
    # product with the seed.
    _, (g,) = interpret(trace(x -> T.withgradient(x -> sum(transpose(x .> 0) * x), x), x), x)
    @test g ≈ (x .> 0) * ones(5, 5)
end

# `dot` adds its products by `+`, as Base's does: of truth values an `Int`,
# of small integers their own type, which wraps. A row times a vector is that
# `dot` where the row is an adjoint or of the vector's type, and otherwise a
# sum of products, which `sum` widens, as LinearAlgebra's.
@testset "dot in the type of Base's" begin
    x = data(6)
    i8 = fill(Int8(100), 6)
    @testset "$name" for (name, f, a) in [
        ("dot of masks", x -> dot(x .> 0, x .> -1), x),
        ("dot of Int8, which wraps", a -> dot(a, a), i8),
        ("dot of a mask and Int8", a -> dot(a .> 50, a), i8),
        ("an Int8 row times Int8", a -> fill(Int8(3), 6)' * a, i8),
        ("a transposed row of truth values times Int8", a -> transpose(fill(true, 6)) * a, i8),
    ]
        p = trace(f, a)
        @test interpret(p, a) == f(a)
        @test typeof(interpret(p, a)) == typeof(f(a))
        @test on_host(outputs(execute!(prepare(p, a)))) == f(a)
    end
end

# A norm is its formula, the elements' powers summed, without Base's division
# by the largest element first, which branches on the elements.
@testset "norms" begin
    x = data(8, 6)
    @test length(trace(norm, x).nodes) == 4
    @testset "p = $p" for p in (2, 1, Inf, -Inf, 0, 3, 0.5)
        @test interpret(trace(x -> norm(x, p), x), x) ≈ norm(x, p)
    end
    @test interpret(trace(normalize, x), x) ≈ normalize(x)
    @test interpret(trace(x -> norm(x), Float32.(x)), Float32.(x)) isa Float32
end

# Rotations, circular shifts and repeats are reads of the array by formulas of
# the position, as a reversal is, of as many nodes at every size: Base's loops
# over the elements would record two for each. Their derivatives read back by
# formulas too, gathering and scattering nothing.
@testset "rotations, circular shifts and repeats" begin
    @testset "$name" for (name, f) in [
        ("rotl90(x)", rotl90),
        ("rotr90(x)", rotr90),
        ("rot180(x)", rot180),
        ("rotl90(x, 3)", x -> rotl90(x, 3)),
        ("circshift(x, (1, 0))", x -> circshift(x, (1, 0))),
        ("circshift(x, (-3, 5))", x -> circshift(x, (-3, 5))),
        ("circshift(x, 2)", x -> circshift(x, 2)),
        ("circshift(x, [1, 1])", x -> circshift(x, [1, 1])),
        ("repeat(x, 2, 1)", x -> repeat(x, 2, 1)),
        ("repeat(x, 16, 16)", x -> repeat(x, 16, 16)),
        ("repeat(x; inner = (1, 2))", x -> repeat(x; inner = (1, 2))),
        ("repeat(x; inner = (2, 1, 2), outer = (1, 3))", x -> repeat(x; inner = (2, 1, 2), outer = (1, 3))),
        ("repeat(x[:, 1], 3)", x -> repeat(x[:, 1], 3)),
    ]
        x = data(8, 6)
        p = trace(f, x)
        @test interpret(p, x) == f(x)
        @test outputs(execute!(prepare(p, x))) == f(x)
        @test length(trace(f, data(64, 62)).nodes) == length(trace(f, data(256, 254)).nodes) == length(p.nodes)
        for q in (p, differentiate(trace(x -> sum(abs2, f(x)), x)))
            @test !any(v -> v.definition isa Union{C.Keyed, C.ConstantArray}, C.lower(q).values)
        end
    end
end

# A draw from Julia's global generator is made when the program is traced, so
# the numbers drawn are constants of the program, and tracing says so; a
# generator of the program's own, keyed by a seed passed in, draws anew.
import Random

@testset "a draw from the global generator" begin
    x = Float32.(data(8, 6))
    drawn = r"drew from Julia's global random number generator"
    @test_logs (:warn, drawn) trace(x -> x .+ rand(Float32, size(x)), x)
    @test_logs (:warn, drawn) trace(x -> NNlib.rrelu.(x), x)
    @test_logs trace((x, s) -> Ops.dropout(x, s; rate = 0.25), x, Int32[7])
    # A generator passed in draws when the program is traced too, but its
    # state is the caller's to move, unseen.
    @testset "gap: a draw from a generator passed in warns once a draw from any generator is seen while tracing" begin
        _, logs = Test.collect_test_logs(() -> trace(x -> x .+ rand(Random.Xoshiro(1), Float32, size(x)), x))
        @test_broken !isempty(logs)
    end
end

# A branch on a traced truth value is taken by Julia, which asks for a `Bool`
# and fails: tracing says in its words what the program did and what to write
# instead, keeping Julia's error, where the branch is, as its cause.
@testset "a branch on a value known only when the program runs" begin
    x = data(8, 6)
    branches = "branches on a value known only when the program runs"
    @test occursin(branches, message(() -> trace(x -> sum(x) > 0 ? x : -x, x)))
    @test occursin(branches, message(() -> trace(x -> findfirst(>(0), vec(x)), x)))
    @test occursin(branches, message(() -> T.gradient(x -> x[1] > 0 && x[2] > 0 ? sum(x) : 0.0, x)))
    cause = try
        trace(x -> sum(x) > 0 ? x : -x, x)
    catch
        first(current_exceptions()).exception
    end
    @test cause isa TypeError && cause.got isa C.Traced{Bool}
    # What the refusal names instead traces.
    @test interpret(trace(x -> ifelse(any(x .> 1), 1.0, -1.0) .* x, x), x) == (any(x .> 1) ? x : -x)
end

# A traced array converts to a traced array's type as Base converts an
# array to an `Array`'s: of another element type, a copy cast element by
# element, the conversion `push!` into a vector of them makes; of its own
# type, itself; of another number of axes, no method.
@testset "a traced array converted to another element type" begin
    x = Float32.(data(3, 2))
    cast(x) = (v = [BFloat16s.BFloat16.(x)]; push!(v, x); v)
    p = trace(cast, x)
    @test count(n -> n.op isa C.Map{C.Cast{BFloat16s.BFloat16}}, p.nodes) == 2
    @test interpret(p, x) == cast(x) && interpret(p, x) isa Vector{Matrix{BFloat16s.BFloat16}}
    @test outputs(execute!(prepare(p, x))) == cast(x)
    @test interpret(trace(x -> (v = [x]; push!(v, 2 .* x); v), x), x) == [x, 2 .* x]
    @test interpret(trace(x -> (v = [x]; push!(v, x); v[2] === x), x), x)
    @test interpret(trace(x -> convert(AbstractMatrix{Float64}, x), x), x) == Float64.(x)
    @test occursin("no method matching", message(() -> trace(x -> push!([x], vec(x)), x)))
    @test occursin("no method matching", message(() -> push!([x], vec(x))))
end

# Scalar code that asks a number's type, `promote_type(typeof(x), Float32)`
# say, is answered for a traced number as for its element type, traced: a
# widening written by type converts, inside a broadcast's function as on the
# array.
widened(x) = promote_type(typeof(x), Float32)(x)

@testset "a traced number's type promotes as its element type's" begin
    @testset "$S" for S in (BFloat16s.BFloat16, Float16, Int8, Int32, Bool)
        w = S <: Integer ? S.(data(4, 4) .> 0) : S.(data(4, 4))
        @testset "$name" for (name, f) in [
            ("widened.(w)", w -> widened.(w)),
            ("a widened number computed with", w -> (x -> (y = widened(x); y / (1 + exp(-y)))).(w)),
            ("float(typeof(x))(x)", w -> (x -> float(typeof(x))(x)).(w)),
            ("promote_type of two traced numbers", w -> (x -> promote_type(typeof(x), typeof(2.0 * x))(x)).(w)),
            ("one(x) + x", w -> (x -> one(x) + x).(w)),
        ]
            p = trace(f, w)
            @test eltype(interpret(p, w)) === eltype(f(w)) && interpret(p, w) == f(w)
            @test outputs(execute!(prepare(p, w))) == f(w)
        end
        S <: Union{Int8, Int32, Float16} && @test interpret(trace(w -> widen.(w), w), w) == widen.(w)
    end
end

# A Julia array indexed by traced indices is a constant of the program, as one
# beside a traced array in a broadcast or a product is: the selection is the
# program's, a gather, as it is of the array passed in. A table of values by
# code is one.
@testset "a Julia array indexed by traced indices" begin
    table = Float32[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
    grid = reshape(Float32.(1:24), 4, 6)
    codes = UInt8.(mod.(reshape(0:47, 8, 6) .* 7, 16))
    @testset "$name" for (name, f) in [
        ("table[Int.(u) .+ 1]", u -> table[Int.(u) .+ 1]),
        ("getindex.(Ref(table), Int.(u) .+ 1)", u -> getindex.(Ref(table), Int.(u) .+ 1)),
        ("grid[:, i]", u -> grid[:, Int.(u[1:3, 1]) .÷ 3 .+ 1]),
        ("grid[2, i]", u -> grid[2, Int.(u[:, 2]) .÷ 3 .+ 1]),
        ("grid[i, j]", u -> grid[Int.(u[1:2, 1]) .÷ 4 .+ 1, Int.(u[1:3, 2]) .÷ 3 .+ 1]),
        ("table[sum(i)]", u -> table[sum(Int.(u[1:2, 1])) .÷ 2 + 1]),
    ]
        p = trace(f, codes)
        @test any(n -> n.op isa C.Select && any(i -> i isa C.IndexInput, n.op.indices), p.nodes)
        @test interpret(p, codes) == f(codes)
        @test on_host(outputs(execute!(prepare(p, codes)))) == f(codes)
    end
end
