# Extremes and where they are as Base finds them (`EXTREMES` and `FOUND` in
# fixtures/programs.jl), and the derivative: the cotangent at the element
# found.
include("../fixtures/programs.jl")

@testset "extremes" begin
    @testset "$(eltype(x)) $i" for (i, x) in enumerate(EXTREMES), f in FOUND
        @test isequal(found(interpret(trace(f, x), x)), found(f(x)))
    end
    x = Float64[1 5 2; 3 -5 7; 0 4 -1; 2 2 9]
    _, g = interpret(differentiate(trace(x -> sum(findmax(x; dims = 1)[1] .* [1.0 2.0 3.0]) + sum(abs2, x[argmin(x)]), x)), x)
    @test g == [0 2 0; 1 -10 0; 0 0 0; 0 0 3]
    # A maximum's and a minimum's cotangent goes where `findmax` and
    # `findmin` find theirs, the first of equals, as Zygote's does: never
    # NaN, wherever the elements are recomputed.
    ties = Float64[1 5 5; 3 5 7; 3 4 7]
    _, g = interpret(differentiate(trace(x -> sum(maximum(x; dims = 2) .* [1.0, 2.0, 3.0]) + sum(minimum(x; dims = 1)) + maximum(x), ties)), ties)
    @test g == [1 1 1; 0 0 3; 0 1 3]
    # A fold of functions with a maximum among its state's components gives
    # that maximum's cotangent to the first of equals too, so where a column
    # holds one element twice, as a scan of maxima leaves it, the element's
    # derivative counts once.
    function first_of_equals(x)
        m = reverse(accumulate(max, reverse(x; dims = 1); dims = 1); dims = 1)
        s = mapreduce(e -> (e, abs2(e)), (p, q) -> (p[1] + q[1], max(p[2], q[2])), m; dims = 1, init = (0.0, 0.0))
        sum((t -> t[1] + 0.5 * t[2]).(s))
    end
    x = [-2.0 1.0; -0.5 3.0]
    _, g = interpret(differentiate(trace(first_of_equals, x)), x)
    @test g == [0 0; 1.5 5]
end

# Order statistics as Base computes them, of vectors and of slices, by its
# orders and keywords: equals in Base's stable order, NaN and -0.0 where
# `isless` puts them, and the first of a slice in the order `findmax` keeps
# where `findmax` finds it.
const ORDERED = (
    Float32[0.5, -1, 2, 2, 0.25, -1, 3, 0], Float32[1, NaN, 3, -0.0, 0.0, 3, NaN, -Inf], Int32[4, -2, 9, 4, 7, -9, 7, 0],
    BFloat16s.BFloat16.(Float32[0.5, -1, 2, 2, 0.25, -1, 3, 0]), Bool[1, 0, 0, 1, 1, 0, 1, 0],
)
const SORTS = [
    sort, sortperm, v -> sort(v; rev = true), v -> sortperm(v; rev = true), v -> sortperm(v; by = abs, rev = true),
    v -> sort(v; order = Base.Order.Reverse), v -> sort(v; by = e -> e > 0 ? e : -e),
    v -> partialsortperm(v, 1:3; rev = true), v -> partialsortperm(v, 2:2:6), v -> partialsortperm(v, 3), v -> partialsort(v, 1:3; rev = true),
    v -> partialsort(v, 2), v -> partialsortperm(v, 1:length(v)), v -> mapslices(c -> partialsortperm(c, 1:2; rev = true), reshape(v, 4, 2); dims = 1),
    v -> sortperm(reshape(v, 4, 2); dims = 1, rev = true), v -> sort(reshape(v, 2, 4); dims = 2), v -> (partialsortperm(v, 1; rev = true), argmax(v)),
    v -> (w = copy(v); sort!(w; rev = true); w),
]

@testset "order statistics" begin
    @testset "$(eltype(v)) $i" for (i, v) in enumerate(ORDERED), f in SORTS
        @test isequal(found(interpret(trace(f, v), v)), found(f(v)))
    end
    # A comparison the user gives runs as it traces. The interpreter's
    # comparisons of BFloat16 arrays abort in LLVM on aarch64 with SVE.
    @testset "lt $(eltype(v))" for v in ORDERED[[1, 2, 3, 5]]
        f = v -> sort(v; lt = (a, b) -> isless(b, a))
        @test isequal(interpret(trace(f, v), v), f(v))
    end
    # Compiled, a router's k largest scores of each column plus a bias, and
    # the weights its scores at those rows.
    s, bias = Float32[0.3 0.9 0.1; 0.8 0.2 0.5; 0.8 0.7 0.4; 0.1 0.6 0.9; 0.5 0.4 0.2], Float32[0, 0.1, 0, 0, 0.1]
    function router(s, bias)
        idx = mapslices(c -> partialsortperm(c, 1:3; rev = true), s .+ bias; dims = 1)
        idx, s[CartesianIndex.(idx, (1:size(s, 2))')]
    end
    @test T.compile(router, s, bias; target = T.CPUTarget(), measure = :none, capture = false)(s, bias) == router(s, bias)
    @test T.compile(s -> sortperm(s; dims = 2, rev = true), s; target = T.CPUTarget(), measure = :none, capture = false)(s) ==
        sortperm(s; dims = 2, rev = true)
    @test_throws UndefKeywordError trace(x -> sortperm(x), s)
    # The cotangent of each value selected or sorted goes to the element it
    # came from, and none through the positions.
    c = Float32[1, 2, 3]
    _, g = interpret(differentiate(trace(s -> sum(last(router(s, bias)) .* c), s)), s)
    chosen = first(router(s, bias))
    want = zeros(Float32, size(s))
    foreach(at -> want[chosen[at], at[2]] = c[at[1]], CartesianIndices(chosen))
    @test g == want
    _, g = interpret(differentiate(trace(s -> sum(sort(s; dims = 1) .* (1:5)), s)), s)
    @test g == stack(invperm(sortperm(column)) for column in eachcol(s))
end
