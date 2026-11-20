# Arrays of no elements. A value of none is the one array of its shape and
# type, a constant, and a fold over none what it starts from, so that nothing
# a lowered program computes ranges over an axis of extent zero, and no kernel
# is asked for one; the program gives what Julia gives, an extreme of none
# Base's refusal among it. On the device in cuda/empty.jl.
include("../fixtures/empty.jl")

# The values of `graph` computed over an axis of extent zero, a fold's
# iteration among them.
function computed_over_none(graph)
    over(v) = 0 in v.dims || v.definition isa Union{C.Reduction, C.Keyed} && 0 in v.definition.iteration
    [v for v in graph.values if over(v) && !(v.definition isa Union{C.Input, C.ConstantArray})]
end

@testset "a program over no elements gives what Julia does" begin
    @testset "$name" for (name, f, args) in OF_NONE
        p = trace(f, args...)
        @test isempty(computed_over_none(C.lower(p)))
        @test as_julia(map(on_host, C.leaves(outputs(execute!(prepare(p, args...))))), listed(f(args...)))
    end
end

@testset "a derivative with respect to no elements" begin
    f(x, y) = sum(abs2, x) + sum(abs2, y) + sum(x * y')
    x, y = nothing32(0), counted32(3)
    r = T.withgradient(f, x, y)
    @test r.val == f(x, y)
    @test r.grad[1] isa Vector{Float32} && isempty(r.grad[1]) && r.grad[2] == 2 .* y
    # Through a loop of no steps, whose results the interpreter collects.
    v = nothing32(2, 0, 7)
    r = T.withgradient(of_no_slices, v)
    @test r.val == of_no_slices(v) && only(r.grad) isa Array{Float32, 3} && size(only(r.grad)) == size(v)
end

@testset "an extreme of none is Base's" begin
    # Refused without `init`, along an axis of none as over all; where it is
    # found, only where there are slices of none, so that along an axis of
    # none of a 0×0 array `extrema` is refused and `findmax` is not (in
    # OF_NONE). An axis of some of an array of none is reduced to none.
    refused = [
        (x -> maximum(x; dims = 1), nothing32(0, 3)),
        (x -> minimum(x), nothing32(0)),
        (x -> minimum(abs, x), nothing32(0)),
        (x -> extrema(x; dims = 1), nothing32(0, 0)),
        (x -> findmax(x; dims = 1), nothing32(0, 3)),
        (x -> findmin(abs, x; dims = 2), nothing32(3, 0)),
        (x -> findmax(x; dims = (1, 2)), nothing32(0, 0)),
        (x -> argmin(x; dims = 2), nothing32(2, 0, 3)),
        (x -> findmax(abs, x; dims = (1, 2)), nothing32(2, 0, 3)),
        (x -> argmax(x; dims = 1), nothing32(0)),
        (x -> argmin(x), nothing32(0)),
        (x -> argmax(abs, x), nothing32(0)),
    ]
    for (f, x) in refused
        @test_throws ArgumentError f(x)
        @test_throws ArgumentError trace(f, x)
    end
    x = nothing32(0, 3)
    p = trace(x -> maximum(x; dims = 2), x)
    @test only(C.leaves(outputs(execute!(prepare(p, x))))) == maximum(x; dims = 2)
end

@testset "a shift and a norm of none are Base's, once `circshift` skips an axis of none and `norm` of none is zero" begin
    # `circshift` takes each shift modulo its axis's extent, of none a
    # division by zero, and `norm(x, -Inf)` is a smallest, refused of none.
    traced(f, x) = only(C.leaves(outputs(execute!(prepare(trace(f, x), x)))))
    @test_broken size(traced(x -> circshift(x, (1, 0)), nothing32(0, 3))) == (0, 3)
    @test_broken traced(x -> norm(x, -Inf), nothing32(0)) == 0
end
