# Evaluated in every test's module, after the packages runtests.jl loads: what
# all tests share. Programs that several tests run are in fixtures/programs.jl.
using LinearAlgebra, BFloat16s
import Tempest as T
using Tempest.Compiler: trace, differentiate, interpret, prepare, bind!, execute!, capture!, replay!, outputs
import Tempest.Compiler as C
import Tempest.Compiler.IR as IR

# Attention and dropout as a user writes them, on Tempest's primitives.
module Ops
using Tempest
include(joinpath(@__DIR__, "fixtures", "operations.jl"))
end

const CUDA_FUNCTIONAL = CUDACore.functional()

# Every plan a preparation forms is verified (see `Tempest.Compiler.verify`),
# and every result reached by a shorter way checked against the whole
# computation (`Tempest.Compiler.crosschecking`), unless the environment says
# otherwise.
get!(ENV, "TEMPEST_VERIFY", "true")
get!(ENV, "TEMPEST_CROSSCHECK", "true")

# Nothing is measured unless a test asks: the tests share the device with each
# other and, in CI, with another job, so a close call timed is decided by chance.
get!(ENV, "TEMPEST_MEASURE", "none")

# Measurements the tests take stay out of the user's tuning record.
ENV["TEMPEST_CACHE"] = mktempdir()
CUDA_FUNCTIONAL && haskey(ENV, "TEMPEST_RATES") && (mkpath(C.tuning_directory()); cp(ENV["TEMPEST_RATES"], C.rates_path(T.CUDATarget())))

# Reproducible arrays, in Float64 so that finite differences are accurate.
data(dims...; scale = 1.0) = 2.0 .* sin.(scale .* reshape(Float64.(1:prod(dims)), dims...))

# In Float32, which tiles take.
single(x) = x isa AbstractArray{<:AbstractFloat} ? Float32.(x) : x isa AbstractFloat ? Float32(x) : x

# Results agree with a reference wherever they live, a number standing for an
# array of no dimensions, and `nothing` for `nothing`.
on_host(x) = x isa AbstractArray ? (ndims(x) == 0 ? Array(x)[] : Array(x)) : x
agree(a, b; rtol = 1.0e-10) =
    all(map((x, y) -> x === nothing ? y === nothing : isapprox(on_host(x), on_host(y); rtol, atol = rtol * 1.0e-2), a, b))

# What `f` throws, in words, or "" when it throws nothing.
message(f) = try f(); "" catch err; sprint(showerror, err) end

# The plan that recomputes every fold that can be: what the cover proposes.
recomputing(graph) = C.plan(graph; recompute = C.recomputable_folds(graph))

# The proposals the cover took.
taken(ex) = [c.proposal for c in ex.considered if c.accepted]

# The command of a Julia process of its own for a test, given what follows
# its options: this process's options and project, without its coverage,
# under which a process compiles Tempest's own code again as it runs, where
# without it loads that code from its image, a cost at each child's start.
child_julia(arguments...) = `$(Base.julia_cmd()) --code-coverage=none --project=$(Base.active_project()) $arguments`

# Whether `case` of fixtures/at_once.jl holds, run in a process of its own
# with threads: a worker of the test runner has one, on which tasks take
# turns and no two run at once. Its output is printed where it fails.
function at_once(case)
    child = child_julia("--threads=3", joinpath(@__DIR__, "fixtures", "at_once.jl"), case)
    output = IOBuffer()
    process = run(pipeline(ignorestatus(child); stdout = output, stderr = output))
    success(process) || println(stderr, String(take!(output)))
    success(process)
end
