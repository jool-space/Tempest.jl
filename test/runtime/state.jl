# What a program's code may hold of the host (src/Compiler/runtime/state.jl):
# every host value is immutable all the way down. A program whose code holds
# mutable state is refused as it is prepared, on every target, by what the
# value is and whichever way the code reaches it; code that holds none, or
# names mutable state only in a branch inference removes, is prepared.

mutable struct Setting
    slope::Float32
end
struct Wrapper
    setting::Setting
end
mutable struct MutableScale
    slope::Float32
end
(s::MutableScale)(x::Float32) = s.slope * x
(w::Wrapper)(x::Float32) = w.setting.slope * x

const SETTING = Setting(2.0f0)
by_constant(x::Float32) = SETTING.slope * x
const SLOPE_REF = Ref(2.0f0)
by_ref(x::Float32) = SLOPE_REF[] * x
const WRAPPED = Wrapper(Setting(2.0f0))
by_wrapper(x::Float32) = WRAPPED.setting.slope * x
const WEIGHTS = Float32[2]
by_array(x::Float32) = @inbounds WEIGHTS[1] * x
variable_slope::Float32 = 2.0f0
by_variable(x::Float32) = variable_slope * x
@noinline scaled_by_setting(x) = SETTING.slope * x
by_callee(x::Float32) = 2.0f0 * scaled_by_setting(x)
const captured = let setting = Setting(2.0f0)
    (x::Float32) -> setting.slope * x
end

# Named only where a constant mode says no step goes.
const MODE = :fixed
by_mode(x::Float32) = MODE === :fixed ? 2.0f0 * x : SETTING.slope * x

# An accessor declared foldable is evaluated as inference folds it, as Julia's
# own compiled code evaluates it: the code holds the number it returned.
const TABLE = Dict(:slope => 2.0f0)
Base.@assume_effects :foldable table_slope() = TABLE[:slope]
by_foldable(x::Float32) = table_slope() * x

refused_by(f, x; target = T.CPUTarget()) = try
    prepare(trace(f, x), target isa T.CUDATarget ? CuArray(x) : x; target)
    nothing
catch err
    err isa C.MutableState || rethrow()
    err
end

mapped(g) = x -> sum(g.(x) .* x; dims = 1)

@testset "a program whose code holds mutable state is refused, whichever way the code reaches it" begin
    x = single(data(64, 16)) ./ 4
    for (g, held) in [(by_constant, Setting), (by_ref, Base.RefValue{Float32}), (by_wrapper, Setting), (by_array, Vector{Float32}),
            (by_callee, Setting), (captured, Setting), (MutableScale(2.0f0), MutableScale), (Wrapper(Setting(2.0f0)), Setting)]
        err = refused_by(mapped(g), x)
        @test err isa C.MutableState && err.code === g && typeof(err.state) === held
    end
    variable = refused_by(mapped(by_variable), x)
    @test variable isa C.MutableState && variable.state == GlobalRef(@__MODULE__, :variable_slope)
    # The callee holding it is named.
    @test refused_by(mapped(by_callee), x).through === only(methods(scaled_by_setting))
end

@testset "a fold whose functions hold mutable state is refused, naming the function" begin
    x = single(data(64, 16))
    lifting = C.GenericFold(init = T -> (zero(T),), lift = x -> (SETTING.slope * x,), combine = (a, b) -> (a[1] + b[1],))
    observing = C.GenericFold(init = T -> (zero(T),), combine = (a, b) -> (a[1] + b[1],), observe = s -> SETTING.slope * s[1])
    for (fold, part) in [(lifting, :lift), (observing, :observe)]
        err = refused_by(x -> reduce(fold, x; dims = 1), x)
        @test err isa C.MutableState && err.code === fold && err.part === part
    end
end

@testset "a refusal names the function, the state and the remedy" begin
    words = message(() -> prepare(trace(mapped(by_constant), single(data(8))), single(data(8)); target = T.CPUTarget()))
    @test occursin("by_constant applied to Float32", words) && occursin("SETTING", words) && occursin("which is mutable", words) &&
        occursin("Pass it to the program as an argument, or make it immutable", words)
end

@testset "code naming mutable state only where it never goes, or holding a folded number, is prepared" begin
    x = single(data(64, 16)) ./ 4
    for g in (by_mode, by_foldable)
        p = trace(mapped(g), x)
        @test only(C.leaves(outputs(execute!(prepare(p, x; target = T.CPUTarget()))))) ≈ only(C.leaves(interpret(p, x)))
    end
end

if CUDA_FUNCTIONAL
    @testset "the device refuses as the CPU does, before it builds anything" begin
        x = single(data(64, 16)) ./ 4
        before = C.cache_counts()
        err = refused_by(mapped(by_constant), x; target = T.CUDATarget())
        @test err isa C.MutableState && C.cache_counts() == before
        # An array a constant holds, which the floor refused in its own words
        # once the generator had failed.
        @test refused_by(mapped(by_array), x; target = T.CUDATarget()) isa C.MutableState
    end
end
