# One run of the session (session/README.md), in the worker process run.jl
# starts: a program called as its user calls it, `compile` with its defaults
# and two calls, its result checked against the same function untraced.
# Included into the program's module beside its `instance`; `called` returns
# the result line's fields.
using Tempest, CUDACore, Serialization, SHA
using Tempest.Compiler: leaves

device(x::AbstractArray{<:Number}) = CuArray(x)
device(x::CuArray) = x
device(x::Union{Tuple, NamedTuple}) = map(device, x)
device(x) = x

# The inputs as the reference takes them where the program has no `untraced`
# of its own: each Float32 array widened, as measure.jl's.
wide(x::AbstractArray{Float32}) = Float64.(x)
wide(x::Union{Tuple, NamedTuple}) = map(wide, x)
wide(x) = x

# What a run compares: the result, or what the case says, as the decode's
# states it writes beside the tokens it returns.
compared_of(case, result, args) = haskey(case, :compared) ? case.compared(result, args) : result

# The outputs of the function untraced on the host, its floating arrays
# widened or as given: by the program's own `untraced` where it has one,
# else its step on its arguments, widened by `wide`.
function untraced_outputs(shape, widened)
    isdefined(@__MODULE__, :untraced) && return untraced(shape, widened)
    case = instance(shape)
    compared_of(case, case.step(map(widened ? wide : identity, case.args)...), case.args)
end

# Every file at `path`, a file's or a directory's, each by its name under it.
files_at(path) = isdir(path) ? sort!([relpath(joinpath(r, f), path) => joinpath(r, f) for (r, _, fs) in walkdir(path) for f in fs]) : [basename(path) => path]

"""
    reference_key(file) -> String

What a program's untraced outputs depend on besides its seeds, as a word:
the contents of its file, of every file under each path its `reads` names
(none where it has none), the data it loads and the code it includes, and
of the code that makes and holds a reference (this file and the agreement
fixture), each by its name under that path. References kept by it are of
the program as this tree has it, whatever another tree's reads.
"""
function reference_key(file)
    context = SHA.SHA1_CTX()
    for path in [file; isdefined(@__MODULE__, :reads) ? reads() : String[]; REFERENCE_CODE], (name, at) in files_at(path)
        SHA.update!(context, codeunits(name))
        open(io -> while !eof(io)
            SHA.update!(context, read(io, 2^24))
        end, at)
    end
    first(bytes2hex(SHA.digest!(context)), 16)
end

# The code a reference is made and held by.
const REFERENCE_CODE = [@__FILE__, joinpath(@__DIR__, "..", "..", "fixtures", "agreement.jl")]

isdefined(@__MODULE__, :Agreement) || include(joinpath(@__DIR__, "..", "..", "fixtures", "agreement.jl"))

"""
    reference!(path, exact, lost)

The untraced outputs kept at `path` for every run to compare with: `exact`
in a wider element type, `lost` in the program's own (`Agreement.reference`).
"""
reference!(path, exact, lost) = serialize(path, Agreement.reference(collect(Any, leaves(exact)), collect(Any, leaves(lost))))

"""
The largest discrepancy of an output against the reference
(`Agreement.discrepancy`) in the arithmetic of the case's precision, and which.
"""
function agreement(outputs, reference, precision)
    errors = Agreement.discrepancies(collect(Any, leaves(outputs)), reference; unit = Agreement.precision_unit(precision))
    isempty(errors) && return (0.0, 0)
    worst = argmax(errors)
    (errors[worst], worst)
end

# A phase's seconds, as `name=seconds` joined, in the order each first ended.
phase_text(phases) = join(("$(first(p))=$(round(first(last(p)); digits = 2))" for p in phases), ";")

plan_word(ex) = first(string(hash((sprint(Tempest.Compiler.explain, ex.plan), map(string, ex.kernels))); base = 16, pad = 16), 8)

"""
    called(case; reference, started, using_s, instance_s) -> result

`compile(case.step, args...)` with its defaults but the case's target, its
arguments on the device, then two calls, each waited for, and the second's
outputs checked against the reference kept at `reference`, unless that is
`nothing`. `seconds` runs from `started`, the moment the process was
started, to the check's end; `window` is the bytes of the trace written from
the moment `compile` was called to the second call's end, what Julia
compiled to prepare the program and call it (`traced`, of compiled.jl, which
run.jl's worker loads).
"""
function called(case; reference, started, using_s, instance_s)
    C = Tempest.Compiler
    expected = reference === nothing ? nothing : deserialize(reference)
    args = map(device, case.args)
    Base.cumulative_compile_timing(true)
    compiling, kernels, decided = first(Base.cumulative_compile_time_ns()), C.cache_counts(), C.reached_counts()
    from = Main.traced()
    t = time()
    c, _, phases = C.tallied(() -> compile(case.step, args...; target = case.target))
    compile_s = time() - t
    t = time()
    c(args...)
    CUDACore.synchronize()
    result = c(args...)
    CUDACore.synchronize()
    calls_s = time() - t
    to = Main.traced()
    julia_s = 1.0e-9 * (first(Base.cumulative_compile_time_ns()) - compiling)
    t = time()
    agrees, worst = expected === nothing ? (missing, 0) : agreement(compared_of(case, result, args), expected, case.precision)
    check_s = time() - t
    seconds = time() - started
    Base.cumulative_compile_timing(false)
    ex = c.executable
    built, loaded = C.cache_counts().compiled - kernels.compiled, C.cache_counts().loaded - kernels.loaded
    replayed, covered = C.reached_counts().replayed - decided.replayed, C.reached_counts().covered - decided.covered
    note = join(filter(!isempty, [get(case, :note, ""), "output $worst worst", "using $(round(using_s; digits = 1)) s",
        "instance $(round(instance_s; digits = 1)) s", "check $(round(check_s; digits = 1)) s"]), "; ")
    (; seconds, checkpoint_s = get(case, :checkpoint_s, 0.0), compile_s, calls_s, first_s = compile_s + calls_s, julia_s,
        kernels = length(ex.kernels), built, loaded, stored_bytes = C.structure(ex.plan).bytes, replayed, covered, plan = plan_word(ex),
        agreement = agrees, precision = case.precision, phases = phase_text(phases), note, window = "$from:$to")
end
