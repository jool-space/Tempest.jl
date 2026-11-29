# Each case checked stage by stage against eager Julia in Float64, and its
# gradient against central differences: traced and interpreted, prepared on
# the CPU, its gradient prepared with random sums riding a recurrence and
# random folds recomputed, each planned with every value given a dead twin
# (forms.jl), and on CUDA in Float32, where two runs must agree bitwise. A stage's result is an error measure (see verdict.jl), "nonfinite"
# where the reference is finite and the result is not, "unchecked: …" where
# the reference is not finite, or "error: …".
import cuBLAS, cuTile
using Tempest, CUDACore, Random, LinearAlgebra
import Tempest as T, Tempest.Compiler as C, Tempest.Compiler.IR as IR

# A case checks the cover: every preparation covers, none replays decisions
# kept by an earlier run or, as the shrinker prepares a program again, by
# this one; and nothing is kept outside this run's own directory.
include(joinpath(@__DIR__, "..", "fixtures", "stores.jl"))
run_stores!()
ENV["TEMPEST_REPLAY"] = "false"

isdefined(@__MODULE__, :Gen) || include(joinpath(@__DIR__, "gen.jl"))
isdefined(@__MODULE__, :verdict) || include(joinpath(@__DIR__, "verdict.jl"))
isdefined(@__MODULE__, :Labelled) || include(joinpath(@__DIR__, "..", "fixtures", "devices.jl"))
isdefined(@__MODULE__, :Agreement) || include(joinpath(@__DIR__, "..", "fixtures", "agreement.jl"))
isdefined(@__MODULE__, :twinned_error) || include(joinpath(@__DIR__, "forms.jl"))

const CUDA_OK = CUDACore.functional()

host(x) = x isa CuArray ? Array(x) : x
num(x) = x isa AbstractArray ? (ndims(x) == 0 ? host(x)[] : host(x)) : x

# A result computed in element type `E` against the reference, its
# discrepancy (`Agreement.discrepancy`): its error in units of what eager
# Julia loses in Float32 (`lost`), scaled to `E`'s rounding. Where eager
# Float32 gives nothing to compare, as where it overflows, the unit is one
# rounding of the reference's largest magnitude. A result compared with
# another stage's that must be the same (`E = nothing`) is judged by its
# error alone.
function relerr(a, b, lost = b; E = Float64)
    a === nothing && b === nothing && return 0.0
    (a === nothing || b === nothing) && return Inf
    a, b = num(a), num(b)
    size(a) == size(b) || return Inf
    all(isfinite, b) || return "unchecked: reference not finite"
    all(isfinite, a) || return "nonfinite"
    E === nothing && return maximum(abs, a .- b; init = 0.0)
    lost = lost === nothing ? b : num(lost)
    size(lost) == size(b) && all(isfinite, lost) || (lost = b)
    Agreement.discrepancy(Agreement.held(a), Agreement.held(b), Agreement.held(lost); unit = eps(E), lost_unit = eps(Float32))
end

function leaves_err(a, b, lost = b; E = Float64)
    length(a) == length(b) || return Inf
    lost isa AbstractVector && length(lost) == length(b) || (lost = b)
    errors = map((x, y, l) -> relerr(x, y, l; E), a, b, lost)
    any(==("nonfinite"), errors) && return "nonfinite"
    measured = filter(e -> e isa Real, errors)
    isempty(measured) ? 0.0 : maximum(measured)
end

function instantiate(case, E)
    m = Module(:FuzzCase)
    Core.eval(m, Meta.parse("begin\n" * Gen.PRELUDE * "end"))
    for g in case.globals
        Core.eval(m, Meta.parse(g.name * " = " * string(E) * ".(" * Gen.construction(g, case.seed, case.extents) * ")"))
    end
    Core.eval(m, Meta.parse(Gen.source(case, E)))
    Core.eval(m, :f)
end

oneline(e) = first(split(sprint(showerror, e), '\n'))

# The stage after which `check` returns, as the shrinker asks; none by default.
const UPTO = Ref(:none)
struct Reached <: Exception end

# Runs a stage: its error, else what it returns.
function stage!(out, name, f)
    t = time()
    out[name] = try
        Base.invokelatest(f)
    catch e
        e isa InterruptException && rethrow()
        "error: " * first(oneline(e), 300)
    end
    out[Symbol(name, :_s)] = round(time() - t; digits = 2)
    name === UPTO[] && throw(Reached())
    out[name]
end

# The program `f` traces to with nothing rolled (see `ROLLING`).
unrolled(f, args...) = Base.ScopedValues.with(() -> C.trace(f, args...), C.ROLLING => false)

some(rng, xs) = xs[randperm(rng, length(xs))[1:rand(rng, 1:length(xs))]]
floats(args) = map(a -> a isa AbstractArray{<:AbstractFloat}, args)
snapshot(x) = x === nothing ? nothing : copy(num(x))

function check(case; cuda = CUDA_OK)
    out = Dict{Symbol, Any}(:seed => case.seed)
    merge!(out, case.notes)
    out[:extents] = Tuple(sort!(collect(case.extents)))
    try
        stages!(out, case, cuda)
    catch e
        e isa Reached || rethrow()
    end
    out
end

function stages!(out, case, cuda)
    args = Gen.materialize(case)
    # A case the shrinker cut short may not parse, or not run.
    f = nothing
    ref = try
        f = instantiate(case, Float64)
        Base.invokelatest(f, args...)
    catch e
        out[:generator] = first(oneline(e), 200)
        return
    end
    # Values past 1e8 are a recurrence blowing up, where differences mislead.
    if !(ref isa Real && isfinite(ref) && abs(ref) < 1.0e8)
        out[:generator] = "not a finite number below 1e8"
        return
    end
    # What eager Julia loses in Float32, which every stage's error is judged
    # by (`relerr`): its value and its gradient, where it computes them.
    f32 = instantiate(case, Float32)
    a32 = map((a, float) -> float ? Float32.(a) : a, args, floats(args))
    lost = try
        Base.invokelatest(f32, a32...)
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    lost_gradient = try
        C.leaves(Base.invokelatest(T.withgradient, f32, a32...))
    catch e
        e isa InterruptException && rethrow()
        nothing
    end
    rng = Xoshiro(case.seed + 1)
    p = nothing
    stage!(out, :trace, () -> (p = C.trace(f, args...); count(n -> n.op isa C.Loop, p.nodes)))
    p === nothing && return
    out[:nodes] = length(p.nodes)
    stage!(out, :fwd_interp, () -> relerr(C.interpret(p, args...), ref, lost))
    # A roll keeps the program's meaning: traced with nothing rolled, it
    # interprets the same.
    out[:trace] isa Integer && out[:trace] > 0 && stage!(out, :roll, () -> relerr(C.interpret(p, args...), C.interpret(unrolled(f, args...), args...), lost))
    forward = nothing
    unlabelled = nothing
    stage!(out, :fwd_cpu, function ()
        ex = C.prepare(p, args...)
        forward = ex.plan
        unlabelled = snapshot(only(C.leaves(C.outputs(C.execute!(ex)))))
        relerr(unlabelled, ref, lost)
    end)
    # The arrays on two devices by label, drawn by a generator of their own:
    # the plan places the program across them, verified, and computes what it
    # computes on one.
    labels = Xoshiro(case.seed + 3)
    labelled = map(a -> a isa AbstractArray ? Labelled(copy(a), rand(labels, 0:1)) : a, args)
    unlabelled === nothing || stage!(out, :fwd_devices, function ()
        ex = C.prepare(p, labelled...; verify = true)
        out[:fwd_crossings] = crossings(ex.plan)
        relerr(only(C.leaves(C.outputs(C.execute!(ex)))), unlabelled; E = nothing)
    end)
    if forward !== nothing
        riders = C.riding_values(forward)
        out[:riders] = length(riders)
        if !isempty(riders)
            # A generator of its own, so that the stages after draw as before.
            ride = some(Xoshiro(case.seed + 2), riders)
            stage!(out, :fwd_ride, () -> relerr(only(C.leaves(C.outputs(C.execute!(C.prepare(p, args...; ride))))), ref, lost))
        end
        stage!(out, :fwd_forms, () -> twinned_error(p, args, Xoshiro(case.seed + 4)))
    end
    g = (xs...) -> T.withgradient(f, xs...)
    eager = nothing
    # Eager `withgradient` is Tempest's own differentiation, interpreted: only
    # central differences check it.
    stage!(out, :grad_eager, () -> (eager = Base.invokelatest(g, args...); 0.0))
    if eager !== nothing
        stage!(out, :grad_fd, function ()
            vs = map((a, float) -> float ? randn(rng, size(a)...) : nothing, args, floats(args))
            ε = 1.0e-6
            step(s) = map((a, v) -> v === nothing ? a : a .+ s .* v, args, vs)
            dd = (Base.invokelatest(f, step(ε)...) - Base.invokelatest(f, step(-ε)...)) / 2ε
            gv = sum(map((gr, v) -> gr === nothing || v === nothing ? 0.0 : dot(gr, v), eager.grad, vs))
            abs(dd - gv) / max(abs(dd), abs(gv), 1.0e-3)
        end)
        q = nothing
        stage!(out, :grad_trace, () -> (q = C.trace(g, args...); count(n -> n.op isa C.Loop, q.nodes)))
        if q !== nothing
            reference = C.leaves(eager)
            stage!(out, :grad_interp, () -> leaves_err(C.leaves(C.interpret(q, args...)), reference, lost_gradient))
            out[:grad_trace] isa Integer && out[:grad_trace] > 0 && stage!(out, :grad_roll,
                () -> leaves_err(C.leaves(C.interpret(q, args...)), C.leaves(C.interpret(unrolled(g, args...), args...)), lost_gradient))
            planned = nothing
            unlabelled = nothing
            stage!(out, :grad_cpu, function ()
                ex = C.prepare(q, args...)
                planned = ex.plan
                unlabelled = map(snapshot, C.leaves(C.outputs(C.execute!(ex))))
                leaves_err(unlabelled, reference, lost_gradient)
            end)
            unlabelled === nothing || stage!(out, :grad_devices, function ()
                ex = C.prepare(q, labelled...; verify = true)
                out[:grad_crossings] = crossings(ex.plan)
                # Each gradient is returned on its argument's device.
                gradients_off(ex.plan, q) == 0 || return "error: a gradient is returned on another device than its argument's"
                leaves_err(C.leaves(C.outputs(C.execute!(ex))), unlabelled; E = nothing)
            end)
            if planned !== nothing
                sums = C.riding_values(planned)
                out[:sums] = length(sums)
                if !isempty(sums)
                    ride = some(rng, sums)
                    stage!(out, :grad_ride, () -> leaves_err(C.leaves(C.outputs(C.execute!(C.prepare(q, args...; ride)))), reference, lost_gradient))
                end
                folds = collect(C.recomputable_folds(planned.graph))
                out[:folds] = length(folds)
                if !isempty(folds)
                    recompute = some(rng, folds)
                    stage!(out, :grad_recompute, () -> leaves_err(C.leaves(C.outputs(C.execute!(C.prepare(q, args...; recompute)))), reference, lost_gradient))
                end
                stage!(out, :grad_forms, () -> twinned_error(q, args, Xoshiro(case.seed + 5)))
            end
        end
    end
    cuda || return
    dev = map(a -> a isa AbstractArray ? CuArray(a) : a, a32)
    p32 = nothing
    stage!(out, :cuda_trace, () -> (p32 = C.trace(f32, a32...); 0.0))
    p32 === nothing && return
    stage!(out, :cuda_fwd, () -> relerr(only(C.leaves(C.outputs(C.execute!(C.prepare(p32, dev...; measure = :none))))), ref, lost; E = Float32))
    eager === nothing && return
    g32 = (xs...) -> T.withgradient(f32, xs...)
    q32 = nothing
    stage!(out, :cuda_grad_trace, () -> (q32 = C.trace(g32, a32...); 0.0))
    q32 === nothing && return
    reference = C.leaves(eager)
    measure = rand(rng) < 0.25 ? :close : :none
    out[:measure] = measure
    planned = nothing
    stage!(out, :cuda_grad, function ()
        ex = C.prepare(q32, dev...; measure)
        planned = ex.plan
        leaves_err(C.leaves(C.outputs(C.execute!(ex))), reference, lost_gradient; E = Float32)
    end)
    if planned !== nothing
        sums = C.riding_values(planned)
        if !isempty(sums)
            ride = some(rng, sums)
            stage!(out, :cuda_ride, () -> leaves_err(C.leaves(C.outputs(C.execute!(C.prepare(q32, dev...; ride, measure = :none)))), reference, lost_gradient; E = Float32))
        end
    end
    # Two runs agree bitwise on a target that keeps sums' rounding from the
    # order blocks run in, unless the plan sums by key, which accumulates
    # atomically on any target (see `CUDATarget`).
    stage!(out, :cuda_repeat, function ()
        ex = C.prepare(q32, dev...; target = T.CUDATarget(; deterministic = true), measure = :none)
        keyed = any(v -> v.definition isa C.Keyed && !(v.definition.fold isa IR.Overwrite), ex.plan.graph.values)
        out[:keyed] = keyed
        first_run = map(snapshot, C.leaves(C.outputs(C.execute!(ex))))
        second_run = map(snapshot, C.leaves(C.outputs(C.execute!(ex))))
        keyed && return "unchecked: a sum by key"
        all(map((x, y) -> x === y || isequal(x, y), first_run, second_run)) ? 0.0 : 1.0
    end)
    nothing
end

# A worker of run.jl: the cases of its seeds, each started on stderr with the
# time, so that the driver's watchdog knows which runs and since when, and
# each one's results a line on stdout.
function work(range, cuda, big)
    cuda && !CUDA_OK && error("--cuda, but CUDA is not functional")
    for seed in range
        println(stderr, "start ", seed, " ", round(Int, time()))
        flush(stderr)
        out = check(Gen.generate(seed; big = big || cuda); cuda)
        println(repr((; sort!(collect(out); by = first)...)))
        flush(stdout)
    end
end
