# Generator of linear write programs for differential testing of masked writes,
# kernel-cycle prevention, in-place guard safety, and derivative preservation
# (stopgrad / @scalar_rule). Shared by test/plan/write_differential.jl (CPU)
# and test/cuda/write_differential.jl (CUDA).

using Random

# A function whose forward value is `ifelse(x < -1000, zero(x), x)` (looks like
# a masked read-back to a value-only recognizer) while its stated derivative is
# `2`, different from its value's derivative.
stated_double(x) = ifelse(x < oftype(x, -1000), zero(x), x)
ChainRulesCore.@scalar_rule stated_double(x) oftype(x, 2)

# Minimal exact forward-mode dual number for verifying derivatives of programs
# that include `stopgrad`, `stated_double`, or `NNlib.relu` (independent of
# Tempest's tracer and differentiator).
struct LinearDual <: Real
    v::Float64
    d::Float64
end
LinearDual(x::Real) = LinearDual(Float64(x), 0.0)
Base.:+(a::LinearDual, b::LinearDual) = LinearDual(a.v + b.v, a.d + b.d)
Base.:+(a::LinearDual, b::Real) = LinearDual(a.v + Float64(b), a.d)
Base.:+(a::Real, b::LinearDual) = b + a
Base.:-(a::LinearDual, b::LinearDual) = LinearDual(a.v - b.v, a.d - b.d)
Base.:*(a::LinearDual, b::LinearDual) = LinearDual(a.v * b.v, a.v * b.d + a.d * b.v)
Base.:*(a::LinearDual, b::Real) = LinearDual(a.v * Float64(b), a.d * Float64(b))
Base.:*(a::Real, b::LinearDual) = b * a
Base.:<(a::LinearDual, b::LinearDual) = a.v < b.v
Base.:>(a::LinearDual, b::LinearDual) = a.v > b.v
Base.:<(a::LinearDual, b::Real) = a.v < Float64(b)
Base.:>(a::LinearDual, b::Real) = a.v > Float64(b)
Base.zero(::Type{LinearDual}) = LinearDual(0.0, 0.0)
Base.zero(::LinearDual) = LinearDual(0.0, 0.0)
Base.oftype(::LinearDual, x::Real) = LinearDual(Float64(x), 0.0)
Base.convert(::Type{LinearDual}, x::Real) = x isa LinearDual ? x : LinearDual(Float64(x), 0.0)
Base.promote_rule(::Type{LinearDual}, ::Type{<:Real}) = LinearDual
Tempest.stopgrad(x::LinearDual) = LinearDual(x.v, 0.0)
Tempest.stopgrad(x::AbstractArray{LinearDual}) = map(Tempest.stopgrad, x)
stated_double(x::LinearDual) = x.v < -1000.0 ? LinearDual(0.0, 0.0) : LinearDual(x.v, 2.0 * x.d)
NNlib.relu(x::LinearDual) = x.v > 0.0 ? x : LinearDual(0.0, 0.0)

# Specification of one write step in a generated program:
# - `arr`: target array index (1..n_arr)
# - `idx_slot`: which of the 3 unique index vectors (1..3)
# - `kind`: :plain, :masked, :swapped
# - `val_src`: :input (uses `val_slot` in 1..3), :gather_other (gathers from `val_arr` at `idx_slot`), :self_relu, :self_stated
# - `guard_src`: :flag (uses `guard_slot` in 1..3) or :gather_other (gathers from `guard_arr` at `guard_idx` .> threshold)
# - `wrap`: :none, :stop_whole, :stop_readback, :stop_new
struct WriteStep
    arr::Int
    idx_slot::Int
    kind::Symbol
    val_src::Symbol
    val_slot::Int
    val_scale::Int
    guard_src::Symbol
    guard_slot::Int
    guard_idx::Int
    wrap::Symbol
end

struct WriteProgramSpec
    name::String
    n_arr::Int
    steps::Vector{WriteStep}
    has_custom_deriv::Bool
end

function run_write_program(spec::WriteProgramSpec, arrs, vals, w, idxs, flags)
    A = map(copy, arrs)
    T = eltype(A[1])
    thresh = T(4.5)
    for st in spec.steps
        idx = idxs[st.idx_slot]
        dst = A[st.arr]
        if st.val_src === :self_relu
            dst[idx] = NNlib.relu.(dst[idx])
            continue
        elseif st.val_src === :self_stated
            dst[idx] = stated_double.(dst[idx])
            continue
        end
        raw_val = if st.val_src === :input
            st.val_scale == 1 ? vals[st.val_slot] : T(st.val_scale) .* vals[st.val_slot]
        else
            other = A[st.val_slot]
            T(st.val_scale) .* other[idx]
        end
        if st.kind === :plain
            written = st.wrap === :stop_whole ? Tempest.stopgrad(raw_val) : raw_val
            dst[idx] = written
        else
            cond = if st.guard_src === :flag
                flags[st.guard_slot]
            else
                A[st.guard_slot][idxs[st.guard_idx]] .> thresh
            end
            rb = st.wrap === :stop_readback ? Tempest.stopgrad(dst[idx]) : dst[idx]
            nv = st.wrap === :stop_new ? Tempest.stopgrad(raw_val) : raw_val
            expr = st.kind === :masked ? ifelse.(cond, nv, rb) : ifelse.(cond, rb, nv)
            dst[idx] = st.wrap === :stop_whole ? Tempest.stopgrad(expr) : expr
        end
    end
    acc = sum(A[1] .* w)
    for k in 2:spec.n_arr
        acc = acc + T(k) * sum(A[k] .* w)
    end
    # Touch unused float inputs with zero weight so argument gradients are always well-defined.
    acc + T(0) * (sum(vals[1]) + sum(vals[2]) + sum(vals[3]))
end

function generate_write_programs(n_random::Int = 32; seed::Int = 2026)
    rng = MersenneTwister(seed)
    specs = WriteProgramSpec[]
    # Curated edge shapes first (guaranteed coverage of every failure mode).
    push!(specs, WriteProgramSpec("2-arr opposite masked", 2, [
        WriteStep(1, 1, :masked, :input, 1, 1, :flag, 1, 1, :none),
        WriteStep(1, 2, :masked, :input, 2, 1, :flag, 2, 1, :none),
        WriteStep(2, 2, :masked, :input, 2, 1, :flag, 2, 1, :none),
        WriteStep(2, 1, :masked, :input, 1, 1, :flag, 1, 1, :none),
    ], false))
    push!(specs, WriteProgramSpec("3-arr rotating masked", 3, [
        WriteStep(1, 1, :masked, :input, 1, 1, :flag, 1, 1, :none),
        WriteStep(1, 2, :masked, :input, 2, 1, :flag, 2, 1, :none),
        WriteStep(1, 3, :masked, :input, 3, 1, :flag, 3, 1, :none),
        WriteStep(2, 2, :masked, :input, 2, 1, :flag, 2, 1, :none),
        WriteStep(2, 3, :masked, :input, 3, 1, :flag, 3, 1, :none),
        WriteStep(2, 1, :masked, :input, 1, 1, :flag, 1, 1, :none),
        WriteStep(3, 3, :masked, :input, 3, 1, :flag, 3, 1, :none),
        WriteStep(3, 1, :masked, :input, 1, 1, :flag, 1, 1, :none),
        WriteStep(3, 2, :masked, :input, 2, 1, :flag, 2, 1, :none),
    ], false))
    push!(specs, WriteProgramSpec("2-arr guard gathers updated other", 2, [
        WriteStep(1, 1, :plain, :input, 1, 1, :flag, 1, 1, :none),
        WriteStep(2, 2, :masked, :input, 2, 1, :gather_other, 1, 2, :none),
        WriteStep(2, 1, :plain, :input, 1, 1, :flag, 1, 1, :none),
        WriteStep(1, 2, :masked, :input, 2, 1, :gather_other, 2, 2, :none),
    ], false))
    push!(specs, WriteProgramSpec("2-arr value gathers other", 2, [
        WriteStep(1, 1, :plain, :input, 1, 1, :flag, 1, 1, :none),
        WriteStep(2, 2, :masked, :gather_other, 1, 2, :flag, 2, 1, :none),
        WriteStep(2, 1, :plain, :input, 1, 1, :flag, 1, 1, :none),
        WriteStep(1, 2, :masked, :gather_other, 2, 3, :flag, 1, 1, :none),
    ], false))
    push!(specs, WriteProgramSpec("stopgrad whole / readback / new + stated + relu", 3, [
        WriteStep(1, 1, :masked, :input, 1, 1, :flag, 1, 1, :stop_whole),
        WriteStep(1, 2, :masked, :input, 2, 1, :flag, 2, 1, :stop_readback),
        WriteStep(2, 1, :masked, :input, 3, 1, :flag, 1, 1, :stop_new),
        WriteStep(2, 2, :plain, :self_relu, 1, 1, :flag, 1, 1, :none),
        WriteStep(3, 3, :plain, :self_stated, 1, 1, :flag, 1, 1, :none),
    ], true))

    for p in 1:n_random
        n_arr = rand(rng, 1:3)
        n_steps = rand(rng, 2:(2 * n_arr + 1))
        steps = WriteStep[]
        has_custom = false
        for _ in 1:n_steps
            arr = rand(rng, 1:n_arr)
            idx_slot = rand(rng, 1:3)
            kind = rand(rng, (:plain, :masked, :masked, :swapped))
            r_val = rand(rng)
            if r_val < 0.08
                val_src, val_slot, val_scale = :self_relu, 1, 1
                has_custom = true
            elseif r_val < 0.16
                val_src, val_slot, val_scale = :self_stated, 1, 1
                has_custom = true
            elseif n_arr > 1 && r_val < 0.40
                others = [a for a in 1:n_arr if a != arr]
                val_src, val_slot, val_scale = :gather_other, rand(rng, others), rand(rng, 1:3)
            else
                val_src, val_slot, val_scale = :input, rand(rng, 1:3), rand(rng, 1:2)
            end
            if n_arr > 1 && rand(rng) < 0.30
                others = [a for a in 1:n_arr if a != arr]
                guard_src, guard_slot, guard_idx = :gather_other, rand(rng, others), rand(rng, 1:3)
            else
                guard_src, guard_slot, guard_idx = :flag, rand(rng, 1:3), 1
            end
            wrap = if val_src in (:self_relu, :self_stated)
                :none
            elseif kind === :plain
                rand(rng) < 0.15 ? (:stop_whole) : :none
            else
                rand(rng, (:none, :none, :none, :none, :stop_whole, :stop_readback, :stop_new))
            end
            wrap !== :none && (has_custom = true)
            push!(steps, WriteStep(arr, idx_slot, kind, val_src, val_slot, val_scale, guard_src, guard_slot, guard_idx, wrap))
        end
        push!(specs, WriteProgramSpec("random #$p (n_arr=$n_arr, steps=$n_steps)", n_arr, steps, has_custom))
    end
    specs
end

function make_write_inputs(::Type{FT}, seed::Int = 1) where {FT}
    rng = MersenneTwister(seed)
    L, N = 8, 4
    # Small integer float entries (including 0 and negatives for relu) so step 0.25 never crosses .5 thresholds.
    A = FT.(rand(rng, -3:9, L))
    B = FT.(rand(rng, -3:9, L))
    D = FT.(rand(rng, -3:9, L))
    x = FT.(rand(rng, 1:9, N))
    y = FT.(rand(rng, 1:9, N))
    z = FT.(rand(rng, 1:9, N))
    w = FT.(1:L)
    i1 = Int32.(randperm(rng, L)[1:N])
    i2 = Int32.(randperm(rng, L)[1:N])
    i3 = Int32.(randperm(rng, L)[1:N])
    c1 = rand(rng, Bool, N)
    c2 = rand(rng, Bool, N)
    c3 = rand(rng, Bool, N)
    ((A, B, D), (x, y, z), w, (i1, i2, i3), (c1, c2, c3))
end

# Exact reference gradient: coordinate differences with step 0.25 for plain
# linear programs, and exact LinearDual forward-mode for programs with
# stopgrad / @scalar_rule / relu.
function reference_gradient(spec::WriteProgramSpec, arrs, vals, w, idxs, flags)
    floats = (arrs[1:spec.n_arr]..., vals...)
    dual_g = map(eachindex(floats)) do k
        map(eachindex(floats[k])) do j
            dfloats = map(enumerate(floats)) do (m, a)
                [LinearDual(Float64(a[i]), m == k && i == j ? 1.0 : 0.0) for i in eachindex(a)]
            end
            darrs = dfloats[1:spec.n_arr]
            dvals = dfloats[(spec.n_arr + 1):end]
            run_write_program(spec, darrs, dvals, Float64.(w), idxs, flags).d
        end
    end
    if !spec.has_custom_deriv
        step = 0.25
        diff_g = map(eachindex(floats)) do k
            map(eachindex(floats[k])) do j
                up = map(a -> Float64.(copy(a)), floats); up[k][j] += step
                dn = map(a -> Float64.(copy(a)), floats); dn[k][j] -= step
                u = run_write_program(spec, up[1:spec.n_arr], up[(spec.n_arr + 1):end], Float64.(w), idxs, flags)
                d = run_write_program(spec, dn[1:spec.n_arr], dn[(spec.n_arr + 1):end], Float64.(w), idxs, flags)
                (u - d) / (2 * step)
            end
        end
        @assert dual_g == diff_g "LinearDual reference disagreed with coordinate differences on $(spec.name)"
    end
    dual_g
end
