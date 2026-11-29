# What a stage's result says, without loading Tempest: summarize.jl reads
# results with it, and the shrinker asks it whether a failure persists.

# The stages that measure an error, in the order they run, and the element
# type each runs in. The reference is eager Julia in Float64, never eager
# half precision: Tempest sums half-precision values in Float32, closer to
# Float64 than eager's sums are.
const MEASURED = [
    :fwd_interp => Float64, :roll => Float64, :fwd_cpu => Float64, :fwd_devices => Float64, :fwd_ride => Float64, :fwd_forms => Float64, :grad_fd => Float64,
    :grad_interp => Float64, :grad_roll => Float64, :grad_cpu => Float64, :grad_devices => Float64, :grad_ride => Float64, :grad_recompute => Float64,
    :grad_forms => Float64, :cuda_fwd => Float32, :cuda_grad => Float32, :cuda_ride => Float32,
    :cuda_repeat => Float32,
]

isdefined(@__MODULE__, :Agreement) || include(joinpath(@__DIR__, "..", "fixtures", "agreement.jl"))

# A stage agrees within a multiple of what eager Julia loses in its element
# type (see check.jl's `relerr`): on the device a small one
# (`Agreement.AGREES`); on the CPU in Float64 1024, since the CPU executor
# sums term by term in order where eager Julia sums in pairs, and reached
# 129 over 233 cases (seeds 1:100; 101:220, 1:12 and 20453 at the largest
# extents, 19 Nov 2026) where the device reached 2.3 over 13. Finite
# differences are the derivative to about the square root of Float64's
# precision, relative to its size; two runs on a device agree bitwise, and so
# does a program placed on two devices with the program on one.
const TOLERANCE = Dict(Float64 => 1024.0, Float32 => Agreement.AGREES, :grad_fd => 1.0e-4, :cuda_repeat => 0.0, :fwd_devices => 0.0,
    :grad_devices => 0.0)

tolerance(stage) = get(TOLERANCE, stage, TOLERANCE[Dict(MEASURED)[stage]])

# The stages in the order they run, those that trace among them.
const STAGES = [:trace, :fwd_interp, :roll, :fwd_cpu, :fwd_devices, :fwd_ride, :fwd_forms, :grad_eager, :grad_fd, :grad_trace, :grad_interp,
    :grad_roll, :grad_cpu, :grad_devices, :grad_ride, :grad_recompute, :grad_forms, :cuda_trace, :cuda_fwd, :cuda_grad_trace, :cuda_grad, :cuda_ride, :cuda_repeat]

# Messages differ in numbers from case to case; the same fault's do not
# otherwise.
normalized(message) = replace(message, r"%\d+" => "%N", r"\d+" => "N")

"""
    verdict(stage, value) -> nothing or String

How stage `stage` failed with `value`, or `nothing` where it passed: `"error:
…"` for a stage that threw, `"nonfinite"` for a result not finite where the
reference is, `"mismatch"` for one past the stage's tolerance.
"""
function verdict(stage, value)
    value isa String && startswith(value, "error: ") && return "error: " * first(normalized(value[8:end]), 120)
    value == "nonfinite" && return "nonfinite"
    any(p -> first(p) === stage, MEASURED) && value isa Real && !(value <= tolerance(stage)) && return "mismatch"
    nothing
end

"The failed stages of a case's results, each with its verdict."
function failures(out)
    found = Dict{Symbol, String}()
    for stage in STAGES
        haskey(out, stage) || continue
        v = verdict(stage, out[stage])
        v === nothing || (found[stage] = v)
    end
    found
end
