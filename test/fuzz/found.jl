# Faults the randomized checker (run.jl) found that nothing has closed yet,
# each a seed's case shrunk (repro.jl SEED --shrink) and then by hand, under a
# testset naming what closes it. runtests.jl skips this directory; run it
# alone, under the GPU lock where there is a GPU:
#
#     julia --project=test test/fuzz/found.jl
#
# A fault closed becomes a test of its own beside the code it exercises, and
# leaves this file.
import cuBLAS, cuTile
using Tempest, CUDACore, Test, Random, LinearAlgebra
import Tempest as T, Tempest.Compiler as C

# Each fault's case covers, in a directory of the run's own.
include(joinpath(@__DIR__, "..", "fixtures", "stores.jl"))
run_stores!()
ENV["TEMPEST_REPLAY"] = "false"

# The one number a case returns, as its plan computes it on the CPU.
prepared(f, args...) = only(C.leaves(C.outputs(C.execute!(C.prepare(C.trace(f, args...), args...)))))
runs(f, args...) = try
    prepared(f, args...)
    true
catch
    false
end

σ(x) = 1 / (1 + exp(-x))

# Seed 106 (loop), as shrunk; seed 234 shrinks to the like, its scan of one
# state read by the other's update.
function scanning_step(a1)
    s1 = a1
    acc = []
    for t in 3:-1:1
        z1 = σ.(s1)
        z2 = cumsum(z1; dims = 1) .* 0.3
        s1 = tanh.(z2)
        push!(acc, s1)
    end
    sum(acc[end])
end

# Seed 6452 (loop), as shrunk; seed 6466 shrinks to the like, reversed.
function two_shapes(a1)
    s1 = a1
    r = sum(s1) * 0.1
    for t in 1:3
        z1 = s1 .* s1
        z4 = z1 .* r
        s1 = 0.5 .* s1 .+ 0.5 .* tanh.(z4)
        r = 0.5 * r + 0.01 * sum(abs2, z4)
    end
    r
end

# Seed 7093 (loop), as shrunk.
function softmax_gates(xs, a1, a2, U)
    s1 = a1
    s2 = a2
    for t in 1:2
        x = xs[:, :, t]
        z1 = exp.((U * x) .- maximum((U * x); dims = 1))
        z2 = exp.(z1 .- maximum(z1; dims = 1))
        z3 = exp.(z2 .- maximum(z2; dims = 1))
        s1, s2 = 0.5 .* s1 .+ 0.5 .* tanh.(z2), σ.(z3) .* s2 .+ (1 .- σ.(z3)) .* tanh.(z3)
    end
    sum(s2) * 0.3
end

# Seed 1000074 (loop), as shrunk from its draw before the loops' indexed
# state joined it.
function two_gates(xs, a1, a3, W1, U, b1)
    s1 = a1
    s3 = a3
    for t in 3:-1:1
        x = xs[:, :, t]
        z1 = (U * x) .- sum((U * x); dims = 1) ./ 1
        z3 = W1 * (U * x) .+ b1
        s1 = σ.(z3) .* s1 .+ (1 .- σ.(z3)) .* tanh.(z1)
        z4 = z3 ./ (1 .+ abs.(z1))
        s3 = σ.(z4) .* s3 .+ (1 .- σ.(z4)) .* tanh.(z4)
    end
    sum(abs2, s1)
end

# Seed 1000286 (loop), as shrunk.
function two_riders(a1, a2)
    s1 = a1
    s2 = a2
    s3 = s1
    for t in 1:2:5
        z1 = s2 ./ (1 .+ abs.(s2))
        z2 = z1 .* (sum(s1) * 0.1)
        z3 = z2 .* (sum(z2) * 0.1)
        z4 = z3 ./ (1 .+ abs.(s2))
        s1, s2, s3 = tanh.(z4), tanh.(z4), 0.5 .* s3 .+ 0.5 .* tanh.(z4)
    end
    sum(s2) * 0.3 + sum(s3) * 0.3
end

# Seed 1000179 (loop), as shrunk: `s1` reaches no result but its gradient.
function unread_state(xs, x0s, a1, W3, U)
    s1 = a1
    s3 = tanh.(s1)
    for t in 1:4
        x = (t == first(1:4) ? x0s[:, :, t] : xs[:, :, t])
        z4 = W3 * (U * x)
        s3 = tanh.(z4)
        s1 = 0.5 .* s1 .+ 0.5 .* tanh.(z4)
    end
    sum(s3) * 0.3
end

gradient(f) = (xs...) -> T.withgradient(f, xs...)

# A leaf as eager Julia holds it: a number where a plan returns an array of
# no axes.
held(x) = x isa AbstractArray && ndims(x) == 0 ? x[] : x

# Whether `g` prepared on the CPU, its plan verified, with each set of `k`
# of the values that may ride its recurrences riding together, computes what
# `g` computes eagerly.
function rides_by(k, g, args...)
    q = C.trace(g, args...)
    expected = C.leaves(g(args...))
    riders = C.riding_values(C.prepare(q, args...).plan)
    sets = k == 1 ? [[r] for r in riders] : [[a, b] for (i, a) in enumerate(riders) for b in riders[(i + 1):end]]
    all(sets) do ride
        try
            got = C.leaves(C.outputs(C.execute!(C.prepare(q, args...; ride, verify = true))))
            all(map((a, b) -> a === b === nothing || held(a) ≈ b, got, expected))
        catch
            false
        end
    end
end

@testset "found by the randomized checker" begin
    # Seeds 106 and 234 (loop), on the CPU: refused by name, "a recurrence
    # whose step scans, scatters or writes is not supported yet", a scan in
    # the cycle of states as TRIALS counts it. A recurrence's group is a term
    # for each member, which the CPU's `run_recurrence!`, the floor's
    # estimate and `verify` start from, and a scan has no term of an
    # element; `step_graph` copies only maps and folds. What closes it: a
    # recurrence group that runs only a step at a time, its scan a member
    # without a term; `recurrence_places` placing a scan, every axis its
    # own; `step_graph` copying the scan with the steps' axis dropped; and
    # the cover offering it no claim and no floor, the CPU running its
    # step's plan as the stepped run does.
    @testset "a recurrence whose step scans a state prepares" begin
        a = 0.5 .* randn(Xoshiro(106010101), 1, 1)
        @test_broken runs(scanning_step, a) && prepared(scanning_step, a) ≈ scanning_step(a)
    end
    # Seeds 6452 and 6466 (loop), on the CPU: refused by name, "a recurrence
    # whose states differ in shape or direction is not supported yet", a
    # vector state beside a number, as TRIALS counts it. A recurrence's
    # group is over the first state's domain, each state placed at its
    # identity there (`recurrence_places`), and the CPU's
    # `run_recurrence!`, the floor, the claims, `verify` and the stepped
    # run's copies after the steps size a step by the first state's
    # storage. `step_graph` already slices each state by its own shape.
    # What closes it: `recurrence_places` placing a state of fewer axes
    # along those it shares with the first, the steps' among them, as a
    # fold's result is placed, written by one item of the rest; and every
    # reader of the group sizing each state's step by its own storage.
    @testset "a recurrence whose states differ in shape prepares" begin
        a = 0.5 .* randn(Xoshiro(6452029139), 2)
        @test_broken runs(two_shapes, a) && prepared(two_shapes, a) ≈ two_shapes(a)
    end
    # Seed 7093 (loop), on the CPU, every plan verified: the gradient
    # prepared with some of its sums riding its recurrences' steps (check.jl's
    # stage grad_ride, its subset drawn from the seed) is an invalid plan,
    # "invariant 3: %116 Float64(3,), which %174 Float64(3, 2) reads at each
    # step of kernel 8 (recurrence over (3, 3, 3, 3, 3, 2)), is owned by
    # kernel 8", on main at cf7554e as on riders-landing at bd6f691, as
    # drawn; there the gradient planned without rides or recomputing its
    # folds, and the forward with rides, are right. What is known: the value the rider reads at each
    # step is a member of the recurrence's own kernel, which `verify` holds to
    # be no value a rider reads between it and the cycle, the steps computing
    # those with it. Whether the plan or the invariant is wrong is not known:
    # a value two riders read between them and the cycle, one taken as a
    # member, would read so; the ride the checker drew is not known either,
    # so each sum riding alone and all together are tried.
    @testset "a gradient with sums riding its recurrence's steps verifies" begin
        args = (1.0 .* randn(Xoshiro(7093031841), 2, 1, 2), 0.5 .* randn(Xoshiro(7093031062), 3, 1),
            0.5 .* randn(Xoshiro(7093031063), 3, 1), 0.2886751345948129 .* randn(Xoshiro(7093021581), 3, 2))
        q = C.trace((xs...) -> T.withgradient(softmax_gates, xs...), args...)
        sums = C.riding_values(C.prepare(q, args...).plan)
        verifies(ride) = try
            C.prepare(q, args...; ride, verify = true)
            true
        catch
            false
        end
        @test !isempty(sums)
        @test_broken all(r -> verifies([r]), sums) && verifies(sums)
    end
    # Seed 1000074 (loop), on the CPU: the gradient prepared with one value
    # riding, a sum of the backward over the steps that reads both
    # recurrences' carried cotangents, is refused, "kernels depend on each
    # other in a cycle"; each of the other three values rides, and the
    # gradient prepared whole computes what eager does (at cf7554e). What
    # closes it is not known yet; a guess, not isolated: a value that reads
    # two recurrences' states can ride neither, the other's steps not yet
    # run, and `riding_values` offers it as if it could.
    @testset "every value that may ride a recurrence rides it" begin
        args = (randn(Xoshiro(1000077010784), 1, 1, 3), 0.5 .* randn(Xoshiro(1000077010005), 1, 1), 0.5 .* randn(Xoshiro(1000077010007), 1, 1),
            0.35 .* randn(Xoshiro(1000077009695), 1, 1), 0.29 .* randn(Xoshiro(1000077000524), 1, 1), 0.2 .* randn(Xoshiro(1000077010036), 1))
        @test_broken rides_by(1, gradient(two_gates), args...)
    end
    # Seed 1000286 (loop) forward, and 1000256 and 1000179 the gradient, on
    # the CPU (as 7093 of the first vocabulary): two values that may ride,
    # one of which reads the other between itself and the cycle, prepared
    # riding together, form a plan the verifier refuses, "invariant 3: %23,
    # which %25 reads at each step of kernel 3 (recurrence), is owned by
    # kernel 3", where each rides alone; unverified the plan computes what
    # eager does. `riding` asks that what a rider reads between it and the
    # cycle is read by nothing else, and a value riding too is a member the
    # steps store. What closes it is not known yet: either the verifier lets
    # a rider read another rider of its group as a member, or a ride makes
    # the values another rider reads between ride with it, offered as one.
    @testset "two values that ride a recurrence ride it together" begin
        a1, a2 = 0.5 .* randn(Xoshiro(1000289010641), 1, 1), 0.5 .* randn(Xoshiro(1000289010642), 1, 1)
        @test rides_by(1, two_riders, a1, a2)
        @test_broken rides_by(2, two_riders, a1, a2)
    end
    # Seed 1000179 (loop), on the CPU: the gradient prepared with one value
    # riding alone, its plan verified, is refused, "invariant 1: a result
    # reads %39, which nothing stores"; unverified it throws from inside the
    # run, `reshape(::Nothing, …)`. A guess, not isolated: %39, between the
    # rider and the cycle, is also a result (the gradient of `a1`, carried
    # through `s1`, which reaches nothing else), and `riding` counts only the
    # graph's readers of a value, not the results that read it, so it offers
    # a ride that leaves a result unstored. What closes it: `riding` refusing
    # a value whose `between` holds a result, as it refuses one another
    # value reads.
    @testset "a value rides a recurrence leaving every result stored" begin
        args = (randn(Xoshiro(1000182011099), 1, 2, 4), randn(Xoshiro(1000182325997), 1, 2, 4), 0.5 .* randn(Xoshiro(1000182010320), 2, 2),
            0.2886751345948129 .* randn(Xoshiro(1000182010012), 2, 2), 0.5 .* randn(Xoshiro(1000182000839), 2, 1))
        @test_broken rides_by(1, gradient(unread_state), args...)
    end
end
