# Differential tests over generated write programs on CPU: 1-3 arrays, 1-3+
# writes each in arbitrary orders, plain/masked/swapped, optional stopgrad and
# stated derivatives, guards/values gathering from other arrays, and in-place
# guard-vs-update mutation safety.

include(joinpath(@__DIR__, "..", "fixtures", "write_differential.jl"))

@testset "differential write programs (CPU)" begin
    arrs0, vals0, w0, idxs0, flags0 = make_write_inputs(Float64, 42)
    specs = generate_write_programs(32; seed = 2026)

    @testset "$(spec.name)" for spec in specs
        n = spec.n_arr
        f_flat(args...) = run_write_program(spec, args[1:n], args[(n + 1):(n + 3)], args[n + 4],
            args[(n + 5):(n + 7)], args[(n + 8):(n + 10)])
        floats = (arrs0[1:n]..., vals0...)
        fixed = (w0, idxs0..., flags0...)
        all_args = (floats..., fixed...)

        want = f_flat(all_args...)
        want_g = reference_gradient(spec, arrs0[1:n], vals0, w0, idxs0, flags0)

        # 1. Compiled CPU forward == plain Julia.
        @test compile(f_flat, all_args...; target = T.CPUTarget())(all_args...) == want

        # 2. Compiled CPU withgradient == reference gradient (coordinate diffs / exact duals).
        wg = compile((xs...) -> Tempest.withgradient((fs...) -> f_flat(fs..., xs[(n + 4):end]...), xs[1:(n + 3)]...),
            all_args...; target = T.CPUTarget())
        val_wg, gs_wg = wg(all_args...)
        @test val_wg == want
        for k in 1:(n + 3)
            got = gs_wg[k] === nothing ? zeros(Float64, length(floats[k])) : collect(gs_wg[k])
            @test got == want_g[k]
        end

        # 3. differentiate(trace(...)) == reference gradient.
        prog = trace(f_flat, all_args...)
        dres = interpret(differentiate(prog), all_args...)
        @test dres[1] == want
        for k in 1:(n + 3)
            got = dres[1 + k] === nothing ? zeros(Float64, length(floats[k])) : collect(dres[1 + k])
            @test got == want_g[k]
        end
    end

    # Mutating in-place variants where a masked write's guard reads an array
    # updated in place afterwards (direct and gathered).
    @testset "in-place guard-vs-update mutation safety (CPU)" begin
        rng = MersenneTwister(99)
        for trial in 1:6
            L, N = 24, 8
            cache0 = Float32.(rand(rng, -5:5, L))
            x0 = Float32.(rand(rng, 1:9, N))
            flags0 = Float32.(rand(rng, 0:2, N))
            idx0 = Int32.(randperm(rng, L)[1:N])
            perm0 = Int32.(randperm(rng, N))
            f_mut!(cache, x, idx, flags, perm) = begin
                c = isodd(trial) ? (flags .> 0.5f0) : (flags[perm] .> 0.5f0)
                cache[idx] = ifelse.(c, x, cache[idx])
                flags .= flags .+ 1.0f0
                sum(cache) + sum(flags)
            end
            c_ref, f_ref = copy(cache0), copy(flags0)
            want = f_mut!(c_ref, x0, idx0, f_ref, perm0)
            c_got, f_got = copy(cache0), copy(flags0)
            got = compile(f_mut!, c_got, x0, idx0, f_got, perm0; target = T.CPUTarget())(c_got, x0, idx0, f_got, perm0)
            @test got == want
            @test c_got == c_ref
            @test f_got == f_ref
        end
    end
end
