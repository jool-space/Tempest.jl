# Differential tests over a subset of generated write programs on CUDA:
# multi-array opposite/rotating cycles, guard/value gathers, stopgrad / stated
# derivatives, and in-place guard-vs-update mutation safety.

include(joinpath(@__DIR__, "..", "fixtures", "write_differential.jl"))

@testset "differential write programs (CUDA)" begin
    target = T.CUDATarget()
    arrs0, vals0, w0, idxs0, flags0 = make_write_inputs(Float32, 42)
    # All 5 curated edge shapes + first 8 random generated programs.
    specs = generate_write_programs(8; seed = 2026)

    @testset "$(spec.name)" for spec in specs
        n = spec.n_arr
        f_flat(args...) = run_write_program(spec, args[1:n], args[(n + 1):(n + 3)], args[n + 4],
            args[(n + 5):(n + 7)], args[(n + 8):(n + 10)])
        floats = (arrs0[1:n]..., vals0...)
        fixed = (w0, idxs0..., flags0...)
        host_args = (floats..., fixed...)
        dev_args = map(CuArray, host_args)

        want = f_flat(host_args...)
        want_g = map(g -> Float32.(g), reference_gradient(spec, arrs0[1:n], vals0, w0, idxs0, flags0))

        # 1. Compiled CUDA forward == plain Julia.
        @test compile(f_flat, dev_args...; target)(dev_args...) == want

        # 2. Compiled CUDA withgradient == exact reference gradient.
        wg = compile((xs...) -> Tempest.withgradient((fs...) -> f_flat(fs..., xs[(n + 4):end]...), xs[1:(n + 3)]...),
            dev_args...; target)
        val_wg, gs_wg = wg(dev_args...)
        @test val_wg == want
        for k in 1:(n + 3)
            got = gs_wg[k] === nothing ? zeros(Float32, length(floats[k])) : Array(gs_wg[k])
            @test got == want_g[k]
        end
    end

    @testset "in-place guard-vs-update mutation safety (CUDA)" begin
        rng = MersenneTwister(99)
        for trial in 1:4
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
            dc, df = CuArray(copy(cache0)), CuArray(copy(flags0))
            dx, didx, dperm = CuArray(x0), CuArray(idx0), CuArray(perm0)
            got = compile(f_mut!, dc, dx, didx, df, dperm; target)(dc, dx, didx, df, dperm)
            @test got == want
            @test Array(dc) == c_ref
            @test Array(df) == f_ref
        end
    end
end
