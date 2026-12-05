# Masked keyed writes on CUDA / cuTile: in-place donation, predicated scatter
# without an initial-states copy, kernel/decision cache separation from unmasked
# writes of the same shape, idle-sequence bit-exactness, and AD.

const WRITES_EXT = Base.get_extension(Tempest, :cuTileExt)

@testset "masked keyed writes on CUDA" begin
    function masked_kv_write!(cache, x, positions; ring::Bool = true)
        Dh, Hkv, L, B = size(cache)
        nT = size(x, 3)
        P = eltype(positions)
        slot_of(p) = ring ? (mod.(p .- one(P), P(L)) .+ one(P)) : p
        offset = 0:L:((B - 1) * L)
        if nT == 1
            p_last = vec(positions)
            has_valid = p_last .> 0
            slot_last = ifelse.(has_valid, slot_of(p_last), one(P))
            lin = slot_last .+ offset
            fb = reshape(reshape(cache, Dh, Hkv, L * B)[:, :, lin], Dh, Hkv, 1, B)
            vals = ifelse.(reshape(has_valid, 1, 1, 1, B), x, fb)
            for b in axes(positions, 2)
                cache[:, :, slot_last[b:b], b:b] = vals[:, :, :, b:b]
            end
            return cache
        end
        n_valid = vec(sum(positions .> 0; dims = 1))
        t_last = max.(n_valid, 1)
        has_valid = n_valid .> 0
        p_last = vec(positions)[t_last .+ (0:B-1) .* nT]
        slot_last = ifelse.(has_valid, slot_of(p_last), one(P))
        s = Dh * Hkv
        lin_x = reshape(1:s, Dh, Hkv, 1, 1) .+ reshape((t_last .- 1) .* s .+ (0:B-1) .* (s * nT), 1, 1, 1, B)
        x_last = reshape(vec(x)[vec(lin_x)], Dh, Hkv, 1, B)
        keep = ring ? ((positions .> 0) .& (positions .> reshape(p_last .- P(L), 1, B))) : (positions .> 0)
        slots = ifelse.(keep, slot_of(positions), reshape(slot_last, 1, B))
        x_new = ifelse.(reshape(keep, 1, 1, nT, B), x, x_last)
        lin = vec(slots .+ reshape(offset, 1, B))
        fb = reshape(reshape(cache, Dh, Hkv, L * B)[:, :, lin], Dh, Hkv, nT, B)
        vals = ifelse.(reshape(has_valid, 1, 1, 1, B), x_new, fb)
        for b in axes(positions, 2)
            cache[:, :, slots[:, b], b:b] = vals[:, :, :, b:b]
        end
        cache
    end

    target = T.CUDATarget(T.cuTileGenerator())

    @testset "in-place donation, kernel description, and idle-sequence bit-exactness" begin
        for ring in (true, false), (nT, B) in ((1, 1), (1, 4), (4, 1), (4, 4))
            L = ring ? 16 : 32
            K0 = Float32.(data(16, 4, L, B; scale = 1.0))
            x = Float32.(data(16, 4, nT, B; scale = 0.5)) .+ 7.0f0
            pos = zeros(Int32, nT, B)
            for b in 1:B
                B > 1 && b == 2 && continue
                nv = b == 1 ? nT : max(1, nT - 1)
                pos[1:nv, b] .= Int32.(ring ? (14 .+ (0:nv-1)) : (5 .+ (0:nv-1)))
            end
            f(K, x, p) = masked_kv_write!(K, x, p; ring)
            dK, dx, dp = CuArray(copy(K0)), CuArray(x), CuArray(pos)
            ex = prepare(trace(f, copy(K0), x, pos), dK, dx, dp; target)
            @test length(ex.storage.donated) == 1 && isempty(ex.storage.staged) && length(ex.storage.overwrites) == 1
            @test all(k -> !(k isa C.FloorKernels), ex.kernels)
            kdesc = join(map(string, ex.kernels), "\n")
            write_k = ex.plan.owner[first(only(ex.storage.donated))]
            @test !occursin("initial states", string(ex.kernels[write_k]))
            nT == 1 && @test !occursin("initial states", kdesc)
            @test occursin("masked write", kdesc)
            explained = sprint(explain, ex)
            @test occursin("masked overwrite by key", explained)
            @test occursin("masked write", explained)

            got = Array(outputs(execute!(ex)))
            ref = f(copy(K0), x, pos)
            @test got == ref
            B > 1 && @test got[:, :, :, 2] == K0[:, :, :, 2]
        end
    end

    @testset "masked and unmasked writes of the same shape share neither kernel nor decision" begin
        K0 = Float32.(data(16, 32))
        x = Float32.(data(16, 1; scale = 0.5)) .+ 3.0f0
        idx = Int32[5]
        c_false = fill(false, 1)

        # Length-1 index is provably unique so `order_keyed_writes` leaves `unmasked!` genuinely unmasked.
        unmasked!(K, x, idx, _c) = (K[:, idx] = x; K)
        masked!(K, x, idx, c) = (K[:, idx] = ifelse.(reshape(c, 1, :), x, K[:, idx]); K)

        dK1, dK2 = CuArray(copy(K0)), CuArray(copy(K0))
        dx, didx, dc = CuArray(x), CuArray(idx), CuArray(c_false)

        ex_u = prepare(trace(unmasked!, copy(K0), x, idx, c_false), dK1, dx, didx, dc; target)
        ex_m = prepare(trace(masked!, copy(K0), x, idx, c_false), dK2, dx, didx, dc; target)

        # Group structure (derived) and cover decision key (canonical) must both differ.
        gv_u = only(C.group_views(ex_u))
        gv_m = only(C.group_views(ex_m))
        @test WRITES_EXT.derived(gv_u) != WRITES_EXT.derived(gv_m)
        @test C.canonical(ex_u.plan, only(ex_u.plan.groups)) != C.canonical(ex_m.plan, only(ex_m.plan.groups))

        # Compiled kernels must not be aliased: descriptions and outputs differ.
        @test !occursin("masked write", string(only(ex_u.kernels)))
        @test occursin("masked write", string(only(ex_m.kernels)))

        got_u = Array(outputs(execute!(ex_u)))
        got_m = Array(outputs(execute!(ex_m)))
        @test got_u == unmasked!(copy(K0), x, idx, c_false)
        @test got_m == K0
        @test got_u != got_m

        # Reverse order (masked prepared first, then unmasked) also stays distinct.
        dK3, dK4 = CuArray(copy(K0)), CuArray(copy(K0))
        ex_m2 = prepare(trace(masked!, copy(K0), x, idx, c_false), dK3, dx, didx, dc; target)
        ex_u2 = prepare(trace(unmasked!, copy(K0), x, idx, c_false), dK4, dx, didx, dc; target)
        @test Array(outputs(execute!(ex_m2))) == K0
        @test Array(outputs(execute!(ex_u2))) == got_u
    end

    @testset "AD through a masked write on CUDA" begin
        K_h = Float32.(data(16, 32))
        x_h = Float32.(data(16, 4; scale = 0.5))
        w_h = Float32.(data(16, 32; scale = 0.7))
        idx_h = Int32[2, 5, 9, 14]
        c_h = Bool[true, false, true, false]
        function masked_loss(K, x, idx, c, w)
            K2 = copy(K)
            K2[:, idx] = ifelse.(reshape(c, 1, :), x, K2[:, idx])
            sum(K2 .* w)
        end
        dK, dx, didx, dc, dw = CuArray(K_h), CuArray(x_h), CuArray(idx_h), CuArray(c_h), CuArray(w_h)
        l, (gK, gx) = compile((K, x, idx, c, w) -> Tempest.withgradient((a, b) -> masked_loss(a, b, idx, c, w), K, x),
            dK, dx, didx, dc, dw; target)(dK, dx, didx, dc, dw)
        @test l ≈ masked_loss(K_h, x_h, idx_h, c_h, w_h) rtol = 1e-5
        expected_gK = copy(w_h)
        expected_gK[:, [2, 9]] .= 0.0f0
        expected_gx = hcat(w_h[:, 2], zeros(Float32, 16), w_h[:, 9], zeros(Float32, 16))
        @test Array(gK) ≈ expected_gK rtol = 1e-5
        @test Array(gx) ≈ expected_gx rtol = 1e-5

        # Repeated keys on CUDA: mixed guards with at most one active writer per
        # key, and repeated keys whose active elements are equal (e.g. a padded
        # tail repeating the last valid token). Distinct active values colliding
        # at one key are not tested here because `ct.scatter` has no thread
        # ordering across colliding writes (tracked as a separate item).
        function rep_loss_cu(K, x, idx, c, w)
            K2 = copy(K)
            K2[:, idx] = ifelse.(reshape(c, 1, :), x, K2[:, idx])
            sum(K2 .* w)
        end
        ε = 1.0f-2
        dK_dir = Float32.(data(16, 32; scale = 0.2))
        dx_dir = Float32.(data(16, 4; scale = 0.2))
        for (idx_r, c_r, x_r) in [
            (Int32[2, 2, 9, 9], Bool[true, false, false, true], x_h),
            (Int32[2, 2, 9, 9], Bool[false, false, false, false], x_h),
            (Int32[2, 2, 9, 14], Bool[true, true, false, true], hcat(x_h[:, 1], x_h[:, 1], x_h[:, 3], x_h[:, 4])),
        ]
            dKr, dxr, didxr, dcr = CuArray(K_h), CuArray(x_r), CuArray(idx_r), CuArray(c_r)
            fwd_r = compile(rep_loss_cu, dKr, dxr, didxr, dcr, dw; target)
            wg_r = compile((K, x, idx, c, w) -> Tempest.withgradient((a, b) -> rep_loss_cu(a, b, idx, c, w), K, x),
                dKr, dxr, didxr, dcr, dw; target)
            val_r, (gKr, gxr) = wg_r(dKr, dxr, didxr, dcr, dw)
            @test val_r ≈ fwd_r(dKr, dxr, didxr, dcr, dw) rtol = 1e-5
            # Finite differences through the compiled CUDA forward (for equal
            # colliding elements perturb both lanes together so they stay equal).
            dx_pert = idx_r[1] == idx_r[2] && c_r[1] && c_r[2] ? hcat(dx_dir[:, 1], dx_dir[:, 1], dx_dir[:, 3], dx_dir[:, 4]) : dx_dir
            fdK = (fwd_r(CuArray(K_h .+ ε .* dK_dir), dxr, didxr, dcr, dw) - fwd_r(CuArray(K_h .- ε .* dK_dir), dxr, didxr, dcr, dw)) / (2ε)
            fdx = (fwd_r(dKr, CuArray(x_r .+ ε .* dx_pert), didxr, dcr, dw) - fwd_r(dKr, CuArray(x_r .- ε .* dx_pert), didxr, dcr, dw)) / (2ε)
            @test sum(Array(gKr) .* dK_dir) ≈ fdK rtol = 1e-2 atol = 1e-2
            @test sum(Array(gxr) .* dx_pert) ≈ fdx rtol = 1e-2 atol = 1e-2
        end

        # Derivative preservation on CUDA: stopgrad and NNlib.relu in place must
        # stay unmasked and match exact gradients.
        K_sg = Float32[1, -2, 0, 4, 0]
        x_sg = Float32[10, 20, 30, 40]
        w_sg = Float32[1, 2, 3, 4, 5]
        idx_sg = Int32[2, 3, 4, 5]
        c_sg = Bool[true, false, true, false]
        dK_sg, dx_sg, didx_sg, dc_sg, dw_sg = CuArray(K_sg), CuArray(x_sg), CuArray(idx_sg), CuArray(c_sg), CuArray(w_sg)
        relu_in_place(K, idx, w) = (K2 = copy(K); K2[idx] = NNlib.relu.(K2[idx]); sum(K2 .* w))
        stopgrad_rb(K, x, idx, c, w) = (K2 = copy(K); K2[idx] = ifelse.(c, x, Tempest.stopgrad(K2[idx])); sum(K2 .* w))
        _, (gK_relu,) = compile((K, idx, w) -> Tempest.withgradient(a -> relu_in_place(a, idx, w), K),
            dK_sg, didx_sg, dw_sg; target)(dK_sg, didx_sg, dw_sg)
        @test Array(gK_relu) ≈ Float32[1, 0, 0, 4, 0] rtol = 1e-5
        _, (gK_rb, gx_rb) = compile((K, x, idx, c, w) -> Tempest.withgradient((a, b) -> stopgrad_rb(a, b, idx, c, w), K, x),
            dK_sg, dx_sg, didx_sg, dc_sg, dw_sg; target)(dK_sg, dx_sg, didx_sg, dc_sg, dw_sg)
        @test Array(gK_rb) ≈ Float32[1, 0, 0, 0, 0] rtol = 1e-5
        @test Array(gx_rb) ≈ Float32[2, 0, 4, 0] rtol = 1e-5

        # Multi-write and multi-array kernel-cycle shapes on CUDA (value and gradient).
        A0 = Float32[1, 2, 3, 4, 5, 6, 7, 8]
        B0 = Float32[8, 7, 6, 5, 4, 3, 2, 1]
        D0 = Float32[3, 1, 4, 1, 5, 9, 2, 6]
        x0, y0, z0 = Float32[10, 20, 30], Float32[40, 50, 60], Float32[70, 80, 90]
        w0 = Float32[1, 2, 3, 4, 5, 6, 7, 8]
        i1, i2, i3 = Int32[2, 4, 5], Int32[4, 5, 6], Int32[5, 6, 8]
        c1, c2, c3 = Bool[true, false, true], Bool[false, true, true], Bool[true, true, false]
        total(A, B, D, w) = sum(A .* w) + 2.0f0 * sum(B .* w) + 3.0f0 * sum(D .* w)
        floats = (A0, B0, D0, x0, y0, z0)
        fixed = (w0, i1, i2, i3, c1, c2, c3)
        function coord_diffs(f)
            map(eachindex(floats)) do k
                map(eachindex(floats[k])) do j
                    up = map(copy, floats); up[k][j] += 1.0f0
                    dn = map(copy, floats); dn[k][j] -= 1.0f0
                    (f(up..., fixed...) - f(dn..., fixed...)) / 2.0f0
                end
            end
        end
        shapes = (
            (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A, B = copy(A), copy(B)
                A[i1] = ifelse.(c1, x, A[i1]); A[i2] = ifelse.(c2, y, A[i2])
                B[i2] = ifelse.(c2, y, B[i2]); B[i1] = ifelse.(c1, x, B[i1])
                total(A, B, D, w)
            end,
            (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A = copy(A)
                A[i1] = ifelse.(c1, x, A[i1]); A[i2] = ifelse.(c2, 2.0f0 .* x, A[i2])
                total(A, B, D, w)
            end,
            (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A = copy(A)
                A[i1] = ifelse.(c1, x, A[i1]); A[i2] = ifelse.(c2, y, A[i2]); A[i3] = ifelse.(c3, x, A[i3])
                total(A, B, D, w)
            end,
            (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A, B = copy(A), copy(B)
                A[i1] = ifelse.(c1, x, A[i1]); A[i2] = ifelse.(c2, y, A[i2])
                B[i1] = ifelse.(c1, x, B[i1]); B[i2] = ifelse.(c2, y, B[i2])
                total(A, B, D, w)
            end,
            (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A, B, D = copy(A), copy(B), copy(D)
                A[i1] = x; A[i2] = y; A[i3] = z
                B[i2] = y; B[i3] = z; B[i1] = x
                D[i3] = z; D[i1] = x; D[i2] = y
                total(A, B, D, w)
            end,
        )
        for f in shapes
            want = f(floats..., fixed...)
            wantg = coord_diffs(f)
            dargs = map(CuArray, (floats..., fixed...))
            @test compile(f, dargs...; target)(dargs...) == want
            wg = compile((A, B, D, x, y, z, rest...) -> Tempest.withgradient((a, b, d, u, v, t) -> f(a, b, d, u, v, t, rest...), A, B, D, x, y, z),
                dargs...; target)
            l, gs = wg(dargs...)
            @test l == want
            for k in eachindex(floats)
                got_g = gs[k] === nothing ? zeros(Float32, length(floats[k])) : Array(gs[k])
                @test got_g == wantg[k]
            end
        end
    end

    @testset "guard reading an in-place updated array, cache-reading guard, and older-version fallback" begin
        function guard_reads_updated!(cache, x, idx, flags)
            c = flags .> 0.5f0
            cache[idx] = ifelse.(c, x, cache[idx])
            flags .= flags .+ 1.0f0
            flags
        end
        function guard_gathers_updated!(cache, x, idx, flags, perm)
            c = flags[perm] .> 0.5f0
            cache[idx] = ifelse.(c, x, cache[idx])
            flags .= flags .+ 1.0f0
            flags
        end
        cache0 = zeros(Float32, 8)
        x0 = ones(Float32, 4)
        idx0 = Int32[2, 4, 6, 8]
        flags0 = Float32[0, 1, 0, 1]
        perm0 = Int32[4, 3, 2, 1]

        c_ref, f_ref = copy(cache0), copy(flags0)
        guard_reads_updated!(c_ref, x0, idx0, f_ref)
        dc, dx, didx, df = CuArray(copy(cache0)), CuArray(x0), CuArray(idx0), CuArray(copy(flags0))
        compile(guard_reads_updated!, dc, dx, didx, df; target)(dc, dx, didx, df)
        @test Array(dc) == c_ref
        @test Array(df) == f_ref

        c_ref2, f_ref2 = copy(cache0), copy(flags0)
        guard_gathers_updated!(c_ref2, x0, idx0, f_ref2, perm0)
        dc2, df2, dperm = CuArray(copy(cache0)), CuArray(copy(flags0)), CuArray(perm0)
        compile(guard_gathers_updated!, dc2, dx, didx, df2, dperm; target)(dc2, dx, didx, df2, dperm)
        @test Array(dc2) == c_ref2
        @test Array(df2) == f_ref2

        # Guard reading the cache itself stays staged when the guard stays in the write kernel
        # (unique constant index), and produces the exact right result when `order_keyed_writes`
        # moves the guard into the preceding `winner` kernel (allowing safe in-place donation).
        const_idx0 = Int32[2, 4, 6, 8]
        function guard_reads_cache_unique!(cache, x)
            c = cache[const_idx0] .> 0.0f0
            cache[const_idx0] = ifelse.(c, x, cache[const_idx0])
            cache
        end
        function guard_reads_cache!(cache, x, idx)
            c = cache[idx] .> 0.0f0
            cache[idx] = ifelse.(c, x, cache[idx])
            cache
        end
        cache1 = Float32[-1, 2, -3, 4, -5, 6, -7, 8]
        x1 = Float32[10, 20, 30, 40]
        dcache1u, dx1 = CuArray(copy(cache1)), CuArray(x1)
        ex_grcu = prepare(trace(guard_reads_cache_unique!, copy(cache1), x1), dcache1u, dx1; target)
        @test isempty(ex_grcu.storage.donated) && length(ex_grcu.storage.staged) == 1
        @test Array(outputs(execute!(ex_grcu))) == guard_reads_cache_unique!(copy(cache1), x1)
        dcache1 = CuArray(copy(cache1))
        ex_grc = prepare(trace(guard_reads_cache!, copy(cache1), x1, idx0), dcache1, dx1, didx; target)
        @test Array(outputs(execute!(ex_grc))) == guard_reads_cache!(copy(cache1), x1, idx0)

        # Fallback taken from an older version of the cache stays staged.
        function older_fallback!(cache, x, y, idx, jdx, c)
            fb = cache[idx]
            cache[jdx] = y
            cache[idx] = ifelse.(c, x, fb)
            cache
        end
        cache2 = Float32[1, 2, 3, 4, 5, 6, 7, 8]
        x2, y2 = Float32[10, 20, 30], Float32[100, 200, 300]
        idx2, jdx2, c2 = Int32[2, 4, 6], Int32[4, 5, 6], Bool[true, false, true]
        dcache2 = CuArray(copy(cache2))
        ex_old = prepare(trace(older_fallback!, copy(cache2), x2, y2, idx2, jdx2, c2),
            dcache2, CuArray(x2), CuArray(y2), CuArray(idx2), CuArray(jdx2), CuArray(c2); target)
        @test isempty(ex_old.storage.donated) && length(ex_old.storage.staged) == 1
        @test Array(outputs(execute!(ex_old))) == older_fallback!(copy(cache2), x2, y2, idx2, jdx2, c2)
    end

    @testset "read-first keyed write split goes in place on CUDA" begin
        function read_first_plain!(K, x, idx)
            s = sum(abs2, x; dims = 1)
            y = x .* (1.0f0 ./ (sqrt.(s) .+ 1.0f0))
            out = sum(K) + sum(y)
            K[:, idx] = y
            out
        end
        function read_first_masked!(K, x, idx, flag)
            s = sum(abs2, x; dims = 1)
            y = x .* (1.0f0 ./ (sqrt.(s) .+ 1.0f0))
            out = sum(K) + sum(y)
            c = flag .> 0.0f0
            K[:, idx] = ifelse.(reshape(c, 1, :), y, K[:, idx])
            out
        end
        K0 = Float32.(reshape(collect(1:48), 4, 12))
        x0 = Float32.(reshape(collect(0.5:0.5:6.0), 4, 3))
        idx0 = Int32[2, 5, 9]
        flag0 = Float32[1, 0, 1]
        for (f!, args) in ((read_first_plain!, (copy(K0), x0, idx0)),
                           (read_first_masked!, (copy(K0), x0, idx0, flag0)))
            ref = map(copy, args)
            want = f!(ref...)
            dargs = map(CuArray, args)
            ex = prepare(trace(f!, map(copy, args)...), dargs...; target, point = true)
            @test length(ex.storage.donated) == 1 && isempty(ex.storage.staged)
            @test length(ex.storage.overwrites) == 1
            @test isapprox(only(Array(outputs(execute!(ex)))), want; rtol = 1f-5)
            @test isapprox(Array(dargs[1]), ref[1]; rtol = 1f-5)
        end
    end

    @testset "MaxFold by key on CUDA" begin
        function run_graph_gpu(tgt, g::C.IndexGraph, args...)
            d = C.Decider(tgt, g)
            dec = C.reach!(d; settle = false)
            p = dec.plan
            buffers = Vector{Any}(undef, length(p.graph.values))
            for (v, val) in enumerate(p.graph.values)
                if val.definition isa C.Input
                    buffers[v] = C.upload(tgt, vec(collect(args[val.definition.argument])))
                elseif val.definition isa C.ConstantArray
                    buffers[v] = C.upload(tgt, vec(collect(val.definition.data)))
                elseif p.stored[v]
                    buffers[v] = C.allocate(tgt, val.eltype, C.storage_length(val))
                end
            end
            res = C.Resources(tgt)
            for (g_k, dec_k) in zip(p.groups, dec.decisions)
                launch, _, _ = C.build_group(d, p, g_k, dec_k, buffers, res)
                launch()
            end
            CUDACore.synchronize()
            [reshape(Array(buffers[o.value]), dims) for (o, dims) in zip(p.graph.results, p.graph.result_dims)]
        end

        function make_max_keyed(::Type{E}, L::Int, N::Int; guarded::Bool = false, literal_zero::Bool = true) where {E <: Integer}
            vals = C.Value[
                C.Value(C.Input(1), (N,), E, false),
                C.Value(C.Input(2), (N,), Int32, false),
            ]
            args = Int[1, 2]
            guard = nothing
            if guarded
                push!(vals, C.Value(C.Input(3), (N,), Bool, false))
                push!(args, 3)
                guard = C.Read(3, (C.var(1),))
            end
            dom = C.Domain((N,))
            key_expr = C.add(C.normalize(0, (C.Indirect(2, (C.var(1),), 1, L) => 1,), dom), -1, dom)
            into = literal_zero ? C.Literal(zero(E)) : nothing
            push!(vals, C.Value(C.Keyed(C.MaxFold(), C.Read(1, (C.var(1),)), (N,), (key_expr,), into, guard), (L,), E, false))
            out_id = length(vals)
            C.IndexGraph(vals, args, C.Operand[C.Read(out_id, (C.var(1),))], Tuple[(L,)], Bool[false], DataType[E])
        end

        rng = Random.MersenneTwister(51)
        floor_target = T.CUDATarget(:full, true, ())
        L, N = 16, 128
        idx = Int32.(rand(rng, 1:L, N))
        c = rand(rng, Bool, N)
        for E in (Int32, Int64), guarded in (false, true), literal_zero in (true, false)
            x = E.(rand(rng, -50:50, N))
            g = make_max_keyed(E, L, N; guarded, literal_zero)
            in_args = guarded ? (x, idx, c) : (x, idx)
            want = only(C.interpret(g, in_args...))
            @test only(run_graph_gpu(target, g, in_args...)) == want
            @test only(run_graph_gpu(floor_target, g, in_args...)) == want
        end
    end

    @testset "deterministic landing on CUDA" begin
        rng = Random.MersenneTwister(61)

        # 1. Repeated keys: Float32, Float64, BFloat16, partial last tiles, 1024 -> 64.
        col_write!(A, x, idx) = (A[:, idx] = x; A)
        for (E, D, L, N) in ((Float32, 4, 64, 1024), (Float64, 4, 64, 1024),
                             (BFloat16, 5, 11, 37), (Float32, 5, 11, 37))
            A0 = zeros(E, D, L)
            x0 = E.(randn(rng, D, N))
            idx0 = Int32.(rand(rng, 1:L, N))
            f_gpu = compile(col_write!, CuArray(copy(A0)), CuArray(x0), CuArray(idx0); target)
            f_cpu = compile(col_write!, copy(A0), x0, idx0; target = T.CPUTarget())
            for _ in 1:5
                x = E.(randn(rng, D, N))
                idx = Int32.(rand(rng, 1:L, N))
                want = col_write!(copy(A0), x, idx)
                @test f_cpu(copy(A0), x, idx) == want
                g1 = Array(f_gpu(CuArray(copy(A0)), CuArray(x), CuArray(idx)))
                g2 = Array(f_gpu(CuArray(copy(A0)), CuArray(x), CuArray(idx)))
                @test g1 == want
                @test g2 == want
            end
        end

        # 2. Rolled loops with colliding steps (all unguarded shapes from landing_premise).
        loop_cases = (
            ((A, x, slots) -> (for b in axes(slots, 2); A[:, slots[:, b], b:b] = x[:, :, b:b]; end; A),
             () -> (zeros(Float32, 2, 6, 3), Float32.(reshape(1:60, 2, 10, 3)), Int32.(rand(rng, 1:6, 10, 3)))),
            ((A, x, idx) -> (for i in axes(idx, 1); A[idx[i, :]] = x[i, :]; end; A),
             () -> (zeros(Float32, 8), Float32.(reshape(1:20, 4, 5)), Int32.(rand(rng, 1:8, 4, 5)))),
            ((A, x, idx) -> (for i in axes(idx, 1); A[:, idx[i, :]] = x[:, i, :]; end; A),
             () -> (zeros(Float32, 2, 8), Float32.(reshape(1:40, 2, 4, 5)), Int32.(rand(rng, 1:8, 4, 5)))),
            ((A, x, idx) -> (for j in axes(idx, 2); A[idx[:, j]] = x[:, j]; end; A),
             () -> (zeros(Float32, 8), Float32.(reshape(1:20, 4, 5)), Int32.(rand(rng, 1:8, 4, 5)))),
        )
        for (f!, fresh) in loop_cases
            a0 = fresh()
            cg = compile(f!, map(CuArray, a0)...; target)
            for _ in 1:5
                a = fresh()
                want = f!(map(copy, a)...)
                @test Array(cg(map(CuArray, a)...)) == want
            end
        end

        # 3. Masked writes with mixed guards, including guard varying along non-indexed rows.
        masked_row!(A, x, idx, c) = (A[:, idx] = ifelse.(c, x, A[:, idx]); A)
        A_m = zeros(Float32, 5, 11)
        x_m = Float32.(randn(rng, 5, 37))
        idx_m = Int32.(rand(rng, 1:11, 37))
        c_m = rand(rng, Bool, 5, 37)
        c_m_gpu = compile(masked_row!, CuArray(copy(A_m)), CuArray(x_m), CuArray(idx_m), CuArray(c_m); target)
        c_m_cpu = compile(masked_row!, copy(A_m), x_m, idx_m, c_m; target = T.CPUTarget())
        p_m = trace(masked_row!, copy(A_m), x_m, idx_m, c_m)
        want_m = c_m_cpu(copy(A_m), x_m, idx_m, c_m)
        @test Array(c_m_gpu(CuArray(copy(A_m)), CuArray(x_m), CuArray(idx_m), CuArray(c_m))) == want_m
        @test C.interpret(p_m, copy(A_m), x_m, idx_m, c_m) == want_m
        @test first(C.interpret(C.lower(p_m), copy(A_m), x_m, idx_m, c_m)) == want_m

        # 4. Gradient credits the exact element that landed (value + gradient consistent).
        function both!(cache, x, idx, c, w)
            l, (gx,) = T.withgradient(x) do x
                cache[:, idx] = ifelse.(reshape(c, 1, :), x, cache[:, idx])
                sum(cache .* w)
            end
            (l, gx)
        end
        for (D, L, N) in ((4, 6, 10), (8, 16, 64))
            draw() = (zeros(Float64, D, L), randn(rng, D, N), Int32.(rand(rng, 1:L, N)), rand(rng, Bool, N), randn(rng, D, L))
            a0 = draw()
            cb = compile(both!, map(CuArray, a0)...; target)
            for _ in 1:6
                c0, x, idx, c, w = draw()
                cache = CuArray(copy(c0))
                l, gx = cb(cache, CuArray(x), CuArray(idx), CuArray(c), CuArray(w))
                out, gx_h = Array(cache), Array(gx)
                want_gx = [out[d, idx[j]] == x[d, j] && c[j] ? w[d, idx[j]] : 0.0 for d in 1:D, j in 1:N]
                @test gx_h == want_gx
                @test l ≈ sum(out .* w)
            end
        end

        # 5. SumFold by key (adjoint of Select) unchanged.
        gather_sum(A, idx) = sum(A[:, idx])
        A_s = randn(rng, Float32, 4, 8)
        idx_s = Int32[2, 2, 5, 2, 7, 5]
        _, (gA_gpu, _) = compile((a, ix) -> T.withgradient(gather_sum, a, ix), CuArray(A_s), CuArray(idx_s); target)(CuArray(A_s), CuArray(idx_s))
        _, (gA_cpu, _) = compile((a, ix) -> T.withgradient(gather_sum, a, ix), A_s, idx_s; target = T.CPUTarget())(A_s, idx_s)
        @test Array(gA_gpu) ≈ gA_cpu

        # 6. Provably injective packed per-batch write keeps zero MaxFold values.
        function per_batch_decode!(K, x, slot, active)
            Dh, Hkv, L, B = size(K)
            fb = reshape(reshape(K, Dh, Hkv, L * B)[:, :, slot .+ (0:L:((B - 1) * L))], Dh, Hkv, 1, B)
            vals = ifelse.(reshape(active, 1, 1, 1, B), x, fb)
            for b in axes(slot, 1)
                K[:, :, slot[b:b], b:b] = vals[:, :, :, b:b]
            end
            K
        end
        K_d = zeros(Float32, 4, 2, 16, 8)
        x_d = randn(rng, Float32, 4, 2, 1, 8)
        sl_d = Int32[3, 1, 5, 2, 8, 4, 7, 6]
        ac_d = Bool[true, false, true, true, false, true, true, true]
        ex_d = prepare(trace(per_batch_decode!, copy(K_d), x_d, sl_d, ac_d),
            CuArray(copy(K_d)), CuArray(x_d), CuArray(sl_d), CuArray(ac_d); target, point = true)
        @test !any(v -> v.definition isa C.Keyed && v.definition.fold isa C.MaxFold, ex_d.plan.graph.values)
        @test length(ex_d.storage.donated) == 1 && isempty(ex_d.storage.staged)
    end
end
