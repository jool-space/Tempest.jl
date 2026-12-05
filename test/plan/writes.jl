# A loop writing each slice of an axis at positions of its own, no two
# landing at one position, rolls as a map over the slices and one write of
# what the map computes (see `joined_write`).

# A cache (features, positions, heads, sequences) written at each sequence's
# own positions, a sequence at a time, as a transformer's step appends its
# keys; the sequences `b` at `step·b - shift`.
function appended(K, k, p; step = 1, shift = 0)
    K = copy(K)
    for b in axes(k, 4)
        K[:, p[:, b], :, step * b - shift] .= permutedims(k[:, :, :, b], (1, 3, 2))
    end
    K
end

keyed(g) = count(v -> v.definition isa C.Keyed, g.values)
loops(p) = count(n -> n.op isa C.Loop, p.nodes)

@testset "a loop's writes each landing apart are a map and one write" begin
    for B in (1, 2, 3, 5)
        K, k = data(3, 8, 2, B), data(3, 2, 2, B; scale = 0.3)
        p = Int32.(mod1.([3, 6] .+ 2 .* (1:B)', 8))
        loss(K, k, p) = sum(abs2, sin.(appended(K, k, p)))
        for program in (trace(appended, K, k, p), differentiate(trace(loss, K, k, p)))
            g = C.lower(program)
            @test agree(C.execute(recomputing(g), K, k, p), filter(!isnothing, C.leaves(interpret(program, K, k, p))))
        end
        # From two sequences the trace rolls them, a map and one write.
        program = trace(appended, K, k, p)
        g = C.lower(program)
        @test keyed(g) == 1 && (loops(program) > 0) == (B > 1)
        @test prod(only(C.plan(g).groups).domain) == 3 * 2 * 2 * B
    end
    K, k, p = data(3, 8, 2, 6), data(3, 2, 2, 3; scale = 0.3), Int32[1 4 2; 2 5 3]
    # Sequences a step apart other than one, and the writes of the gradient,
    # each along the sequences too.
    g = C.lower(trace((K, k, p) -> appended(K, k, p; step = 2, shift = 1), K, k, p))
    @test keyed(g) == 1
    @test agree(C.execute(recomputing(g), K, k, p), [appended(K, k, p; step = 2, shift = 1)])
    # Elements each write converts to the cache's type, a value per slice,
    # are stacked into one value over the slices, which the one write reads.
    Ks = single(K[:, :, :, 1:3])
    g = C.lower(trace(appended, Ks, k, p))
    @test keyed(g) == 1 && length(C.plan(g).groups) == 1
    @test C.execute(recomputing(g), Ks, k, p) == [appended(Ks, k, p)]
    # Writes into one sequence, where a later one may land where an earlier
    # did, stay in their order, as does a write whose contents something
    # reads before the next.
    into_one(K, k, p) = (K = copy(K); foreach(b -> K[:, p[:, b], :, 1] .= permutedims(k[:, :, :, b], (1, 3, 2)), 1:3); K)
    function read_between(K, k, p)
        K = copy(K)
        s = sum(K)
        for b in 1:3
            K[:, p[:, b], :, b] .= permutedims(k[:, :, :, b], (1, 3, 2)) .* s
            s = sum(K)
        end
        K
    end
    for f in (into_one, read_between)
        program = trace(f, K, k, p)
        g = C.lower(program)
        @test keyed(g) == 3
        @test agree(C.execute(recomputing(g), K, k, p), [f(K, k, p)])
    end
    # So the step a model writes its cache in, a sequence at a time or in
    # one statement over Cartesian indices, is one kernel's write, in place.
    cartesian(K, k, p) = (K = copy(K); K[:, :, CartesianIndex.(p, reshape(axes(p, 2), 1, :))] .= k; K)
    Kc = permutedims(K[:, :, :, 1:3], (1, 3, 2, 4))
    for (f, K) in ((appended, K[:, :, :, 1:3]), (cartesian, Kc))
        ex = prepare(trace(f, K, k, p), copy(K), k, p; target = T.CPUTarget(), replaces = (1 => 1,))
        @test count("overwrite by key", sprint(explain, ex)) == 1 && length(ex.storage.overwrites) == 1
        @test outputs(execute!(ex)) == f(K, k, p)
    end
end

@testset "opposite-order keyed writes do not fuse into a kernel cycle" begin
    function plain!(A, B, x, y, idx, idx2)
        A[idx] = x; A[idx2] = y
        B[idx2] = y; B[idx] = x
        sum(A) + sum(B)
    end
    fresh() = (Float64[1, 2, 3, 4, 5, 6], Float64[6, 5, 4, 3, 2, 1], Float64[10, 20, 30], Float64[40, 50, 60], Int32[2, 4, 5], Int32[4, 5, 6])
    ref_args = fresh()
    want = plain!(ref_args...)
    args = fresh()
    got = compile(plain!, args...; target = T.CPUTarget())(args...)
    @test got == want
    @test args[1] == ref_args[1]
    @test args[2] == ref_args[2]
end

@testset "masked writes via Keyed guard" begin
    # Helper matching Vallmo's respelled write_kv! (pre-loop gather at written slots).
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

    # Address equality ignores conservative Indirect bounds (lo, hi) but compares value & index.
    a1 = C.IR.Affine(-1, (C.IR.Indirect(8, (), 1, 16) => 1,))
    a2 = C.IR.Affine(-1, (C.IR.Indirect(8, (), -2147483647, 2147483647) => 1,))
    a3 = C.IR.Affine(-1, (C.IR.Indirect(9, (), 1, 16) => 1,))
    @test a1 != a2
    @test C.IR.same_address(a1, a2)
    @test !C.IR.same_address(a1, a3)

    # Recognition, in-place donation, explain output, and bit-for-bit parity with Eager
    # across (T, B), ring/non-ring, and idle sequences starting from non-empty state.
    for ring in (true, false), (nT, B) in ((1, 1), (1, 4), (4, 1), (4, 4))
        L = ring ? 8 : 16
        K0 = Float32.(data(3, 2, L, B; scale = 1.0))
        x = Float32.(data(3, 2, nT, B; scale = 0.5)) .+ 10.0f0
        pos = zeros(Int32, nT, B)
        for b in 1:B
            if B > 1 && b == 2
                # Idle sequence: all zeros; must leave cache[:, :, :, 2] bit-identical.
                continue
            end
            nv = b == 1 ? nT : max(1, nT - 1)
            pos[1:nv, b] .= Int32.(ring ? (6 .+ (0:nv-1)) : (3 .+ (0:nv-1)))
        end
        f(K, x, p) = masked_kv_write!(K, x, p; ring)
        prog = trace(f, copy(K0), x, pos)
        g = C.lower(prog)
        ks = [v.definition for v in g.values if v.definition isa C.Keyed]
        @test length(ks) == 1 && ks[1].guard !== nothing
        @test occursin(" when ", sprint(show, MIME("text/plain"), g))

        ex = prepare(prog, copy(K0), x, pos; target = T.CPUTarget())
        @test length(ex.storage.donated) == 1 && isempty(ex.storage.staged) && length(ex.storage.overwrites) == 1
        explained = sprint(explain, ex)
        @test occursin("masked overwrite by key", explained)
        @test occursin(" when ", explained)

        got = outputs(execute!(ex))
        ref = f(copy(K0), x, pos)
        @test got == ref
        B > 1 && @test got[:, :, :, 2] == K0[:, :, :, 2]
        # IndexGraph interpreter also respects Keyed.guard.
        @test all(==(ref), C.interpret(g, copy(K0), x, pos))
    end

    # Swapped ifelse branch `ifelse(c, cache[key], x)` negates guard and donates in place.
    function swapped_write!(cache, x, idx, keep_old)
        cache[:, idx] = ifelse.(reshape(keep_old, 1, :), cache[:, idx], x)
        cache
    end
    C0 = Float32.(data(4, 12))
    xs = Float32.(data(4, 3; scale = 0.7)) .+ 5.0f0
    idx = Int32[2, 5, 9]
    keep_old = Bool[true, false, true]
    ex_sw = prepare(trace(swapped_write!, copy(C0), xs, idx, keep_old), copy(C0), xs, idx, keep_old;
        target = T.CPUTarget())
    @test length(ex_sw.storage.donated) == 1 && isempty(ex_sw.storage.staged)
    @test outputs(execute!(ex_sw)) == swapped_write!(copy(C0), xs, idx, keep_old)

    # Recomputed (unstored) guard `x .> 0` is recognized, inlined, and donated in place.
    function positive_write!(cache, x, idx)
        cache[:, idx] = ifelse.(x .> 0.0f0, x, cache[:, idx])
        cache
    end
    xs_signed = Float32[-1.0 2.0 -3.0; 4.0 -5.0 6.0; -7.0 8.0 9.0; 10.0 11.0 -12.0]
    ex_pos = prepare(trace(positive_write!, copy(C0), xs_signed, idx), copy(C0), xs_signed, idx;
        target = T.CPUTarget())
    @test length(ex_pos.storage.donated) == 1 && isempty(ex_pos.storage.staged)
    @test outputs(execute!(ex_pos)) == positive_write!(copy(C0), xs_signed, idx)

    # Slot-1 read-back (not at written key) and RMW (`cache[idx] .+ 1`) are NOT recognized
    # as masked writes and stay staged.
    function slot1_write!(cache, x, idx, c)
        cache[:, idx] = ifelse.(reshape(c, 1, :), x, cache[:, 1:1])
        cache
    end
    function rmw_write!(cache, idx)
        cache[:, idx] = cache[:, idx] .+ 1.0f0
        cache
    end
    g_s1 = C.lower(trace(slot1_write!, copy(C0), xs, idx, Bool[true, false, true]))
    @test all(v -> !(v.definition isa C.Keyed) || v.definition.guard === nothing, g_s1.values)
    g_rmw = C.lower(trace(rmw_write!, copy(C0), Int32[2, 2, 5]))
    @test all(v -> !(v.definition isa C.Keyed) || v.definition.guard === nothing, g_rmw.values)
    ex_rmw = prepare(trace(rmw_write!, copy(C0), Int32[2, 2, 5]), copy(C0), Int32[2, 2, 5];
        target = T.CPUTarget())
    @test isempty(ex_rmw.storage.donated) && length(ex_rmw.storage.staged) == 1
    @test outputs(execute!(ex_rmw)) == rmw_write!(copy(C0), Int32[2, 2, 5])

    # AD through a masked write: unique keys and uniform-c repeated keys (idle + padded).
    function masked_loss(K, x, idx, c, w)
        K2 = copy(K)
        K2[:, idx] = ifelse.(reshape(c, 1, :), x, K2[:, idx])
        sum(K2 .* w)
    end
    K_ad = Float64.(data(4, 10))
    x_ad = Float64.(data(4, 3; scale = 0.5))
    w_ad = Float64.(data(4, 10; scale = 0.8))
    c_ad = Bool[true, false, true]
    idx_ad = Int32[2, 5, 8]
    l_ad, (gK, gx) = compile((K, x) -> Tempest.withgradient((a, b) -> masked_loss(a, b, idx_ad, c_ad, w_ad), K, x), K_ad, x_ad)(K_ad, x_ad)
    @test l_ad ≈ masked_loss(K_ad, x_ad, idx_ad, c_ad, w_ad) rtol = 1e-12
    expected_gK = copy(w_ad)
    expected_gK[:, [2, 8]] .= 0.0
    expected_gx = hcat(w_ad[:, 2], zeros(4), w_ad[:, 8])
    @test gK ≈ expected_gK rtol = 1e-12
    @test gx ≈ expected_gx rtol = 1e-12

    # Uniform-c repeated keys (B = 2, T = 4: seq 1 padded at tail, seq 2 idle).
    K_kv = Float64.(data(2, 2, 8, 2))
    x_kv = Float64.(data(2, 2, 4, 2; scale = 0.4))
    w_kv = Float64.(data(2, 2, 8, 2; scale = 0.7))
    pos_kv = Int32[3 0; 4 0; 0 0; 0 0]
    kv_loss(K, x) = (K2 = copy(K); masked_kv_write!(K2, x, pos_kv; ring = true); sum(K2 .* w_kv))
    l_kv, (gK_kv, gx_kv) = compile((K, x) -> Tempest.withgradient(kv_loss, K, x), K_kv, x_kv)(K_kv, x_kv)
    @test l_kv ≈ kv_loss(K_kv, x_kv) rtol = 1e-12
    dK = Float64.(data(2, 2, 8, 2; scale = 0.3))
    dx = Float64.(data(2, 2, 4, 2; scale = 0.3))
    ε = 1e-6
    @test sum(gK_kv .* dK) ≈ (kv_loss(K_kv .+ ε .* dK, x_kv) - kv_loss(K_kv .- ε .* dK, x_kv)) / (2ε) rtol = 1e-6
    @test sum(gx_kv .* dx) ≈ (kv_loss(K_kv, x_kv .+ ε .* dx) - kv_loss(K_kv, x_kv .- ε .* dx)) / (2ε) rtol = 1e-6
    # Idle sequence (b = 2) passes full gradient through cache and zero through x.
    @test gK_kv[:, :, :, 2] ≈ w_kv[:, :, :, 2] rtol = 1e-12
    @test gx_kv[:, :, :, 2] == zeros(2, 2, 4)

    # Guard reading an array the program then updates in place: must not overwrite
    # `flags` before the guard reads it (both direct and gathered guard).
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
    let cache0 = zeros(Float32, 8), x0 = ones(Float32, 4), idx0 = Int32[2, 4, 6, 8],
        flags0 = Float32[0, 1, 0, 1], perm0 = Int32[4, 3, 2, 1]
        c_ref, f_ref = copy(cache0), copy(flags0)
        guard_reads_updated!(c_ref, x0, idx0, f_ref)
        c_got, f_got = copy(cache0), copy(flags0)
        compile(guard_reads_updated!, c_got, x0, idx0, f_got; target = T.CPUTarget())(c_got, x0, idx0, f_got)
        @test c_got == c_ref
        @test f_got == f_ref

        c_ref2, f_ref2 = copy(cache0), copy(flags0)
        guard_gathers_updated!(c_ref2, x0, idx0, f_ref2, perm0)
        c_got2, f_got2 = copy(cache0), copy(flags0)
        compile(guard_gathers_updated!, c_got2, x0, idx0, f_got2, perm0; target = T.CPUTarget())(c_got2, x0, idx0, f_got2, perm0)
        @test c_got2 == c_ref2
        @test f_got2 == f_ref2
    end

    # Guard reading the cache itself must stay staged (cannot overwrite in place).
    function guard_reads_cache!(cache, x, idx)
        c = cache[idx] .> 0.0f0
        cache[idx] = ifelse.(c, x, cache[idx])
        cache
    end
    let cache0 = Float32[-1, 2, -3, 4, -5, 6, -7, 8], x0 = Float32[10, 20, 30, 40], idx0 = Int32[2, 4, 6, 8]
        ex_grc = prepare(trace(guard_reads_cache!, copy(cache0), x0, idx0), copy(cache0), x0, idx0;
            target = T.CPUTarget())
        @test isempty(ex_grc.storage.donated) && length(ex_grc.storage.staged) == 1
        @test outputs(execute!(ex_grc)) == guard_reads_cache!(copy(cache0), x0, idx0)
    end

    # Fallback read taken from an older version of the cache (before an intervening write)
    # must NOT be recognized as a masked write and must stay staged.
    function older_fallback!(cache, x, y, idx, jdx, c)
        fb = cache[idx]
        cache[jdx] = y
        cache[idx] = ifelse.(c, x, fb)
        cache
    end
    let cache0 = Float32[1, 2, 3, 4, 5, 6, 7, 8], x0 = Float32[10, 20, 30], y0 = Float32[100, 200, 300],
        idx0 = Int32[2, 4, 6], jdx0 = Int32[4, 5, 6], c0 = Bool[true, false, true]
        p_old = trace(older_fallback!, copy(cache0), x0, y0, idx0, jdx0, c0)
        g_old = C.lower(p_old)
        @test all(v -> !(v.definition isa C.Keyed) || v.definition.guard === nothing, g_old.values)
        ex_old = prepare(p_old, copy(cache0), x0, y0, idx0, jdx0, c0; target = T.CPUTarget())
        @test isempty(ex_old.storage.donated) && length(ex_old.storage.staged) == 1
        @test outputs(execute!(ex_old)) == older_fallback!(copy(cache0), x0, y0, idx0, jdx0, c0)
    end

    # Guarded Update invariant: static indices cannot be guarded.
    @test_throws ArgumentError C.Update((1:4,), true)

    # Defect B: repeated keys with mixed guards — forward, both interpreters,
    # and pullback follow one rule (inactive elements skipped; last active wins
    # in order on CPU/interpreters).
    @testset "repeated keys with mixed guards (CPU & both interpreters)" begin
        function rep_loss(K, x, idx, c, w)
            K2 = copy(K)
            K2[idx] = ifelse.(c, x, K2[idx])
            sum(K2 .* w)
        end
        function rep_loss_swapped(K, x, idx, c, w)
            K2 = copy(K)
            K2[idx] = ifelse.(c, K2[idx], x)
            sum(K2 .* w)
        end
        K0 = zeros(Float64, 3)
        x0 = [10.0, 20.0]
        w0 = [1.0, 2.0, 3.0]
        idx0 = Int32[2, 2]
        cases = [
            (Bool[true, false],  20.0, [1.0, 0.0, 3.0], [2.0, 0.0]),
            (Bool[false, true],  40.0, [1.0, 0.0, 3.0], [0.0, 2.0]),
            (Bool[false, false],  0.0, [1.0, 2.0, 3.0], [0.0, 0.0]),
            (Bool[true, true],   40.0, [1.0, 0.0, 3.0], [0.0, 2.0]),
        ]
        ε = 1e-6
        dK = [0.3, -0.7, 0.5]
        dx = [0.4, -0.9]
        for (c0, want_val, want_gK, want_gx) in cases
            fwd = compile(rep_loss, K0, x0, idx0, c0, w0; target = T.CPUTarget())
            prog = trace(rep_loss, K0, x0, idx0, c0, w0)
            @test any(n -> n.op isa C.Update && n.op.guarded, prog.nodes)
            @test interpret(prog, K0, x0, idx0, c0, w0) == want_val
            @test only(C.interpret(C.lower(prog), K0, x0, idx0, c0, w0)) == want_val
            @test fwd(K0, x0, idx0, c0, w0) == want_val

            ival, igK, igx, _, _, _ = interpret(differentiate(prog), K0, x0, idx0, c0, w0)
            @test ival == want_val
            @test igK == want_gK
            @test igx == want_gx

            wg = compile((K, x, idx, c, w) -> Tempest.withgradient((a, b) -> rep_loss(a, b, idx, c, w), K, x),
                K0, x0, idx0, c0, w0; target = T.CPUTarget())
            val, (gK, gx) = wg(K0, x0, idx0, c0, w0)
            @test val == want_val
            @test gK == want_gK
            @test gx == want_gx
            # Central finite differences through the compiled forward.
            @test sum(gK .* dK) ≈ (fwd(K0 .+ ε .* dK, x0, idx0, c0, w0) - fwd(K0 .- ε .* dK, x0, idx0, c0, w0)) / (2ε) rtol = 1e-6 atol = 1e-10
            @test sum(gx .* dx) ≈ (fwd(K0, x0 .+ ε .* dx, idx0, c0, w0) - fwd(K0, x0 .- ε .* dx, idx0, c0, w0)) / (2ε) rtol = 1e-6 atol = 1e-10

            # Swapped branch with negated guard matches identically.
            c_sw = .!c0
            fwd_sw = compile(rep_loss_swapped, K0, x0, idx0, c_sw, w0; target = T.CPUTarget())
            wg_sw = compile((K, x, idx, c, w) -> Tempest.withgradient((a, b) -> rep_loss_swapped(a, b, idx, c, w), K, x),
                K0, x0, idx0, c_sw, w0; target = T.CPUTarget())
            val_sw, (gK_sw, gx_sw) = wg_sw(K0, x0, idx0, c_sw, w0)
            @test fwd_sw(K0, x0, idx0, c_sw, w0) == want_val
            @test val_sw == want_val
            @test gK_sw == want_gK
            @test gx_sw == want_gx
        end

        # Multi-slot mix of repeated-mixed, repeated-all-false, and unique keys.
        Km = Float64[1, 2, 3, 4, 5, 6]
        xm = Float64[10, 20, 30, 40, 50]
        wm = Float64[0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
        idxm = Int32[2, 2, 4, 4, 5]
        cm = Bool[true, false, false, false, true]
        fwd_m = compile(rep_loss, Km, xm, idxm, cm, wm; target = T.CPUTarget())
        prog_m = trace(rep_loss, Km, xm, idxm, cm, wm)
        @test any(n -> n.op isa C.Update && n.op.guarded, prog_m.nodes)
        @test interpret(prog_m, Km, xm, idxm, cm, wm) ≈ fwd_m(Km, xm, idxm, cm, wm) rtol = 1e-12
        @test only(C.interpret(C.lower(prog_m), Km, xm, idxm, cm, wm)) ≈ fwd_m(Km, xm, idxm, cm, wm) rtol = 1e-12
        val_m, (gKm, gxm) = compile((K, x, idx, c, w) -> Tempest.withgradient((a, b) -> rep_loss(a, b, idx, c, w), K, x),
            Km, xm, idxm, cm, wm; target = T.CPUTarget())(Km, xm, idxm, cm, wm)
        @test val_m ≈ fwd_m(Km, xm, idxm, cm, wm) rtol = 1e-12
        dKm = Float64[0.2, -0.3, 0.4, -0.5, 0.6, -0.7]
        dxm = Float64[-0.1, 0.8, -0.2, 0.5, -0.4]
        @test sum(gKm .* dKm) ≈ (fwd_m(Km .+ ε .* dKm, xm, idxm, cm, wm) - fwd_m(Km .- ε .* dKm, xm, idxm, cm, wm)) / (2ε) rtol = 1e-6
        @test sum(gxm .* dxm) ≈ (fwd_m(Km, xm .+ ε .* dxm, idxm, cm, wm) - fwd_m(Km, xm .- ε .* dxm, idxm, cm, wm)) / (2ε) rtol = 1e-6
    end

    # Masked-write recognition must preserve derivatives: never look through
    # `stopgrad` or `Stated` maps (`@scalar_rule`, e.g. `NNlib.relu`).
    @testset "recognition preserves stopgrad and stated derivatives" begin
        floor0_test(x) = ifelse(x < 0, zero(x), x)
        ChainRulesCore.@scalar_rule floor0_test(x) 2.0

        K0 = [1.0, -2.0, 0.0, 4.0, 0.0]
        x0 = [10.0, 20.0, 30.0, 40.0]
        w0 = [1.0, 2.0, 3.0, 4.0, 5.0]
        idx0 = Int32[2, 3, 4, 5]
        c0 = Bool[true, false, true, false]
        on = falses(5); on[idx0[c0]] .= true
        wr = falses(5); wr[idx0] .= true
        zero_or(g, n) = g === nothing ? zeros(n) : collect(g)

        cases = (
            ("plain masked write",
                (K, x, idx, c, w) -> (K2 = copy(K); K2[idx] = ifelse.(c, x, K2[idx]); sum(K2 .* w)),
                ifelse.(on, 0.0, w0), ifelse.(c0, w0[idx0], 0.0), 1),
            ("stopgrad around new value only",
                (K, x, idx, c, w) -> (K2 = copy(K); K2[idx] = ifelse.(c, Tempest.stopgrad(x), K2[idx]); sum(K2 .* w)),
                ifelse.(on, 0.0, w0), zeros(4), 1),
            ("stopgrad around whole written value",
                (K, x, idx, c, w) -> (K2 = copy(K); K2[idx] = Tempest.stopgrad(ifelse.(c, x, K2[idx])); sum(K2 .* w)),
                ifelse.(wr, 0.0, w0), zeros(4), 0),
            ("stopgrad around read-back",
                (K, x, idx, c, w) -> (K2 = copy(K); K2[idx] = ifelse.(c, x, Tempest.stopgrad(K2[idx])); sum(K2 .* w)),
                ifelse.(wr, 0.0, w0), ifelse.(c0, w0[idx0], 0.0), 0),
            ("relu in place (NNlib stated derivative)",
                (K, x, idx, c, w) -> (K2 = copy(K); K2[idx] = NNlib.relu.(K2[idx]); sum(K2 .* w) + 0.0 * sum(x)),
                [1.0, 0.0, 0.0, 4.0, 0.0], zeros(4), 0),
            ("custom @scalar_rule in place",
                (K, x, idx, c, w) -> (K2 = copy(K); K2[idx] = floor0_test.(K2[idx]); sum(K2 .* w) + 0.0 * sum(x)),
                [1.0, 4.0, 6.0, 8.0, 10.0], zeros(4), 0),
        )
        for (name, f, wantK, wantx, want_guarded) in cases
            prog = trace(f, K0, x0, idx0, c0, w0)
            @test count(n -> n.op isa C.Update && n.op.guarded, prog.nodes) == want_guarded
            # Entry point 1: differentiate(trace(...))
            r = interpret(differentiate(prog), K0, x0, idx0, c0, w0)
            @test r[1] == f(K0, x0, idx0, c0, w0)
            @test zero_or(r[2], 5) == wantK
            @test zero_or(r[3], 4) == wantx
            # Entry point 2: compiled Tempest.withgradient
            wg = compile((K, x, idx, c, w) -> Tempest.withgradient((a, b) -> f(a, b, idx, c, w), K, x),
                K0, x0, idx0, c0, w0; target = T.CPUTarget())
            l, (gK, gx) = wg(K0, x0, idx0, c0, w0)
            @test l == f(K0, x0, idx0, c0, w0)
            @test zero_or(gK, 5) == wantK
            @test zero_or(gx, 4) == wantx
        end
    end

    @testset "multi-write and multi-array kernel-cycle shapes (value and gradient)" begin
        A0 = Float64[1, 2, 3, 4, 5, 6, 7, 8]
        B0 = Float64[8, 7, 6, 5, 4, 3, 2, 1]
        D0 = Float64[3, 1, 4, 1, 5, 9, 2, 6]
        x0, y0, z0 = Float64[10, 20, 30], Float64[40, 50, 60], Float64[70, 80, 90]
        w0 = Float64[1, 2, 3, 4, 5, 6, 7, 8]
        i1, i2, i3 = Int32[2, 4, 5], Int32[4, 5, 6], Int32[5, 6, 8]
        c1, c2, c3 = Bool[true, false, true], Bool[false, true, true], Bool[true, true, false]
        total(A, B, D, w) = sum(A .* w) + 2 * sum(B .* w) + 3 * sum(D .* w)
        floats = (A0, B0, D0, x0, y0, z0)
        fixed = (w0, i1, i2, i3, c1, c2, c3)
        function coord_diffs(f)
            map(eachindex(floats)) do k
                map(eachindex(floats[k])) do j
                    up = map(copy, floats); up[k][j] += 1.0
                    dn = map(copy, floats); dn[k][j] -= 1.0
                    (f(up..., fixed...) - f(dn..., fixed...)) / 2
                end
            end
        end
        shapes = (
            "masked, 2 arrays, opposite orders" => (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A, B = copy(A), copy(B)
                A[i1] = ifelse.(c1, x, A[i1]); A[i2] = ifelse.(c2, y, A[i2])
                B[i2] = ifelse.(c2, y, B[i2]); B[i1] = ifelse.(c1, x, B[i1])
                total(A, B, D, w)
            end,
            "2 masked writes in a row, 1 array" => (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A = copy(A)
                A[i1] = ifelse.(c1, x, A[i1]); A[i2] = ifelse.(c2, 2 .* x, A[i2])
                total(A, B, D, w)
            end,
            "3 masked writes in a row, 1 array" => (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A = copy(A)
                A[i1] = ifelse.(c1, x, A[i1]); A[i2] = ifelse.(c2, y, A[i2]); A[i3] = ifelse.(c3, x, A[i3])
                total(A, B, D, w)
            end,
            "same 2 masked writes into 2 arrays, same order" => (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A, B = copy(A), copy(B)
                A[i1] = ifelse.(c1, x, A[i1]); A[i2] = ifelse.(c2, y, A[i2])
                B[i1] = ifelse.(c1, x, B[i1]); B[i2] = ifelse.(c2, y, B[i2])
                total(A, B, D, w)
            end,
            "plain, 3 arrays, rotating orders" => (A, B, D, x, y, z, w, i1, i2, i3, c1, c2, c3) -> begin
                A, B, D = copy(A), copy(B), copy(D)
                A[i1] = x; A[i2] = y; A[i3] = z
                B[i2] = y; B[i3] = z; B[i1] = x
                D[i3] = z; D[i1] = x; D[i2] = y
                total(A, B, D, w)
            end,
        )
        for (name, f) in shapes
            want = f(floats..., fixed...)
            wantg = coord_diffs(f)
            args = (map(copy, floats)..., fixed...)
            @test compile(f, args...; target = T.CPUTarget())(args...) == want
            wg = compile((A, B, D, x, y, z, rest...) -> Tempest.withgradient((a, b, d, u, v, t) -> f(a, b, d, u, v, t, rest...), A, B, D, x, y, z),
                args...; target = T.CPUTarget())
            l, gs = wg(args...)
            @test l == want
            for k in eachindex(floats)
                got_g = gs[k] === nothing ? zeros(Float64, length(floats[k])) : collect(gs[k])
                @test got_g == wantg[k]
            end
        end
    end
end

@testset "splitting keyed writes out of ordering cycles" begin
    # 1. Read-first reproducer (plain and masked): a reduction kernel computes
    # the written value `y` (like Inkling-2's `clip(k)`), a reader consumes
    # both the old cache `K` and `y` before the write, and the write joins `y`'s
    # reduction group during grouping. `split_keyed_cycles` separates the write
    # into its own kernel so `K` is written in place.
    function read_first_plain!(K, x, idx)
        s = sum(abs2, x; dims = 1)
        y = x .* (1.0 ./ (sqrt.(s) .+ 1.0))
        out = sum(K) + sum(y)
        K[:, idx] = y
        out
    end
    function read_first_masked!(K, x, idx, flag)
        s = sum(abs2, x; dims = 1)
        y = x .* (1.0 ./ (sqrt.(s) .+ 1.0))
        out = sum(K) + sum(y)
        c = flag .> 0.0
        K[:, idx] = ifelse.(reshape(c, 1, :), y, K[:, idx])
        out
    end
    K0 = reshape(collect(1.0:48.0), 4, 12)
    x0 = reshape(collect(0.5:0.5:6.0), 4, 3)
    idx0 = Int32[2, 5, 9]
    flag0 = [1.0, 0.0, 1.0]

    for (f!, args) in ((read_first_plain!, (copy(K0), x0, idx0)),
                       (read_first_masked!, (copy(K0), x0, idx0, flag0)))
        ref = map(copy, args)
        want = f!(ref...)
        got_args = map(copy, args)
        ex = prepare(trace(f!, map(copy, args)...), got_args...; target = T.CPUTarget(), point = true)
        @test length(ex.storage.donated) == 1 && isempty(ex.storage.staged)
        @test length(ex.storage.overwrites) == 1
        @test only(outputs(execute!(ex))) == want
        @test got_args[1] == ref[1]
    end

    # 2. Two-device programs (as `test/plan/devices.jl` places them) where a
    # reader of the contents is on the other stream (a crossing `(1, 2)`).
    # 2a. Cross-stream reader of `K` (device 1 -> device 2) does not run before
    # the split write kernel (even when it feeds another member of `k` via a
    # return crossing): splitting is rejected by `can_run_after_readers` on the
    # split kernel, so `K` stays staged and the write stays in its group.
    function cross_stream_blocks!(K, x, idx, w2)
        # `w2` is large on device 2 so min-cut crosses `K` (4×12) to device 2
        # on stream `(1, 2)` rather than `w2` (4×12×8) to device 1.
        c2 = sum(reshape(K, 4, 12, 1) .* w2)
        s = sum(abs2, x; dims = 1)
        y = x .* (1.0 ./ (sqrt.(s) .+ 1.0))
        # Another output in `s`'s kernel depends on `c2` (so `c2` precedes the
        # fused kernel `k`, but NOT the split kernel for `K[:, idx] = y`!).
        z = y .+ c2
        r1 = sum(K) + sum(z) + sum(abs2, z)
        K[:, idx] = y
        r1
    end
    w2 = reshape(collect(0.25:0.25:(4 * 12 * 8 * 0.25)), 4, 12, 8)
    prog_cs = trace(cross_stream_blocks!, copy(K0), x0, idx0, w2)
    g_cs = C.with_devices(C.rewrite(C.lower(prog_cs)), [1, 1, 1, 2])
    p_cs = C.verify(C.plan(g_cs))
    kv_cs = only(v for (v, val) in enumerate(p_cs.graph.values) if val.definition isa C.Keyed)
    in_arg = findfirst(v -> v.definition isa C.Input && v.definition.argument == 1, p_cs.graph.values)
    # Confirm `K` actually crosses to device 2 (reader on stream `(1, 2)`).
    @test any(c -> C.crossing(p_cs.graph, c) && p_cs.graph.values[c].definition.operand.value == in_arg, eachindex(p_cs.graph.values))
    k_cs = p_cs.owner[kv_cs]
    # Because the cross-stream reader does not precede the split kernel, the
    # write is NOT split out of its multi-member group and `K` stays staged.
    @test length(C.members(p_cs.groups[k_cs])) > 1
    q_cs, _, st_cs = C.storage(p_cs, [kv_cs => in_arg])
    @test C.verify(q_cs, st_cs) === q_cs
    @test isempty(st_cs.donated) && st_cs.staged == [kv_cs => in_arg]
    ref_cs = copy(K0)
    want_cs = cross_stream_blocks!(ref_cs, x0, idx0, w2)
    @test only(C.execute(q_cs, copy(K0), x0, idx0, w2)[1]) ≈ want_cs

    # 2b. Cross-stream reader of `K` DOES precede the write through the write's
    # own reads (`K` crosses to device 2 -> feeds `u` -> `y` -> `K[:, idx] = y`),
    # while a same-stream reader causes a cycle with `y`'s kernel: splitting
    # succeeds and `K` goes in place.
    function cross_stream_precedes!(K, x, idx, w2)
        c2 = sum(reshape(K, 4, 12, 1) .* w2)
        u = x .+ c2
        s = sum(abs2, u; dims = 1)
        y = u .* (1.0 ./ (sqrt.(s) .+ 1.0))
        r1 = sum(K) + sum(y) + sum(abs2, y)
        K[:, idx] = y
        r1
    end
    prog_cp = trace(cross_stream_precedes!, copy(K0), x0, idx0, w2)
    g_cp = C.with_devices(C.rewrite(C.lower(prog_cp)), [1, 1, 1, 2])
    p_cp = C.verify(C.plan(g_cp))
    kv_cp = only(v for (v, val) in enumerate(p_cp.graph.values) if val.definition isa C.Keyed)
    in_arg_cp = findfirst(v -> v.definition isa C.Input && v.definition.argument == 1, p_cp.graph.values)
    @test any(c -> C.crossing(p_cp.graph, c) && p_cp.graph.values[c].definition.operand.value == in_arg_cp, eachindex(p_cp.graph.values))
    q_cp, _, st_cp = C.storage(p_cp, [kv_cp => in_arg_cp])
    @test C.verify(q_cp, st_cp) === q_cp
    @test st_cp.donated == [kv_cp => in_arg_cp] && isempty(st_cp.staged)
    ref_cp = copy(K0)
    want_cp = cross_stream_precedes!(ref_cp, x0, idx0, w2)
    @test only(C.execute(q_cp, copy(K0), x0, idx0, w2)[1]) ≈ want_cp

    # 3. `split_keyed_cycles` never mutates `p.stored`: a fold whose term
    # reaches an unstored fold of its kernel without passing a stored value
    # stays where it is. In `passes`, `trim_outputs!` already keeps every
    # primary fold read by a `Keyed` fold stored (for `keyed_kernels` to load),
    # so we test both: (a) a program where `K[:, idx] = x .+ s` reads `s`
    # directly (confirming `trim_outputs!` kept `s` stored and `K` goes in
    # place without changing `stored`), and (b) calling `split_keyed_cycles`
    # when `s` is marked unstored (confirming the fold stays in its kernel and
    # `stored` stays false).
    function reads_primary_fold!(K, x, idx)
        s = sum(abs2, x; dims = 1)
        y = x .* s
        out = sum(K' * y) + sum(K' * (2.0 .* y))
        K[:, idx] = x .+ s
        out
    end
    ref_u = copy(K0)
    want_u = reads_primary_fold!(ref_u, x0, idx0)
    got_u = copy(K0)
    ex_u = prepare(trace(reads_primary_fold!, copy(K0), x0, idx0), got_u, x0, idx0; target = T.CPUTarget(), point = true)
    @test length(ex_u.storage.donated) == 1 && isempty(ex_u.storage.staged)
    @test only(outputs(execute!(ex_u))) ≈ want_u
    @test got_u == ref_u

    # Build the pre-split grouped plan and mark the primary fold `s` unstored to
    # exercise the rule-3 guard directly.
    g_u = C.with_stored_results(C.rewrite(C.lower(trace(reads_primary_fold!, copy(K0), x0, idx0))))
    up_u = C.ancestors(g_u)
    st_u = C.storing(C.Resolution(g_u, Dict{Int, Int}(), g_u, up_u))
    gr_u = C.Grounds(g_u, st_u, up_u)
    grp_u = C.formation(gr_u, C.Plain(C.Kernels(copy(st_u.stored), up_u)), Vector{Int}[], st_u.riders)
    C.trim_outputs!(gr_u, grp_u.kernels)
    p_pre = C.order_plan(gr_u, grp_u.kernels)
    kv_u = only(v for (v, val) in enumerate(p_pre.graph.values) if val.definition isa C.Keyed)
    k_u = p_pre.owner[kv_u]
    s_u = only(r for r in p_pre.groups[k_u].reductions if r != kv_u)
    stored_unstored = copy(p_pre.stored)
    stored_unstored[s_u] = false
    p_unstored = C.Plan(p_pre.graph, stored_unstored, p_pre.groups, p_pre.owner)
    @test C.reaches_unstored_fold(p_unstored.graph, p_unstored.stored, p_unstored.groups[k_u], kv_u)
    p_after = C.split_keyed_cycles(gr_u, p_unstored)
    @test p_after === p_unstored
    @test !p_after.stored[s_u]
    @test length(C.members(p_after.groups[p_after.owner[kv_u]])) > 1
end

@testset "MaxFold by key as a graph value" begin
    function run_graph_cpu(g::C.IndexGraph, args...)
        target = T.CPUTarget()
        d = C.Decider(target, g)
        dec = C.reach!(d; settle = false)
        p = dec.plan
        buffers = Vector{Any}(undef, length(p.graph.values))
        for (v, val) in enumerate(p.graph.values)
            if val.definition isa C.Input
                buffers[v] = C.upload(target, vec(collect(args[val.definition.argument])))
            elseif val.definition isa C.ConstantArray
                buffers[v] = C.upload(target, vec(collect(val.definition.data)))
            elseif p.stored[v]
                buffers[v] = C.allocate(target, val.eltype, C.storage_length(val))
            end
        end
        res = C.Resources(target)
        for (g_k, dec_k) in zip(p.groups, dec.decisions)
            launch, _, _ = C.build_group(d, p, g_k, dec_k, buffers, res)
            launch()
        end
        [reshape(Array(buffers[o.value]), dims) for (o, dims) in zip(p.graph.results, p.graph.result_dims)]
    end

    function make_max_keyed_graph(::Type{E}, L::Int, N::Int; guarded::Bool = false, into_mode::Symbol = :literal) where {E <: Integer}
        vals = C.Value[
            C.Value(C.Input(1), (N,), E, false),
            C.Value(C.Input(2), (N,), Int32, false),
        ]
        args = Int[1, 2]
        guard = nothing
        if guarded
            push!(vals, C.Value(C.Input(length(args) + 1), (N,), Bool, false))
            push!(args, length(vals))
            guard = C.Read(length(vals), (C.var(1),))
        end
        into = if into_mode === :none
            nothing
        elseif into_mode === :literal
            C.Literal(zero(E))
        else
            push!(vals, C.Value(C.Input(length(args) + 1), (L,), E, false))
            push!(args, length(vals))
            C.Read(length(vals), (C.var(1),))
        end
        dom = C.Domain((N,))
        key_expr = C.add(C.normalize(0, (C.Indirect(2, (C.var(1),), 1, L) => 1,), dom), -1, dom)
        push!(vals, C.Value(C.Keyed(C.MaxFold(), C.Read(1, (C.var(1),)), (N,), (key_expr,), into, guard), (L,), E, false))
        out_id = length(vals)
        C.IndexGraph(vals, args, C.Operand[C.Read(out_id, (C.var(1),))], Tuple[(L,)], Bool[false], DataType[E])
    end

    rng = Random.MersenneTwister(31)
    L, N = 8, 25
    idx = Int32.(rand(rng, 1:L, N))
    c = rand(rng, Bool, N)
    for E in (Int32, Int64), guarded in (false, true), into_mode in (:none, :literal, :read)
        x = E.(rand(rng, -50:50, N))
        init = E.(rand(rng, -20:20, L))
        g = make_max_keyed_graph(E, L, N; guarded, into_mode)
        in_args = Any[x, idx]
        guarded && push!(in_args, c)
        into_mode === :read && push!(in_args, init)
        want = into_mode === :none ? fill(typemin(E), L) : into_mode === :literal ? zeros(E, L) : copy(init)
        for j in 1:N
            guarded && !c[j] && continue
            want[idx[j]] = max(want[idx[j]], x[j])
        end
        @test only(C.interpret(g, in_args...)) == want
        @test only(C.execute(C.verify(C.plan(g)), in_args...)) == want
        @test only(run_graph_cpu(g, in_args...)) == want
    end
end

@testset "order_keyed_writes" begin
    max_keyed_values(g::C.IndexGraph) = [v for v in g.values if v.definition isa C.Keyed && v.definition.fold isa C.MaxFold]

    # 1. Provably injective writes stay untouched (exact same IndexGraph returned).
    single!(A, x, idx) = (A[idx] = x; A)
    g_single = C.rewrite(C.lower(trace(single!, zeros(8), [1.0], Int32[3])))
    @test C.order_keyed_writes(g_single) === g_single

    const_unique!(A, x) = (A[Int32[5, 2, 7]] = x; A)
    g_const = C.rewrite(C.lower(trace(const_unique!, zeros(8), [1.0, 2.0, 3.0])))
    @test C.order_keyed_writes(g_const) === g_const

    # Packed per-batch single-slot write (Inkling-2 (1, 8) decode shape).
    function per_batch_decode!(K, x, slot, active)
        Dh, Hkv, L, B = size(K)
        fb = reshape(reshape(K, Dh, Hkv, L * B)[:, :, slot .+ (0:L:((B - 1) * L))], Dh, Hkv, 1, B)
        vals = ifelse.(reshape(active, 1, 1, 1, B), x, fb)
        for b in axes(slot, 1)
            K[:, :, slot[b:b], b:b] = vals[:, :, :, b:b]
        end
        K
    end
    g_decode = C.rewrite(C.lower(trace(per_batch_decode!, zeros(Float32, 4, 2, 16, 8), ones(Float32, 4, 2, 1, 8),
        Int32.(1:8), fill(true, 8))))
    @test C.order_keyed_writes(g_decode) === g_decode

    # 2. Non-injective writes: winner-axis closure and exact semantics.
    rng = Random.MersenneTwister(41)
    A2 = zeros(Float64, 4, 6)
    x2 = randn(rng, 4, 12)
    idx2 = Int32.(rand(rng, 1:6, 12))
    col_write!(A, x, idx) = (A[:, idx] = x; A)
    g_col = C.rewrite(C.lower(trace(col_write!, copy(A2), x2, idx2)))
    g_col_ord = C.order_keyed_writes(g_col)
    m_col = max_keyed_values(g_col_ord)
    @test length(m_col) == 1
    @test only(m_col).dims == (6,) # row axis dropped from winner!
    @test first(C.interpret(g_col_ord, copy(A2), x2, idx2)) == first(C.interpret(g_col, copy(A2), x2, idx2))

    # Guard varying along non-indexed row axis: closure keeps both axes in winner.
    c2d = rand(rng, Bool, 4, 12)
    row_guard!(A, x, idx, c) = (A[:, idx] = ifelse.(c, x, A[:, idx]); A)
    g_rg = C.rewrite(C.lower(trace(row_guard!, copy(A2), x2, idx2, c2d)))
    g_rg_ord = C.order_keyed_writes(g_rg)
    m_rg = max_keyed_values(g_rg_ord)
    @test length(m_rg) == 1
    @test only(m_rg).dims == (4, 6) # row axis kept because guard mentions it!
    @test first(C.interpret(g_rg_ord, copy(A2), x2, idx2, c2d)) == first(C.interpret(g_rg, copy(A2), x2, idx2, c2d))

    # Per-batch repeated slots: kept key formula mentions batch axis -> batch kept in winner.
    function batch_repeat!(A, x, slots)
        for b in axes(slots, 2)
            A[:, slots[:, b], b:b] = x[:, :, b:b]
        end
        A
    end
    A3 = zeros(Float64, 2, 6, 3)
    x3 = randn(rng, 2, 10, 3)
    s3 = Int32.(rand(rng, 1:6, 10, 3))
    g_br = C.rewrite(C.lower(trace(batch_repeat!, copy(A3), x3, s3)))
    g_br_ord = C.order_keyed_writes(g_br)
    m_br = max_keyed_values(g_br_ord)
    @test length(m_br) == 1
    @test prod(only(m_br).dims) == 18 # 6 slots x 3 batches, row axis dropped
    @test first(C.interpret(g_br_ord, copy(A3), x3, s3)) == batch_repeat!(copy(A3), x3, s3)

    # Constant key (empty kept_dest): winner uses (1,) and still lands last active element.
    const_collide!(A, x, c) = (A[Int32[2, 2, 2, 2]] = ifelse.(c, x, A[Int32[2, 2, 2, 2]]); A)
    g_cc = C.rewrite(C.lower(trace(const_collide!, zeros(4), [1.0, 2.0, 3.0, 4.0], [true, false, true, false])))
    g_cc_ord = C.order_keyed_writes(g_cc)
    @test length(max_keyed_values(g_cc_ord)) == 1
    @test only(max_keyed_values(g_cc_ord)).dims == (1,)
    @test first(C.interpret(g_cc_ord, zeros(4), [1.0, 2.0, 3.0, 4.0], [true, false, true, false])) == [0.0, 3.0, 0.0, 0.0]

    # 3. Identical winners computed once (CSE), both direct and structurally equivalent (K & V).
    function kv_pair!(K, V, x, y, pos)
        L = size(K, 2)
        c1 = pos .> Int32(0)
        s1 = ifelse.(c1, mod.(pos .- Int32(1), Int32(L)) .+ Int32(1), Int32(1))
        K[:, s1] = ifelse.(reshape(c1, 1, :), x, K[:, s1])
        c2 = pos .> Int32(0)
        s2 = ifelse.(c2, mod.(pos .- Int32(1), Int32(L)) .+ Int32(1), Int32(1))
        V[:, s2] = ifelse.(reshape(c2, 1, :), y, V[:, s2])
        (K, V)
    end
    pos_kv = Int32[1, 0, 3, 1, 0, 3]
    g_kv = C.rewrite(C.lower(trace(kv_pair!, zeros(4, 6), zeros(4, 6), randn(rng, 4, 6), randn(rng, 4, 6), pos_kv)))
    g_kv_ord = C.order_keyed_writes(g_kv)
    @test length(max_keyed_values(g_kv_ord)) == 1
    @test C.interpret(g_kv_ord, zeros(4, 6), zeros(4, 6), x2[:, 1:6], x2[:, 7:12], pos_kv) ==
          C.interpret(g_kv, zeros(4, 6), zeros(4, 6), x2[:, 1:6], x2[:, 7:12], pos_kv)

    # 4. `landed` in `pullback(op::Update)` becomes a single MaxFold directly.
    function rep_loss(K, x, idx, c, w)
        K2 = copy(K)
        K2[:, idx] = ifelse.(reshape(c, 1, :), x, K2[:, idx])
        sum(K2 .* w)
    end
    c12 = rand(rng, Bool, 12)
    w2 = randn(rng, 4, 6)
    g_ad = C.rewrite(C.lower(C.differentiate(trace(rep_loss, copy(A2), x2, idx2, c12, w2))))
    g_ad_ord = C.order_keyed_writes(g_ad)
    # 1 MaxFold for forward winner (shape (6,)), 1 MaxFold for backward `landed` (shape (4, 6)) — no extra winner for `landed`.
    # Plus backward zeroing write of contents shares the exact same (key, iter, guard) as forward!
    ms_ad = max_keyed_values(g_ad_ord)
    @test length(ms_ad) == 2
    @test sort([m.dims for m in ms_ad]; by = length) == [(6,), (4, 6)]
    @test C.interpret(g_ad_ord, copy(A2), x2, idx2, c12, w2) == C.interpret(g_ad, copy(A2), x2, idx2, c12, w2)
end
