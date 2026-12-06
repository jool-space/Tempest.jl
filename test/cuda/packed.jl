# Bit-packed storage: per-value bit widths, shared bit layout tested against
# BitPacking (1-, 4-, 6-bit), dense vs packed narrow types, NarrowArray{Bool},
# packed output refusal via prototype broadcast, and cuTile NarrowMatrix
# FP4/FP8 kernels with gather, stride, odd offset, and live repointing.
using BitPacking
using Microfloats

# Storage protocol bridge for BitPacking.NarrowArray (lives in the package,
# registered here to exercise Tempest's public protocol without depending on
# BitPacking in Tempest itself).
C.IR.storage_bits(x::NarrowArray{T}) where {T} = BitPacking.bitwidth(T)
C.IR.storage_leaf(x::NarrowArray) = vec(reinterpret(UInt8, parent(x)))

gpu_narrow(x::NarrowArray) = NarrowArray(CuArray(parent(x)))

# A minimal packed array whose BroadcastStyle mirrors BitPacking's chunked
# broadcast rule (returning a packed array for `T.(p)` and `.!p`, and a dense
# Array for widening casts and comparisons), so Tempest's zero-length prototype
# query is exercised regardless of BitPacking's installed broadcast rule.
struct PackedBox{T, N, B, A <: AbstractArray{UInt8, 1}} <: AbstractArray{T, N}
    bytes::A
    dims::NTuple{N, Int}
end

struct PackedBoxStyle{N} <: Broadcast.AbstractArrayStyle{N} end
PackedBoxStyle{N}(::Val{M}) where {N, M} = PackedBoxStyle{M}()

Base.size(x::PackedBox) = x.dims
Base.IndexStyle(::Type{<:PackedBox}) = IndexLinear()
Base.getindex(x::PackedBox{T, <:Any, B}, i::Int) where {T, B} =
    C.IR.unpack_element(T, x.bytes, i - 1, Val(B))
Base.similar(x::PackedBox{T, <:Any, B}, dims::Dims) where {T, B} =
    PackedBox{T, length(dims), B, Vector{UInt8}}(Vector{UInt8}(undef, C.IR.storage_bytes(T, B, prod(dims))), dims)
Base.BroadcastStyle(::Type{<:PackedBox{<:Any, N}}) where {N} = PackedBoxStyle{N}()
function Base.copy(bc::Broadcast.Broadcasted{PackedBoxStyle{N}}) where {N}
    axes_bc = axes(bc)
    dims = map(length, axes_bc)
    T = Base.Broadcast.combine_eltypes(bc.f, bc.args)
    if T === Bool && bc.f === (!)
        return PackedBox{Bool, N, 1, Vector{UInt8}}(zeros(UInt8, C.IR.storage_bytes(Bool, 1, prod(dims))), dims)
    elseif T === Float4_E2M1FN
        return PackedBox{Float4_E2M1FN, N, 4, Vector{UInt8}}(zeros(UInt8, C.IR.storage_bytes(Float4_E2M1FN, 4, prod(dims))), dims)
    end
    copy(convert(Broadcast.Broadcasted{Broadcast.DefaultArrayStyle{N}}, bc))
end

C.IR.storage_bits(::PackedBox{<:Any, <:Any, B}) where {B} = B
C.IR.storage_leaf(x::PackedBox) = x.bytes

# Counting wrapper to verify `storage_leaf` is unwrapped once per call.
mutable struct CountingNarrow{T, N, A <: NarrowArray{T, N}} <: AbstractArray{T, N}
    inner::A
    unwraps::Int
end
CountingNarrow(inner::NarrowArray{T, N}) where {T, N} = CountingNarrow{T, N, typeof(inner)}(inner, 0)
Base.size(x::CountingNarrow) = size(x.inner)
Base.getindex(x::CountingNarrow, i...) = getindex(x.inner, i...)
C.IR.storage_bits(x::CountingNarrow) = C.IR.storage_bits(x.inner)
C.IR.storage_leaf(x::CountingNarrow) = (x.unwraps += 1; C.IR.storage_leaf(x.inner))

@testset "shared bit layout matches BitPacking for 1-, 4-, and 6-bit elements" begin
    bool_vec = NarrowVector{Bool}(Bool[isodd(i * 7 + (i >> 2)) for i in 1:64])
    bool_mat = NarrowMatrix{Bool}(Bool[isodd(i * 3 + j * 5) for i in 1:16, j in 1:5])
    fp4_vec = NarrowVector{Float4_E2M1FN}([reinterpret(Float4_E2M1FN, UInt8(i & 0x0f)) for i in 0:63])
    fp4_mat = NarrowMatrix{Float4_E2M1FN}([reinterpret(Float4_E2M1FN, UInt8((i + 3j) & 0x0f)) for i in 1:16, j in 1:5])
    fp6_vec = NarrowVector{Float6_E2M3FN}([reinterpret(Float6_E2M3FN, UInt8(i)) for i in 0:63])
    fp6_mat = NarrowMatrix{Float6_E2M3FN}([reinterpret(Float6_E2M3FN, UInt8((i * 5 + j * 11) & 0x3f)) for i in 1:12, j in 1:5])

    for (label, arr) in (
        ("1-bit Bool vector", bool_vec),
        ("1-bit Bool matrix", bool_mat),
        ("4-bit Float4 vector", fp4_vec),
        ("4-bit Float4 matrix", fp4_mat),
        ("6-bit Float6 vector", fp6_vec),
        ("6-bit Float6 matrix", fp6_mat),
    )
        @testset "$label" begin
            T_el = eltype(arr)
            B = BitPacking.bitwidth(T_el)
            dense = collect(arr)
            bytes = C.IR.storage_leaf(arr)
            @test length(bytes) == C.IR.storage_bytes(T_el, B, length(arr))
            # Shared host unpack matches BitPacking element-for-element.
            @test C.IR.unpack_host(T_el, B, bytes, size(arr)) == dense
            # Program interpreter matches eager.
            f_cast(x) = Float32.(x)
            p = trace(f_cast, arr)
            @test interpret(p, arr) == Float32.(dense)
            # CPU floor matches eager.
            ex_cpu = prepare(p, arr; target = T.CPUTarget())
            @test outputs(execute!(ex_cpu)) == Float32.(dense)
            # CUDA scalar floor matches eager.
            g_arr = gpu_narrow(arr)
            ex_gpu = prepare(p, g_arr; target = T.CUDATarget())
            @test Array(outputs(execute!(ex_gpu))) == Float32.(dense)
        end
    end
end

@testset "per-value packed vs dense storage and NarrowArray{Bool}" begin
    bvec = Bool[true, false, true, true, false, false, true, false, false, true, true, false, true, false, false, true]
    mask = NarrowVector{Bool}(bvec)
    gmask = gpu_narrow(mask)
    a = Float32.(collect(1:16))
    b = Float32.(collect(-16:-1))
    ga, gb = CuArray(a), CuArray(b)

    # NarrowArray{Bool} inputs on CPU and CUDA (cuTile target falls back to floor).
    for (lbl, m, x, y, tgt) in (
        ("CPU", mask, a, b, T.CPUTarget()),
        ("CUDA", gmask, ga, gb, T.CUDATarget(T.cuTileGenerator())),
    )
        @testset "NarrowArray{Bool} on $lbl" begin
            ex1 = prepare(trace(v -> Float32.(v), m), m; target = tgt)
            @test Array(outputs(execute!(ex1))) == Float32.(bvec)

            ex2 = prepare(trace((v, u, w) -> ifelse.(v, u, w), m, x, y), m, x, y; target = tgt)
            @test Array(outputs(execute!(ex2))) == ifelse.(bvec, a, b)

            ex3 = prepare(trace(v -> sum(Float32.(.!v)), m), m; target = tgt)
            @test only(Array(outputs(execute!(ex3)))) == sum(Float32.(.!bvec))
        end
    end

    # Dense Array{Float4_E2M1FN} input and computing Float4_E2M1FN.(x) on a dense x.
    raw_f32 = Float32[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    dense_fp4 = Float4_E2M1FN.(raw_f32)
    packed_fp4 = NarrowVector{Float4_E2M1FN}(dense_fp4)
    g_raw = CuArray(raw_f32)
    g_dense_fp4 = CuArray(dense_fp4)
    g_packed_fp4 = gpu_narrow(packed_fp4)

    for (lbl, df, pf, fx, tgt) in (
        ("CPU", dense_fp4, packed_fp4, raw_f32, T.CPUTarget()),
        ("CUDA", g_dense_fp4, g_packed_fp4, g_raw, T.CUDATarget(T.cuTileGenerator())),
    )
        @testset "dense vs packed Float4 on $lbl" begin
            # Dense Float4_E2M1FN input is accepted and matches eager.
            ex_in = prepare(trace(w -> Float32.(w), df), df; target = tgt)
            @test Array(outputs(execute!(ex_in))) == Float32.(dense_fp4)

            # Computing Float4_E2M1FN.(x) on dense x returns a dense array matching eager.
            ex_out = prepare(trace(v -> Float4_E2M1FN.(v), fx), fx; target = tgt)
            out = outputs(execute!(ex_out))
            @test !(out isa NarrowArray)
            @test eltype(out) === Float4_E2M1FN
            @test Array(out) == dense_fp4

            # copy(narr) and narr .> 0 produce dense arrays matching eager.
            ex_copy = prepare(trace(copy, pf), pf; target = tgt)
            out_copy = outputs(execute!(ex_copy))
            @test eltype(out_copy) === Float4_E2M1FN
            @test Array(out_copy) == dense_fp4

            ex_cmp = prepare(trace(w -> w .> Float4_E2M1FN(0), pf), pf; target = tgt)
            out_cmp = outputs(execute!(ex_cmp))
            @test eltype(out_cmp) === Bool
            @test Array(out_cmp) == (dense_fp4 .> Float4_E2M1FN(0))
        end
    end

    # `compile` distinguishes packed vs dense of the same (eltype, dims), and
    # `bind!` rejects a dense/packed bit-width mismatch.
    c_packed = T.compile(w -> Float32.(w), packed_fp4; target = T.CPUTarget())
    c_dense = T.compile(w -> Float32.(w), dense_fp4; target = T.CPUTarget())
    @test c_packed(packed_fp4) == Float32.(dense_fp4)
    @test c_dense(dense_fp4) == Float32.(dense_fp4)
    @test_throws ArgumentError c_packed(dense_fp4)
    @test_throws ArgumentError c_dense(packed_fp4)

    ex_packed = prepare(trace(w -> Float32.(w), packed_fp4), packed_fp4; target = T.CPUTarget())
    @test_throws ArgumentError bind!(ex_packed, dense_fp4)
    ex_dense = prepare(trace(w -> Float32.(w), dense_fp4), dense_fp4; target = T.CPUTarget())
    @test_throws ArgumentError bind!(ex_dense, packed_fp4)

    # Packed outputs are refused with ArgumentError (never returned as dense).
    @test_throws ArgumentError prepare(trace(identity, packed_fp4), packed_fp4; target = T.CPUTarget())
    @test_throws ArgumentError trace(v -> Narrow(Float4_E2M1FN).(v), raw_f32)

    # Dynamic check against BitPacking's own broadcast rule: whenever eager
    # returns a NarrowArray, Tempest refuses rather than returning a dense array.
    for (f, arr) in ((w -> Float4_E2M1FN.(w), packed_fp4), (b -> .!b, mask))
        eager = f(arr)
        if eager isa NarrowArray
            @test_throws ArgumentError prepare(trace(f, arr), arr; target = T.CPUTarget())
        else
            ex = prepare(trace(f, arr), arr; target = T.CPUTarget())
            @test outputs(execute!(ex)) == collect(eager)
        end
    end

    # Prototype-broadcast refusal with PackedBox (eagerly packed T.(p) and .!p).
    pb_fp4 = PackedBox{Float4_E2M1FN, 1, 4, Vector{UInt8}}(copy(C.IR.storage_leaf(packed_fp4)), size(packed_fp4))
    pb_bool = PackedBox{Bool, 1, 1, Vector{UInt8}}(copy(C.IR.storage_leaf(mask)), size(mask))
    @test_throws ArgumentError prepare(trace(w -> Float4_E2M1FN.(w), pb_fp4), pb_fp4; target = T.CPUTarget())
    @test_throws ArgumentError prepare(trace(b -> .!b, pb_bool), pb_bool; target = T.CPUTarget())
    @test outputs(execute!(prepare(trace(w -> Float32.(w), pb_fp4), pb_fp4; target = T.CPUTarget()))) == Float32.(dense_fp4)
    @test outputs(execute!(prepare(trace(copy, pb_fp4), pb_fp4; target = T.CPUTarget()))) == dense_fp4
    @test outputs(execute!(prepare(trace(w -> w .> Float4_E2M1FN(0), pb_fp4), pb_fp4; target = T.CPUTarget()))) == (dense_fp4 .> Float4_E2M1FN(0))
end

@testset "storage_leaf unwrapped once and cost model uses per-value bits" begin
    vals = Float4_E2M1FN[0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -1.5, -2, -3, -4, -6, 0]
    cn = CountingNarrow(NarrowVector{Float4_E2M1FN}(vals))
    ex = prepare(trace(w -> Float32.(w), cn), cn; target = T.CPUTarget())
    cn.unwraps = 0
    bind!(ex, cn)
    @test cn.unwraps == 1
    @test outputs(execute!(ex)) == Float32.(vals)

    # Cost model distinguishes 4-bit packed from 8-bit dense Float4_E2M1FN.
    g_packed = C.lower(trace(w -> Float32.(w), NarrowVector{Float4_E2M1FN}(vals)))
    g_dense = C.lower(trace(w -> Float32.(w), vals))
    @test g_packed.values[1].bits == 4 && g_dense.values[1].bits == 8
    @test C.value_bytes(g_packed.values[1]) == 8
    @test C.value_bytes(g_dense.values[1]) == 16
    @test C.IR.sector_elements(g_packed.values[1].bits) == 64
    @test C.IR.sector_elements(g_dense.values[1].bits) == 32
end

function fp4_swizzled_weight_gemm(W, S, X, B)
    K, M = size(W)
    unsw = reshape(permutedims(S, (1, 4, 3, 2, 5)), 4 * size(S, 4), 128 * size(S, 5))[1:(K ÷ B), 1:M]
    scales = reshape(reshape(Float32.(unsw), 1, K ÷ B, M) .* ones(Float32, B, 1, 1), K, M)
    transpose(Float32.(W) .* scales) * X
end

@testset "NarrowMatrix{Float4_E2M1FN} GEMM, repointing, gather, stride, and odd offset on cuTile" begin
    tgt = T.CUDATarget(T.cuTileGenerator())
    sm100 = CUDACore.capability(CUDACore.device()) >= v"10.0"

    # 1. Real NarrowMatrix{Float4_E2M1FN} weight-only GEMM + 5-D Float8_E8M0FNU
    #    swizzled scales + ragged N = 70, plus live repointing.
    K, M, N, B = 64, 128, 70, 16
    w1_dense = Float4_E2M1FN[reinterpret(Float4_E2M1FN, UInt8((i * 5 + j * 3) & 0x0f)) for i in 1:K, j in 1:M]
    w2_dense = Float4_E2M1FN[reinterpret(Float4_E2M1FN, UInt8((i * 7 + j * 11 + 1) & 0x0f)) for i in 1:K, j in 1:M]
    w1 = NarrowMatrix{Float4_E2M1FN}(w1_dense)
    w2 = NarrowMatrix{Float4_E2M1FN}(w2_dense)
    s_dense = Float8_E8M0FNU[Float8_E8M0FNU(2.0f0^(((i + j + k + l + m) % 5) - 2))
        for i in 1:4, j in 1:4, k in 1:32, l in 1:cld(K ÷ B, 4), m in 1:cld(M, 128)]
    x_host = single(data(K, N; scale = 0.1))

    gw1, gw2 = gpu_narrow(w1), gpu_narrow(w2)
    gs, gx = CuArray(s_dense), CuArray(x_host)
    p = trace((W, S, X) -> fp4_swizzled_weight_gemm(W, S, X, B), gw1, gs, gx)
    ex = prepare(p, gw1, gs, gx; target = tgt, point = true)
    if sm100
        @test length(ex.kernels) == 1
        @test !(ex.kernels[1] isa C.FloorKernels)
    end
    ref1 = fp4_swizzled_weight_gemm(w1_dense, s_dense, x_host, B)
    ref2 = fp4_swizzled_weight_gemm(w2_dense, s_dense, x_host, B)
    @test agree((Array(outputs(execute!(ex))),), (ref1,); rtol = 2.0e-3)
    # Repoint live to a second NarrowMatrix without recompiling.
    C.point!(ex, gw2, gs, gx)
    @test agree((Array(outputs(execute!(ex))),), (ref2,); rtol = 2.0e-3)

    # 2. Packed reads through gather, stride, and odd offset on cuTile target.
    Wm_dense = Float4_E2M1FN[reinterpret(Float4_E2M1FN, UInt8((i * 3 + j * 7) & 0x0f)) for i in 1:32, j in 1:16]
    Wm = NarrowMatrix{Float4_E2M1FN}(Wm_dense)
    gWm = gpu_narrow(Wm)
    col_idx = Int32[3, 1, 16, 7, 2, 12, 5, 9]
    row_idx = Int32[2, 17, 1, 32, 5, 24, 11, 8]
    gcol_idx, grow_idx = CuArray(col_idx), CuArray(row_idx)
    x_small = single(data(32, 8; scale = 0.1))
    gx_small = CuArray(x_small)
    v_dense = Float4_E2M1FN[reinterpret(Float4_E2M1FN, UInt8(i & 0x0f)) for i in 0:31]
    gv = gpu_narrow(NarrowVector{Float4_E2M1FN}(v_dense))

    @testset "gather (column gather)" begin
        f_col_gather(W, idx) = Float32.(W[:, idx])
        ex_g = prepare(trace(f_col_gather, gWm, gcol_idx), gWm, gcol_idx; target = tgt)
        @test Array(outputs(execute!(ex_g))) == Float32.(Wm_dense[:, col_idx])

        f_col_dot(W, idx, X) = sum(Float32.(W[:, idx]) .* X; dims = 1)
        ex_gd = prepare(trace(f_col_dot, gWm, gcol_idx, gx_small), gWm, gcol_idx, gx_small; target = tgt)
        @test agree((Array(outputs(execute!(ex_gd))),), (sum(Float32.(Wm_dense[:, col_idx]) .* x_small; dims = 1),); rtol = 1.0e-4)
    end

    @testset "gather (elementwise row gather)" begin
        f_row_gather(W, idx) = Float32.(W[idx, :])
        ex_rg = prepare(trace(f_row_gather, gWm, grow_idx), gWm, grow_idx; target = tgt)
        @test Array(outputs(execute!(ex_rg))) == Float32.(Wm_dense[row_idx, :])
    end

    @testset "stride (outer axis and packed axis)" begin
        f_outer_stride(W) = Float32.(W[:, 1:2:end])
        ex_os = prepare(trace(f_outer_stride, gWm), gWm; target = tgt)
        if sm100
            @test all(k -> !(k isa C.FloorKernels), ex_os.kernels)
        end
        @test Array(outputs(execute!(ex_os))) == Float32.(Wm_dense[:, 1:2:end])

        f_inner_stride(W) = Float32.(W[1:2:end, :])
        ex_is = prepare(trace(f_inner_stride, gWm), gWm; target = tgt)
        @test Array(outputs(execute!(ex_is))) == Float32.(Wm_dense[1:2:end, :])
    end

    @testset "odd offset (vector and matrix)" begin
        f_vec_odd(v) = Float32.(v[2:end])
        ex_vo = prepare(trace(f_vec_odd, gv), gv; target = tgt)
        @test Array(outputs(execute!(ex_vo))) == Float32.(v_dense[2:end])

        f_mat_odd(W) = Float32.(W[2:end, :])
        ex_mo = prepare(trace(f_mat_odd, gWm), gWm; target = tgt)
        @test Array(outputs(execute!(ex_mo))) == Float32.(Wm_dense[2:end, :])
    end
end

@testset "cuTile per-SM Cast lowering trials for narrow floats" begin
    ext = Base.get_extension(Tempest, :cuTileExt)
    @test ext !== nothing
    for (T_src, bits, sm80_ok, sm89_ok, sm100_ok) in (
        (Float8_E4M3FN, 8, false, true, true),
        (Float8_E5M2, 8, false, true, true),
        (Float8_E8M0FNU, 8, false, false, true),
        (Float4_E2M1FN, 4, false, false, true),
    )
        kind = bits < 8 ? (:tile, T_src, bits) : (:tile, T_src)
        @test ext.trial(C.IR.Cast{BFloat16}(), (kind,), BFloat16, v"8.0") == sm80_ok
        @test ext.trial(C.IR.Cast{BFloat16}(), (kind,), BFloat16, v"8.9") == sm89_ok
        @test ext.trial(C.IR.Cast{BFloat16}(), (kind,), BFloat16, v"10.0") == sm100_ok
        @test ext.trial(C.IR.Cast{BFloat16}(), (kind,), BFloat16, v"12.1") == sm100_ok
    end
end
