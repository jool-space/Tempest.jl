# Microscaling composite array bridge: BlockScaledArray over SwizzledArray on
# CUDA via MicroscalingExt + BitPackingExt, reaching the same plan and values
# as the hand-written dequantize+GEMM without `ones`.
using BitPacking
using Microfloats
using Microscaling

gpu_narrow(x::NarrowArray) = NarrowArray(CuArray(parent(x)))

function handwritten_swizzled_gemm(S, W, X, B)
    K, M = size(W)
    unsw = reshape(permutedims(S, (1, 4, 3, 2, 5)), 4 * size(S, 4), 128 * size(S, 5))[1:(K ÷ B), 1:M]
    scaled = reshape(reshape(Float32.(unsw), 1, K ÷ B, M) .* reshape(Float32.(W), B, K ÷ B, M), K, M)
    transpose(scaled) * X
end

@testset "Microscaling BlockScaledArray over SwizzledArray on CUDA" begin
    tgt = T.CUDATarget(T.cuTileGenerator())
    sm100 = CUDACore.capability(CUDACore.device()) >= v"10.0"
    gemm(A, X) = transpose(A) * X

    for (label, K, M, N, B) in (
        ("64x128x70 (1x1 scale tiles)", 64, 128, 70, 16),
        ("128x200x70 (2x2 scale tiles + unpad)", 128, 200, 70, 16),
    )
        @testset "$label" begin
            w1_dense = Float4_E2M1FN[reinterpret(Float4_E2M1FN, UInt8((i * 5 + j * 3) & 0x0f)) for i in 1:K, j in 1:M]
            w2_dense = Float4_E2M1FN[reinterpret(Float4_E2M1FN, UInt8((i * 7 + j * 11 + 1) & 0x0f)) for i in 1:K, j in 1:M]
            w1, w2 = NarrowMatrix{Float4_E2M1FN}(w1_dense), NarrowMatrix{Float4_E2M1FN}(w2_dense)
            s_dense = Float8_E8M0FNU[Float8_E8M0FNU(2.0f0^(((i + j + k + l + m) % 5) - 2))
                for i in 1:4, j in 1:4, k in 1:32, l in 1:cld(K ÷ B, 4), m in 1:cld(M, 128)]
            x_host = single(data(K, N; scale = 0.1))

            bsa1_host = BlockScaledArray(SwizzledArray(s_dense, :f8_4x128; dims = (K ÷ B, M)), w1)
            bsa2_host = BlockScaledArray(SwizzledArray(s_dense, :f8_4x128; dims = (K ÷ B, M)), w2)
            ref1 = transpose(copy(bsa1_host)) * x_host
            ref2 = transpose(copy(bsa2_host)) * x_host

            gw1, gw2 = gpu_narrow(w1), gpu_narrow(w2)
            gs, gx = CuArray(s_dense), CuArray(x_host)
            bsa1 = BlockScaledArray(SwizzledArray(gs, :f8_4x128; dims = (K ÷ B, M)), gw1)
            bsa2 = BlockScaledArray(SwizzledArray(gs, :f8_4x128; dims = (K ÷ B, M)), gw2)

            # Reaches the exact plan and explain output of the hand-written program without `ones`.
            p_hand = trace((S, W, X) -> handwritten_swizzled_gemm(S, W, X, B), gs, gw1, gx)
            ex_hand = prepare(p_hand, gs, gw1, gx; target = tgt, point = true)
            out_hand = Array(outputs(execute!(ex_hand)))

            p_comp = trace(gemm, bsa1, gx)
            ex_comp = prepare(p_comp, bsa1, gx; target = tgt, point = true)
            out_comp = Array(outputs(execute!(ex_comp)))

            @test sprint(C.explain, ex_comp.plan) == sprint(C.explain, ex_hand.plan)
            @test sprint(T.explain, ex_comp) == sprint(T.explain, ex_hand)
            if sm100
                @test length(ex_comp.kernels) == 1
                @test !(ex_comp.kernels[1] isa C.FloorKernels)
            end
            @test out_comp == out_hand
            @test agree((out_comp,), (ref1,); rtol = 2.0e-3)

            # Compiled call + second call with other weights + Float16 mismatch refusal.
            c = T.compile(gemm, bsa1, gx; target = tgt)
            @test Array(c(bsa1, gx)) == out_hand
            @test agree((Array(c(bsa2, gx)),), (ref2,); rtol = 2.0e-3)
            bsa_f16 = BlockScaledArray{Float16}(SwizzledArray(gs, :f8_4x128; dims = (K ÷ B, M)), gw1)
            @test occursin("BlockScaledArray{Float16", message(() -> c(bsa_f16, gx)))
        end
    end

    @testset "in-program and eager gradients are dense" begin
        K, M, N, B = 64, 128, 70, 16
        w_dense = Float4_E2M1FN[reinterpret(Float4_E2M1FN, UInt8((i * 5 + j * 3) & 0x0f)) for i in 1:K, j in 1:M]
        w = NarrowMatrix{Float4_E2M1FN}(w_dense)
        s_dense = Float8_E8M0FNU[Float8_E8M0FNU(2.0f0^(((i + j + k + l + m) % 5) - 2))
            for i in 1:4, j in 1:4, k in 1:32, l in 1:cld(K ÷ B, 4), m in 1:cld(M, 128)]
        x_host = single(data(K, N; scale = 0.1))

        bsa_host = BlockScaledArray(SwizzledArray(s_dense, :f8_4x128; dims = (K ÷ B, M)), w)
        dense_A = copy(bsa_host)
        loss(A, X) = sum(abs2, transpose(A) * X)

        ref_val, (ref_gA, ref_gX) = T.withgradient(loss, dense_A, x_host)

        # Eager gradient with respect to BlockScaledArray is dense.
        eval_w, (egA, egX) = T.withgradient(loss, bsa_host, x_host)
        @test egA isa Matrix{Float32}
        @test eval_w ≈ ref_val && agree((egA, egX), (ref_gA, ref_gX); rtol = 1.0e-4)

        # In-program gradient on CUDA is dense.
        bsa_gpu = BlockScaledArray(SwizzledArray(CuArray(s_dense), :f8_4x128; dims = (K ÷ B, M)), gpu_narrow(w))
        gx = CuArray(x_host)
        cg = T.compile((A, X) -> T.withgradient(loss, A, X), bsa_gpu, gx; target = tgt)
        val_gpu, (gA_gpu, gX_gpu) = cg(bsa_gpu, gx)
        @test gA_gpu isa CuMatrix{Float32}
        @test isapprox(val_gpu, ref_val; rtol = 2.0e-3)
        @test agree((Array(gA_gpu), Array(gX_gpu)), (ref_gA, ref_gX); rtol = 2.0e-3)
    end
end
