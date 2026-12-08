# Composite array arguments: arrays whose values are computed from their fields
# via `Tempest.Compiler.IR.array_code`, without reading elements on the host.

const SCALED_HOST_READS = Ref(0)

# Minimal wrapper: one array field and one constant field, nestable in itself.
# Read-only untraced (no `setindex!`), and counts host `getindex` calls.
struct ScaledArray{T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    data::A
    factor::T
end
ScaledArray(data::AbstractArray{T, N}, factor::T) where {T, N} = ScaledArray{T, N, typeof(data)}(data, factor)
Base.size(x::ScaledArray) = size(x.data)
Base.getindex(x::ScaledArray, I...) = (SCALED_HOST_READS[] += 1; x.data[I...] * x.factor)
Base.copy(x::ScaledArray) = x.data .* x.factor
C.IR.array_code(::ScaledArray) = copy

struct WrapperHolder{W, B}
    weight::W
    bias::B
end

struct BadArrayCode{kind, T, N, A <: AbstractArray{T, N}} <: AbstractArray{T, N}
    data::A
end
BadArrayCode{kind}(data::AbstractArray{T, N}) where {kind, T, N} = BadArrayCode{kind, T, N, typeof(data)}(data)
Base.size(x::BadArrayCode) = size(x.data)
Base.getindex(x::BadArrayCode, I...) = x.data[I...]
C.IR.array_code(::BadArrayCode{:size}) = x -> vec(x.data)
C.IR.array_code(::BadArrayCode{:eltype}) = x -> Float64.(x.data)
C.IR.array_code(::BadArrayCode{:scalar}) = x -> sum(x.data)

@testset "composite array arguments: values, nesting, caching, and zero host reads" begin
    d1 = single(data(8, 6; scale = 0.2))
    d2 = single(data(8, 6; scale = 0.5))
    x1 = single(data(8, 5; scale = 0.3))
    x2 = single(data(8, 5; scale = 0.7))

    w1 = ScaledArray(d1, 2.5f0)
    w2 = ScaledArray(d2, 2.5f0)
    w_other_factor = ScaledArray(d2, 4.0f0)

    # Nested in itself: ScaledArray wrapping ScaledArray.
    n1 = ScaledArray(ScaledArray(d1, 2.0f0), 1.5f0)
    n2 = ScaledArray(ScaledArray(d2, 2.0f0), 1.5f0)
    n_other_inner = ScaledArray(ScaledArray(d2, 5.0f0), 1.5f0)

    # Eager references (these read on host).
    ref_w1 = transpose(w1) * x1
    ref_w2 = transpose(w2) * x2
    ref_n1 = transpose(n1) * x1
    ref_n2 = transpose(n2) * x2
    ref_dense_w1 = copy(w1)

    # Single wrapper: trace, interpret, prepare/bind!/point!/execute!, compile.
    SCALED_HOST_READS[] = 0
    f_gemm(A, X) = transpose(A) * X
    p = trace(f_gemm, w1, x1)
    @test length(p.arguments) == 2
    @test interpret(p, w1, x1) ≈ ref_w1
    @test interpret(p, w2, x2) ≈ ref_w2
    ex = prepare(p, w1, x1; target = T.CPUTarget(), point = true)
    @test outputs(execute!(ex)) ≈ ref_w1
    C.bind!(ex, w2, x2)
    @test outputs(execute!(ex)) ≈ ref_w2
    C.point!(ex, w1, x1)
    @test outputs(execute!(ex)) ≈ ref_w1
    c = compile(f_gemm, w1, x1)
    @test c(w1, x1) ≈ ref_w1
    @test c(w2, x2) ≈ ref_w2
    @test SCALED_HOST_READS[] == 0

    # Same constant field hits the cache; a different constant field mismatches.
    @test occursin("argument 1.factor is the constant 4.0f0, not the constant 2.5f0",
        message(() -> c(w_other_factor, x2)))
    # Passing a plain array where a wrapper was compiled, and vice versa, mismatches.
    @test occursin("not a ScaledArray", message(() -> c(d1, x1)))
    c_plain = compile(f_gemm, d1, x1)
    @test occursin("argument 1 is a ScaledArray", message(() -> c_plain(w1, x1)))

    # Plan fingerprint matches the direct expression `(D, X) -> transpose(D .* 2.5f0) * X`.
    p_direct = trace((D, X) -> transpose(D .* 2.5f0) * X, d1, x1)
    @test sprint(C.explain, C.plan(C.rewrite(C.lower(p)))) ==
        sprint(C.explain, C.plan(C.rewrite(C.lower(p_direct))))

    # Nested in itself: innermost first, zero host reads, constant field checked at any depth.
    SCALED_HOST_READS[] = 0
    pn = trace(f_gemm, n1, x1)
    @test length(pn.arguments) == 2
    @test interpret(pn, n1, x1) ≈ ref_n1
    cn = compile(f_gemm, n1, x1)
    @test cn(n1, x1) ≈ ref_n1
    @test cn(n2, x2) ≈ ref_n2
    @test SCALED_HOST_READS[] == 0
    @test occursin("argument 1.data.factor is the constant 5.0f0, not the constant 2.0f0",
        message(() -> cn(n_other_inner, x2)))

    # Returned unchanged: comes back as dense values, as today.
    SCALED_HOST_READS[] = 0
    out_unchanged = compile(identity, w1)(w1)
    @test out_unchanged isa Matrix{Float32}
    @test out_unchanged == ref_dense_w1
    @test SCALED_HOST_READS[] == 0

    # Inside a struct, tuple, and vector.
    b = single(data(6; scale = 0.4))
    holder = WrapperHolder(w1, b)
    holder2 = WrapperHolder(w2, b)
    ref_holder = transpose(w2) * x2 .+ b
    SCALED_HOST_READS[] = 0
    ch = compile((h, x) -> transpose(h.weight) * x .+ h.bias, holder, x1)
    @test ch(holder2, x2) ≈ ref_holder
    cv = compile(ws -> sum(ws[1]) + sum(ws[2]), [w1, w2])
    @test cv([w2, w1]) ≈ sum(d2 .* 2.5f0) + sum(d1 .* 2.5f0)
    @test SCALED_HOST_READS[] == 0

    # Plan CPU execute and IndexGraph interpret open composite arguments too.
    SCALED_HOST_READS[] = 0
    g = C.rewrite(C.lower(p))
    @test only(C.interpret(g, w2, x2)) ≈ ref_w2
    @test only(C.execute(C.plan(g), w2, x2)) ≈ ref_w2
    @test SCALED_HOST_READS[] == 0
end

@testset "composite array arguments: writes refused, in-program gradient dense, differentiate refused" begin
    d = single(data(6, 4; scale = 0.2))
    x = single(data(6, 4; scale = 0.4))
    w = ScaledArray(d, 2.0f0)
    nested_w = ScaledArray(ScaledArray(d, 2.0f0), 1.5f0)

    # Untraced composite array is read-only.
    @test_throws CanonicalIndexError (w[1] = 0.0f0)

    # Writing into a composite array argument (direct, broadcast, view, or inside a struct) is refused.
    @test occursin("cannot write into a composite array argument", message(() -> trace(a -> (a[1] = 0.0f0; a), w)))
    @test occursin("cannot write into a composite array argument", message(() -> trace(a -> (a .= 0.0f0; a), w)))
    @test occursin("cannot write into a composite array argument", message(() -> trace(a -> (v = view(a, 1:2, :); v .= 0.0f0; a), w)))
    @test occursin("cannot write into a composite array argument", message(() -> trace(h -> (h.weight[1] = 0.0f0; h.weight), WrapperHolder(w, x))))

    # In-program gradient is dense and matches the gradient on dense values.
    loss(a, b) = sum(abs2, a .* b)
    dense_w = collect(w)
    ref_val, (ref_ga, ref_gb) = T.withgradient(loss, dense_w, x)
    SCALED_HOST_READS[] = 0
    cg = compile((a, b) -> T.withgradient(loss, a, b), w, x)
    val, (ga, gb) = cg(w, x)
    @test SCALED_HOST_READS[] == 0
    @test val ≈ ref_val
    @test ga isa Matrix{Float32}
    @test ga ≈ ref_ga && gb ≈ ref_gb

    # Nested in itself: in-program gradient is dense too.
    dense_n = collect(nested_w)
    ref_nval, (ref_nga, ref_ngb) = T.withgradient(loss, dense_n, x)
    SCALED_HOST_READS[] = 0
    cng = compile((a, b) -> T.withgradient(loss, a, b), nested_w, x)
    nval, (nga, ngb) = cng(nested_w, x)
    @test SCALED_HOST_READS[] == 0
    @test nval ≈ ref_nval && nga isa Matrix{Float32} && nga ≈ ref_nga && ngb ≈ ref_ngb

    # Eager `withgradient` / `gradient` on host composite arrays returns the dense gradient
    # without reading elements on the host; zero-array and scalar-only calls work too.
    SCALED_HOST_READS[] = 0
    eval_w, (ega_w, egb_w) = T.withgradient(loss, w, x)
    @test SCALED_HOST_READS[] == 0
    @test eval_w ≈ ref_val && ega_w isa Matrix{Float32} && ega_w ≈ ref_ga && egb_w ≈ ref_gb
    SCALED_HOST_READS[] = 0
    gga_w, ggb_w = T.gradient(loss, w, x)
    @test SCALED_HOST_READS[] == 0
    @test gga_w isa Matrix{Float32} && gga_w ≈ ref_ga && ggb_w ≈ ref_gb
    SCALED_HOST_READS[] = 0
    eval_n, (ega_n, egb_n) = T.withgradient(loss, nested_w, x)
    @test SCALED_HOST_READS[] == 0
    @test eval_n ≈ ref_nval && ega_n isa Matrix{Float32} && ega_n ≈ ref_nga && egb_n ≈ ref_ngb
    @test T.withgradient(() -> 3.0) == (val = 3.0, grad = ())
    @test T.withgradient(a -> 2a, 3.0) == (val = 6.0, grad = (nothing,))

    # `differentiate(p)` keeps its refusal for composite array arguments.
    p = trace(a -> sum(abs2, a), w)
    @test occursin("differentiate does not support composite array argument ScaledArray", message(() -> differentiate(p)))
    pn = trace(a -> sum(abs2, a), nested_w)
    @test occursin("differentiate does not support composite array argument ScaledArray",
        message(() -> differentiate(pn)))

    # Wrong `array_code` declarations (wrong size, wrong eltype, non-array) are refused.
    @test occursin("must return an array of element type Float32 and size (6, 4)",
        message(() -> trace(sum, BadArrayCode{:size}(d))))
    @test occursin("of element type Float64 and size (6, 4)",
        message(() -> trace(sum, BadArrayCode{:eltype}(d))))
    @test occursin("must return an array of element type Float32 and size (6, 4), got Tempest.Compiler.Traced{Float32}",
        message(() -> trace(sum, BadArrayCode{:scalar}(d))))

    # No method ambiguities introduced on `tangent_of`.
    @test isempty(filter(pair -> any(m -> m.name === :tangent_of, pair), Test.detect_ambiguities(C)))
end

@testset "host composite array in values stays a dense constant" begin
    d = single(data(4; scale = 0.3))
    host_w = ScaledArray(d, 3.0f0)
    x = single(data(4; scale = 0.5))
    cols = single(data(4, 3; scale = 0.2))
    expected_w = collect(host_w)

    # Host wrapper among results (not passed as an argument) comes back dense, as today.
    p_res = trace(v -> (v .+ 1.0f0, host_w), x)
    y_i, r_i = interpret(p_res, x)
    @test y_i ≈ x .+ 1.0f0 && r_i isa Vector{Float32} && r_i == expected_w
    ex_res = prepare(p_res, x; target = T.CPUTarget())
    y_e, r_e = outputs(execute!(ex_res))
    @test y_e ≈ x .+ 1.0f0 && r_e isa Vector{Float32} && r_e == expected_w
    c_res = compile(v -> (v .+ 1.0f0, ScaledArray(Float32[1, 2, 3, 4], 3.0f0)), x)
    _, r_c = c_res(x)
    @test r_c isa Vector{Float32} && r_c == Float32[3, 6, 9, 12]

    # Host wrapper as a constant operand stays a dense constant.
    p_op = trace(v -> v .+ host_w, x)
    @test interpret(p_op, x) ≈ x .+ expected_w
    @test compile(v -> v .+ ScaledArray(Float32[1, 2, 3, 4], 3.0f0), x)(x) ≈ x .+ Float32[3, 6, 9, 12]

    # Host wrapper as `accumulate`'s `init` works, as today.
    p_acc = trace(mat -> accumulate((s, col) -> s .+ col, eachcol(mat); init = host_w), cols)
    @test interpret(p_acc, cols) ≈ accumulate((s, col) -> s .+ col, eachcol(cols); init = expected_w)
    c_acc = compile(mat -> accumulate((s, col) -> s .+ col, eachcol(mat); init = ScaledArray(Float32[1, 2, 3, 4], 3.0f0)), cols)
    @test c_acc(cols) ≈ accumulate((s, col) -> s .+ col, eachcol(cols); init = Float32[3, 6, 9, 12])
end

if CUDA_FUNCTIONAL
    @testset "composite array arguments on CUDA" begin
        d1 = single(data(64, 32; scale = 0.1))
        d2 = single(data(64, 32; scale = 0.2))
        x_host = single(data(64, 16; scale = 0.15))
        gd1, gd2, gx = CuArray(d1), CuArray(d2), CuArray(x_host)
        gw1 = ScaledArray(gd1, 2.5f0)
        gw2 = ScaledArray(gd2, 2.5f0)
        gn1 = ScaledArray(ScaledArray(gd1, 2.0f0), 1.5f0)

        f_gemm(A, X) = transpose(A) * X
        SCALED_HOST_READS[] = 0
        @test C.default_target((gw1, gx)) isa T.CUDATarget
        c = compile(f_gemm, gw1, gx)
        out1 = Array(c(gw1, gx))
        out2 = Array(c(gw2, gx))
        cn = compile(f_gemm, gn1, gx)
        outn = Array(cn(gn1, gx))
        @test SCALED_HOST_READS[] == 0

        @test agree((out1,), (transpose(d1 .* 2.5f0) * x_host,); rtol = 1.0e-4)
        @test agree((out2,), (transpose(d2 .* 2.5f0) * x_host,); rtol = 1.0e-4)
        @test agree((outn,), (transpose((d1 .* 2.0f0) .* 1.5f0) * x_host,); rtol = 1.0e-4)

        # Plan matches direct expression verbatim on CUDA target.
        tgt = T.CUDATarget(T.cuTileGenerator())
        ex_wrap = prepare(trace(f_gemm, gw1, gx), gw1, gx; target = tgt, point = true)
        ex_dir = prepare(trace((D, X) -> transpose(D .* 2.5f0) * X, gd1, gx), gd1, gx; target = tgt, point = true)
        @test sprint(C.explain, ex_wrap.plan) == sprint(C.explain, ex_dir.plan)
    end
end

mutable struct CountingBits{T, N} <: AbstractArray{T, N}
    data::Array{T, N}
    bits_calls::Int
end
CountingBits(data::Array{T, N}) where {T, N} = CountingBits{T, N}(data, 0)
Base.size(x::CountingBits) = size(x.data)
Base.getindex(x::CountingBits, i...) = getindex(x.data, i...)
C.IR.storage_bits(x::CountingBits) = (x.bits_calls += 1; 8 * sizeof(eltype(x.data)))
C.IR.storage_leaf(x::CountingBits) = x.data

@testset "placed! asks storage_bits once per input array" begin
    a = CountingBits(Float32[1, 2, 3, 4])
    c = compile(v -> sum(abs2, v), a)
    a.bits_calls = 0
    C.bound(c, (c.f, a))
    @test a.bits_calls == 1
end
