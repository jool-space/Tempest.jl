# Float32 tile divisions emit under cuTile's `Rounding.Approx` (`divf ...
# rounding<approx>`) when the target permits rounding changes (`online = true`),
# avoiding IEEE division's range-checking slow path on zeros and subnormals.
# Other element types (Tile IR admits `approx` on f32 alone) and targets with
# `online = false` emit default IEEE nearest-even `divf`.

const DIV_EXT = Base.get_extension(Tempest, :cuTileExt)

function emitted_tile_ir(ex)
    approx = C.permits_rewrites(ex.target)
    irs = String[]
    for (g, d) in zip(C.group_views(ex), ex.decisions)
        d !== nothing && d.choice.implementation isa T.cuTileGenerator || continue
        workspaces = Dict{Any, DIV_EXT.Workspace}()
        s = d.choice.claim.schedule
        for k in DIV_EXT.schedule_kernels(DIV_EXT.Context(g, s; approx), workspaces)
            arrays = DIV_EXT.unbacked_arguments(g, k, workspaces)
            f = C.generated(DIV_EXT.source(k))
            tt = Tuple{map(Core.Typeof, arrays)...}
            ir = Base.invokelatest(f, tt) do fn, argtypes
                sprint(io -> cuTile.code_tiled(io, fn, argtypes))
            end
            push!(irs, ir)
        end
    end
    join(irs, "\n")
end

function divf_lines(ir)
    [line for line in split(ir, '\n') if occursin("divf ", line)]
end

@testset "Float32 tile division rounding mode" begin
    t_approx = T.CUDATarget(T.cuTileGenerator(); online = true)
    t_ieee = T.CUDATarget(T.cuTileGenerator(); online = false)

    a32 = Float32.(data(256; scale = 1.0))
    b32 = Float32.(abs.(data(256; scale = 1.0)) .+ 0.5f0)
    ca32, cb32 = CuArray(a32), CuArray(b32)

    @testset "Float32 /, \\, inv emit rounding<approx> when online = true" begin
        for (name, f, args, dargs) in [
            ("/", (x, y) -> x ./ y, (a32, b32), (ca32, cb32)),
            ("\\", (x, y) -> y .\ x, (a32, b32), (ca32, cb32)),
            ("inv", x -> inv.(x), (b32,), (cb32,)),
        ]
            @testset "$name" begin
                ex = prepare(trace(f, args...), dargs...; target = t_approx)
                @test all(d -> !(d isa C.FloorKernels), ex.kernels)
                lines = divf_lines(emitted_tile_ir(ex))
                @test !isempty(lines)
                @test all(l -> occursin("rounding<approx>", l), lines)
                got = Array(outputs(execute!(ex)))
                ref = f(args...)
                @test all(isapprox.(got, ref; rtol = 1.0f-6, atol = 0.0f0))
            end
        end
    end

    @testset "online = false keeps IEEE division without aliasing EMITTED cache" begin
        f(x, y) = x ./ y
        # Compile online = true first, then online = false on the same group.
        ex_approx = prepare(trace(f, a32, b32), ca32, cb32; target = t_approx)
        ex_ieee = prepare(trace(f, a32, b32), ca32, cb32; target = t_ieee)
        @test all(d -> !(d isa C.FloorKernels), ex_ieee.kernels)

        lines_approx = divf_lines(emitted_tile_ir(ex_approx))
        lines_ieee = divf_lines(emitted_tile_ir(ex_ieee))
        @test !isempty(lines_approx) && all(l -> occursin("rounding<approx>", l), lines_approx)
        @test !isempty(lines_ieee) && all(l -> !occursin("rounding<approx>", l), lines_ieee)

        # IEEE division handles |b| > 2^126 and exact 0-ulp quotients; approx underflows 1/1e38.
        hi = fill(1.0f38, 256)
        ex_hi = prepare(trace(f, hi, hi), CuArray(hi), CuArray(hi); target = t_ieee)
        @test Array(outputs(execute!(ex_hi))) == fill(1.0f0, 256)
        @test Array(outputs(execute!(ex_ieee))) == f(a32, b32)
    end

    @testset "fpmode scope closes before neighboring operations" begin
        f(x, y, z) = (x ./ y) .+ z
        c32 = Float32.(data(256; scale = 1.0))
        ex = prepare(trace(f, a32, b32, c32), ca32, cb32, CuArray(c32); target = t_approx)
        ir = emitted_tile_ir(ex)
        @test all(l -> occursin("rounding<approx>", l), divf_lines(ir))
        add_lines = [line for line in split(ir, '\n') if occursin("addf ", line)]
        @test !isempty(add_lines)
        @test all(l -> !occursin("rounding<approx>", l), add_lines)
    end

    @testset "mixed-type Float32 divisions emit rounding<approx>" begin
        bf = BFloat16s.BFloat16.(data(256; scale = 0.5))
        i32 = Int32.(round.(Int, 10 .* data(256)))
        for (name, x) in [("BFloat16 / Float32", bf), ("Int32 / Float32", i32)]
            @testset "$name" begin
                f(u, v) = u ./ v
                ex = prepare(trace(f, x, b32), CuArray(x), cb32; target = t_approx)
                @test all(d -> !(d isa C.FloorKernels), ex.kernels)
                lines = divf_lines(emitted_tile_ir(ex))
                @test !isempty(lines) && all(l -> occursin("rounding<approx>", l), lines)
                @test all(isapprox.(Array(outputs(execute!(ex))), f(x, b32); rtol = 1.0f-6, atol = 0.0f0))
            end
        end
    end

    @testset "non-Float32 divisions and float fld stay IEEE and compile cleanly" begin
        for (name, Tval) in [
            ("Float16", Float16),
            ("BFloat16", BFloat16s.BFloat16),
        ]
            @testset "$name" begin
                x = Tval.(data(256; scale = 0.5))
                y = Tval.(abs.(data(256; scale = 0.5)) .+ 0.5)
                f(u, v) = u ./ v
                ex = prepare(trace(f, x, y), CuArray(x), CuArray(y); target = t_approx)
                @test all(d -> !(d isa C.FloorKernels), ex.kernels)
                lines = divf_lines(emitted_tile_ir(ex))
                @test !isempty(lines) && all(l -> !occursin("rounding<approx>", l), lines)
                @test all(isapprox.(Array(outputs(execute!(ex))), f(x, y); rtol = 1e-2))
            end
        end
        # Float32 `fld` lowers to floor(divf); approximate rounding could flip integer boundaries.
        ex_fld = prepare(trace((u, v) -> fld.(u, v), a32, b32), ca32, cb32; target = t_approx)
        @test all(d -> !(d isa C.FloorKernels), ex_fld.kernels)
        lines_fld = divf_lines(emitted_tile_ir(ex_fld))
        @test !isempty(lines_fld) && all(l -> !occursin("rounding<approx>", l), lines_fld)
        @test Array(outputs(execute!(ex_fld))) == fld.(a32, b32)
    end

    @testset "fused product-sweep division emits rounding<approx> on planar path" begin
        # Mirrors the attention P*V pattern where w ./ (sum(w) + exp(s - t)) is
        # fused into a cuTile product sweep (planar matrix operand).
        V = BFloat16s.BFloat16.(data(64, 4, 256; scale = 0.3))
        w = Float32.(abs.(data(256, 3, 4; scale = 0.2)) .+ 0.01f0)
        w[129:end, :, :] .= 0.0f0
        s = Float32.(data(1, 3, 4; scale = 0.1))
        t = fill(1.0f0, 1, 3, 4)
        f(V, w, s, t) = begin
            denom = @reduce(sum, w, "c g h -> 1 g h") .+ exp.(s .- t)
            @einsum(V, w ./ denom, "d h c, c g h -> d (g h)")
        end
        ex_a = prepare(trace(f, V, w, s, t), CuArray(V), CuArray(w), CuArray(s), CuArray(t); target = t_approx)
        ex_i = prepare(trace(f, V, w, s, t), CuArray(V), CuArray(w), CuArray(s), CuArray(t); target = t_ieee)
        @test all(l -> occursin("rounding<approx>", l), divf_lines(emitted_tile_ir(ex_a)))
        @test all(l -> !occursin("rounding<approx>", l), divf_lines(emitted_tile_ir(ex_i)))
        @test all(isapprox.(Array(outputs(execute!(ex_a))), Array(outputs(execute!(ex_i))); rtol = 1.0f-4, atol = 1.0f-5))
    end

    @testset "Float32 approx division handles zeros and subnormals" begin
        xs = vcat(Float32[0.0, -0.0, 1.0f-40, -1.0f-40], a32[5:end])
        ys = vcat(Float32[1.0, 2.0, 2.0, 1.0f-40], b32[5:end])
        f(u, v) = u ./ v
        ex = prepare(trace(f, xs, ys), CuArray(xs), CuArray(ys); target = t_approx)
        got = Array(outputs(execute!(ex)))
        ref = f(xs, ys)
        @test got[1] === 0.0f0 && got[2] === -0.0f0
        @test isapprox(got[3], ref[3]; rtol = 1.0f-6)
        @test isapprox(got[4], ref[4]; rtol = 1.0f-6)
        @test all(isapprox.(got, ref; rtol = 1.0f-6, atol = 0.0f0))
    end

    @testset "default target pins |b| > 2^126 behavior of approx Float32 division" begin
        f(u, v) = u ./ v
        t_default = T.CUDATarget()
        xs = vcat(Float32[1.0f38, 3.0f38, -1.0f38, 2.0f0^126], a32[5:end])
        ys = vcat(Float32[1.0f38, 2.0f38, 2.0f38, 2.0f0^126], b32[5:end])
        ex = prepare(trace(f, xs, ys), CuArray(xs), CuArray(ys); target = t_default)
        got = Array(outputs(execute!(ex)))
        @test got[1] == 0.0f0
        @test got[2] == 0.0f0
        @test got[3] == 0.0f0
        @test isapprox(got[4], 1.0f0; rtol = 2 * eps(Float32), atol = 0.0f0)
    end
end
