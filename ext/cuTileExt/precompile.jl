# Work the generator does while it precompiles, without a GPU: preparing
# small programs for CUDA without building them, which plans, claims,
# estimates and decides; then emitting their kernels and naming them for the
# kernel cache, and taking the chosen ones through cuTile's front end to Tile
# IR, for an architecture the machine need not have. cuTile's compiler is
# compiled so here, with Tempest's methods defined, which void cuTile's own
# compiled code: without it a session's first kernels spent 13 s compiling
# Julia. It takes every chosen kernel, since cuTile compiles its emitter again
# for each intrinsic signature and tile type, which one kernel of each kind
# leaves to the session (1.6 s of attention's). What each kernel's
# compilation used is checked as loading it from the store checks it
# (`holds_as_stored`), which a session's tasks loading kernels side by side
# would each compile at once. Not tileiras, which compiles no Julia and would
# keep its CUBINs in the object cache. Loading and launching need a device,
# so they compile in the session. Its targets name device 0, as cuBLASExt's
# do.

using PrecompileTools: PrecompileTools, @setup_workload, @compile_workload

# A tile array over no memory, enough to name a kernel: at its offset in a
# buffer at `base`, as `tile_array` places one.
function unbacked_tile_array(T, spec, base)
    if spec.pack > 1
        r = spec.pack
        ptr = Ptr{UInt8}(base) + spec.offset ÷ r
        sizes = (spec.sizes[1] ÷ r, spec.sizes[2:end]...)
        strides = (1, (spec.strides[2:end] .÷ r)...)
        return ct.TileArray(ptr, Int32.(sizes), Int32.(strides))
    end
    S = kernel_eltype(T)
    ct.TileArray(Ptr{S}(base) + spec.offset * sizeof(S), Int32.(spec.sizes), Int32.(spec.strides))
end

# Kernel `k`'s arguments over no memory, for group `g`. Each buffer lies a
# terabyte from the others, so that arrays overlap only where they share one,
# as in a session: the kernel compiles for the aliasing a session's has.
function unbacked_arguments(g, k, workspaces)
    bases = Dict{Any, Int}()
    map(k.args) do spec
        T = spec.buffer isa Int ? g.values[spec.buffer].eltype : workspaces[spec.buffer].eltype
        unbacked_tile_array(T, spec, get!(() -> (length(bases) + 1) << 40, bases, spec.buffer))
    end
end

# The kernels the workload compiles are defined here, since `Generated` is
# closed to it, for an architecture tileiras compiles for without a device.
module Workload end
const WORKLOAD_ARCH = v"12.1"

# An extension has no preferences of its own, since no project names it: its
# workload follows Tempest's, so `[Tempest] precompile_workload = false` turns
# every workload off.
if !isdefined(PrecompileTools, :workload_enabled) || PrecompileTools.workload_enabled(Tempest)
    @setup_workload begin
        sample(dims...) = Float32.(reshape(sin.(1:prod(dims)), dims))
        gelu(x) = x / (1 + exp(-1.702f0 * x))
        rmsnorm(x, w) = x ./ sqrt.(sum(abs2, x; dims = 1) ./ size(x, 1) .+ 1.0f-5) .* w
        # Causal attention over (features, keys or queries, heads, batch), written out.
        function attention(q, k, v)
            s = Tempest.Compiler.contract(k, q, (1, 2, 3, 4), (1, 5, 3, 4), (2, 5, 3, 4))
            s = ifelse.((1:size(s, 1)) .<= (1:size(s, 2))', s, -Inf32)
            Tempest.Compiler.contract(v, exp.(s .- Tempest.logsumexp(s; dims = 1)), (1, 2, 3, 4), (2, 5, 3, 4), (1, 5, 3, 4))
        end
        # Grouped queries: two query heads per key head, the queries over five axes.
        function grouped(q, k, v)
            f, h, n, b = size(q)
            q5 = reshape(q, f, h ÷ size(k, 2), size(k, 2), n, b)
            s = Tempest.Compiler.contract(k, q5, (1, 2, 3, 4), (1, 5, 2, 6, 4), (3, 6, 5, 2, 4))
            s = ifelse.((1:size(s, 1)) .<= (1:size(s, 2))', s, -Inf32)
            Tempest.Compiler.contract(v, exp.(s .- Tempest.logsumexp(s; dims = 1)), (1, 2, 3, 4), (3, 6, 5, 2, 4), (1, 6, 5, 2, 4))
        end
        # A recurrence: a cell stepped over a sequence's slices in a plain loop.
        function recurrent(u, w, xs)
            h = tanh.(w * xs[:, :, 1])
            for t in 2:size(xs, 3)
                h = tanh.(u * h .+ w * xs[:, :, t])
            end
            h
        end
        x, w, b, v, y = sample(64, 48), sample(32, 64), sample(32), sample(64), sample(48, 4096)
        tall, long, h = sample(8192, 16), sample(16, 8192), Float16.(sample(256, 64))
        q, k = sample(16, 32, 2, 2), sample(16, 32, 2, 2)
        losses = [
            ((w, x, b) -> sum(abs2, gelu.(w * x .+ b)), (w, x, b)),
            ((x, v) -> sum(abs2, rmsnorm(x, v)), (x, v)),
            (x -> sum(exp.(x .- Tempest.logsumexp(x; dims = 1)) .* x), (x,)),
            (y -> sum(exp.(y .- Tempest.logsumexp(y; dims = 2))) + sum(maximum(y; dims = 1)), (y,)),
            ((t, l) -> sum(abs2, sum(t; dims = 1)) + sum(abs2, sum(l; dims = 2)) + sum(abs2, l * t), (tall, long)),
            (h -> sum(abs2, sum(abs2, h; dims = 1)) + sum(abs2, h), (h,)),
            ((q, k) -> sum(abs2, attention(q, k, k) .+ q), (q, k)),
            ((q, k) -> sum(abs2, grouped(q, k, k)), (sample(16, 4, 32, 2), sample(16, 2, 32, 2))),
            ((u, w, xs) -> sum(abs2, recurrent(u, w, xs)), (sample(32, 32), sample(32, 16), sample(16, 8, 6))),
            ((e, w, idx) -> sum(abs2, w * e[:, idx]), (sample(64, 32), sample(32, 64), Int32[1, 3, 2, 1, 4, 2, 3, 1])),
        ]
        @compile_workload Tempest.Compiler.in_own_store() do
            for (f, args) in losses, target in (CUDATarget(cuTileGenerator(); device = 0), CUDATarget(cuTileGenerator(); precision = :tf32, device = 0))
                program = Tempest.Compiler.trace((xs...) -> Tempest.withgradient(f, xs...), args...)
                ex = Tempest.Compiler.prepare(program, args...; target, build = false)
                explain(devnull, ex)
                # Again, replaying the decisions the first kept.
                Tempest.Compiler.prepare(program, args...; target, build = false)
                approx = Tempest.Compiler.permits_rewrites(target)
                for g in Tempest.Compiler.group_views(ex), claim in claims(cuTileGenerator(), target, g)
                    workspaces = Dict{Any, Workspace}()
                    for k in schedule_kernels(Context(g, claim.schedule; approx), workspaces)
                        arrays = unbacked_arguments(g, k, workspaces)
                        src = Tempest.Compiler.GeneratedSource(source(k))
                        Tempest.Compiler.content_key("cuTile kernel", src, Tuple{map(Core.Typeof, arrays)...}, nothing, nothing, alias_groups(arrays), WORKLOAD_ARCH, v"1.0", v"1.0", ENTRY; checked = true)
                        flatten!(Any[], src)
                        foreach(a -> flatten!(Any[], a), arrays)
                    end
                end
                # cuTile reads the version of the bytecode it emits from tileiras.
                target.precision === :full && ct.tileiras_available() || continue
                for (g, d) in zip(Tempest.Compiler.group_views(ex), ex.decisions)
                    d !== nothing && d.choice.implementation isa cuTileGenerator || continue
                    workspaces = Dict{Any, Workspace}()
                    s = d.choice.claim.schedule
                    for k in schedule_kernels(Context(g, s; approx), workspaces)
                        arrays = unbacked_arguments(g, k, workspaces)
                        f = Tempest.Compiler.generated(source(k), Workload)
                        occupancy, workers = kernel_hints(k, s)
                        # In the world the kernel was defined in, as its
                        # dependencies name it.
                        Base.invokelatest(f, Tuple{map(Core.Typeof, arrays)...}) do f, tt
                            job = tile_job(f, tt, occupancy, workers, alias_groups(arrays), WORKLOAD_ARCH)
                            ct.invoke_frozen(ct.emit_tile, job)
                            # Dependencies that do not hold as stored just
                            # after the kernel compiled would have a session
                            # compile it again at each load.
                            used = job_dependencies(job)
                            used === nothing || Tempest.Compiler.holds_as_stored(used) ||
                                @warn "What a kernel the workload compiled used does not hold as the store keeps it"
                        end
                    end
                end
            end
            # Exercise scalar lowering trial construction without writing to the
            # object cache, so `trial_spec` and `content_key` compile once here.
            for (f, kinds, R) in ((+, ((:tile, Float32), (:tile, Float32)), Float32),
                    (exp, ((:tile, Float32),), Float32),
                    (ifelse, ((:tile, Bool), (:tile, Float32), (:literal, Float32, 2.0f0)), Float32))
                all_tile_kinds(kinds)
                src, arrays = trial_spec(f, kinds, R)
                Tempest.Compiler.content_key("cuTile kernel", Tempest.Compiler.GeneratedSource(src), Tuple{map(Core.Typeof, arrays)...}, nothing, nothing, (), WORKLOAD_ARCH, v"1.0", v"1.0", ENTRY; checked = true)
            end
        end
    end
    # What runs a compilation on a cache miss, and the device launch & trial
    # entry points, which the workload leaves out since they need a device or
    # would write the cache.
    precompile(Tuple{Compilation})
    precompile(Tuple{LoweringTrial})
    precompile(Tuple{typeof(spawn_trial), LoweringTrial, Vector{Any}})
    precompile(Tuple{typeof(fetch_trial), Task})
    precompile(Tuple{typeof(all_lowered), Vector{Apply}, GroupView})
    precompile(Tuple{typeof(trial), Any, Any, Any, VersionNumber})
    precompile(Tuple{typeof(compiled_binary), Any, Any, Any, Any, Any, VersionNumber})
    precompile(Tuple{typeof(compiled_function), Any, Any, Any, Any, Any})
    precompile(Tuple{typeof(tile_function), Any, Vector{Any}, Any, Any})
    precompile(Tuple{typeof(tile_launch), Any, Vector{Any}, Tuple, Any, Any})
    precompile(Tuple{typeof(TileLaunch), CuFunction, Any, Vector{Any}, Tuple})
    precompile(Tuple{typeof(build_claim), cuTileGenerator, Claim, CUDATarget, GroupView, Vector{Any}, Nothing})
    precompile(Tuple{typeof(launch_kernels), Emitted, Vector{Int}, Vector{Any}, TileSchedule, CUDATarget})
    for T in (Float32, Float16, BFloat16, Int32, Int64, UInt8)
        precompile(Tuple{typeof(tile_array), CuArray{T, 1, CUDACore.DeviceMemory}, ArgSpec})
        for N in (1, 2, 3, 4)
            precompile(Tuple{Type{ct.TileArray}, Ptr{T}, NTuple{N, Int32}, NTuple{N, Int32}})
        end
    end
    precompile(Tuple{TileRun})
    precompile(Tuple{typeof(repoint!), TileRun, Int, CuArray{Float32, 1, CUDACore.DeviceMemory}})
end
