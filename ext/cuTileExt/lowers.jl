# Which scalar functions the generator lowers over tiles: found by compiling a
# trial kernel that applies the function once, through the kernel cache, so
# that a function cuTile lowers compiles once per machine and loads after, and
# one it cannot fails once and fails from the cache after (`store_failure`).
# Asked as the generator claims (`expressible`): a group that applies a
# function cuTile has no lowering for, like Base's `exp10`, which branches on a
# comparison of its argument, is not claimed, rather than claimed and failing
# to build.

# What the generator lowers itself rather than as a scalar function over
# tiles: a fold's element of several components, a product's weight, and
# conversions.
own(f) = f === tuple || f isa Weight || f isa Cast

# The length of a trial's tiles.
const TRIAL = 16

# Answers by function, with its definition where no package's (see
# `Tempest.Compiler.definitions`), the kinds of its arguments, its result's
# type and the architecture the trial compiled for: a function one
# architecture's assembler takes, another's may not. Keyed as `Vector{Any}` so
# `Dict` lookup compiles once rather than per scalar function type, with
# concurrent trials deduplicated in `LOWERED_IN_FLIGHT`.
const LOWERED = Tempest.Compiler.SessionTable{Vector{Any}, Bool}()
const LOWERED_IN_FLIGHT = Tempest.Compiler.SessionTable{Vector{Any}, Task}()

# A single non-parametric callable for `once!`, avoiding a closure type per
# scalar function.
struct LoweringTrial
    f::Any
    kinds::Any
    R::DataType
    arch::VersionNumber
end

(t::LoweringTrial)() = trial(t.f, t.kinds, t.R, t.arch)

Implement.lowers(::cuTileGenerator, ::CUDATarget, t, g) = lowered(t, g)

# Whether every element of `kinds` is a literal or a tile-typed (or narrow-float)
# argument, read by fields so nothing compiles per tuple type.
Base.@nospecializeinfer function all_tile_kinds(@nospecialize(kinds))
    for i in 1:nfields(kinds)
        pair = getfield(kinds, i)
        if getfield(pair, 1) !== :literal
            T = getfield(pair, 2)
            T <: TILE_TYPES || narrow_float(T) || return false
        end
    end
    true
end

# The `(f, kinds, R)` triple to trial for `t::Apply` in `g`, or `nothing` when
# `t` needs no trial: lowered directly (`own`, except a `Cast` from a narrow
# float whose lowering depends on the target SM), applied to literals alone on
# the host, or over non-tile types that `expressible` rejects. A literal names
# its type beside its placeholder so `2::Int64` and `2.0f0::Float32` do not
# collide in `LOWERED` while hashing apart in the kernel cache.
function lowering_query(t::Apply, g)
    if t.f isa Cast && length(t.args) == 1
        arg = only(t.args)
        src = term_eltype(arg, g)
        if narrow_float(src) && t.eltype <: TILE_TYPES
            bits = arg isa Load ? g.values[arg.value].bits : 8 * sizeof(src)
            kind = bits < 8 * sizeof(src) ? (:tile, src, bits) : (:tile, src)
            return (t.f, (kind,), t.eltype)
        end
        return nothing
    end
    (own(t.f) || all_elements(a -> a isa Lit, t.args)) && return nothing
    kinds = map_elements(t.args) do a
        if a isa Lit
            (:literal, typeof(a.value), placeholder(a.value))
        else
            T = term_eltype(a, g)
            bits = a isa Load ? g.values[a.value].bits : 8 * sizeof(T)
            bits < 8 * sizeof(T) ? (:tile, T, bits) : (:tile, T)
        end
    end
    all_tile_kinds(kinds) && t.eltype <: TILE_TYPES || return nothing
    (t.f, kinds, t.eltype)
end

spawn_trial(job::LoweringTrial, key::Vector{Any}) = Threads.@spawn Tempest.Compiler.once!(job, LOWERED_IN_FLIGHT, key)

function fetch_trial(task::Task)
    try
        fetch(task)
    catch err
        err isa TaskFailedException ? throw(err.task.exception) : rethrow()
    end
end

"""
Whether the generator lowers `t`, an `Apply` in `g`. True for what it lowers
itself, for a function of literals, which it applies on the host, for
arguments or results it has no tiles for, which `expressible` rejects, and
while a preparation compiles nothing (`compiling`).
"""
function lowered(t::Apply, g)
    Implement.compiling() || return true
    q = lowering_query(t, g)
    q === nothing && return true
    f, kinds, R = q
    arch = ct.device_sm_arch()
    key = Any[f, Tempest.Compiler.definitions((f,)), kinds, R, arch]
    found = get(LOWERED, key, nothing)
    found === nothing || return found
    asked = Tempest.Compiler.session()
    res = Tempest.Compiler.once!(LoweringTrial(f, kinds, R, arch), LOWERED_IN_FLIGHT, key)
    get!(LOWERED, key, res, asked)
end

# Whether the generator lowers every `Apply` in `applies` for `g`, running any
# uncached unique trials concurrently in one burst and deduplicating against
# `LOWERED_IN_FLIGHT` across tasks.
function all_lowered(applies::Vector{Apply}, g::GroupView)
    isempty(applies) && return true
    Implement.compiling() || return true
    arch = nothing
    pending_keys = Vector{Any}[]
    pending_jobs = LoweringTrial[]
    pending_asked = UInt[]
    for t in applies
        q = lowering_query(t, g)
        q === nothing && continue
        f, kinds, R = q
        arch === nothing && (arch = ct.device_sm_arch())
        key = Any[f, Tempest.Compiler.definitions((f,)), kinds, R, arch]
        found = get(LOWERED, key, nothing)
        if found !== nothing
            found || return false
            continue
        end
        key in pending_keys && continue
        push!(pending_keys, key)
        push!(pending_jobs, LoweringTrial(f, kinds, R, arch))
        push!(pending_asked, Tempest.Compiler.session())
    end
    n = length(pending_keys)
    n == 0 && return true
    if n == 1
        res = Tempest.Compiler.once!(pending_jobs[1], LOWERED_IN_FLIGHT, pending_keys[1])
        return get!(LOWERED, pending_keys[1], res, pending_asked[1])
    end
    tasks = Vector{Task}(undef, n)
    for i in 1:n
        tasks[i] = spawn_trial(pending_jobs[i], pending_keys[i])
    end
    for i in 1:n
        try wait(tasks[i]) catch end
    end
    ok = true
    for i in 1:n
        res = fetch_trial(tasks[i])
        get!(LOWERED, pending_keys[i], res, pending_asked[i])
        ok &= res
    end
    ok
end

# A literal argument enters the trial as a two of its type, so that a
# function is tried once per type rather than per value; a function that
# lowers some literals and not others fails at build (see `build_group`).
placeholder(x) = x isa Number && !(x isa Bool) ? oftype(x, 2) : x

# Bools are stored as bytes (`kernel_eltype`); a trial's come from a
# comparison and leave converted.
trial_storage(T) = T === Bool ? Int32 : T

Base.@nospecializeinfer function trial_spec(@nospecialize(f), @nospecialize(kinds), @nospecialize(R))
    types = DataType[trial_storage(R)]
    lengths = Int[TRIAL]
    params, body, args = Symbol[], Expr[], Any[]
    for i in 1:nfields(kinds)
        pair = getfield(kinds, i)
        kind = getfield(pair, 1)
        if kind === :literal
            push!(args, getfield(pair, nfields(pair)))
            continue
        end
        x = getfield(pair, 2)
        bits = nfields(pair) >= 3 ? getfield(pair, 3) : 8 * sizeof(x)
        a, y = Symbol(:arg, i), Symbol(:t, i)
        push!(params, a)
        if bits < 8 * sizeof(x)
            r = 8 ÷ bits
            push!(types, UInt8)
            push!(lengths, TRIAL ÷ r)
            load = :($(ct.load)($a; index = Int32(1), shape = ($(TRIAL ÷ r),)))
            push!(body, :($y = reinterpret($x, $load)))
        else
            push!(types, trial_storage(x))
            push!(lengths, TRIAL)
            load = :($(ct.load)($a; index = Int32(1), shape = ($TRIAL,)))
            push!(body, :($y = $(x === Bool ? :($load .!= Int32(0)) : load)))
        end
        push!(args, y)
    end
    y = f isa Cast ? converted_tile(R, only(args)) : over_tiles(f, args)
    R === Bool && (y = converted_tile(Int32, y))
    source = :(function (out, $(params...))
        $(body...)
        $(ct.store)(out; index = Int32(1), tile = $y)
        return
    end)
    # Distinct 1 TiB-spaced unbacked pointers: zero GPU allocations and zero
    # aliasing, and the trial needs no GPU driver module upload since it never
    # launches.
    arrays = Any[ct.TileArray(Ptr{T}(i << 40), (Int32(n),), (Int32(1),)) for (i, (T, n)) in enumerate(zip(types, lengths))]
    (source, arrays)
end

Base.@nospecializeinfer function trial(@nospecialize(f), @nospecialize(kinds), @nospecialize(R), arch::VersionNumber)
    source, arrays = trial_spec(f, kinds, R)
    tt = Tuple{map(Core.Typeof, arrays)...}
    try
        # Trial arrays are 1 TiB apart and never alias (`()`).
        compiled_binary(Tempest.Compiler.GeneratedSource(source), tt, nothing, nothing, (), arch)
        true
    catch err
        err isa InterruptException && rethrow()
        @debug "cuTile does not lower $f over $(kinds)" exception = err
        false
    end
end
