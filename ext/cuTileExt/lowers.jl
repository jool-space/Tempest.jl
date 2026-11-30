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

# Core Tile IR scalar primitives that cuTile always lowers over tile types
# without branching control flow. Skipping trial compilation for these avoids
# compiling/loading ~16 trial kernels per model while transcendentals (`tanh`,
# `^`, `exp10`, `log10`, `expm1`, ...) and user functions still run `trial`.
Base.@nospecializeinfer function builtin_lowered(@nospecialize(f), @nospecialize(kinds), @nospecialize(R))
    if f === identity || f === (+) || f === (-) || f === (*) || f === abs2
        R <: TILE_TYPES && R !== Bool || return false
        for i in 1:nfields(kinds)
            pair = getfield(kinds, i)
            getfield(pair, 1) === :literal || getfield(pair, 2) !== Bool || return false
        end
        return true
    end
    (f === (==) || f === (!=) || f === (<) || f === (<=) || f === (>) || f === (>=)) && return R === Bool
    f === ifelse && return nfields(kinds) == 3 && getfield(getfield(kinds, 1), 2) === Bool && R <: TILE_TYPES
    if f === (/) || f === exp || f === sqrt
        (R === Float32 || R === Float64) || return false
        for i in 1:nfields(kinds)
            pair = getfield(kinds, i)
            getfield(pair, 1) === :literal && continue
            x = getfield(pair, 2)
            (x === Float32 || x === Float64) || return false
        end
        return true
    end
    false
end

"""
Whether the generator lowers `t`, an `Apply` in `g`. True for what it lowers
itself, for core Tile IR primitives (`builtin_lowered`), for a function of
literals, which it applies on the host, for arguments or results it has no
tiles for, which `expressible` rejects, and while a preparation compiles
nothing (`compiling`).
"""
function lowered(t::Apply, g)
    (own(t.f) || all_elements(a -> a isa Lit, t.args)) && return true
    kinds = map_elements(a -> a isa Lit ? (:literal, placeholder(a.value)) : (:tile, term_eltype(a, g)), t.args)
    all(((kind, x),) -> kind === :literal || x <: TILE_TYPES, kinds) && t.eltype <: TILE_TYPES || return true
    builtin_lowered(t.f, kinds, t.eltype) && return true
    Implement.compiling() || return true
    arch = ct.device_sm_arch()
    key = Any[t.f, Tempest.Compiler.definitions((t.f,)), kinds, t.eltype, arch]
    found = get(LOWERED, key, nothing)
    found === nothing || return found
    asked = Tempest.Compiler.session()
    res = Tempest.Compiler.once!(LoweringTrial(t.f, kinds, t.eltype, arch), LOWERED_IN_FLIGHT, key)
    get!(LOWERED, key, res, asked)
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
    params, body, args = Symbol[], Expr[], Any[]
    for (i, pair) in enumerate(kinds)
        kind, x = pair
        kind === :literal && (push!(args, x); continue)
        a, y = Symbol(:arg, i), Symbol(:t, i)
        push!(types, trial_storage(x))
        push!(params, a)
        load = :($(ct.load)($a; index = Int32(1), shape = ($TRIAL,)))
        push!(body, :($y = $(x === Bool ? :($load .!= Int32(0)) : load)))
        push!(args, y)
    end
    y = over_tiles(f, args)
    R === Bool && (y = converted_tile(Int32, y))
    source = :(function (out, $(params...))
        $(body...)
        $(ct.store)(out; index = Int32(1), tile = $y)
        return
    end)
    # Distinct 1 TiB-spaced unbacked pointers: zero GPU allocations and zero
    # aliasing, and the trial needs no GPU driver module upload since it never
    # launches.
    arrays = Any[ct.TileArray(Ptr{T}(i << 40), (Int32(TRIAL),), (Int32(1),)) for (i, T) in enumerate(types)]
    (source, arrays)
end

Base.@nospecializeinfer function trial(@nospecialize(f), @nospecialize(kinds), @nospecialize(R), arch::VersionNumber)
    source, arrays = trial_spec(f, kinds, R)
    tt = Tuple{map(Core.Typeof, arrays)...}
    groups = alias_groups(arrays)
    try
        compiled_binary(Tempest.Compiler.generated(source), tt, nothing, nothing, groups, arch)
        true
    catch err
        err isa InterruptException && rethrow()
        @debug "cuTile does not lower $f over $(kinds)" exception = err
        false
    end
end
