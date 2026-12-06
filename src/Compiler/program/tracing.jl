# Tracing: ordinary Julia array code runs on stand-ins that record nodes.
#
# There is one scalar stand-in, `Traced`, a handle to a node that behaves as a
# number. Outside a broadcast it is a scalar result such as `sum(x)`. Inside a
# broadcast it stands for the element of an array node: the broadcast function
# runs on handles, and each primitive operation it performs records a `Map`
# whose shape is the broadcast of its inputs' shapes. So a user's scalar
# function enters the program as primitives, and derivative rules are written
# as ordinary Julia on handles. A function that cannot run on handles (it
# branches on a traced value, say) is recorded whole, as an opaque `Map`.
#
# A traced array is memory, as a Julia array is: an array the traced code
# allocates can be written, and each write is a functional update (see
# `write!`). Views, reshapes and transposes share the memory of the array they
# are made from.

public logsumexp, TracedArray, Traced, contract, record_map

"""
How a traced array shares the memory of `parent`: it is `op`, a selection, a
reshape or a permutation, of `parent` and of the nodes `inputs` (a
selection's index arrays).
"""
struct Layout{A}
    parent::A
    op::Operation
    inputs::Tuple{Vararg{Int}}
end

"""
An array a program is written with: a stand-in that records what is done to
it as nodes of its tape. It is memory, as a Julia array is: an array the
traced code allocates can be written, and views, reshapes and transposes
share the memory of the array they are made from. A package that adds
functions programs call defines them on it, in Tempest's primitives.
"""
mutable struct TracedArray{T, N} <: AbstractArray{T, N}
    const tape::Tape
    # The node holding the array's contents. A write records a new node and
    # moves the array, and every array sharing its memory, to it.
    id::Int
    const dims::NTuple{N, Int}
    # The array whose memory this one shares, or nothing.
    const layout::Union{Nothing, Layout}
    # The layouts made from this array, which read its writes.
    const views::Vector{WeakRef}
end

"""
A number a program computes: a stand-in for a scalar result such as `sum(x)`,
and, inside a broadcast, for an element of an array, which the broadcast's
function runs on, each primitive operation it performs recorded. A package
whose scalar function does not trace, a `ccall` say, defines it on `Traced` in
operations that do; `scalar_partials` rules receive it too.
"""
struct Traced{T} <: Real
    tape::Tape
    id::Int
end

TracedArray{T, N}(tape::Tape, id::Int, dims) where {T, N} = TracedArray{T, N}(tape, id, dims, nothing, WeakRef[])
TracedArray(tape::Tape, id::Int) =
    TracedArray{tape.nodes[id].eltype, length(tape.nodes[id].dims)}(tape, id, tape.nodes[id].dims, nothing, WeakRef[])
Traced(tape::Tape, id::Int) = Traced{tape.nodes[id].eltype}(tape, id)

# A handle names its node only while its function is traced: a roll leaves
# the nodes it rolls where they are (see `roll!`), and the trace's end closes
# the tape. Every use of a handle reads its node's place here, so that one
# whose trace has ended is refused where it is read, never read as another
# program's value.
@inline Base.getproperty(x::Union{TracedArray, Traced}, name::Symbol) = name === :id ? named(x) : getfield(x, name)

@inline function named(x::Union{TracedArray, Traced})
    stale(x) && throw(ArgumentError(ENDED))
    getfield(x, :id)
end

stale(@nospecialize(x::Union{TracedArray, Traced})) = !getfield(x, :tape).open

const ENDED = "a traced value was read after the trace that made it ended: the traced function stored it where it \
    outlived the function's run, in a `Ref`, a variable it captures, a global or a container. A traced value stands for \
    one only while its function is traced: return it from the function"

node(@nospecialize(x::Union{TracedArray, Traced})) = x.tape.nodes[x.id]

# A handle stands for a value only on its tape, while the program is traced:
# held by an operation, as a constant's value or captured by a function the
# program calls, it would be read where it means nothing.
const HANDLE_AS_DATA = "a traced value would be recorded as data: a function the program calls holds one, captured or \
    bound, as a broadcast's or a fold's function capturing a traced number or a host array of them does. Pass traced \
    values as arguments of the broadcast, and arrays the program makes rather than host arrays of traced numbers"

"Whether `x` holds a handle: itself, or among its elements, keys, values or fields."
holds_handle(@nospecialize(x)) = holds_handle(x, nothing)
Base.@nospecializeinfer function holds_handle(@nospecialize(x), seen)
    x isa Union{Traced, TracedArray} && return true
    T = typeof(x)
    (isbitstype(T) || x isa Union{AbstractString, Symbol, Module, Type, Tape}) && return false
    x isa AbstractArray && isbitstype(eltype(x)) && return false
    if ismutable(x)
        seen === nothing && (seen = Base.IdSet{Any}())
        x in seen && return false
        push!(seen, x)
    end
    # A container's elements, a dictionary's pairs, are walked in a loop, each
    # by a call on whatever it is. `any` over a container of unknown type would
    # be inferred against each of the few methods `any` has, Tempest's own for
    # traced arrays among them though a traced array never gets this far, and
    # that inference, with every caller of this walk, is voided whenever a
    # package loaded later adds a method of `any`.
    if x isa Union{AbstractArray, Tuple, NamedTuple, AbstractSet, AbstractDict}
        for y in x
            holds_handle(y, seen) && return true
        end
        return false
    end
    any(k -> isdefined(x, k) && holds_handle(getfield(x, k), seen), 1:fieldcount(T))
end

Base.size(x::TracedArray) = x.dims
Base.IndexStyle(::Type{<:TracedArray}) = IndexCartesian()
Base.show(io::IO, x::TracedArray{T, N}) where {T, N} =
    print(io, "TracedArray{$T}(%", getfield(x, :id), ", ", x.dims, stale(x) ? ", stale)" : ")")
Base.show(io::IO, ::MIME"text/plain", x::TracedArray) = show(io, x)
Base.show(io::IO, x::Traced{T}) where {T} = print(io, "Traced{$T}(%", getfield(x, :id), stale(x) ? ", stale)" : ")")

function broadcast_dims(@nospecialize(dims...))
    n = maximum(length, dims; init = 0)::Int
    ntuple(n) do k
        extent = 1
        for d in dims
            e = (k <= length(d) ? d[k] : 1)::Int
            e == 1 && continue
            extent == 1 || extent == e || throw(DimensionMismatch("cannot broadcast shapes $(dims)"))
            extent = e
        end
        extent
    end
end

# Zero-length prototype for a bit-packed input array, used to query the array
# package's own broadcast rules without restating them.
function empty_prototype(x::AbstractArray)
    try
        similar(x, ntuple(_ -> 0, ndims(x)))
    catch
        similar(x, (0,))
    end
end

struct YieldEltype{R} end
(::YieldEltype{R})(xs...) where {R} = Base.inferencebarrier(nothing)::R

function collect_broadcast_prototypes!(protos, @nospecialize(bc::Broadcast.Broadcasted), tape::Tape)
    for arg in getfield(bc, :args)
        if arg isa Broadcast.Broadcasted
            collect_broadcast_prototypes!(protos, arg, tape)
        elseif arg isa TracedArray
            p = get(tape.prototypes, arg.id, nothing)
            p === nothing || push!(protos, p)
        elseif arg isa AbstractArray
            is_packed(eltype(arg), storage_bits(arg)) && push!(protos, empty_prototype(arg))
        end
    end
end

function proto_arg(@nospecialize(a), tape::Tape)
    a isa Broadcast.Broadcasted &&
        return Broadcast.broadcasted(getfield(a, :f), map_elements(x -> proto_arg(x, tape), getfield(a, :args))...)
    if a isa TracedArray
        p = get(tape.prototypes, a.id, nothing)
        p === nothing || return p
        return Array{node(a).eltype}(undef, ntuple(_ -> 0, ndims(a)))
    elseif a isa Traced
        return zero(node(a).eltype)
    elseif a isa AbstractArray
        is_packed(eltype(a), storage_bits(a)) && return empty_prototype(a)
        return Array{eltype(a)}(undef, ntuple(_ -> 0, ndims(a)))
    end
    a
end

# Query the array package's own broadcast on zero-length prototypes of the
# operands (zero elements executed) to determine whether the eager broadcast
# returns a packed array, and if so return its prototype.
function broadcast_result_prototype(@nospecialize(bc::Broadcast.Broadcasted), tape::Tape, ::Type{R}) where {R}
    isempty(tape.prototypes) && return nothing
    protos = Any[]
    collect_broadcast_prototypes!(protos, bc, tape)
    isempty(protos) && return nothing
    res = try
        Broadcast.materialize(proto_arg(bc, tape))
    catch
        broadcast(YieldEltype{R}(), protos...)
    end
    is_packed(R, storage_bits(res)) ? res : nothing
end

constant!(tape::Tape, x::Number) = record!(tape, Constant(x), (), (), typeof(x); scalar = true)
function constant!(tape::Tape, x::AbstractArray{<:Number})
    holds_traced(x) && throw(ArgumentError(HOST_CONTAINER))
    push!(tape.met, x)
    T = eltype(x)
    b = storage_bits(x)
    packed = is_packed(T, b)
    data = packed ? collect(UInt8, storage_leaf(x)) : collect(x)
    id = record!(tape, Constant(data), (), size(x), T; bits = b)
    packed && (tape.prototypes[id] = empty_prototype(x))
    id
end

# A tuple of numbers read at a traced position, a model's flags at a layer's
# index say, is a constant vector of the program read there. Base's method for
# a position of another type than `Int` converts it and reads again, which for
# a traced position recurses until the stack overflows.
Base.getindex(t::Tuple{Vararg{Number}}, i::Traced{<:Integer}) =
    isempty(t) || any(x -> x isa Traced, t) ? throw(ArgumentError(TUPLE_AT_TRACED)) :
    TracedArray(i.tape, constant!(i.tape, collect(t)))[i]
Base.getindex(::Tuple, ::Traced{<:Integer}) = throw(ArgumentError(TUPLE_AT_TRACED))

const TUPLE_AT_TRACED = "a tuple read at a traced position is a constant vector of the program, which holds numbers: \
    choose among arrays at a traced position by `ifelse`, or select from them stacked"

# A host array of traced numbers, as a comprehension, `map` over a range or
# `[a, b]` makes, is trace-time organisation of the numbers it holds, as a
# vector of traced arrays is (see `nested`): never data, which a handle means
# nothing as, and never an array the tracer makes of them unasked. An
# operation that takes an array of numbers, a broadcast with traced arrays, a
# write, a product, is given an array the program makes.
const HOST_CONTAINER = "a host array of traced numbers, as a comprehension or `map` over a range makes, holds them \
    for the trace and is no array of the program: an operation on arrays takes one the program makes, by `stack` of \
    traced arrays, a reduction along `dims`, or `map` or `mapslices` over slices"

# Julia's generic methods over such an array, a product's say, allocate a
# host array of traced numbers and fill it with plain ones, which no tape
# holds.
Traced(::Number) = throw(ArgumentError(HOST_CONTAINER))
Traced{T}(::Number) where {T} = throw(ArgumentError(HOST_CONTAINER))
Traced{T}(x::Traced{T}) where {T} = x

# Whether `x` is a host array some of whose elements are traced numbers.
# An array of numbers of one plain type holds none, and is not walked: a
# model's weights, or a device array, which is not read element by element.
function holds_traced(@nospecialize(x))
    x isa AbstractArray{<:Number} && !(x isa TracedArray) || return false
    T = eltype(x)
    isconcretetype(T) && !(T <: Traced) && return false
    holds_element(Traced, x)
end

# Whether some element of host array `x` is a `T`, found by a loop, as
# `holds_handle` walks: `any` over an array of unknown type would be inferred
# against Tempest's own `any` for traced arrays, though a traced array never
# comes here, and voided when a package loaded later adds a method of `any`.
function holds_element(::Type{T}, @nospecialize(x::AbstractArray)) where {T}
    for v in x
        v isa T && return true
    end
    false
end

# A range is the index itself: it stays a range, and lowers to a formula
# rather than an array in memory, as does a range reshaped or transposed. So
# `reshape(1:size(x, 2), 1, :)` broadcast against `x` is the position along
# its second axis, and `reshape(1:length(x), size(x))` the linear index.
constant!(tape::Tape, x::AbstractRange{<:Integer}) = record!(tape, Constant(x), (), size(x), eltype(x))
constant!(tape::Tape, x::Base.ReshapedArray{<:Integer, N, <:AbstractRange}) where {N} =
    record!(tape, Reshape(), (constant!(tape, parent(x)),), size(x), eltype(x))
constant!(tape::Tape, x::LinearAlgebra.AdjOrTrans{<:Integer, <:AbstractRange}) =
    record!(tape, Reshape(), (constant!(tape, parent(x)),), size(x), eltype(x))

operand_id(tape, @nospecialize(x::Union{Traced, TracedArray})) = x.id
operand_id(tape, x::Number) = constant!(tape, x)

# The tape of the traced operands among `args`, or among a broadcast's: a
# map of traced operands has one, and so has a broadcast of `TracedStyle`,
# which a traced operand gave its style.
function tape_of(@nospecialize(args...))
    for a in args
        a isa Union{Traced, TracedArray} && return getfield(a, :tape)
        a isa Broadcast.Broadcasted || continue
        tape = tape_in(a)
        tape === nothing || return tape
    end
    error("no traced operand")
end

# A plain number, or a handle to a scalar constant: its value; else nothing.
constant_value(x::Traced) = (op = node(x).op; op isa Constant && op.value isa Number ? op.value : nothing)
constant_value(x::Number) = x
constant_value(x) = nothing
plain(x) = constant_value(x) !== nothing
one_(x) = plain(x) && isone(constant_value(x))
zero_(x) = plain(x) && iszero(constant_value(x))
# Exact identities: multiplying or dividing by one, adding or subtracting zero.
# They return an operand unchanged, so equal values stay one node.
neutral(::typeof(*), a, b) = one_(b) ? a : one_(a) ? b : nothing
neutral(::typeof(/), a, b) = one_(b) ? a : nothing
neutral(::typeof(+), a, b) = zero_(b) ? a : zero_(a) ? b : nothing
neutral(::typeof(-), a, b) = zero_(b) ? a : nothing
neutral(f, args...) = nothing

function simplify(@nospecialize(f), @nospecialize(args...))
    length(args) == 2 && any(plain, args) || return nothing
    a = neutral(f, args...)
    a isa Traced || return nothing
    n = node(a)
    dims = broadcast_dims(map(x -> x isa Traced ? node(x).dims : (), args)...)
    T = Base.promote_op(f, map(x -> x isa Traced ? node(x).eltype : typeof(x), args)...)
    n.dims == dims && n.eltype === T && n.scalar == all(x -> !(x isa Traced) || node(x).scalar, args) ? a : nothing
end

# The tracer does not specialize on what it traces. A program's functions
# and shapes are its data, and Julia code specialized on them is compiled
# once per program, hundreds of instances for a transformer step, before a
# single node is recorded. So the tracer's entry points take their arguments
# unspecialized and dispatch at run time, which costs a traced operation
# about a microsecond.
"""
    record_map(f, args...) -> Traced

`f` applied elementwise to the operands, traced numbers and plain ones,
broadcast together, recorded as one map: a primitive of the program, as
`tanh` is, which every target runs as `f` on the elements. A package whose
scalar function branches on its argument makes it a primitive with a method on
`Traced` that records it so, and differentiable with a `scalar_partials` rule.
"""
function record_map(@nospecialize(f), @nospecialize(args...))
    simplified = simplify(f, args...)
    simplified === nothing || return simplified
    tape = tape_of(args...)
    ids = Tuple(Int[operand_id(tape, a) for a in args])
    nodes = tape.nodes
    dims = broadcast_dims(map(i -> nodes[i].dims, ids)...)
    T = Base.promote_op(f, map(i -> nodes[i].eltype, ids)...)
    scalar = all(i -> nodes[i].scalar, ids)
    Traced(tape, record!(tape, Map(f), ids, dims, T; scalar))
end

# Primitive scalar functions. Each has a derivative rule in `differentiate.jl`.
# `>`, `>=` and `!=` are not among them: Base states each once for every type,
# as `<`, `<=` and `==` with the operands swapped or the result negated, and a
# method of Tempest's beside that one would void every caller Julia compiled
# against it.
const UNARY = (
    :-, :abs, :abs2, :sign, :exp, :exp2, :exp10, :expm1, :log, :log2, :log10, :log1p,
    :sqrt, :cbrt, :sin, :cos, :tan, :sinh, :cosh, :tanh, :asin, :acos, :atan, :asinh,
    :acosh, :atanh, :inv, :floor, :ceil, :round, :trunc, :isnan, :isinf, :isfinite,
    :signbit, :!,
)
const BINARY = (
    :+, :-, :*, :/, :^, :max, :min, :atan, :copysign, :flipsign, :rem, :mod, :div, :fld,
    :cld, :<, :<=, :(==), :isless, :&, :|, :xor,
)

for f in UNARY
    @eval Base.$f(x::Traced) = record_map(Base.$f, x)
end

for f in BINARY
    @eval begin
        Base.$f(x::Traced, y::Traced) = record_map(Base.$f, x, y)
        Base.$f(x::Traced, y::Real) = record_map(Base.$f, x, y)
        Base.$f(x::Real, y::Traced) = record_map(Base.$f, x, y)
        Base.$f(x::Traced, y::Bool) = record_map(Base.$f, x, y)
        Base.$f(x::Bool, y::Traced) = record_map(Base.$f, x, y)
    end
end

Base.:+(x::Traced) = x
Base.:^(x::Traced, p::Integer) = record_map(^, x, p)
# A traced choice is between operands of a map: numbers and traced arrays.
Base.ifelse(@nospecialize(c::Traced), a::Union{Number, TracedArray}, b::Union{Number, TracedArray}) = record_map(ifelse, c, a, b)
Base.muladd(@nospecialize(a::Traced), b::Real, c::Real) = record_map(muladd, a, b, c)
Base.muladd(a::Real, @nospecialize(b::Traced), c::Real) = record_map(muladd, a, b, c)
Base.muladd(a::Real, b::Real, c::Traced) = record_map(muladd, a, b, c)
Base.muladd(@nospecialize(a::Traced), @nospecialize(b::Traced), c::Real) = record_map(muladd, a, b, c)
Base.muladd(@nospecialize(a::Traced), @nospecialize(b::Traced), c::Traced) = record_map(muladd, a, b, c)
Base.muladd(@nospecialize(a::Traced), b::Real, c::Traced) = record_map(muladd, a, b, c)
Base.muladd(a::Real, @nospecialize(b::Traced), c::Traced) = record_map(muladd, a, b, c)
Base.fma(@nospecialize(a::Traced), b::Real, c::Real) = muladd(a, b, c)
Base.clamp(@nospecialize(x::Traced), lo::Real, hi::Real) = min(max(x, lo), hi)

# `x^2` and other literal powers reach here from broadcasts and from code.
function Base.literal_pow(::typeof(^), @nospecialize(x::Traced), ::Val{p}) where {p}
    p == 0 && return one(node(x).eltype)
    p == 1 && return x
    p == 2 && return x * x
    p == -1 && return inv(x)
    record_map(^, x, p)
end

cast(::Type{T}, x::Traced) where {T} = node(x).eltype === T ? x : record_map(Cast{T}(), x)

for T in (Float16, Float32, Float64, BFloat16, Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, Bool)
    @eval (::Type{$T})(x::Traced) = cast($T, x)
end

Base.convert(::Type{T}, x::Traced) where {T <: Number} = cast(T, x)
# Whether Base converts every number of type `S` to `T` without looking at
# its value: to its own type; to a float, rounded; to an integer that holds
# every `S`. Any other conversion Base checks, an error where the value does
# not fit, which a compiled program has no way to raise.
unchecked(::Type{T}, ::Type{S}) where {T, S} = T === S || T <: AbstractFloat && S <: Union{AbstractFloat, Integer} ||
    T <: Integer && S <: Integer && typemin(T) <= typemin(S) && typemax(S) <= typemax(T)

# To a traced number's type, which a container typed by the first number it
# held asks of the next, `push!` into `[a]` or `r[] = b` of a `Ref`: the
# number in that type where Base converts any number of its type, and
# refused where Base would check the value, so that nothing is silently
# another number.
function Base.convert(::Type{Traced{T}}, x::Traced{S}) where {T, S}
    unchecked(T, S) || throw(ArgumentError("a traced $S is stored where a traced $T is held, as `push!` into `[a]`, an element \
        assigned, a `Ref` set or a typed local store it: Base converts it by checking its value, an error where a $T cannot hold \
        it, which a compiled program cannot raise. Hold the wider type from the first number on, or say the conversion where the \
        number is made, `$T(x)`, which converts as a kernel does, a value a $T cannot hold undefined"))
    cast(T, x)
end
Base.float(x::Traced{T}) where {T} = cast(float(T), x)
Base.oftype(@nospecialize(x::Traced{T}), y::Real) where {T} = convert(T, y)
Base.oftype(@nospecialize(x::Traced{T}), y::Traced) where {T} = cast(T, y)

# An array converts as Base converts one to an `Array`'s type: to its own
# type, itself; to another element type, a copy of its elements cast, which
# `push!` into a vector of arrays of that type makes; to another number of
# axes, by no method.
TracedArray{T, N}(x::TracedArray{<:Any, N}) where {T, N} = TracedArray(x.tape, cast(T, handle(x)).id)
TracedArray{T}(x::TracedArray{<:Any, N}) where {T, N} = TracedArray{T, N}(x)
Base.AbstractArray{T, N}(x::TracedArray{<:Any, N}) where {T, N} = TracedArray{T, N}(x)
Base.convert(::Type{T}, x::TracedArray) where {T <: TracedArray} = x isa T ? x : T(x)

# Rounding to a type, `round(Int, x)` or `floor(Int32, x)`, is Base's: the
# number rounded in the mode, then converted. Base asks a new number for its
# rounding by mode, which is the primitive of that name.
Base.round(@nospecialize(x::Traced), ::RoundingMode{:Nearest}) = round(x)
Base.round(@nospecialize(x::Traced), ::RoundingMode{:Down}) = floor(x)
Base.round(@nospecialize(x::Traced), ::RoundingMode{:Up}) = ceil(x)
Base.round(@nospecialize(x::Traced), ::RoundingMode{:ToZero}) = trunc(x)
# A value outside the type is undefined, as a kernel's conversion leaves it.
Base.unsafe_trunc(::Type{T}, x::Traced) where {T <: Integer} = cast(T, trunc(x))

# A traced number's type stands for its element type: what Base asks of a
# number's type, its promotion with another, its widening, its zero, answers
# as of the element type, in plain types and numbers, which no tape holds, as
# Base's `float` of it already did. So a widening written by type,
# `promote_type(typeof(x), Float32)(x)`, converts, by the cast the plain type
# makes, and `rand(float(typeof(x)))` draws a plain number.
Base.promote_rule(::Type{Traced{S}}, ::Type{T}) where {S, T <: Number} = promote_type(S, T)
Base.promote_rule(::Type{Traced{S}}, ::Type{Traced{T}}) where {S, T} = promote_type(S, T)
Base.widen(::Type{Traced{T}}) where {T} = widen(T)

for f in (:zero, :one, :typemin, :typemax, :eps, :floatmin, :floatmax)
    @eval begin
        Base.$f(::Traced{T}) where {T} = $f(T)
        Base.$f(::Type{Traced{T}}) where {T} = $f(T)
    end
end

# Broadcasting over traced arrays.
struct TracedStyle <: Broadcast.BroadcastStyle end
Base.BroadcastStyle(::Type{<:TracedArray}) = TracedStyle()
Base.BroadcastStyle(s::TracedStyle, ::Broadcast.AbstractArrayStyle) = s
Base.BroadcastStyle(s::TracedStyle, ::Broadcast.Style{Tuple}) = s

# A traced number broadcast with numbers and arrays of no dimensions is
# computed as Julia computes a number's broadcast. With an array of dimensions
# it is the program's broadcast, as a traced array's is: one operation reading
# the array as a constant, not a traced number per element. Base makes the
# style of a number met with an array of `N` dimensions `TracedNumberStyle(Val(N))`.
struct TracedNumberStyle <: Broadcast.AbstractArrayStyle{0} end
TracedNumberStyle(::Val) = TracedStyle()
Base.BroadcastStyle(::Type{<:Traced}) = TracedNumberStyle()

# The handles, dimensions and components of a broadcast's operands, each
# compiled once whatever the operand's element type and axes, as the walks of
# a broadcast below: the operands are the program's.
handle(@nospecialize(x::TracedArray)) = Traced(x.tape, x.id)
handle(@nospecialize(x::TracedArray), tape) = handle(x)
handle(@nospecialize(x::AbstractArray{<:Number}), tape) = Traced(tape, constant!(tape, x))
# A tuple of numbers broadcast is a vector of them, as in Base.
handle(@nospecialize(x::Tuple{Vararg{Number}}), tape) = handle(collect(x), tape)
handle(@nospecialize(x), tape) = handle(x)
handle(@nospecialize(x::Traced)) = x
handle(@nospecialize(x::Number)) = x
handle(@nospecialize(x::Base.RefValue)) = x[]
handle(@nospecialize(x::Val)) = x
handle(@nospecialize(x::Function)) = x
handle(@nospecialize(x::Type)) = x
handle(@nospecialize(x)) = throw(ArgumentError("cannot broadcast a $(typeof(x)) with traced arrays; pass arrays as inputs"))

operand_dims(@nospecialize(x::TracedArray)) = x.dims
operand_dims(@nospecialize(x::Traced)) = node(x).dims
operand_dims(@nospecialize(x::AbstractArray{<:Number})) = size(x)
operand_dims(@nospecialize(x::Tuple{Vararg{Number}})) = (length(x),)
operand_dims(@nospecialize(x)) = ()

"The `I`th component of a tuple."
struct Component{I} end
(::Component{I})(t::Tuple) where {I} = t[I]
Base.show(io::IO, ::Component{I}) where {I} = print(io, "component ", I)

# A handle is a number, and `s[1]` of a number is the number. So a tuple
# element, a fold's state say, is the tuple of its components, each a handle,
# and a function of it runs on them as on a tuple.
components(@nospecialize(a::Traced)) = node(a).eltype <: Tuple ? ntuple(i -> record_map(Component{i}(), a), fieldcount(node(a).eltype)) : a
components(@nospecialize(a)) = a

# A component of a tuple made by `tuple` is the operand it was made from.
function simplify(::Component{I}, t::Traced) where {I}
    n = node(t)
    n.op isa Map{typeof(tuple)} || return nothing
    a = t.tape.nodes[n.inputs[I]]
    a.dims == n.dims && a.scalar == n.scalar ? Traced(t.tape, n.inputs[I]) : nothing
end

# Each function of a broadcast, nested ones included, runs on handles by
# itself, so a function that cannot be traced is recorded whole without taking
# the functions around it along.
function trace_broadcast(@nospecialize(f), @nospecialize(args), tape)
    if f isa DataType && f <: Real && isbitstype(f) && nfields(args) == 1 && getfield(args, 1) isa Traced
        return cast(f, getfield(args, 1))
    end
    mark = length(tape.nodes)
    result = try
        f(map_elements(components, args)...)
    catch
        resize!(tape.nodes, mark)
        nothing
    end
    result isa Traced && return stated(f, result, args, tape)
    result isa Number && return Traced(tape, constant!(tape, result))
    tuple_of_handles(result) && return record_map(tuple, result...)
    # The function did not run on handles: record it whole, with its arguments
    # that are neither traced nor numbers bound into it.
    result === nothing || resize!(tape.nodes, mark)
    inputs = Any[]
    for k in 1:nfields(args)
        a = getfield(args, k)
        traced_or_number(a) && push!(inputs, a)
    end
    g = length(inputs) == nfields(args) ? f : Bound(f, map_elements(@nospecialize(a) -> traced_or_number(a) ? Slot() : fixed(a), args))
    record_map(g, inputs...)
end

traced_or_number(@nospecialize(x)) = x isa Union{Traced, Number}

# A tuple of handles is the tuple of its components, each traced.
tuple_of_handles(@nospecialize(x)) = x isa Tuple && all_elements(traced_or_number, x) && any_element(@nospecialize(r) -> r isa Traced, x)

"""
`f`, whose derivative its author stated: a map of `f`'s result as the program
computes it, and of `f`'s arguments, which is that result, differentiated by
the statement instead of through the code that computed it.
"""
struct Stated{F}
    f::F
end
(::Stated)(y, xs...) = y
Base.show(io::IO, s::Stated) = print(io, s.f, ", stated")

# A function whose derivative is stated, by a `scalar_partials` method or as
# a package does with ChainRulesCore's `@scalar_rule`, is recorded as its code
# computes it and differentiated by the statement: Flux's `xlogy` guards
# `x log y` against `x = 0` with a branch, whose derivative in `x` there,
# none, is not the function's, `log y`.
function stated(@nospecialize(f), y::Traced, @nospecialize(args), tape)
    n = node(y)
    n.op isa Map && n.op.f === f && return y
    all_elements(@nospecialize(a) -> a isa Traced ? !(node(a).eltype <: Tuple) && a.id != y.id : a isa Number, args) || return y
    derivatives_stated(f, y, args...) ? record_map(Stated(f), y, args...) : y
end

# A broadcast is walked by the fields of its tree, unspecialized: its type is
# the program's expression, and Base's `map` and `any` over its arguments
# would compile again for each expression a program broadcasts.
broadcast_handle(@nospecialize(bc::Broadcast.Broadcasted), tape) =
    trace_broadcast(getfield(bc, :f), map_elements(@nospecialize(a) -> broadcast_handle(a, tape), getfield(bc, :args)), tape)
broadcast_handle(@nospecialize(x), tape) = handle(x, tape)

broadcast_dims_of(@nospecialize(bc::Broadcast.Broadcasted)) = broadcast_dims(map_elements(broadcast_dims_of, getfield(bc, :args))...)
broadcast_dims_of(@nospecialize(x)) = operand_dims(x)

function tape_in(@nospecialize(bc::Broadcast.Broadcasted))
    args = getfield(bc, :args)
    for k in 1:nfields(args)
        a = getfield(args, k)
        t = a isa Broadcast.Broadcasted ? tape_in(a) : a isa Union{Traced, TracedArray} ? getfield(a, :tape) : nothing
        t === nothing || return t
    end
    nothing
end

# Whether a broadcast reads a traced number that stands for an element of an
# array: one a broadcast's function runs on.
reads_element(@nospecialize(bc::Broadcast.Broadcasted)) = any_element(reads_element, getfield(bc, :args))
reads_element(@nospecialize(x::Traced)) = !node(x).scalar
reads_element(@nospecialize(x)) = false

# A broadcast of numbers and arrays of no dimensions is a number, as in Julia:
# the program's number, a scalar node. In a broadcast's function a traced
# number stands for an element, a number to the code around it: broadcast
# with an array, it makes an array for each element, which a program does not
# hold, so it is broadcast element by element, as a number is.
function Base.copy(@nospecialize(bc::Broadcast.Broadcasted{TracedStyle}))
    reads_element(bc) && return copy(convert(Broadcast.Broadcasted{Broadcast.DefaultArrayStyle{ndims(bc)}}, bc))
    tape = tape_of(bc)
    dims = broadcast_dims_of(bc)
    y = broadcast_handle(bc, tape)
    isempty(dims) && return number(y)
    R = node(y).eltype
    proto = broadcast_result_prototype(bc, tape, R)
    bits = proto === nothing ? 8 * sizeof(R) : storage_bits(proto)
    id = filled(tape, y.id, dims; bits)
    if proto !== nothing
        tape.prototypes[id] = proto
    end
    TracedArray(tape, id)
end

number(y::Traced) = node(y).scalar ? y : Traced(y.tape, record!(y.tape, Reshape(), (y.id,), (), node(y).eltype; scalar = true))

# An array for a broadcast's result, zero as `similar` of a traced array is:
# Base's arithmetic on arrays, `x + y` and `2x`, and on a traced number and a
# Julia array, keeps a result of no dimensions an array by writing it into one
# (`broadcast_preserving_zero_d`).
function Base.similar(@nospecialize(bc::Broadcast.Broadcasted{<:Union{TracedStyle, TracedNumberStyle}}), ::Type{T}, dims) where {T}
    E = element_type(T)
    E <: Number || throw(ArgumentError("cannot allocate a traced array of non-numeric element type $E; bit-packed outputs are not supported"))
    tape = tape_of(bc)
    TracedArray(tape, record!(tape, Constant(zero(E)), (), map(length, dims), E))
end

# Node `id` as an array of shape `dims`: a result smaller than a broadcast, or
# a scalar, is filled out to it. A scalar read from an array of that shape is
# the array, so that `map` and Base's arithmetic over arrays of no dimensions,
# which make their broadcast a number and write it back into one, record
# just the broadcast.
function filled(tape, id, dims; bits::Int = 8 * sizeof(tape.nodes[id].eltype))
    n = tape.nodes[id]
    if read_from(tape, n, dims)
        orig = only(n.inputs)
        tape.nodes[orig].bits == bits && return orig
        return record!(tape, Map(identity), (orig,), dims, n.eltype; bits)
    end
    if n.dims != dims || n.scalar || n.bits != bits
        return record!(tape, Map(identity), (id,), dims, n.eltype; bits)
    end
    id
end

# Whether scalar node `n` is a reshape of an array of shape `dims`.
function read_from(tape, n, dims)
    n.scalar && n.op isa Reshape || return false
    array = tape.nodes[only(n.inputs)]
    array.dims == dims && !array.scalar
end

"A function with some arguments fixed; each `Slot` takes the next input."
struct Bound{F, A <: Tuple}
    f::F
    fixed::A
end

struct Slot end

# A type fixed as an argument, kept in the type of `Bound` rather than as a
# `DataType` among its fields, so that what `f(Int32, x)` returns infers as
# it does called directly.
struct FixedType{T} end
fixed(a) = a
fixed(::Type{T}) where {T} = FixedType{T}()
unfixed(a) = a
unfixed(::FixedType{T}) where {T} = T

fill_slots(::Tuple{}, xs) = ()
fill_slots(fixed::Tuple, xs) = first(fixed) isa Slot ?
    (first(xs), fill_slots(Base.tail(fixed), Base.tail(xs))...) :
    (unfixed(first(fixed)), fill_slots(Base.tail(fixed), xs)...)
(b::Bound)(xs...) = b.f(fill_slots(b.fixed, xs)...)
Base.show(io::IO, b::Bound) = print(io, b.f)

# Reductions.
function reduced_axes(x, dims)
    dims isa Colon && return Tuple(1:ndims(x))
    ds = dims isa Integer ? (dims,) : Tuple(dims)
    all(d -> d isa Integer && d > 0, ds) || throw(ArgumentError("reduction dimensions must be positive integers"))
    Tuple(sort!(unique!([Int(d) for d in ds if d <= ndims(x)])))
end

# The size of a reduction's result: one along each reduced axis, and the
# array's along the others.
reduced_size(@nospecialize(x::AbstractArray), axes) = ntuple(d -> d in axes ? 1 : size(x, d), ndims(x))

# Whether each slice a reduction folds has no elements: an axis it folds
# along has none. Of such slices Base finds no extreme without `init`.
slices_of_none(@nospecialize(x::AbstractArray), axes) = any(a -> size(x, a) == 0, axes)

"""
    fold(f::Fold, x; dims = :)

Reduce `x` over `dims` with the fold `f`: what `sum`, `maximum`, `mapreduce`
and `logsumexp` record.
"""
function fold(f::Fold, x::TracedArray; dims = :)
    axes = reduced_axes(x, dims)
    T = fold_eltype(f, eltype(x))
    if dims isa Colon
        return Traced(x.tape, record!(x.tape, Reduce(f, axes), (x.id,), (), T; scalar = true))
    end
    isempty(axes) && return copy(x)
    TracedArray(x.tape, record!(x.tape, Reduce(f, axes), (x.id,), reduced_size(x, axes), T))
end

fold(f::Fold, x::AbstractArray; dims = :) = (y = fold_array(f, x, reduced_axes(x, dims)); dims isa Colon ? only(y) : y)

# A sum, a product, an extreme and a count are Base's: reductions by
# `add_sum`, `mul_prod`, `max` and `min`, in the type those return (see
# `widened`), from `init` where one is given.
Base.sum(x::TracedArray; kw...) = mapreduce(identity, Base.add_sum, x; kw...)
Base.maximum(x::TracedArray; kw...) = mapreduce(identity, max, x; kw...)
Base.minimum(x::TracedArray; kw...) = mapreduce(identity, min, x; kw...)
Base.prod(x::TracedArray; kw...) = mapreduce(identity, Base.mul_prod, x; kw...)
Base.sum(f, x::TracedArray; kw...) = mapreduce(f, Base.add_sum, x; kw...)
Base.maximum(f, x::TracedArray; kw...) = mapreduce(f, max, x; kw...)
Base.minimum(f, x::TracedArray; kw...) = mapreduce(f, min, x; kw...)
Base.prod(f, x::TracedArray; kw...) = mapreduce(f, Base.mul_prod, x; kw...)

# Truth values fold as numbers do: `count` sums them, as Base does, from
# `init`, and `any` and `all` are their largest and smallest, of none false
# and true, as Base's are. Base's loops stop at the first that decides, a
# branch on each element.
Base.count(f, x::TracedArray; dims = :, init = 0) = mapreduce(f, Base.add_sum, x; dims, init)
Base.any(x::TracedArray{Bool}; dims = :) = fold(MaxFold(), x; dims)
Base.all(x::TracedArray{Bool}; dims = :) = fold(MinFold(), x; dims)
Base.any(f::Function, x::TracedArray; dims = :) = any(f.(x); dims)
Base.all(f::Function, x::TracedArray; dims = :) = all(f.(x); dims)

"""
    Tempest.logsumexp(x; dims = :)

`log.(sum(exp.(x); dims))`, computed stably in one pass: of integers, of the
floats `exp` takes them to, as the fold relative to the maximum holds over
floats (see `relative_over`).
"""
logsumexp(x::AbstractArray; dims = :) = fold(Relative(Exponential(), LOGSUMEXP), relative_over(Exponential(), eltype(x)) ? x : float.(x); dims)

# The fast-math operators are the operators: what they permit, a fold
# grouping its elements in any order, every fold does (see `Fold`).
builtin_fold(::Union{typeof(+), typeof(Base.add_sum), typeof(Base.FastMath.add_fast)}) = SumFold()
builtin_fold(::Union{typeof(*), typeof(Base.mul_prod), typeof(Base.FastMath.mul_fast)}) = ProdFold()
builtin_fold(::Union{typeof(max), typeof(Base.FastMath.max_fast)}) = MaxFold()
builtin_fold(::Union{typeof(min), typeof(Base.FastMath.min_fast)}) = MinFold()
builtin_fold(op) = nothing

# A reduction by one of Base's operators is of the type the operator returns,
# of `init` and an element or of two elements: `add_sum` and `mul_prod` widen
# truth values and small integers to `Int` or `UInt`, and `+` widens truth
# values alone. Base widens by converting each element (`add_sum` of two Int8
# is `Int(x) + Int(y)`, its first element `Int(x)`), and so does a traced
# reduction, before a fold that keeps its elements' type. The fold's own
# accumulator is a matter of rounding, not of type (see `fold_accumulator`).
widened(op, x, init) = in_type(reduced_eltype(op, eltype(x), init), x)
reduced_eltype(op, T, init) = Base.promote_op(op, typeof(init), T)
reduced_eltype(op, T, ::Nothing) = Base.promote_op(op, T, T)
in_type(::Type{S}, x) where {S} = eltype(x) === S ? x : map(S, x)

struct OperatorCombine{O}
    op::O
end
(c::OperatorCombine)(a, b) = (c.op(a[1], b[1]),)

# A function of the user's is taken to associate and commute, up to rounding,
# and `init` to be its identity, as a reduction groups and interleaves the
# elements (see `Fold`). Base asks for the first and the identity, and keeps
# the elements' order.
function Base.mapreduce(f, op, x::TracedArray; dims = :, init = nothing)
    init isa Tuple && return state_fold(f, op, x, init; dims)
    y = f === identity ? x : map(f, x)
    builtin = builtin_fold(op)
    if builtin !== nothing
        # Of no elements a sum is zero and a product one, the folds' own. An
        # extreme is `init`, and without one what Base gives of none, along an
        # axis of none as over all: zero for the largest of magnitudes, and
        # for any other its refusal.
        if init === nothing && builtin isa Union{MaxFold, MinFold} && slices_of_none(x, reduced_axes(x, dims))
            init = Base.mapreduce_empty(f, op, eltype(x))
        end
        z = widened(op, y, init)
        r = fold(builtin, z; dims)
        # An `init` that is the fold's identity, of the elements' type, changes
        # nothing: NNlib's `-Inf` for a maximum, say.
        return init === nothing || init === only(fold_init(builtin, eltype(z))) ? r : op.(init, r)
    end
    init === nothing && throw(ArgumentError("reducing a traced array by $op needs `init`, its identity"))
    holds_handle(op) && throw(ArgumentError(HANDLE_AS_DATA))
    T = promote_type(eltype(y), typeof(init))
    fold(GenericFold(; init = (convert(T, init),), combine = OperatorCombine(op)), T.(y); dims)
end

Base.reduce(op, x::TracedArray{<:Real}; dims = :, init = nothing) = mapreduce(identity, op, x; dims, init)

# A `GenericFold` given where the operator goes claims what Base cannot spell
# (see `Fold`). `reduce` takes an operator's laws on trust too, so there it
# brings a lift and an observe; `accumulate` combines an operator's elements in
# sequence, and a `GenericFold`'s in any grouping. The methods on traced
# arrays only settle which of these a traced array takes.
Base.reduce(f::GenericFold, x::AbstractArray; dims = :) = fold(f, x; dims)
Base.reduce(f::GenericFold, x::TracedArray{<:Real}; dims = :) = fold(f, x; dims)
Base.accumulate(f::GenericFold, x::AbstractArray; dims = nothing) = scan_array(f, x, scan_axes(x, dims), false, false)
Base.accumulate(f::GenericFold, x::TracedArray; dims = nothing) = scan(f, x, scan_axes(x, dims))

# A reduction whose `init` is a tuple is a fold whose state is a tuple, as
# Base reduces it: `f` lifts an element to a state, `op` merges two, and
# `init` is the identity. The lift runs in the fold, on the elements, so its
# tuples are never an array, and the fold's result is the state: what the
# program computes from it is composed into the fold (see `rewrite`), and
# over every axis it is the tuple of its components, as Base's is a tuple.
# The state is of the type of `init`, as Base's result is, so an `init` in
# Float32 accumulates half-precision elements in Float32. The fold carries
# `init` in its type, so that the fold, as its functions are, is a constant of
# a kernel: cuTile takes no other functions to reduce with.
function state_fold(f, op, x, init; dims)
    S = typeof(init)
    lift = Base.promote_op(f, eltype(x)) === S ? f : Converted{S}(f)
    r = fold(GenericFold(; init = Initial{init}(), lift, combine = op, observe = identity), x; dims)
    dims isa Colon ? components(r) : r
end

"The state `s`, whatever the elements' type."
struct Initial{s} end
(::Initial{s})(T) where {s} = s

"`f`, its result converted to `S`."
struct Converted{S, F}
    f::F
end
Converted{S}(f) where {S} = Converted{S, typeof(f)}(f)
(c::Converted{S})(x) where {S} = convert(S, c.f(x))

# Extremes and where they are, as Base finds them: `findmax` compares by
# `isless` and `findmin` by Base's `isgreater`, so that either finds a NaN,
# and both the first of equals. The fold sees each element with its linear
# index and keeps the better pair, the earlier among equals: an order on the
# pairs, so that any grouping finds what Base's loop finds. An index into a
# vector is an integer, into an array of more axes a `CartesianIndex`, as
# into a Julia array.
Base.findmax(x::TracedArray; dims = :) = extreme(x, true, dims)
Base.findmin(x::TracedArray; dims = :) = extreme(x, false, dims)
Base.findmax(f, x::TracedArray; dims = :) = findmax(f.(x); dims)
Base.findmin(f, x::TracedArray; dims = :) = findmin(f.(x); dims)
Base.argmax(x::TracedArray; dims = :) = last(findmax(x; dims))
Base.argmin(x::TracedArray; dims = :) = last(findmin(x; dims))
Base.argmax(f, x::TracedArray) = x[last(findmax(f, x))]
Base.argmin(f, x::TracedArray) = x[last(findmin(f, x))]
Base.extrema(x::TracedArray; dims = :) = dims isa Colon ? (minimum(x), maximum(x)) : tuple.(minimum(x; dims), maximum(x; dims))
Base.extrema(f, x::TracedArray; dims = :) = extrema(f.(x); dims)

function extreme(@nospecialize(x::TracedArray), largest, dims)
    axes = reduced_axes(x, dims)
    # Base refuses where there are slices and they have no elements. Where
    # there are no slices it gives a result of none, even along an axis of
    # none, which `maximum` refuses, and keeps such an axis as it is
    # (`reduced_indices0`): of a 0×0 array along its first axis, a 0×0 array.
    # So it folds along the reduced axes that have elements.
    slices_of_none(x, axes) && !iszero(prod(reduced_size(x, axes))) &&
        throw(ArgumentError(dims isa Colon ? "reducing over an empty collection is not allowed; consider supplying `init` to the reducer" :
            "collection slices must be non-empty"))
    along = dims isa Colon ? dims : filter(a -> size(x, a) > 0, axes)
    T = eltype(x)
    pairs = tuple.(x, reshape(1:length(x), size(x)))
    init = Initial{(largest ? typemin(T) : typemax(T), typemax(Int))}()
    where = GenericFold(; init, lift = identity, combine = Better{largest}(), observe = last)
    # Along no axis, each element is its own extreme.
    found(observe) = isempty(reduced_axes(x, along)) ? observe.(pairs) :
        reduce(GenericFold(; init, lift = identity, combine = Better{largest}(), observe, pullback = AtFound(where)), pairs; dims = along)
    index = found(last)
    found(first), ndims(x) == 1 ? index : cartesian(index, size(x))
end

"""
The derivative of an extreme: the cotangent at the element found, by the
fold `where` that finds its index, and none at the others, equals among them.
"""
struct AtFound{F}
    where::F
end
function (r::AtFound)(x, y, g, axes)
    index = Traced(x.tape, record!(x.tape, Reduce(r.where, axes), (x.id,), node(y).dims, Int; scalar = node(y).scalar))
    (cast(node(g).eltype, components(x)[2] == index) * g, nothing)
end

"Of two (element, linear index) pairs, the one an extreme keeps: the larger or the smaller, the earlier of equals."
struct Better{largest} end
function (::Better{largest})(a, b) where {largest}
    t = comes_first(InOrder(extreme_order(largest)), b, a)
    (ifelse(t, b[1], a[1]), ifelse(t, b[2], a[2]))
end

# The order whose first element each extreme finds: `findmax` the greatest by
# `isless`, `findmin` the least by `isgreater`.
extreme_order(largest) = largest ? Base.Order.Reverse : Base.Order.ReverseOrdering(Base.Order.Lt(Base.isgreater))

"""
Whether pair `a` of an element and its index comes before pair `b` where
`precedes` orders the elements: its element precedes, or neither does and its
index is the earlier. Base's stable order, in which every pair has a place of
its own: an extreme keeps the first pair, and an order statistic counts the
pairs before each.
"""
comes_first(precedes, a, b) = precedes(a[1], b[1]) | (!precedes(b[1], a[1]) & (a[2] < b[2]))

"Base's ordering of elements, `precedes(order, x, y)`, as a function."
struct InOrder{O <: Base.Order.Ordering}
    order::O
end
(o::InOrder)(x, y) = precedes(o.order, x, y)

# Base's orderings in the comparisons a kernel runs: `isless` and `isgreater`
# as `lesser` and `greater`, and a function the user gives as it traces.
precedes(::Base.Order.ForwardOrdering, x, y) = lesser(x, y)
precedes(o::Base.Order.ReverseOrdering, x, y) = precedes(o.fwd, y, x)
precedes(o::Base.Order.By, x, y) = precedes(o.order, o.by(x), o.by(y))
precedes(::Base.Order.Lt{typeof(isless)}, x, y) = lesser(x, y)
precedes(::Base.Order.Lt{typeof(Base.isgreater)}, x, y) = greater(x, y)
precedes(o::Base.Order.Ordering, x, y) = Base.Order.lt(o, x, y)

# Base's `isless`, in which NaN is the greatest, and its `isgreater`, the
# order `findmin` keeps, in which NaN is the least; -0.0 precedes 0.0 in
# both. Written in comparisons alone, -0.0 told from 0.0 by its reciprocal,
# so that a kernel's tiles and the derivative's handles run them: `isless`
# casts a float's bits and `isgreater` branches, which neither can.
lesser(x, y) = ifelse(x != x, false, (y != y) | (x < y) | ((x == y) & (inv(x) < inv(y))))
greater(x, y) = ifelse(x != x, false, (y != y) | (y < x) | ((x == y) & (inv(y) < inv(x))))
lesser(x::Integer, y::Integer) = x < y
greater(x::Integer, y::Integer) = y < x
# BFloat16s compares through the bits, which a kernel's tiles cannot, and
# its comparisons of arrays, the interpreter's, are instructions LLVM cannot
# select on aarch64 with SVE: in Float32, which holds each exactly.
const BFloat16Element = Union{BFloat16, Traced{BFloat16}}
lesser(x::BFloat16Element, y::BFloat16Element) = lesser(Float32(x), Float32(y))
greater(x::BFloat16Element, y::BFloat16Element) = greater(Float32(x), Float32(y))

# Order statistics, Base's sorts and partial sorts of slices, are ranks: an
# element's rank is the count of its slice's pairs that come first (see
# `comes_first`), a fold of a broadcast of the comparisons of every two
# positions, as a product is, n² for a slice of n with no branch on an element.
# The extremes' fold widened to the k best pairs would give one number a slice
# where k are wanted, and merge 2k numbers in k² comparisons a step, k = n for
# a sort. The values are the elements the ranked positions select, so that the
# derivative of a selection gives each its cotangent.

"""
The rank of each element of `x` in its slice along axis `d` by `order`: how
many of the slice's elements come before it in Base's stable sort, from 0, so
that a slice's ranks are a permutation.
"""
function ranks(@nospecialize(x::TracedArray), d, order)
    s = size(x)
    xi = reshape(x, (s[1:d]..., 1, s[(d + 1):end]...))
    xj = reshape(x, (s[1:(d - 1)]..., 1, s[d:end]...))
    before = ComesFirst(InOrder(order)).(xj, along(d + 1, s[d]), xi, along(d, s[d]))
    reshape(count(before; dims = d + 1), s)
end

"Whether the element `xj` at `j` comes before `xi` at `i`."
struct ComesFirst{P}
    precedes::P
end
(c::ComesFirst)(xj, j, xi, i) = comes_first(c.precedes, (xj, j), (xi, i))

"Positions `1:n` along axis `d` of a broadcast."
along(d, n) = reshape(1:n, (ntuple(_ -> 1, d - 1)..., n))

"The position along axis `d` of the element of each rank in `wanted`, from 1: the one whose rank it is."
function ranked(rank, d, wanted)
    s = size(rank)
    r = reshape(rank, (s[1:d]..., 1, s[(d + 1):end]...))
    k = reshape(wanted .- 1, (ntuple(_ -> 1, d)..., length(wanted)))
    at = sum(ifelse.(r .== k, along(d, s[d]), 0); dims = d)
    reshape(at, (s[1:(d - 1)]..., length(wanted), s[(d + 1):end]...))
end

# Base's keywords. `alg` and `scratch` choose how Base sorts: an algorithm
# that is not stable may give equal elements in any order, the stable one
# among them.
sort_order(; lt = isless, by = identity, rev::Union{Bool, Nothing} = nothing, order::Base.Order.Ordering = Base.Order.Forward,
    alg = nothing, scratch = nothing) = Base.Order.ord(lt, by, rev, order)

# A vector is sorted along its one axis; an array of more is sorted along the
# axis `dims` names, which Base asks for.
function sorted_axis(@nospecialize(x::TracedArray), dims)
    dims === nothing && ndims(x) == 1 && return 1
    dims === nothing && throw(UndefKeywordError(:dims))
    dims isa Integer && 1 <= dims <= ndims(x) || throw(ArgumentError("dimension out of range: sorting along $dims of an array of $(ndims(x))"))
    Int(dims)
end

# Positions as Base gives them: along a vector, and into an array of more
# axes, linear indices.
function Base.sortperm(@nospecialize(x::TracedArray); dims = nothing, kw...)
    d = sorted_axis(x, dims)
    at = ranked(ranks(x, d, sort_order(; kw...)), d, 1:size(x, d))
    ndims(x) == 1 && return at
    s = size(x)
    broadcast((i...) -> linear_index(i, s), ntuple(e -> e == d ? at : along(e, s[e]), length(s))...)
end

Base.sort(x::TracedArray{<:Any, 1}; kw...) = x[sortperm(x; kw...)]
Base.sort(@nospecialize(x::TracedArray); dims, kw...) = x[sortperm(x; dims, kw...)]
Base.sort!(x::TracedArray{<:Any, 1}; kw...) = (x .= sort(x; kw...); x)
Base.sort!(@nospecialize(x::TracedArray); dims, kw...) = (x .= sort(x; dims, kw...); x)

function Base.partialsortperm(x::TracedArray{<:Any, 1}, k::Union{Integer, OrdinalRange}; kw...)
    checkbounds(x, k)
    at = ranked(ranks(x, 1, sort_order(; kw...)), 1, k isa Integer ? (k:k) : k)
    k isa Integer ? at[1] : at
end
Base.partialsort(x::TracedArray{<:Any, 1}, k::Union{Integer, OrdinalRange}; kw...) = x[partialsortperm(x, k; kw...)]

"The Cartesian index into an array of size `dims` at a linear index."
struct CartesianAt{dims} end
(::CartesianAt{dims})(i::Integer) where {dims} = CartesianIndices(dims)[i]
Base.show(io::IO, ::CartesianAt{dims}) where {dims} = print(io, "CartesianIndices(", dims, ")[·]")

cartesian(@nospecialize(i::Traced), dims) = record_map(CartesianAt{dims}(), i)
cartesian(@nospecialize(i::TracedArray), dims) = TracedArray(i.tape, cartesian(handle(i), dims).id)

# A Cartesian index is its components. One made from a linear index has them
# as formulas of it, and one made from integers, as `CartesianIndex.(i, j)`
# makes them, has them as those integers filled out to its shape, so that
# taking them leaves no index of another type.
function Base.getindex(@nospecialize(c::Traced{CartesianIndex{N}}), d::Integer) where {N}
    op = node(c).op
    n = node(c)
    if op isa Map && op.f isa Type{<:CartesianIndex} && length(n.inputs) == N && all(i -> c.tape.nodes[i].eltype <: Integer, n.inputs)
        component = cast(Int, Traced(c.tape, n.inputs[d]))
        return Traced(c.tape, filled(c.tape, component.id, n.dims))
    end
    op isa Map{<:CartesianAt} || return record_map(Component{d}(), c)
    dims = typeof(op.f).parameters[1]::Dims
    i = Traced(c.tape, only(node(c).inputs)) - 1
    stride = prod(dims[1:(d - 1)]; init = 1)
    i = stride == 1 ? i : fld(i, stride)
    (d == N ? i : mod(i, dims[d])) + 1
end
Base.Tuple(c::Traced{CartesianIndex{N}}) where {N} = ntuple(d -> c[d], N)
Base.length(::Traced{CartesianIndex{N}}) where {N} = N
(::Component{I})(c::CartesianIndex) where {I} = c[I]

# The linear index into an array of size `dims` a Cartesian index names.
function linear_at(@nospecialize(c::Traced{CartesianIndex{N}}), dims) where {N}
    op = node(c).op
    op isa Map{CartesianAt{dims}} && return Traced(c.tape, only(node(c).inputs))
    linear_index(Tuple(c), dims)
end

"""
    linear_index(components, extents)

The linear index into axes of `extents` merged into one, as `LinearIndices`
numbers them, `i₁ + (i₂ - 1)·e₁ + (i₃ - 1)·e₁e₂ + …`, from the index along
each axis, traced numbers that broadcast against each other. It is how a
selection or a write states indices that run along several axes together,
where its indices, one per axis, are taken as every combination: an array
of Cartesian indices, and in a loop's step over the steps, an index array
each step computes beside the steps (`batched_indexing!`).
"""
function linear_index(components, extents)
    i = first(components)
    stride = 1
    for k in 2:length(components)
        stride *= extents[k - 1]
        i = i + (components[k] - 1) * stride
    end
    i
end
linear_at(@nospecialize(c::TracedArray{CartesianIndex{N}}), dims) where {N} = TracedArray(c.tape, linear_at(handle(c), dims).id)

# Products. Julia arrays among the factors are constants of the program.

"""
    contract(a, b, la, lb, lo)

The product of `a` and `b` summed over shared axes, as an einsum: `la` and `lb`
label the axes of `a` and `b`, `lo` those of the result, and labels of both
factors missing from the result are summed over. Every product is one: `a * b`
of matrices is `contract(a, b, (1, 2), (2, 3), (1, 3))`, and so is each product
of an Einops `einsum`.

```jldoctest
julia> Tempest.Compiler.contract([1.0 2; 3 4], [5.0 6; 7 8], (1, 2), (2, 3), (1, 3))
2×2 Matrix{Float64}:
 19.0  22.0
 43.0  50.0
```
"""
function contract end

# A product is of the type Base's is, `matprod`'s of an element of each
# factor: `x * y + x * y`, products added by `+`, which widens truth values to
# `Int` where their product is a truth value. Where the sum widens past the
# products, the factors convert to its type, as a sum's elements do (see
# `widened`), before a contraction in the type its products are of.
function contract(@nospecialize(a::TracedArray), @nospecialize(b::TracedArray), la, lb, lo)
    S = Base.promote_op(LinearAlgebra.matprod, eltype(a), eltype(b))
    Base.promote_op(*, eltype(a), eltype(b)) === S || return contract(in_type(S, a), in_type(S, b), la, lb, lo)
    labels = Dict{Int, Int}()
    for (l, n) in zip((la..., lb...), (size(a)..., size(b)...))
        get!(labels, l, n) == n || throw(DimensionMismatch("contracted axes differ: $(size(a)) and $(size(b))"))
    end
    dims = map(l -> labels[l], lo)
    TracedArray(a.tape, record!(a.tape, Contract(la, lb, lo), (a.id, b.id), dims, S))
end

contract(@nospecialize(a::TracedArray), b::AbstractArray{<:Number}, la, lb, lo) = contract(a, TracedArray(a.tape, constant!(a.tape, b)), la, lb, lo)
contract(a::AbstractArray{<:Number}, @nospecialize(b::TracedArray), la, lb, lo) = contract(TracedArray(b.tape, constant!(b.tape, a)), b, la, lb, lo)
contract(a::AbstractArray, b::AbstractArray, la, lb, lo) = einsum(a, la, b, lb, lo)

# Each product with a traced factor, the other traced or not.
for (A, B) in ((TracedArray, TracedArray), (TracedArray, AbstractArray), (AbstractArray, TracedArray))
    @eval begin
        Base.:*(a::$A{<:Real, 2}, b::$B{<:Real, 2}) = contract(a, b, (1, 2), (2, 3), (1, 3))
        Base.:*(a::$A{<:Real, 2}, b::$B{<:Real, 1}) = contract(a, b, (1, 2), (2,), (1,))
    end
end

# A row vector or a diagonal matrix times a traced array, as LinearAlgebra
# multiplies them: a row times a vector is a number, `dot` of an adjoint or of
# a transpose of the vector's element type, and otherwise a sum of products,
# which widens as `sum` does.
Base.:*(a::LinearAlgebra.AdjOrTransAbsVec{<:Real}, b::TracedArray{<:Real, 2}) = contract(a, b, (1, 2), (2, 3), (1, 3))
Base.:*(a::LinearAlgebra.AdjointAbsVec{<:Real}, b::TracedArray{<:Real, 1}) = dot(parent(a), b)
Base.:*(a::Transpose{T, <:AbstractVector}, b::TracedArray{T, 1}) where {T <: Real} = dot(parent(a), b)
Base.:*(a::LinearAlgebra.AdjOrTransAbsVec{<:Real}, b::TracedArray{<:Real, 1}) = sum(vec(a) .* b)
Base.:*(a::LinearAlgebra.Diagonal{<:Real}, b::TracedArray{<:Real, 1}) = a.diag .* b

# Layout. As in Julia, `reshape`, `vec`, `view`, `transpose` and
# `PermutedDimsArray` share the memory of the array they are made from;
# `permutedims` and `getindex` copy.

"""
A layout of `x` that shares its memory: it reads later writes into `x`, and a
write into it writes into `x`. `op` is applied to `x` and the nodes `inputs`.
"""
function layout(@nospecialize(x::TracedArray), op, inputs, dims; bits::Int = 8 * sizeof(eltype(x)), proto = nothing)
    id = record!(x.tape, op, (x.id, inputs...), dims, eltype(x); bits)
    proto === nothing || (x.tape.prototypes[id] = proto)
    y = TracedArray{eltype(x), length(dims)}(x.tape, id, Tuple(dims), Layout(x, op, Tuple(inputs)), WeakRef[])
    push!(x.views, WeakRef(y))
    y
end

"A copy of `x`: its contents now, in an array of its own (dense when `x` is packed, as `copy(::NarrowArray)`)."
function Base.copy(x::TracedArray)
    is_packed(node(x)) || return TracedArray(x.tape, x.id)
    TracedArray(x.tape, record!(x.tape, Map(identity), (x.id,), x.dims, eltype(x)))
end

# A reshape of a reshape is a reshape of the array the first was made from,
# the same elements in the same order sharing the same memory, and a
# permutation of a permutation one permutation of it: an axis dropped and put
# back, as Einops' patterns do after a fold, and a transpose taken twice are
# the array itself, so that what reads them reads what made it, as a
# derivative's laws do (see `moved`).
function Base.reshape(@nospecialize(x::TracedArray), dims::Tuple{Vararg{Int}})
    prod(dims) == length(x) || throw(DimensionMismatch("cannot reshape $(size(x)) to $dims"))
    dims == size(x) && return x
    laid(x, Reshape) && return reshape(x.layout.parent, dims)
    n = node(x)
    keep_packed = is_packed(n) && !isempty(dims) && first(dims) % pack_count(n) == 0
    layout(x, Reshape(), (), dims; bits = keep_packed ? n.bits : 8 * sizeof(eltype(x)),
        proto = keep_packed ? get(x.tape.prototypes, x.id, nothing) : nothing)
end

# Whether `x` is a layout of kind `L` of another array.
laid(@nospecialize(x::TracedArray), ::Type{L}) where {L} = x.layout !== nothing && x.layout.op isa L

function check_permutation(x, perm)
    perm = Tuple(perm)
    isperm(perm) && length(perm) == ndims(x) || throw(ArgumentError("$perm is not a permutation of $(ndims(x)) axes"))
    perm
end

function Base.permutedims(@nospecialize(x::TracedArray), perm)
    perm = check_permutation(x, perm)
    perm == ntuple(identity, ndims(x)) && return copy(x)
    TracedArray(x.tape, record!(x.tape, Permute(perm), (x.id,), map(p -> size(x, p), perm), eltype(x)))
end

# A traced array, as a view of one is, rather than Base's wrapper.
function Base.PermutedDimsArray(@nospecialize(x::TracedArray), perm)
    perm = check_permutation(x, perm)
    perm == ntuple(identity, ndims(x)) && return x
    laid(x, Permute) && return PermutedDimsArray(x.layout.parent, map(p -> x.layout.op.perm[p], perm))
    layout(x, Permute(perm), (), map(p -> size(x, p), perm))
end

Base.permutedims(x::TracedArray{<:Any, 2}) = permutedims(x, (2, 1))
Base.permutedims(x::TracedArray{<:Any, 1}) = reshape(x, (1, length(x)))
Base.transpose(x::TracedArray{<:Real, 2}) = PermutedDimsArray(x, (2, 1))
Base.transpose(x::TracedArray{<:Real, 1}) = reshape(x, (1, length(x)))
Base.adjoint(x::TracedArray{<:Real}) = transpose(x)

# Indexing: integers drop an axis; ranges keep one; an array of integers,
# traced or not, replaces it by its own axes (a gather). A traced integer is
# an array without axes. An integer and a range are positions in `Int`,
# whatever integer type the program wrote them in: what places an element
# computes with them, and computes in `Int`.
selection_index(i::Integer) = Int(i)
selection_index(i::Base.Slice) = 1:length(i)
selection_index(i::AbstractUnitRange{<:Integer}) = Int(first(i)):Int(last(i))
selection_index(i::AbstractRange{<:Integer}) = Int(first(i)):Int(step(i)):Int(last(i))
# A vector of integers that steps evenly is a range: a formula, not a gather.
selection_index(i::Vector{<:Integer}) = linear_range(i)
selection_index(i::AbstractArray{<:Integer}) = i
selection_index(i::AbstractArray{<:Traced}) = throw(ArgumentError(HOST_CONTAINER))
selection_index(i) = throw(ArgumentError("unsupported index $(typeof(i)) into a traced array"))

index_array(i) = i
index_array(i::Traced{T}) where {T <: Integer} = TracedArray{T, 0}(i.tape, i.id, ())

# A traced Cartesian index is an index along each axis.
index_components(i::Traced{<:CartesianIndex}) = Tuple(i)
index_components(i) = (i,)
index_array(::Traced{Bool}) = mask_error()
index_array(::TracedArray{Bool}) = mask_error()
mask_error() = throw(ArgumentError("a traced mask selects a number of elements known only when the program runs"))

# Linear indices, as a range where they step evenly: a range of `Int`, as a
# selection's are, its step the difference of two `Int`s, which unsigned
# indices that step down would wrap.
function linear_range(l)
    l isa AbstractVector && !isempty(l) || return l
    at(k) = Int(l[k])
    s = length(l) > 1 ? at(2) - at(1) : 1
    s != 0 && all(k -> at(k) - at(k - 1) == s, 2:length(l)) ? (at(1):s:at(length(l))) : l
end

# The axes of an array an index stands for, as Base counts them: an array of
# `CartesianIndex{N}` for `N`, any other index for one.
index_axes(::AbstractArray{CartesianIndex{N}}) where {N} = N
index_axes(i) = 1

# An index along the axes of extents `dims` as one axis, the linear index
# into them: an array of Cartesian indices the linear indices it holds.
merged_index(@nospecialize(i::TracedArray{<:CartesianIndex}), dims) = linear_at(i, dims)
merged_index(i::AbstractArray{<:CartesianIndex}, dims) = linear_range(LinearIndices(dims)[i])
merged_index(i, dims) = i

"""
    selection(x, I) -> (array, indices)

What indexing `x` by `I` selects, and from which array: `x`, or `x` with the
axes an index stands for together merged into one, a reshape that shares its
memory; by integers, ranges and arrays of integers, one per axis. As in Base,
an array of `CartesianIndex{N}` stands for `N` axes and a sole index for all
of them, each the linear index into its axes: one linear index into an array
of several axes selects from `vec(x)`, and an array of Cartesian indices
beside other indices from `x` with the axes it names merged. A sole integer
is its Cartesian index instead.
"""
function selection(@nospecialize(x::TracedArray), I)
    I = Base.to_indices(x, map(index_array, Tuple(Iterators.flatten(map(index_components, I)))))
    sole_integer = length(I) == 1 && only(I) isa Integer && ndims(x) != 1
    if sole_integer
        checkbounds(x, only(I))
        return x, Tuple(CartesianIndices(x)[only(I)])
    end
    spans = length(I) == 1 ? [ndims(x)] : Int[index_axes(i) for i in I]
    # Indices past the array's axes or short of them, those axes of extent
    # one, merge nothing.
    sum(spans) == ndims(x) || return x, map(selection_index, I)
    merged = map((n, l) -> size(x)[(l - n + 1):l], spans, cumsum(spans))
    y = reshape(x, Tuple(map(prod, merged)))
    y, map((i, dims) -> selection_index(merged_index(i, dims)), I, Tuple(merged))
end

# Arrays of integers among a selection's indices as the inputs of its node,
# from the second on, constants unless traced.
function index_inputs(tape, indices)
    inputs = Int[]
    indices = map(indices) do i
        i isa AbstractArray && !(i isa AbstractRange) || return i
        push!(inputs, i isa TracedArray ? i.id : constant!(tape, i))
        IndexInput(length(inputs) + 1)
    end
    (indices, inputs)
end

# With `scalar`, as `getindex`, a selection copies the elements, and one
# element is a number; otherwise it is a view that shares their memory.
function select(@nospecialize(x::TracedArray), I; scalar)
    colon_first = !isempty(I) && first(I) isa Colon
    n = node(x)
    keep_packed = is_packed(n) && colon_first
    proto = keep_packed ? get(x.tape.prototypes, x.id, nothing) : nothing
    x, indices = selection(x, I)
    for (k, i) in enumerate(indices)
        i isa TracedArray || all(j -> 1 <= j <= size(x, k), i) || throw(BoundsError(x, I))
    end
    dims = Tuple(n for i in indices if !(i isa Integer) for n in size(i))
    full = length(indices) == ndims(x) &&
        all(k -> indices[k] isa AbstractRange && indices[k] == 1:size(x, k), 1:ndims(x))
    full && !(scalar && isempty(dims)) && return (scalar && !keep_packed) ? copy(x) : x
    indices, inputs = index_inputs(x.tape, indices)
    bits = keep_packed ? n.bits : 8 * sizeof(eltype(x))
    scalar || return layout(x, Select(indices), inputs, dims; bits, proto)
    scalar = isempty(dims)
    id = record!(x.tape, Select(indices), (x.id, inputs...), dims, eltype(x); scalar, bits = scalar ? 8 * sizeof(eltype(x)) : bits)
    !scalar && proto !== nothing && (x.tape.prototypes[id] = proto)
    scalar ? Traced(x.tape, id) : TracedArray(x.tape, id)
end

Base.getindex(@nospecialize(x::TracedArray), I...) = any(reads_element, I) ? select_elements(x, I) : select(x, I; scalar = true)
Base.view(@nospecialize(x::TracedArray), I...) = select(x, I; scalar = false)

# In a broadcast's function, indices that stand for elements of arrays, as in
# `getindex.(Ref(x), i, j)`, select an element at each position of their
# broadcast, as Base's broadcast does: a gather from `vec(x)` by the linear
# index they name together, itself an element. A selection by them as arrays
# would take every combination of their positions.
function select_elements(@nospecialize(x::TracedArray), I)
    components = Tuple(Iterators.flatten(map(index_components, I)))
    linear = linear_index(components, ntuple(d -> size(x, d), length(components)))
    handle(vec(x)[TracedArray(linear.tape, linear.id)])
end

# A Julia array indexed by traced indices is a constant of the program, as one
# beside a traced array in a broadcast or a product is, and the selection is
# the program's, a gather. Julia dispatches on where an argument stands, so
# there is a method for each place the first traced index may take among an
# array's first four axes, the indices before it plain; past those, Base's
# `checkbounds` meets the traced index.
const TracedIndex = Union{Traced{<:Integer}, TracedArray{<:Integer}}
const PlainIndex = Union{Integer, AbstractRange{<:Integer}, Colon}
for k in 0:3
    plain = [Symbol(:i, j) for j in 1:k]
    @eval Base.getindex(@nospecialize(x::Array{<:Number}), $((:($i::PlainIndex) for i in plain)...), @nospecialize(t::TracedIndex), @nospecialize(rest...)) =
        TracedArray(t.tape, constant!(t.tape, x))[$(plain...), t, rest...]
end

# A reversal is a selection by reversed ranges, not a loop of swaps.
Base.reverse(x::TracedArray; dims = :) = x[ntuple(k -> dims isa Colon || k in dims ? (size(x, k):-1:1) : (1:size(x, k)), ndims(x))...]

# So are the rotations, a reversal of the transpose. A circular shift swaps
# the slices on either side of the shift, concatenated, as JAX rolls an
# array: a read by formulas whose adjoint reads back by them, where a read by
# positions wrapped around would have a scatter by them.
Base.rotl90(x::TracedArray{<:Any, 2}) = reverse(permutedims(x); dims = 1)
Base.rotr90(x::TracedArray{<:Any, 2}) = reverse(permutedims(x); dims = 2)
Base.rot180(x::TracedArray{<:Any, 2}) = reverse(x)

Base.circshift(@nospecialize(x::TracedArray), shift::Real) = circshift(x, (shift,))
Base.circshift(@nospecialize(x::TracedArray), shifts) = circshift(x, Tuple(shifts))
function Base.circshift(@nospecialize(x::TracedArray), shifts::Tuple{Vararg{Integer}})
    y = copy(x)
    for k in 1:min(ndims(x), length(shifts))
        n = size(x, k)
        s = mod(shifts[k], n)
        s == 0 && continue
        slice(r) = y[ntuple(j -> j == k ? r : Colon(), ndims(x))...]
        y = cat(slice((n - s + 1):n), slice(1:(n - s)); dims = k)
    end
    y
end

# A repeat is a broadcast: each axis of `x` between an axis of `inner` copies
# before it and one of `outer` copies after, filled out, and the three merged,
# so that the copies of an element are adjacent and those of the axis follow
# one another.
function Base.repeat(x::TracedArray; inner = nothing, outer = nothing)
    inner = inner === nothing ? () : Tuple(inner)
    outer = outer === nothing ? () : Tuple(outer)
    n = max(ndims(x), length(inner), length(outer))
    copies(counts, k) = k <= length(counts) ? Int(counts[k]) : 1
    apart = Tuple(Iterators.flatten((1, size(x, k), 1) for k in 1:n))
    spread = Tuple(Iterators.flatten((copies(inner, k), size(x, k), copies(outer, k)) for k in 1:n))
    y = TracedArray(x.tape, filled(x.tape, reshape(x, apart).id, spread))
    reshape(y, ntuple(k -> prod(spread[(3k - 2):3k]), n))
end

# Triangles are masks of positions, not loops over elements.
LinearAlgebra.tril(@nospecialize(x::TracedArray{<:Any, 2}), k::Integer = 0) =
    ifelse.(reshape(1:size(x, 1), :, 1) .- reshape(1:size(x, 2), 1, :) .>= -k, x, zero(eltype(x)))
LinearAlgebra.triu(@nospecialize(x::TracedArray{<:Any, 2}), k::Integer = 0) =
    ifelse.(reshape(1:size(x, 1), :, 1) .- reshape(1:size(x, 2), 1, :) .<= -k, x, zero(eltype(x)))

# Scans: folds that keep the axes they fold along, as Base's `accumulate`
# defines them, each element the fold of the elements up to it.

"`x` scanned by the fold `f` along `axes` (see `Accumulate`)."
function scan(f::Fold, @nospecialize(x::TracedArray), axes; reverse = false, exclusive = false)
    op = Accumulate(f, Tuple(axes), reverse, exclusive)
    TracedArray(x.tape, record!(x.tape, op, (x.id,), size(x), fold_eltype(f, eltype(x))))
end

# Without `dims`, a vector is scanned along its axis and an array of more axes
# along all of them in their linear order, as Base collects
# `Iterators.accumulate`. An axis past the array's has extent one.
scan_axes(x, dims) = dims === nothing ? Tuple(1:ndims(x)) : dims <= ndims(x) ? (Int(dims),) : ()

# A function of the user's claims nothing: Base combines its elements in
# sequence, from `init`, the state the scan starts from, and so does the scan
# (see `InSequence`).
function Base.accumulate(op, x::TracedArray; dims = nothing, init = nothing)
    axes = scan_axes(x, dims)
    init isa Tuple && return state_scan(op, x, init, axes)
    builtin = builtin_fold(op)
    if builtin !== nothing
        z = widened(op, x, init)
        r = scan(builtin, z, axes)
        # As in `mapreduce`: an `init` that is the fold's identity changes
        # nothing, and another combines with each element after the scan,
        # which groups it apart from Base's sequence.
        return init === nothing || init === only(fold_init(builtin, eltype(z))) ? r : op.(init, r)
    end
    init === nothing && throw(ArgumentError("accumulating a traced array by $op needs `init`, the state the scan starts from"))
    T = promote_type(eltype(x), typeof(init))
    scan(InSequence(GenericFold(; init = (convert(T, init),), combine = OperatorCombine(op))), T.(x), axes)
end

# A scan whose `init` is a tuple, as `state_fold` folds one: `op` merges the
# elements, states of the type of `init`, into the state, the earlier first.
# A linear recurrence `h = a h′ + b` is one, of the pairs `(a, b)`; its
# combine associates, which a `GenericFold` of it claims.
function state_scan(op, x, init, axes)
    S = typeof(init)
    lift = eltype(x) === S ? identity : Converted{S}(identity)
    scan(InSequence(GenericFold(; init = Initial{init}(), lift, combine = op, observe = identity)), x, axes)
end

Base.cumsum(x::TracedArray; dims::Integer) = accumulate(Base.add_sum, x; dims)
Base.cumsum(x::TracedArray{<:Any, 1}) = cumsum(x; dims = 1)
Base.cumprod(x::TracedArray; dims::Integer) = accumulate(Base.mul_prod, x; dims)
Base.cumprod(x::TracedArray{<:Any, 1}) = cumprod(x; dims = 1)

# Recurrences: Base's `accumulate` over slices of traced arrays, from `init`,
# each step's result the next step's state, as Base runs it: `f(state, x)`,
# `x` a slice of each array, zipped. The step is traced once, on stand-ins for
# the state and the slices, on the program's tape: what it computes from them
# is the loop's body (see `Loop`), and what it computes from neither stays
# outside, computed once. Its result has the structure of `init`; a part of
# the state the step never reads, `nothing` in `init` say, is a result of each
# step rather than a state, as JAX's `scan` returns `ys` beside its carry. The
# result is Base's: a vector of each step's result, each a slice of the
# loop's stacked results.
const TracedSlices = Base.Slices{<:TracedArray}

Base.accumulate(f, xs::TracedSlices; init) = recurrence(f, (xs,), init, false)
Base.accumulate(f, xs::Iterators.Zip{<:Tuple{Vararg{TracedSlices}}}; init) = recurrence(f, xs.is, init, true)

const STEP_WRITE = "a step of `accumulate` writes an array made before it: each step is a function of its state and \
    slices, which it reads, so a write into an array from outside the step, or into a view of one, would change \
    it once per step without the loop stating it. Carry the array in the state instead"

function recurrence(f, scanned, init, zipped)
    (; stacked, scalar, result, steps) = traced_loop(f, scanned, init, zipped)
    map(1:steps) do t
        k = 0
        rebuild(result) do _
            k += 1
            x = stacked[k]
            x === nothing && return nothing
            scalar[k] ? x[t] : x[ntuple(_ -> Colon(), ndims(x) - 1)..., t]
        end
    end
end

# Maps over slices: Base's `map` over slices of traced arrays, zipped where
# there are several, a broadcast over them, `stack` of a function over them
# and `mapslices`, which each state one. Each is a loop with no state (see
# `traced_loop`): `f` traced once on a stand-in for a slice of each array, so
# that the slices are one computation over the axes they are taken along,
# whatever their count, where `f` run on each slice in turn would trace a
# computation a slice. An array sliced along several axes is looped over
# them as one, its last.
Base.map(f, xs::TracedSlices, more::TracedSlices...) = map_slices(f, (xs, more...))
Broadcast.broadcasted(f, xs::TracedSlices, more::TracedSlices...) = map_slices(f, (xs, more...))

function map_slices(f, xs)
    shape = size(first(xs))
    all(s -> size(s) == shape, xs) || throw(DimensionMismatch("map over slices of sizes $(map(size, xs))"))
    (; stacked, scalar, result) = sliced_loop(f, map(slicing, xs), shape)
    # A number at each position is an array of them, as Base's map makes
    # one; else each position's result, its slice of the stacked results.
    length(stacked) == 1 && only(scalar) && result isa Traced && return reshape(only(stacked), shape)
    map(CartesianIndices(shape)) do at
        t = LinearIndices(shape)[at]
        k = 0
        rebuild(result) do _
            x = stacked[k += 1]
            x === nothing ? nothing : scalar[k] ? x[t] : x[ntuple(_ -> Colon(), ndims(x) - 1)..., t]
        end
    end
end

# Stacked along new last axes, the slices' results are the loop's own.
function Base.stack(f, xs::TracedSlices; dims = :)
    dims isa Colon || return stack(map(f, xs); dims)
    (; stacked, result) = sliced_loop(f, (slicing(xs),), size(xs))
    result isa Union{Traced, TracedArray} || throw(ArgumentError("stack over slices of a traced array takes a function returning an array or a number"))
    reshape(only(stacked), (size(result)..., size(xs)...))
end

# The array slices `s` are of, and the axes a slice's position runs along, in
# order; an axis of extent one where `drop = false` keeps one runs along none.
slicing(s::TracedSlices) = (parent(s), Tuple(d for k in 1:ndims(s) for d in findall(==(k), s.slicemap)))

# Base's: `f` of each slice with a colon at each axis of `dims`, its result
# along those axes, padded with axes of extent one, and the other axes as the
# array's.
function Base.mapslices(f, x::TracedArray; dims)
    isempty(dims) && return map(f, x)
    others = Tuple(d for d in 1:ndims(x) if !(d in dims))
    kept = ndims(x) - length(others)
    (; stacked, scalar) = sliced_loop(f, ((x, others),), map(d -> size(x, d), others))
    length(stacked) == 1 && only(stacked) !== nothing ||
        throw(ArgumentError("mapslices over a traced array takes a function returning an array or a number"))
    r = only(stacked)
    own = only(scalar) ? () : size(r)[1:(end - 1)]
    all(==(1), own[(kept + 1):end]) ||
        throw(DimensionMismatch("mapslices cannot assign slice f(x) of size $own into output of size $(own[1:kept])"))
    own = (own[1:min(kept, end)]..., ntuple(_ -> 1, kept - min(kept, length(own)))...)
    y = reshape(r, (own..., map(d -> size(x, d), others)...))
    permutedims(y, map(d -> d in dims ? count(e -> e in dims, 1:d) : kept + findfirst(==(d), others), 1:ndims(x)))
end

"""
    sliced_loop(f, arrays, shape) -> (; stacked, scalar, result)

`f` of a slice of each of `arrays`, each an array and the axes it is sliced
along, at each position of `shape`: a loop with no state over those axes as
one, each array's last, laid out at their positions in order. The results
stacked along a last axis, as `traced_loop` gives them.
"""
function sliced_loop(f, arrays, shape)
    lined = map(arrays) do (a, along)
        rest = Tuple(d for d in 1:ndims(a) if !(d in along))
        y = PermutedDimsArray(a, (rest..., along...))
        eachslice(reshape(y, (map(d -> size(a, d), rest)..., prod(shape))); dims = length(rest) + 1)
    end
    traced_loop((_, slices) -> f(slices...), lined, (), true)
end

"""
    traced_loop(f, scanned, init, zipped; reverse = false) -> TracedLoop

The recurrence `accumulate(f, slices; init)` traced as a loop, run from its
last slice to its first where `reverse`: its step traced once into a
`LoopBody`, and a `Loop` node for each of the step's results (see
`TracedLoop`). Its arrays, slices, states and results are walked in vectors
of `Any`, by code compiled once whatever the program's loop carries and
slices, where the tuples and the vectors made of them were typed by each.
"""
function traced_loop(@nospecialize(f), @nospecialize(scanned), @nospecialize(init), zipped; reverse = false)
    arrays = Any[]
    sliced = Int[]
    for xs in scanned
        push!(arrays, parent(xs))
        slicemap = getproperty(xs, :slicemap)
        along = Int[i for i in 1:length(slicemap) if !(slicemap[i] isa Colon)]
        length(along) == 1 || throw(ArgumentError("accumulate over slices takes them along one axis, got $(slicemap)"))
        push!(sliced, only(along))
    end
    tape = first(arrays).tape::Tape
    all(a -> a.tape === tape, arrays) || throw(ArgumentError("accumulate's arrays were traced by different programs"))
    steps = size(first(arrays), first(sliced))::Int
    all(k -> size(arrays[k], sliced[k]) == steps, eachindex(arrays)) ||
        throw(DimensionMismatch("accumulate zips slices of different counts: $(map(size, arrays, sliced))"))
    stand_in(dims, T; scalar = false) = record!(tape, Placeholder(), (), dims, T; scalar)
    states = state_handles(tape, init)
    start = length(tape.nodes)
    held = Any[x === nothing ? nothing : x isa Traced ? Traced(tape, stand_in((), node(x).eltype; scalar = true)) :
        TracedArray(tape, stand_in(size(x), eltype(x))) for x in states]
    slices = Any[]
    for (a, k) in zip(arrays, sliced)
        dims = Int[size(a, i) for i in 1:ndims(a) if i != k]
        push!(slices, TracedArray(tape, stand_in(Tuple(dims), eltype(a))))
    end
    count = Ref(0)
    state = rebuild(_ -> held[count[] += 1], init)
    push!(tape.steps, start)
    result = try
        f(state, zipped ? Tuple(slices) : only(slices))
    finally
        pop!(tape.steps)
    end
    outs = map(leaves(result)) do leaf
        leaf === nothing && return nothing
        leaf isa Union{TracedArray, Traced} && leaf.tape === tape && return leaf.id
        leaf isa Union{Number, AbstractArray{<:Number}} && return constant_handle(tape, leaf).id
        throw(ArgumentError("a step of accumulate returns arrays and numbers, got $(typeof(leaf))"))
    end
    # A loop with no state, a map, returns what its step does.
    isempty(held) || length(outs) == length(held) || throw(ArgumentError("a step of accumulate returns a result of the structure of `init`"))
    stand_ins = Set{Int}(x.id for x in [held; slices] if x !== nothing)
    reads = reads_stand_in(tape, start, stand_ins)
    body = [id for id in (start + 1):length(tape.nodes) if reads[id] && !(id in stand_ins)]
    captured = sort!(unique([[i for id in body for i in tape.nodes[id].inputs if !reads[i]];
        [o for o in outs if o !== nothing && !reads[o]]]))
    carried = carried_states(tape, held, outs)
    # The step's program: its arguments the state, the slices and the captures.
    arguments = [Int[x.id for x in held if x !== nothing]; Int[x.id for x in slices]; captured]
    nodes, renumbered = step_program_nodes(tape, arguments, body)
    results = Int[]
    output_structure = Tuple(map(outs) do o
        o === nothing && return nothing
        push!(results, renumbered[o])
        length(results)
    end)
    # After the step's results, the state at each step's start (see `LoopBody`).
    program = Program(nodes, collect(eachindex(arguments)), [results; 1:length(carried)], Tuple(eachindex(arguments)), output_structure)
    loop = LoopBody(program, steps, [output_structure[k] for k in carried], collect(sliced), reverse)
    inputs = [Int[x.id for x in states if x !== nothing]; Int[a.id for a in arrays]; captured]
    stacked = Any[]
    for k in eachindex(results)
        n = nodes[results[k]]
        push!(stacked, TracedArray(tape, record!(tape, Loop(loop, k), inputs, n.scalar ? (steps,) : (n.dims..., steps), n.eltype)))
    end
    TracedLoop(Any[r === nothing ? nothing : stacked[r] for r in output_structure],
        Bool[r !== nothing && nodes[results[r]].scalar for r in output_structure], result, steps)
end

# The state's arrays and numbers; a plain one is a constant.
function state_handles(tape, @nospecialize(init))
    states = Any[]
    for leaf in leaves(init)
        leaf === nothing && (push!(states, nothing); continue)
        x = leaf isa Union{TracedArray, Traced} ? leaf : leaf isa Union{Number, AbstractArray{<:Number}} ?
            constant_handle(tape, leaf) : throw(ArgumentError("accumulate's `init` holds arrays and numbers, got $(typeof(leaf))"))
        x.tape === tape || throw(ArgumentError("accumulate's `init` was traced by another program"))
        push!(states, x)
    end
    states
end

# Whether each node of the step, which begins after `start`, is one of the
# `stand_ins` or computed from one. What does is the step; the rest stays
# outside, its values the step's captures.
function reads_stand_in(tape, start, stand_ins)
    reads = falses(length(tape.nodes))
    for id in (start + 1):length(tape.nodes)
        reads[id] = id in stand_ins || any(i -> reads[i], tape.nodes[id].inputs)
    end
    reads
end

# The positions in `held` of the states the step carries: those `init` holds,
# each returned by the step in the dimensions and element type it started in.
function carried_states(tape, held, outs)
    carried = Int[]
    for (k, x) in enumerate(held)
        x === nothing && continue
        o = outs[k]
        o === nothing && throw(ArgumentError("a step of accumulate returns `nothing` where `init` holds its state"))
        n, m = tape.nodes[x.id], tape.nodes[o]
        (n.dims, n.eltype, n.scalar) == (m.dims, m.eltype, m.scalar) || throw(ArgumentError(
            "the state accumulate carries changes from $(node_type(n)) to $(node_type(m)); convert it in the step"))
        push!(carried, k)
    end
    carried
end

# The nodes of the step's program, its `arguments` first, and where each node
# of the tape it holds is in them.
function step_program_nodes(tape, arguments, body)
    renumbered = Dict(id => k for (k, id) in enumerate(arguments))
    nodes = [Node(Argument(), (), tape.nodes[id].dims, tape.nodes[id].eltype, tape.nodes[id].scalar, tape.nodes[id].bits) for id in arguments]
    for id in body
        n = tape.nodes[id]
        push!(nodes, Node(n.op, map(i -> renumbered[i], n.inputs), n.dims, n.eltype, n.scalar, n.bits))
        renumbered[id] = length(nodes)
    end
    nodes, renumbered
end

"""
A loop `traced_loop` traced: the result at every step stacked along a last
axis, at the step's position, one for each leaf of the step's `result` in
order, `nothing` where the result is (`stacked`), whether each is a number at
each step (`scalar`), the step's result as traced, and the number of steps.
"""
struct TracedLoop
    stacked::Vector{Any}
    scalar::Vector{Bool}
    result::Any
    steps::Int
end

constant_handle(tape, x::Number) = Traced(tape, constant!(tape, x))
constant_handle(tape, x::AbstractArray) = TracedArray(tape, constant!(tape, x))

# `map` over arrays of one shape is a broadcast, and `dot` a sum of products,
# rather than loops over their elements. A map of arrays of no dimensions is
# one, where their broadcast is a number.
function Base.map(f, @nospecialize(x::TracedArray), xs::AbstractArray...)
    all(y -> size(y) == size(x), xs) || throw(DimensionMismatch("map over arrays of sizes $(map(size, (x, xs...)))"))
    Broadcast.broadcast_preserving_zero_d(f, x, xs...)
end

# The products are added by `+`, as Base's `dot` adds each to a zero of their
# type: truth values widen to `Int` and small integers keep their type and
# wrap, where `sum`, by `add_sum`, would widen them.
for (X, Y) in ((TracedArray, TracedArray), (TracedArray, AbstractArray), (AbstractArray, TracedArray))
    @eval function LinearAlgebra.dot(x::$X{<:Real}, y::$Y{<:Real})
        length(x) == length(y) || throw(DimensionMismatch("dot of arrays of lengths $(length(x)) and $(length(y))"))
        reduce(+, vec(x) .* vec(y))
    end
end

# A norm is its formula. Base's divides the elements by the largest first, so
# that their squares do not overflow, which branches on the elements; a sum
# accumulates in Float32 at least, wide enough for the squares of the numbers
# a network holds.
function LinearAlgebra.norm(@nospecialize(x::TracedArray{<:Real}), p::Real = 2)
    p == 2 && return sqrt(float(sum(abs2, x)))
    p == 1 && return float(sum(abs, x))
    p == Inf && return float(maximum(abs, x))
    p == -Inf && return float(minimum(abs, x))
    T = float(eltype(x))
    p == 0 && return T(count(!iszero, x))
    # The power in the elements' type, as Base takes it.
    q = T(p)
    sum(abs.(T.(x)) .^ q)^inv(q)
end

LinearAlgebra.normalize(@nospecialize(x::TracedArray{<:Real}), p::Real = 2) = x ./ norm(x, p)

# Tracing a function.

# What becomes a program's input among the leaves of its arguments: arrays.
# Numbers are constants, as configuration is: a layer's epsilon, a rule's
# rate, a size.
is_input(@nospecialize(leaf)) = leaf isa AbstractArray{<:Number}

# A constant among the results, returned as it is, unless it holds traced
# values where nothing rebuilds them: a dictionary, a set or a `Complex` of
# them. A closure over traced values is a struct, and a host array of traced
# numbers or arrays a container, built anew around the results.
function kept(leaf)
    holds_handle(leaf) && throw(ArgumentError("a program's results are arrays and numbers, in tuples, named tuples, \
        structs and vectors, and constants; a $(typeof(leaf)) holding traced values is none of them"))
    leaf === nothing ? nothing : Kept(leaf)
end

"""
    trace(f, args...) -> Program

Run `f` on stand-ins for `args` and record what it computes. Arrays among
`args`, also inside tuples, named tuples, structs, mutable ones too, and
vectors of other things than numbers, become the program's inputs. Numbers are constants, as configuration is: an integer
can be a size, a layer's epsilon or a rule's rate is a number of the program,
and a number that varies between executions is an array, `[x]` say. Each
struct and vector is built anew around the stand-ins, so `f` never writes the
caller's, and a vector's length is the program's. The results are arrays and
numbers in the same kinds of structure, a vector among them built as `map`
builds one, its element type the join of its elements'; any other leaf,
`nothing` or a layer's function, is returned as it is.

`f` itself is code here: the arrays it holds, a closure's captures or a
callable struct's fields, are constants of the program, copied when traced.
To make them inputs, pass `f` among the arguments, as `compile` does:
`trace((f, x) -> f(x), f, x)`.

`f` may write into an input, as a layer updates its running statistics: what
it wrote is the input's contents when the program ends, a result after those
`f` returns, which replaces the input (see `Program`). Executed, the program
leaves it in the caller's array, as `f` would.

```jldoctest
julia> p = trace(x -> sum(abs2, x), [1.0, 2.0, 3.0])
Program with 3 nodes: Float64(3,) → Float64
  %1 = argument :: Float64(3,)
  %2 = map abs2 %1 :: Float64(3,)
  %3 = reduce sum over (1,) %2 :: Float64  [result]
```
"""
trace(@nospecialize(f), @nospecialize(args...)) = first(trace_meeting(f, args...))

const GLOBAL_DRAW = "the traced function drew from Julia's global random number generator: the numbers were drawn \
    when the program was traced and are constants in it, the same each time it runs. Draw them outside the traced \
    function and pass them in as an array"

const BRANCH = "the traced function branches on a value known only when the program runs, a `Traced{Bool}` where \
    Julia needs a `Bool`: choose between values with `ifelse.(c, a, b)` or by a mask, and fold truth values with \
    `any`, `all` or `count`"

# A traced number stands for a number of its type everywhere a number may be,
# but where Julia needs a plain one: a branch, which needs a `Bool` (above);
# a place typed for plain numbers, which a host container is when its element
# type is one, as `zeros(Float32, n)`, `Float32[…]`, `push!` into a
# `Vector{Float32}`, a typed field, `Ref` or `Dict` are, and as `[a, 1f0]` is,
# its traced and plain numbers promoting to the plain type; and a hash, which
# a `Dict`'s key and a `Set`'s element need. Julia finds each where it is
# taken, as a `TypeError` or in `hash`, and the trace says what happened.
plain_needed(T, x) = "a traced $(node(x).eltype), whose value is known only when the program runs, is stored where \
    Julia needs a plain $T: a host container typed for plain numbers, as `zeros`, `Float32[…]`, `push!` into a \
    `Vector{Float32}`, a typed field, `Ref` or `Dict` are, and `[a, 1f0]` is, its numbers promoting to the plain type, \
    cannot hold it. Hold traced numbers where their type is inferred, `[a, b]` of traced numbers alone, `Any[…]` or a \
    tuple, or make an array of the program: `fill(a, n)`, or `similar(x, n)` written into"

const HASHED = "a traced number, whose value is known only when the program runs, is hashed, as a `Dict`'s key or a \
    `Set`'s element is: choose by position or by a mask instead, or compare with `==`, which is traced"
Base.hash(::Traced, ::UInt) = throw(ArgumentError(HASHED))

# The error Julia throws where a traced value stands for a plain one, in the
# trace's words.
function plain_error(err)
    err isa TypeError && err.got isa Traced || return err
    err.got isa Traced{Bool} && err.expected === Bool && return ArgumentError(BRANCH)
    ArgumentError(plain_needed(err.expected, err.got))
end

# `trace`, and the arrays it met as constants, as they were.
function trace_meeting(@nospecialize(f), @nospecialize(args...))
    tape = Tape()
    try
        traced_on(tape, f, args...)
    finally
        # A handle the function left where it outlives the trace names
        # nothing from here on: nothing untraced reads a traced value.
        tape.open = false
    end
end

function traced_on(tape, @nospecialize(f), @nospecialize(args...))
    arguments = Int[]
    inputs = TracedArray[]
    function stand_in(leaf)
        is_input(leaf) || return leaf
        T = eltype(leaf)
        dims = size(leaf)
        b = leaf isa Shape ? 8 * sizeof(T) : storage_bits(leaf)
        packed = is_packed(T, b)
        packed && storage_bytes(T, b, prod(dims; init = 1))
        id = record!(tape, Argument(), (), dims, T; bits = b)
        packed && (tape.prototypes[id] = empty_prototype(leaf))
        push!(arguments, id)
        push!(inputs, TracedArray(tape, id))
        last(inputs)
    end
    traced = rebuild(stand_in, args)
    position = Dict(id => k for (k, id) in enumerate(arguments))
    input_structure = structure_of(t -> t isa Union{Traced, TracedArray} ? position[t.id] : nothing, traced)
    # A draw from a generator is made as `f` runs, so the program holds the
    # numbers drawn as constants. Only the global generator's are seen: its
    # state moves.
    drawn = copy(Random.default_rng())
    output = try
        f(traced...)
    catch err
        # Julia has no method for `if` on a number of a package's, nor a
        # plain number's place for a traced one: each fails where it is
        # taken, in Julia's words, which this explains. Thrown while Julia's
        # is handled, it keeps Julia's, and where it was taken, as its cause.
        explained = plain_error(err)
        explained === err ? rethrow() : throw(explained)
    end
    copy(Random.default_rng()) == drawn || @warn GLOBAL_DRAW
    results = Int[]
    gradients = Pair{Int, Int}[]
    output_structure = structure_of(output) do leaf
        # Any other leaf, `nothing` as a gradient has for an integer argument,
        # a layer's function, or a number, constant as among the arguments,
        # is a constant of the results, which the structure holds in place of
        # a result's position.
        leaf isa Union{Traced, TracedArray, AbstractArray{<:Number}} || return kept(leaf)
        id = if leaf isa Union{Traced, TracedArray}
            leaf.tape === tape || throw(ArgumentError("a result was traced by another program"))
            leaf.id
        else
            constant!(tape, leaf)
        end
        push!(results, id)
        # A gradient of an argument as the program gets it, the handle a
        # `withgradient` returned for it.
        haskey(tape.adjoints, leaf) && haskey(position, tape.adjoints[leaf]) && push!(gradients, length(results) => position[tape.adjoints[leaf]])
        length(results)
    end
    # An input `f` wrote holds what it wrote when the program ends, as the
    # caller's array does when `f` runs untraced: a result that replaces it.
    writes = Pair{Int, Int}[]
    for (k, x) in enumerate(inputs)
        x.id == arguments[k] && continue
        push!(results, x.id)
        push!(writes, length(results) => k)
    end
    # A loop `f` ran outside any gradient is rolled (see `rolled`), and masked
    # writes are recognized once at the program level so lowering, both
    # interpreters, and differentiation share them.
    nodes, backward, at = rolled(tape.nodes, tape.backward, 1, [results; arguments])
    results = map(r -> at[r], results)
    arguments = map(a -> at[a], arguments)
    nodes, backward, masked_at = mask_updates(nodes, backward, 1, [results; arguments])
    program = Program(nodes, map(a -> masked_at[a], arguments), map(r -> masked_at[r], results),
        input_structure, output_structure, backward, writes, gradients)
    prune(program), tape.met
end
