# Layouts: a value is stored densely, its first axis fastest, and an index into
# it is a formula over a domain, so its position in storage is one too. A value
# here is anything with `dims` and `scalar`: a number is stored as one element.

public storage_length, storage_bits, storage_leaf, array_code, from_storage_bits, address, group_stride

"The elements value `v` stores."
storage_length(v) = v.scalar || isempty(v.dims) ? 1 : prod(v.dims)

"""
    storage_bits(x) -> Int

Bits per element of input array `x` in its backing buffer (default:
`8 * sizeof(eltype(x))`). A bit-packed array package defines `storage_bits(x)`
to return its element bit width (e.g. `1` for `NarrowArray{Bool}`, `4` for
`NarrowArray{Float4_E2M1FN}`, `6` for `NarrowArray{Float6_E2M3FN}`). Dense
arrays of the same element type keep the default `8 * sizeof(eltype(x))`.

A packed array (`storage_bits(x) < 8 * sizeof(eltype(x))`) is assumed to pack
elements LSB-first along dimension 1 in contiguous chunks of
`L = 8 ÷ gcd(bits, 8)` elements occupying `(L * bits) ÷ 8` bytes, with
dimension 1 divisible by `L`. Under this layout, selections that keep
dimension 1 whole (`Colon` on axis 1) and `reshape`s whose first dimension is a
multiple of `L` stay packed, a `reshape` whose first dimension splits chunks
throws `ArgumentError`, and other layouts (`permutedims`, slicing along
dimension 1, `copy`) unpack to dense storage.
"""
storage_bits(x::AbstractArray) = 8 * sizeof(eltype(x))

"""
    storage_leaf(x) -> array

The physical contiguous storage backing input leaf `x` (default: `x`). A
bit-packed array package defines `storage_leaf(x)` to return its dense 1-D
`UInt8` buffer (`Vector{UInt8}` or `CuVector{UInt8}`).
"""
storage_leaf(x) = x

"""
    array_code(x::AbstractArray) -> Union{Nothing, Function}

For a composite array whose values are computed from its fields by Julia array
code, return that callable (e.g. `copy`); otherwise `nothing` (the default,
meaning `x` is a single storage input).

Bridge contract when `array_code(x)` is not `nothing`:
- Every `AbstractArray{<:Number}` field of `x` is an input whose values may
  change between calls; every other field (and any non-field type parameter) is
  a constant of the compiled signature.
- Tempest builds a copy of `x` around traced fields as `new` builds one, so
  `x`'s constructors do not run; fields holding arrays need types that are
  parameters of the struct.
- Nested composite arrays are evaluated innermost first, so an inner composite
  field arrives as a plain array (`TracedArray`); `array_code(x)` must not
  depend on a field's wrapper type.
- `array_code(x)` must return an array of the wrapper's `eltype` and `size`
  computing `x`'s values, without reading `x`'s elements on the host.
"""
array_code(::AbstractArray) = nothing

# Extension boundaries: called in the latest world so Tempest's precompiled
# code is not invalidated when a package or extension declares a method, as
# `needs` and `loaded_implementations` do for the Implementation protocol.
# `@noinline` keeps `@nospecialize(x)` unnarrowed at `invokelatest`, avoiding
# a dynamic dispatch on the wrapper when a caller has checked `x isa AbstractArray`.
@noinline latest_storage_bits(@nospecialize(x)) = Base.invokelatest(storage_bits, x)::Int
@noinline latest_storage_leaf(@nospecialize(x)) = Base.invokelatest(storage_leaf, x)
@noinline latest_array_code(@nospecialize(x)) = Base.invokelatest(array_code, x)

"""
    from_storage_bits(::Type{T}, raw::UInt8) -> T

Construct an element of type `T` from its low `bits` bits (zeros above).
Defaults to `reinterpret(T, raw)`.
"""
from_storage_bits(::Type{T}, raw::UInt8) where {T} = reinterpret(T, raw)

is_packed(::Type{T}, bits::Int) where {T} = bits < 8 * sizeof(T)
is_packed(v) = is_packed(v.eltype, v.bits)
pack_count(bits::Int) = 8 ÷ gcd(bits, 8)
pack_count(::Type{T}, bits::Int) where {T} = is_packed(T, bits) ? pack_count(bits) : 1
pack_count(v) = pack_count(v.eltype, v.bits)
chunk_bytes(bits::Int) = (pack_count(bits) * bits) ÷ 8
storage_eltype(::Type{T}, bits::Int) where {T} = is_packed(T, bits) ? UInt8 : T
storage_eltype(v) = storage_eltype(v.eltype, v.bits)
elem_bytes(bits::Int) = bits / 8.0
elem_bytes(v) = elem_bytes(v.bits)

function storage_bytes(::Type{T}, bits::Int, n::Integer) where {T}
    is_packed(T, bits) || return Int(n) * sizeof(T)
    L = pack_count(bits)
    Int(n) % L == 0 || throw(ArgumentError("packed $bits-bit $T length $n is not a multiple of $L"))
    (Int(n) ÷ L) * chunk_bytes(bits)
end

storage_count(::Type{T}, bits::Int, n::Integer) where {T} = is_packed(T, bits) ? storage_bytes(T, bits, n) : Int(n)
storage_count(v, n::Integer = storage_length(v)) = storage_count(v.eltype, v.bits, n)

# Single definition of the LSB-first chunk bit layout (matching BitPacking.jl):
# element `idx` (0-based) of `B`-bit values occupies bits `idx*B .. idx*B + B - 1`
# of the byte stream, where bit `k` is bit `k & 7` of byte `(k >> 3) + 1`.
# Shared by `unpack_host` and the CPU/CUDA scalar floor (`codegen/scalar.jl`).
@inline function unpack_bits(bytes, idx::Integer, ::Val{B}) where {B}
    if 8 % B == 0
        ratio = 8 ÷ B
        mask = UInt8((1 << B) - 1)
        q, r = divrem(idx, ratio)
        return ((@inbounds bytes[q + 1]) >> (r * B)) & mask
    else
        mask = UInt16((1 << B) - 1)
        bit = idx * B
        bi = bit >> 3
        sh = bit & 7
        lo = UInt16(@inbounds bytes[bi + 1])
        hi = sh + B > 8 ? UInt16(@inbounds bytes[bi + 2]) : UInt16(0)
        return (((lo | (hi << 8)) >> sh) & mask) % UInt8
    end
end

@inline unpack_element(::Type{T}, bytes, idx::Integer, b::Val) where {T} =
    from_storage_bits(T, unpack_bits(bytes, idx, b))

# Decode a bit-packed host byte vector into a logical Array{T} of shape `dims`.
function unpack_host(::Type{T}, bits::Int, bytes::AbstractVector{UInt8}, dims::Tuple) where {T}
    out = Array{T}(undef, dims)
    b = Val(bits)
    @inbounds for idx in 0:(length(out) - 1)
        out[idx + 1] = unpack_element(T, bytes, idx, b)
    end
    out
end

"The axes of `dims` wider than one."
wide_axes(dims) = Tuple(k for k in eachindex(dims) if dims[k] != 1)

"The stride of each axis of `dims` stored densely: the product of the extents before it."
dense_strides(dims) = Base.front(cumprod((1, dims...)))

"""
    address(v, index, domain) -> Affine

The position of `index`, a formula over `domain` per axis of value `v`, in the
dense storage of `v`.
"""
function address(v, index, d::Domain)
    (v.scalar || isempty(v.dims)) && return constant(0)
    total = constant(0)
    for (e, s) in zip(index, dense_strides(v.dims))
        total = add(total, scale(e, s), d)
    end
    total
end

"""
    group_stride(e, axes, domain) -> stride or nothing

The stride of address `e` along `axes` collapsed into one axis (the first
fastest), or nothing when its coefficients do not chain over them.
"""
function group_stride(e::Affine, axes, domain)
    stride = nothing
    p = 1
    for k in axes
        n = domain[k]
        c = coefficient(e, k)
        c === nothing && return nothing
        if n > 1
            c % p == 0 || return nothing
            s = c ÷ p
            if stride === nothing
                stride = s
            elseif stride != s
                return nothing
            end
        end
        p *= n
    end
    something(stride, 0)
end
