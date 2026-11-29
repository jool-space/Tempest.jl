# Whether a program's outputs agree with the same function's, untraced, in a
# wider element type (`exact`, the nearest the checker knows to the true
# result): an output's error is judged against what the function itself,
# untraced, loses where it computes in a narrower type (`lost`), not against
# the output's own size. An output that cancels below what its element type
# resolves, as a gradient through a fixed point does, is as far off untraced
# as compiled, and its size says nothing of either. A rounding error is, to
# first order, the unit of the arithmetic times what the function makes of
# it, so `lost` stands for any arithmetic once scaled by the ratio of the
# units: the program's (`unit`) to `lost`'s own (`lost_unit`). Where the
# function loses nothing untraced, the unit is one rounding of the output's
# largest element. The fuzzer (fuzz/check.jl), the corpus runner
# (corpus/measure.jl) and the preparation session (corpus/session/call.jl)
# judge by it, as module `Agreement`.
module Agreement

# An output too large to hold twice on the host is held by a digest: its sum,
# the sum of its magnitudes, of its squares, and its sum weighted by a hash of
# each position.
const WHOLE = 2^22

weight(i) = Float64((UInt32(i) * 0x9e3779b1) >> 8) / 2.0^24 - 0.5

function digest(x::AbstractArray)
    s, a, q, w = 0.0, 0.0, 0.0, 0.0
    for (i, v) in enumerate(x)
        v = Float64(v)
        s += v
        a += abs(v)
        q += v * v
        w += weight(i) * v
    end
    (s, a, q, w)
end

const Digest = NTuple{4, Float64}

"An output as a reference holds it: whole in Float64, or its digest."
held(x::Number) = Float64(x)
held(x::AbstractArray{<:Number}) = length(x) <= WHOLE ? Float64.(Array(x)) : digest(Array(x))
held(::Nothing) = nothing
held(x::Digest) = x

# The largest difference of two outputs held alike, and an output's largest
# magnitude; of a digest, its linear sums and their sum of magnitudes.
difference(a::Float64, b::Float64) = abs(a - b)
difference(a::AbstractArray, b::AbstractArray) = size(a) == size(b) ? maximum(abs.(a .- b); init = 0.0) : Inf
difference(a::Digest, b::Digest) = max(abs(a[1] - b[1]), abs(a[2] - b[2]), abs(a[4] - b[4]))
difference(::Nothing, ::Nothing) = 0.0
difference(a, b) = Inf

magnitude(x::Float64) = abs(x)
magnitude(x::AbstractArray) = maximum(abs, x; init = 0.0)
magnitude(x::Digest) = x[2]
magnitude(::Nothing) = 0.0

"""
    discrepancy(got, exact, lost; unit, lost_unit = unit) -> Float64

`got`'s largest error against `exact`, in units of what the same function
untraced loses: `lost`'s error against `exact` scaled from `lost_unit` to
`unit`, or one rounding (`unit`) of `exact`'s largest magnitude where that
is larger. Each is held (`held`). 1 is as accurate as the function itself in
the program's arithmetic; a correct program is within a small multiple
(`AGREES`).
"""
function discrepancy(got, exact, lost; unit, lost_unit = unit)
    allowed = max(difference(lost, exact) * unit / lost_unit, unit * magnitude(exact), floatmin(Float64))
    difference(got, exact) / allowed
end

"How many times what the function loses untraced an output's error may be."
const AGREES = 16.0

# How many times coarser than its own element types, computed untraced, a
# target's arithmetic is, by the precision a corpus case names
# (`case.precision`): TF32 rounds the products' inputs to 10 bits where
# Float32 keeps 23; the others compute in the types their arrays hold, as the
# function untraced on them does.
const COARSENING = Dict("fp64" => 1.0, "fp32" => 1.0, "tf32" => 2.0^-10 / eps(Float32), "bf16" => 1.0, "fp16" => 1.0)

coarsening(precision::AbstractString) = COARSENING[precision]

# The unit an output's element type rounds to, where the function untraced in
# the program's own types made it; `nothing` for integers, which agree
# exactly, or where the function untraced misses as well.
element_unit(::AbstractArray{T}) where {T <: AbstractFloat} = Float64(eps(T))
element_unit(::T) where {T <: AbstractFloat} = Float64(eps(T))
element_unit(_) = nothing

"""
    reference(exact, lost) -> reference

The outputs of the function untraced, each a list of leaves: `exact` in a
wider element type, `lost` in the program's own, held, with the unit each of
`lost`'s rounds to: what `discrepancies` reads.
"""
reference(exact, lost) = (; exact = map(held, exact), lost = map(held, lost), units = map(element_unit, lost))

"""
    discrepancies(got, reference; coarsening) -> Vector{Float64}

The `discrepancy` of each of a program's outputs `got` against `reference`,
on a target whose arithmetic is `coarsening` times coarser than the
program's types computed untraced (`coarsening(precision)`): each output's
unit is its element type's, from the function untraced, so scaled; Inf for
each where they differ in number. An output in a wider type than the
program computes in (a loss in Float32 of weights in BFloat16) is judged by
what the function untraced loses in it, never by the narrower type's unit.
"""
function discrepancies(got, reference; coarsening)
    length(got) == length(reference.exact) || return fill(Inf, max(length(got), 1))
    map(got, reference.exact, reference.lost, reference.units) do g, e, l, u
        u === nothing ? discrepancy(held(g), e, l; unit = eps(Float64)) : discrepancy(held(g), e, l; unit = u * coarsening, lost_unit = u)
    end
end

end
