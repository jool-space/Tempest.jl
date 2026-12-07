# `NarrowStyle` builds a packed `NarrowArray`, whereas a broadcast with a
# traced value stays traced and unpacks its inputs; and Tempest only unpacks
# packed storage on read today, so `Narrow(T)` outputs are refused.
module BitPackingExt

using BitPacking: BitPacking, Narrow, NarrowArray, NarrowStyle
import Tempest.Compiler as C

C.IR.storage_bits(x::NarrowArray{T}) where {T} = BitPacking.bitwidth(T)
C.IR.storage_leaf(x::NarrowArray) = vec(reinterpret(UInt8, parent(x)))
Base.BroadcastStyle(::NarrowStyle, s::C.TracedStyle) = s
Base.Broadcast.broadcasted(::Narrow{T}, x::Union{C.TracedArray, Base.Broadcast.Broadcasted{C.TracedStyle}}) where {T} =
    throw(ArgumentError("packed $(BitPacking.bitwidth(T))-bit $T outputs (Narrow($T)) are not supported; bit-packed arrays are read-only"))

end
