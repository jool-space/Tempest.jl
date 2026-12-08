# Both types write `copy` in array operations that trace — `BlockScaledArray`
# reshapes and broadcasts its elements against its scales, and `SwizzledArray`
# rearranges and slices its backing — so `copy` computes their values from
# their fields without scalar indexing or an intermediate buffer.
module MicroscalingExt

using Microscaling: BlockScaledArray, SwizzledArray
import Tempest.Compiler as C

C.IR.array_code(::BlockScaledArray) = copy
C.IR.array_code(::SwizzledArray) = copy

end
