"""
How a program becomes kernels: the program, index and plan levels, the
cover, code generation, the kernel cache, and prepared programs. Its public
names are what packages outside it need: beneath `compile`, a program traced
(`trace`) and prepared (`prepare`, `bind!`, `execute!`, `capture!`, `replay!`
and `outputs`), for a step run in place; the language programs are written
in, which `Tempest` makes its own, and what an extension writes traced methods
with (`TracedArray`, `Traced`, `contract`); what implementations read of a
plan beyond `IR`, and what they build kernels with (the kernel cache,
`generated` and `concurrently`); and the protocol a package that adds a
target defines (see `Target`).

Its submodules are `IR`, the vocabulary its levels share and implementations
read, and `Implement`, the interface kernel packages implement. Their public
names are what kernel packages read; the compiler also uses what they keep
to themselves, such as the arithmetic that builds index expressions.
"""
module Compiler

using LinearAlgebra
import Random
using BFloat16s: BFloat16
using Republic: @republic
# The derivatives packages state with `@scalar_rule` (`stated_derivatives`).
# Loaded before the compiler, its methods on every number (`promote_rule` and
# `+` for its zeros) are part of what the compiler's code is inferred with: a
# session that loaded it after, as NNlib, Flux and Lux do, would compile that
# code again.
using ChainRulesCore: AbstractZero, derivatives_given_output

public IR, Implement

include("IR/IR.jl")
include("Implement/Implement.jl")

# The vocabulary, and the arithmetic that builds expressions in it.
@republic republic=false inherit=:public using .IR
using .IR: constant, var, add, scale, mul, normalize, fdiv, fmod, evaluate_index, affine_key, isconstant, int_tuple, commutative, Key, map_elements, all_elements, any_element, parts_cmp, parts_isless,
    wide_axes, dense_strides, fold_array, scan_array, fold_name, fold_eltype, fold_of_none, law_function, relative_over, statistic_name, stats, stored_reads,
    is_packed, pack_count, chunk_bytes, storage_eltype, elem_bytes, storage_bytes, storage_count, unpack_bits, unpack_element, unpack_host,
    latest_storage_bits, latest_storage_leaf, latest_array_code
import .IR: mentions

# The protocol of implementations, which the cover calls and the generator implements.
@republic republic=false inherit=:public import .Implement
using .Implement: loaded_implementations

# Beneath `compile`: a program traced and prepared, for a step run in place.
public trace, prepare, bind!, point!, execute!, capture!, replay!, outputs

# What a target's extension compiles of a call while it precompiles.
public precompile_calls

# What proposals read, until a view of the graph replaces it: the plan, and the
# views of its groups; how kernels are built side by side; and whether two
# buffers are one storage, which a fold written where it starts is built by.
public Plan, group_views, concurrently, same_storage, Thunk

# The compiler's own work, tallied.
include("work.jl")

# The tables of answers a session keeps, the extensions' among them, and
# forgetting them.
public SessionTable, forget_session!, session, once!
include("session.jl")

# The program level.
include("program/program.jl")
include("program/tracing.jl")
include("program/updates.jl")
include("program/interpret.jl")
include("program/roll.jl")
include("program/differentiate.jl")

# The index level.
include("index/graph.jl")
include("index/lower.jl")
include("index/interpret.jl")

# Plans: what is stored, and the kernels.
include("plan/groups.jl")
include("plan/context.jl")
include("plan/terms.jl")
include("plan/recurrences.jl")
include("plan/storing.jl")
include("plan/planner.jl")
include("plan/replan.jl")
include("plan/rewrites.jl")
include("plan/order_writes.jl")
include("plan/forms.jl")
include("plan/grouping.jl")
include("plan/flow.jl")
include("plan/devices.jl")
include("plan/realize.jl")
include("plan/partition.jl")
include("plan/masks.jl")
include("plan/cpu.jl")
include("plan/explain.jl")
include("plan/order.jl")
include("plan/storage.jl")
include("plan/verify.jl")

# Code generation and prepared programs.
include("codegen/scalar.jl")
include("runtime/target.jl")
include("runtime/schedule.jl")
include("runtime/runtime.jl")

# The cover: which groups there are, and how each runs.
include("cover/view.jl")
include("cover/library.jl")
include("cover/cost.jl")
include("cover/record.jl")
include("cover/choose.jl")
include("cover/proposals.jl")
include("cover/cover.jl")
include("cover/calibrate.jl")
include("cover/reached.jl")
include("runtime/stepped.jl")

# The kernel cache, what a program's code may hold, and the front door.
include("runtime/cache.jl")
include("runtime/search.jl")
include("runtime/compile.jl")
include("runtime/state.jl")

# The process's counts of kernels loaded and compiled and of deciders whose
# decisions were replayed or reached (`cache_counts`, `reached_counts`).
zero_counts!() = foreach(counts -> foreach(c -> c[] = 0, counts), (CACHE_COUNTS, REACHED_COUNTS))

# As Tempest loads: the process's session begins, which no table a package
# image holds is of; its counts begin at zero, whatever the workloads that
# wrote the image counted; and the tuning record's scratch space is found.
function __init__()
    start_session!()
    zero_counts!()
    find_tuning!()
end

end
