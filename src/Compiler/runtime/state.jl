# What a program's code holds of the host. A kernel runs on the device, where
# it cannot read the host's memory, so whatever host value its code holds is
# read as the kernel is generated and written into it: a constant's field
# becomes a literal. That is right for a value nothing can change, and wrong
# for any other, since Julia reads a mutable value at every call: a program
# prepared, its state set, and run again, would compute with the state as it
# was, in this process or in another that loads the stored kernel. No keying
# mends that, as a prepared program run twice cannot see a change between the
# runs. So the rule is that every host value a program's code holds is
# immutable all the way down, and a program whose code holds another is
# refused as it is prepared, for every target alike: the CPU reads the state
# as Julia does, but a program it runs must be one the device runs too.
#
# What code holds is what Julia's inference, optimizing, leaves in it: the
# value of each global it reads, each literal, each value inference found a
# call always returns, and what the code it calls holds; and the function
# itself, a closure's captures or a callable's fields. A global named only in
# a branch inference removes, a mode's constant deciding, is not held. A
# value read only to be thrown is not held either: a call that only throws is
# not walked into. A value an accessor declared foldable returns is computed
# as inference folds the call, as Julia's own compiled code computes it, and
# the code holds what it returned.

public MutableState

"""
    MutableState

The error of preparing a program whose code holds mutable host state: `code`,
a function the program applies to elements of `argtypes`, or the `part` of a
fold (`:init`, `:lift`, `:combine` or `:observe`), holds `state`, reached as
`held` says, through the method `through` where that is one it calls: a value
that can change after the program is prepared. A kernel holds such a value as
it was when the kernel was built, where Julia reads it at every call, so
Tempest refuses the program. The state is passed to the program as an
argument instead, or made immutable.
"""
struct MutableState <: Exception
    code::Any
    part::Union{Nothing, Symbol}
    argtypes::Type
    through::Union{Nothing, Method}
    held::String
    state::Any
end

function Base.showerror(io::IO, e::MutableState)
    print(io, "MutableState: ")
    e.part === nothing ? print(io, e.code) : print(io, "the ", e.part, " of the fold ", nameof(typeof(e.code)))
    print(io, " applied to ", join(fieldtypes(e.argtypes), ", "))
    e.through === nothing || print(io, ", through ", e.through)
    print(io, ", reads ", e.held, ", ", e.state isa GlobalRef ? "a variable, not a constant" : "a `$(typeof(e.state))`, which is mutable")
    print(io, ". A kernel holds what its code reads of the host as it was when the kernel was built, where Julia ",
        "reads it at every call, so the program would not see it change. Pass it to the program as an argument, or make ",
        "it immutable: a constant of an immutable type.")
end

"""
    refuse_mutable_state(program)

Throw a `MutableState` where the code of `program`, a function it maps or
the functions of a fold, at the element types it applies them to, holds
mutable host state. The answer for each function's code at its types is kept
for the session (`HELD`): a value it holds stays the value it is, mutable or
not, until code is defined.
"""
function refuse_mutable_state(program::Program)
    for node in program.nodes
        op = node.op
        if op isa Map
            argtypes = Tuple{(program.nodes[i].eltype for i in node.inputs)...}
            refuse_state(op.f, nothing, argtypes, Tuple{Core.Typeof(op.f), fieldtypes(argtypes)...})
        elseif op isa Union{Reduce, Accumulate}
            T = program.nodes[first(node.inputs)].eltype
            (; state, accumulator) = fold_types(op.fold, T)
            F = typeof(op.fold)
            refuse_state(op.fold, :init, Tuple{T}, Tuple{typeof(fold_init), F, Type{accumulator}})
            refuse_state(op.fold, :lift, Tuple{T}, Tuple{typeof(fold_lift), F, accumulator})
            refuse_state(op.fold, :combine, Tuple{T}, Tuple{typeof(fold_combine), F, state, state})
            refuse_state(op.fold, :observe, Tuple{T}, Tuple{typeof(fold_observe), F, state})
        elseif op isa Loop
            refuse_mutable_state(op.body.program)
        end
    end
end

function refuse_state(@nospecialize(code), part, @nospecialize(argtypes), @nospecialize(sig))
    found = mutable_within(code, "")
    found === nothing || throw(MutableState(code, part, argtypes, nothing, isempty(found[2]) ? "its own fields" : "its field `$(found[2][2:end])`", found[1]))
    held = get!(() -> held_state(sig, Base.IdSet{Any}()), HELD, sig)
    held === nothing || throw(MutableState(code, part, argtypes, held.through, held.held, held.state))
end

const HELD = SessionTable{Any, Union{Nothing, @NamedTuple{through::Union{Nothing, Method}, held::String, state::Any}}}()

"""
    mutable_within(x, path) -> (value, path) or nothing

The first mutable value `x` is or holds through its fields, and the path of
fields to it after `path`; nothing where `x` is immutable all the way down.
Code and names, types, modules, symbols and strings among them (`CODE`), are
not state; an immutable value holds no cycle but through a mutable one.
"""
function mutable_within(@nospecialize(x), path::String)
    x isa CODE && return nothing
    isbits(x) && return nothing
    ismutable(x) && return (x, path)
    for i in 1:nfields(x)
        isdefined(x, i) || continue
        found = mutable_within(getfield(x, i), string(path, ".", fieldname(typeof(x), i)))
        found === nothing || return found
    end
    nothing
end

# The mutable state the code of the method instance for `sig` holds, as Julia
# infers and optimizes it, with the method holding it where that is a callee;
# nothing where it holds none. `walked` holds the signatures walked, so that
# recursion ends, the first of them the code's own.
function held_state(@nospecialize(sig), walked, method::Union{Nothing, Method} = nothing)
    sig in walked && return nothing
    own = isempty(walked)
    push!(walked, sig)
    # A builtin's code is Julia's own, and inference reads none of it.
    unwrapped = Base.unwrap_unionall(sig)
    unwrapped isa DataType && !isempty(unwrapped.parameters) && fieldtype(unwrapped, 1) <: Core.Builtin && return nothing
    for (ir, _) in Base.code_ircode_by_type(sig)
        for (stmt, type) in zip(ir.stmts.stmt, ir.stmts.type)
            found = held_operands(stmt)
            found = something(found, type isa Core.Const ? held_value(type.val, "what a call returns") : nothing, Some(nothing))
            found === nothing || return (; through = own ? nothing : method !== nothing ? method : Base._which(sig).method, found...)
            stmt isa Expr && stmt.head === :invoke && type !== Union{} || continue
            mi = instance(stmt.args[1])
            callee = held_state(mi.specTypes, walked, mi.def isa Method ? mi.def : nothing)
            callee === nothing || return callee
        end
    end
    nothing
end

function held_value(@nospecialize(x), what)
    found = mutable_within(x, "")
    found === nothing ? nothing : (held = isempty(found[2]) ? what : string(what, ", its field `", found[2][2:end], "`"), state = found[1])
end

function held_global(g::GlobalRef)
    isconst(g.mod, g.name) || return (held = "the global `$g`", state = g)
    held_value(getglobal(g.mod, g.name), "the constant `$g`")
end

# The mutable state among what a statement holds: the globals it names and
# its literals, not the method an `invoke` names, which is walked as code.
function held_operands(@nospecialize(x))
    x isa GlobalRef && return held_global(x)
    x isa QuoteNode && return held_value(x.value, "a literal")
    if x isa Expr
        x.head in (:meta, :boundscheck, :inbounds, :loopinfo, :code_coverage_effect) && return nothing
        for a in (x.head === :invoke ? x.args[2:end] : x.args)
            found = held_operands(a)
            found === nothing || return found
        end
        return nothing
    end
    x isa Core.PhiNode && return something((held_operands(v) for (k, v) in enumerate(x.values) if isassigned(x.values, k))..., Some(nothing))
    x isa Core.PiNode && return held_operands(x.val)
    x isa Core.ReturnNode && return isdefined(x, :val) ? held_operands(x.val) : nothing
    x isa Core.GotoIfNot && return held_operands(x.cond)
    x isa Union{Core.SSAValue, Core.Argument, Core.GotoNode, Core.SlotNumber, Core.NewvarNode, Core.UpsilonNode, Core.PhiCNode,
        Core.EnterNode, LineNumberNode, Nothing} && return nothing
    held_value(x, "a literal")
end
