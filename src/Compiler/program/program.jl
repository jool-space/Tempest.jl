# The program level: what the user wrote, as a typed graph with concrete shapes.
# Nodes are appended to a tape during tracing; every node's inputs precede it.

abstract type Operation end

"An input of the program."
struct Argument <: Operation end

"A stand-in for a recurrence's state or slice while its step is traced; no program keeps one (see `recurrence`)."
struct Placeholder <: Operation end

"A constant: a number filling the node's shape, an array of it, or a range of integers."
struct Constant{T} <: Operation
    value::T
end

"`f` applied elementwise, with the inputs broadcast to the node's shape as Julia broadcasts."
struct Map{F} <: Operation
    f::F
end

"A fold of the input over `axes`; the reduced axes stay, with extent one."
struct Reduce{F} <: Operation
    fold::F
    axes::Tuple{Vararg{Int}}
end

"""
A fold of the input along `axes` that keeps them, as Base's `accumulate`:
each element is the fold of the elements up to it in the axes' linear order,
the first fastest; from the last down with `reverse`, and without the element
itself with `exclusive`.
"""
struct Accumulate{F} <: Operation
    fold::F
    axes::Tuple{Vararg{Int}}
    reverse::Bool
    exclusive::Bool
end

"""
A product summed over shared axes, as an einsum: `a` and `b` label the axes of
the two inputs and `out` those of the result. Labels in both inputs but not in
the result are summed over.
"""
struct Contract <: Operation
    a::Tuple{Vararg{Int}}
    b::Tuple{Vararg{Int}}
    out::Tuple{Vararg{Int}}
end

"The input in another shape with the same elements in the same linear order."
struct Reshape <: Operation end

"The input's axes reordered: axis `k` of the result is axis `perm[k]` of the input."
struct Permute <: Operation
    perm::Tuple{Vararg{Int}}
end

"""
Part of the input, its first input. Each entry of `indices` selects along one
axis of the input: an integer drops the axis, a range keeps it, and an
`IndexInput` replaces it by the axes of an array of integers (a gather). The
indices are data, not a type parameter: every method on a selection would be
compiled once per shape of selection a program makes.
"""
struct Select <: Operation
    indices::Tuple
end

"""
The adjoint of a selection: an array of the shape `dims` of zeros, with each
element of the first input added at the position it was selected from, the
elements at one position summed as a sum fold sums them.
"""
struct Scatter <: Operation
    indices::Tuple
end

"""
A write: the first input with the elements of the second at the positions
`indices` select, a selection's indices whose index arrays are inputs from the
third on. When `guarded` is true, the last input is a `Bool` array of the
written values' shape (requiring at least one `IndexInput`): elements where
the guard is `false` are skipped and never land, and where no element at a
position has `guard == true` the existing contents remain. Where several active elements land at one position, the last element in
column-major iteration order whose condition holds lands on every target (CPU,
CUDA, and both interpreters), matching Base for unguarded writes. Note that Base
does otherwise for `cache[idx] = ifelse.(c, x, cache[idx])` where indices repeat:
there the last element at an index decides and a `false` condition restores the
old contents, whereas here the last element whose condition holds lands.
"""
struct Update <: Operation
    indices::Tuple
    guarded::Bool
    function Update(indices::Tuple, guarded::Bool = false)
        guarded && !any(i -> i isa IndexInput, indices) &&
            throw(ArgumentError("a guarded Update requires at least one IndexInput"))
        new(indices, guarded)
    end
end

"""
    update_inputs(op::Update, inputs) -> (; contents, values, indices, guard)

The parts of an `Update` node's inputs: `contents` (the array written into),
`values` (the elements written), `indices` (the index arrays referenced by
`IndexInput` entries of `op.indices`), and `guard` (the `Bool` mask, or
`nothing` when `!op.guarded`).
"""
function update_inputs(op::Update, inputs)
    if op.guarded
        (; contents = inputs[1], values = inputs[2], indices = inputs[3:(end - 1)], guard = inputs[end])
    else
        (; contents = inputs[1], values = inputs[2], indices = inputs[3:end], guard = nothing)
    end
end

"""
An entry of a selection's, a scatter's or a write's indices: the node's
`input`th input, an array of one-based integers, whose axes take the place of
the axis it indexes. An index out of range is an error in the interpreters,
and undefined in a prepared program, as under `@inbounds`.
"""
struct IndexInput
    input::Int
end

# Identity on an integer array known to lie in `lo:hi` (an `IndexInput`'s axis
# extent, preserved across axis merging in `joined_write` and `batched_indexing!`).
struct BoundedIndex
    lo::Int
    hi::Int
end
(b::BoundedIndex)(x) = x

struct Node
    op::Operation
    inputs::Tuple{Vararg{Int}}
    dims::Tuple{Vararg{Int}}
    eltype::DataType
    # A Julia number rather than an array, as `sum(x)` returns one.
    scalar::Bool
    # Bits per element in storage (`8 * sizeof(eltype)` when dense, smaller
    # only for packed inputs and views of them).
    bits::Int
    # Zero-length prototype of the array eager Julia would produce when that
    # array is bit-packed, else `nothing`. Carried on the node so passes that
    # renumber nodes (`roll!`, `prune`, `mask_updates!`) preserve it.
    prototype::Any
    # Bits per element of `prototype` when present, else `nothing`. Recorded once
    # here so `packed_bits` and `lower` read it without querying `storage_bits`.
    prototype_bits::Union{Nothing, Int}
    # Compiled once, whatever the operation, its function and the node's
    # numbers of inputs and axes.
    Base.@nospecializeinfer Node(@nospecialize(op), @nospecialize(inputs), @nospecialize(dims), eltype, scalar,
            bits::Int = 8 * sizeof(eltype), @nospecialize(prototype = nothing)) =
        new(op, inputs, dims, eltype, scalar, bits, prototype,
            prototype === nothing ? nothing : latest_storage_bits(prototype))
end

# Effective packed bit width of node `n` (either stored packed or eagerly
# packed), or `nothing` when dense.
packed_bits(n::Node) = is_packed(n) ? n.bits : n.prototype_bits

# Which layouts of a packed node stay packed (matching the `storage_bits`
# protocol): a `Select` stays packed iff axis 1 is `Colon` and the result is
# non-scalar; a `Reshape` stays packed iff the new first dimension is a
# multiple of the chunk length `pack_count(b)`, throwing `ArgumentError` when
# it would split chunks.
function layout_packing(n::Node, ::Type{Select}, I, dims)
    packed_bits(n) === nothing && return (8 * sizeof(n.eltype), nothing)
    !isempty(I) && first(I) isa Colon && !isempty(dims) ? (n.bits, n.prototype) : (8 * sizeof(n.eltype), nothing)
end

function layout_packing(n::Node, ::Type{Reshape}, dims)
    b = packed_bits(n)
    b === nothing && return (8 * sizeof(n.eltype), nothing)
    L = pack_count(b)
    !isempty(dims) && first(dims) % L == 0 ||
        throw(ArgumentError("the first dimension of a packed $b-bit $(n.eltype) array with chunk length $L must be divisible by $L, got $(isempty(dims) ? 0 : first(dims)); reshape(copy(x), dims) reshapes the unpacked values"))
    (n.bits, n.prototype)
end

mutable struct Tape
    nodes::Vector{Node}
    # The nodes a reverse pass appended: the backward of the program.
    backward::BitSet
    # Of each recurrence's step being traced, the last node before it: a step
    # writes no array made before it (see `recurrence`).
    steps::Vector{Int}
    # How many gradients' functions are being traced (see `differentiating`).
    gradients::Int
    # The arrays met as constants, as they were: `compile` asks whether one
    # lives in a global.
    met::Vector{Any}
    # Whether the function is being traced: when its trace ends, a handle to
    # the tape names nothing (see `named`).
    open::Bool
    # Each gradient a `withgradient` returned, the handle it returned to the
    # node of the array it is the gradient of, as it was when the gradient was
    # taken: by the handle, as two arguments' gradients may be one node, the
    # gradient of `x .+ y` of `x` and of `y` alike, and each is still its own
    # argument's.
    adjoints::IdDict{Any, Int}
end

Tape() = Tape(Node[])
Tape(nodes::Vector{Node}) = Tape(nodes, BitSet())
Tape(nodes::Vector{Node}, backward::BitSet) = Tape(nodes, backward, Int[], 0, Any[], true, IdDict{Any, Int}())

function record!(tape::Tape, @nospecialize(op), @nospecialize(inputs), @nospecialize(dims), @nospecialize(T);
        scalar = false, bits::Int = 8 * sizeof(T), prototype = nothing)
    # A loop's step was recorded node by node.
    op isa Loop || !holds_handle(op) || throw(ArgumentError(HANDLE_AS_DATA))
    isconcretetype(T) || throw(ArgumentError("element type $T of a $(op_name(op)) is not concrete"))
    push!(tape.nodes, Node(op, Tuple(inputs), Tuple(dims), T, scalar, bits, prototype))
    length(tape.nodes)
end

"""
    Program

A traced program: its nodes, the nodes that are its inputs and results, the
structures they came in, as nested tuples, named tuples and `Parts` of leaf
indices, the nodes that are its backward, where a reverse pass recorded them,
its writes into its inputs: pairs `result => argument` of positions, each
input's contents when the program ends, a result after those its output
structure names; and its gradients, pairs `result => argument` of
positions, each result a gradient of the argument's contents as the program
gets them, which is computed where the argument lives.
"""
struct Program
    nodes::Vector{Node}
    arguments::Vector{Int}
    results::Vector{Int}
    input_structure::Any
    output_structure::Any
    backward::BitSet
    writes::Vector{Pair{Int, Int}}
    gradients::Vector{Pair{Int, Int}}
    # Compiled once, whatever the structures.
    function Program(nodes, arguments, results, @nospecialize(input_structure), @nospecialize(output_structure), backward = BitSet(),
            writes = Pair{Int, Int}[], gradients = Pair{Int, Int}[])
        new(nodes, arguments, results, input_structure, output_structure, backward, writes, gradients)
    end
end

"""
A recurrence's step: a program whose arguments are the state's arrays, a slice
of each scanned array and the values the step captures, in that order, as the
inputs of the recurrence's nodes are; `steps` steps, the state's `k`th array
carried by the step's `carried[k]`th result, the `k`th scanned array sliced
along its axis `sliced[k]`; the steps run from the last to the first where
`reverse`, as a recurrence's derivative runs them. After the results its
output structure names, the program's results are its state's arguments: a
recurrence's node for one is the state where each step starts, which its
derivative reads.
"""
struct LoopBody
    program::Program
    steps::Int
    carried::Vector{Int}
    sliced::Vector{Int}
    reverse::Bool
end

LoopBody(program, steps, carried, sliced) = LoopBody(program, steps, carried, sliced, false)

"""
A recurrence, as Base's `accumulate` over slices of arrays runs one: `body`
run once per step, each step's result the next step's state. The node is the
body's `result`th result at every step, stacked along a last axis, so a step's
result is its slice there (see `LoopBody`).
"""
struct Loop <: Operation
    body::LoopBody
    result::Int
end

"""
A recurrence's state over its steps, along the node's last axis, as lowering
splices a loop's step into the program (see `inline_loops`): its input, the
state the loop starts from, at the first step, and at each other node `from`,
the state the step computes, one step back; at the last step and one step on
where the loop runs `reverse`. `from` comes after it, the one node read
before it is computed, so only lowering sees one.
"""
struct Carry <: Operation
    from::Int
    reverse::Bool
end

op_name(op::Operation) = lowercase(string(nameof(typeof(op))))
op_detail(op::Operation) = ""
op_detail(op::Constant) = op.value isa AbstractRange ? " " * repr(op.value) : op.value isa AbstractArray ? " array" : " " * repr(op.value)
op_detail(op::Map) = " " * string(op.f)
op_detail(op::Reduce) = " " * string(fold_name(op.fold)) * " over " * string(op.axes)
op_detail(op::Accumulate) = " " * scan_summary(op.fold, op.axes, op.reverse, op.exclusive)
op_detail(op::Loop) = string(" of ", op.body.steps, " steps", op.body.reverse ? " reversed" : "", ", result ", op.result)

# A scan in words: its fold, its axes, and its direction where it is not the plain one.
scan_summary(fold, axes, reverse, exclusive) =
    string(fold_name(fold), " along ", axes, reverse ? ", reversed" : "", exclusive ? ", exclusive" : "")
op_detail(op::Contract) = " " * string(op.a) * "·" * string(op.b) * "→" * string(op.out)
op_detail(op::Permute) = " " * string(op.perm)
op_detail(op::Union{Select, Scatter}) = " " * join(map(index_summary, op.indices), ", ")
op_detail(op::Update) = " " * join(map(index_summary, op.indices), ", ") * (op.guarded ? " masked" : "")

index_summary(i::Integer) = string(i)
index_summary(i::AbstractRange) = string(i)
index_summary(i::IndexInput) = "by input " * string(i.input)

function show_nodes(io::IO, nodes, results)
    for (id, n) in enumerate(nodes)
        inputs = join((" %$i" for i in n.inputs), ",")
        shape = n.scalar ? "" : string(n.dims)
        mark = id in results ? "  [result]" : ""
        println(io, "  %", id, " = ", op_name(n.op), op_detail(n.op), inputs, " :: ", n.eltype, shape, mark)
    end
end

# `n` of something, as people count it.
counted(n, word) = n == 1 ? "1 $word" : "$n $(word)s"

node_type(n::Node) = n.scalar ? string(n.eltype) : string(n.eltype, n.dims)

# The program's inputs and results by type and shape, or by number when many.
function flow(p::Program)
    side(ids, word) = isempty(ids) ? "()" : length(ids) > 3 ? counted(length(ids), word) :
        join(map(id -> node_type(p.nodes[id]), ids), ", ")
    string(side(p.arguments, "input"), " → ", side(p.results, "result"))
end

Base.show(io::IO, p::Program) = print(io, "Program(", flow(p), "; ", counted(length(p.nodes), "node"), ")")

function Base.show(io::IO, ::MIME"text/plain", p::Program)
    println(io, "Program with ", counted(length(p.nodes), "node"), ": ", flow(p))
    show_nodes(io, p.nodes, p.results)
end

# Nested inputs and outputs: tuples, named tuples, structs and vectors, down to
# leaves. A program's structures record a struct or a vector as `Parts`, since
# the leaf indices they hold could not be its fields or its elements.

"A struct or a vector in a structure: its type, and its parts, a struct's fields by name or a vector's elements in order."
struct Parts{T}
    parts::Union{NamedTuple, Tuple}
end

"A constant among a program's results, which its structure holds as it is."
struct Kept
    value::Any
end

# A leaf of a structure of results that is not a result's position: a constant,
# or `nothing`.
constant_leaf(k::Kept) = k.value
constant_leaf(::Nothing) = nothing

# Whether `x` is a struct to look inside: mutable ones too, whose arrays are
# inputs as an immutable struct's are. A program never sets the caller's
# struct's fields: tracing builds one of its own around the traced fields,
# whose fields the traced code may set, and a struct among the results is
# built anew. What it writes into the arrays of one lands in them, as into any
# input's. A closure is a struct whose fields are what it captures, a variable
# assigned again held in a `Core.Box`, a mutable struct; a function without
# fields is a leaf, and so are Tempest's own structs.
function nested(@nospecialize(x))
    T = typeof(x)
    !(x isa Union{AbstractArray, Number, Type, Module, AbstractString, Symbol, AbstractDict, Tuple, NamedTuple}) &&
        isstructtype(T) && fieldcount(T) > 0 && Base.moduleroot(parentmodule(T)) !== Base.moduleroot(@__MODULE__)
end

# A vector whose elements are not numbers holds what a tuple would, a model's
# layers as a checkpoint's tree gives them, and is looked inside as a tuple
# is, its length fixed when traced. As with a struct, tracing builds a vector
# of its own, so a program never pushes into the caller's.
nested(@nospecialize(x::Vector)) = !(eltype(x) <: Number) || holds_traced(x)

# So is a host array of traced numbers or arrays, a comprehension's say,
# whatever its type and axes: it organises them for the trace, and is no
# array of the program (see `HOST_CONTAINER`). Returned, it comes back as
# Julia's run returns it, an array of numbers or arrays on the host. An array
# of more axes is opened by its last, each slice an array of one axis fewer.
nested(@nospecialize(x::AbstractArray)) =
    holds_traced(x) || !(x isa TracedArray) && !(eltype(x) <: Number) && holds_element(TracedArray, x)

fields_of(x) = NamedTuple{fieldnames(typeof(x))}(ntuple(k -> getfield(x, k), fieldcount(typeof(x))))

parts(x) = fields_of(x)
parts(x::AbstractVector) = Tuple(x)
parts(x::AbstractArray) = Tuple(collect(selectdim(x, ndims(x), k)) for k in axes(x, ndims(x)))

# The index among unwrapped struct type `B`'s parameters that is field `k`'s
# declared type, or `nothing`; and whether parameter `j` is any field's type.
field_parameter(B, k) = findfirst(p -> p === fieldtype(B, k), B.parameters)
is_field_parameter(B, j) = any(k -> field_parameter(B, k) == j, 1:fieldcount(B))

# A struct of the kind of `T` with these fields, built as `new` builds one: its
# constructors never run, since what they check of a number or an array a
# traced one cannot answer, and the caller's struct passed their checks. A type
# parameter that is a field's declared type is found anew from the field's
# value; the struct's other parameters are kept.
function construct(T, fields::NamedTuple)
    W = Base.typename(T).wrapper
    B = Base.unwrap_unionall(W)
    parameters = Any[T.parameters...]
    for (k, v) in enumerate(values(fields))
        j = field_parameter(B, k)
        j === nothing || (parameters[j] = typeof(v))
    end
    S = isempty(parameters) ? T : W{parameters...}
    for (k, v) in enumerate(values(fields))
        v isa fieldtype(S, k) || throw(ArgumentError("Tempest builds a $(nameof(T)) from new fields to trace through it, " *
            "and its field $(fieldname(S, k))::$(fieldtype(S, k)) cannot hold a $(typeof(v)); fields holding arrays or " *
            "numbers need types that are parameters of the struct"))
    end
    built(S, values(fields))
end

@generated built(::Type{S}, fields::Tuple) where {S} = Expr(:splatnew, S, :fields)

# A vector of these elements, as `map` over the vector `T` builds one: its
# element type the join of theirs, which a traced copy's elements and a
# result's arrays need, being of other types than the caller's. An empty one
# keeps `T`'s. The elements are walked by their fields, as the walkers below
# walk a tuple.
Base.@nospecializeinfer function construct(::Type{T}, @nospecialize(elements::Tuple)) where {T <: Vector}
    isempty(elements) && return T()
    E = Union{}
    for k in 1:nfields(elements)
        E = Base.promote_typejoin(E, typeof(getfield(elements, k)))
    end
    v = Vector{E}(undef, nfields(elements))
    for k in 1:nfields(elements)
        v[k] = getfield(elements, k)
    end
    v
end

# A vector or an array of more axes rebuilt from its parts, as `parts` gives
# them, as Julia's array of their values.
construct(::Type{T}, @nospecialize(elements::Tuple)) where {T <: AbstractVector} = construct(Vector{eltype(T)}, elements)
construct(::Type{T}, @nospecialize(slices::Tuple)) where {T <: AbstractArray} = stack(slices)

# The leaves of `x` in order, gathered into one vector: a model's hundreds of
# arrays walked at each call in time linear in them.
#
# The walkers take the structure unspecialized and walk tuples by their
# fields: the structure is the program's, and Base's `map` and `foreach` on
# it would compile again for every model's (see `map_elements`).
Base.@nospecializeinfer leaves(@nospecialize(x)) = leaves!(Any[], x)
Base.@nospecializeinfer function leaves!(out, @nospecialize(x::Union{Tuple, NamedTuple}))
    for k in 1:nfields(x)
        leaves!(out, getfield(x, k))
    end
    out
end
Base.@nospecializeinfer leaves!(out, @nospecialize(x::Parts)) = leaves!(out, x.parts)
Base.@nospecializeinfer leaves!(out, @nospecialize(x)) = nested(x) ? leaves!(out, parts(x)) : push!(out, x)

# `g` on each element of a tuple or named tuple, its names kept.
Base.@nospecializeinfer each(g, @nospecialize(x::Tuple)) = map_elements(g, x)
Base.@nospecializeinfer function each(g, @nospecialize(x::NamedTuple))
    out = Vector{Any}(undef, nfields(x))
    for k in eachindex(out)
        out[k] = g(getfield(x, k))
    end
    NamedTuple{fieldnames(typeof(x))}(Tuple(out))
end

# `x` with `f` applied to each leaf, structs and vectors built anew from their parts.
Base.@nospecializeinfer rebuild(f, @nospecialize(x::Union{Tuple, NamedTuple})) = each(@nospecialize(y) -> rebuild(f, y), x)
Base.@nospecializeinfer rebuild(f, @nospecialize(x::Parts)) = construct(typeof(x).parameters[1], rebuild(f, x.parts))
# A leaf is inferred for the value it is given, so a scalar function written
# through `rebuild`, as `stopgrad` is, has the result type `promote_op` finds.
rebuild(f, @nospecialize(x)) = nested(x) ? construct(typeof(x), rebuild(f, parts(x))) : f(x)

# The structure of `x`, `f` applied to each leaf: as `rebuild`, with structs and vectors as `Parts`.
Base.@nospecializeinfer structure_of(f, @nospecialize(x::Union{Tuple, NamedTuple})) = each(@nospecialize(y) -> structure_of(f, y), x)
Base.@nospecializeinfer structure_of(f, @nospecialize(x::Parts)) = Parts{typeof(x).parameters[1]}(structure_of(f, x.parts))
structure_of(f, @nospecialize(x)) = nested(x) ? Parts{typeof(x)}(structure_of(f, parts(x))) : f(x)

# As `structure_of`, with each struct a named tuple of its fields and each
# vector a vector of its elements', as Zygote's are: the structure of a
# gradient, which has no value for a struct's other fields.
Base.@nospecializeinfer tangent(f, @nospecialize(x::Union{Tuple, NamedTuple})) = each(@nospecialize(y) -> tangent(f, y), x)
Base.@nospecializeinfer tangent(f, @nospecialize(x::Parts)) = tangent_of(x, tangent(f, x.parts))
tangent(f, @nospecialize(x)) = nested(x) ? tangent_of(x, tangent(f, parts(x))) : f(x)

# A struct's tangent from its parts' is their named tuple; a vector's is a
# vector of them, in a structure the record of one. A composite array opened by
# field (NamedTuple parts on an AbstractArray) has no per-field tangent here.
tangent_of(@nospecialize(x), parts) = parts
tangent_of(@nospecialize(x::Vector), elements) = construct(Vector{Any}, elements)
tangent_of(@nospecialize(x::Parts{<:Vector}), elements::Tuple) = Parts{Vector{Any}}(elements)
tangent_of(@nospecialize(x::Parts{<:AbstractArray}), @nospecialize(parts::NamedTuple)) =
    throw(ArgumentError("differentiate does not support composite array argument $(nameof(typeof(x).parameters[1])); use `Tempest.withgradient` or `Tempest.gradient`"))

# Argument walks: as `leaves`, `structure_of` and `rebuild`, opening composite
# array arguments by field at the leaf step via `argument_fields`. Walks of
# in-trace values (`leaves`, `structure_of`, `rebuild`) never open them.
argument_fields(@nospecialize(x)) = x isa AbstractArray && latest_array_code(x) !== nothing ? fields_of(x) : nothing

Base.@nospecializeinfer input_leaves(@nospecialize(x)) = input_leaves!(Any[], x)
Base.@nospecializeinfer function input_leaves!(out, @nospecialize(x::Union{Tuple, NamedTuple}))
    for k in 1:nfields(x)
        input_leaves!(out, getfield(x, k))
    end
    out
end
Base.@nospecializeinfer input_leaves!(out, @nospecialize(x::Parts)) = input_leaves!(out, x.parts)
Base.@nospecializeinfer function input_leaves!(out, @nospecialize(x))
    if nested(x)
        input_leaves!(out, parts(x))
    else
        fs = argument_fields(x)
        fs === nothing ? push!(out, x) : input_leaves!(out, fs)
    end
end

function input_structure_of(f, @nospecialize(x))
    structure_of(x) do @nospecialize(y)
        fs = argument_fields(y)
        fs === nothing ? f(y) : Parts{typeof(y)}(input_structure_of(f, fs))
    end
end

function rebuild_inputs(f, @nospecialize(x))
    rebuild(x) do @nospecialize(y)
        fs = argument_fields(y)
        fs === nothing ? f(y) : construct(typeof(y), rebuild_inputs(f, fs))
    end
end

# Replace every composite array argument with its `array_code` applied to a
# copy built around its fields' values, innermost first.
function array_values(@nospecialize(x))
    rebuild(x) do @nospecialize(y)
        fs = argument_fields(y)
        fs === nothing && return y
        w = construct(typeof(y), array_values(fs))
        v = latest_array_code(y)(w)
        v isa AbstractArray && size(v) == size(w) && eltype(v) === eltype(w) ||
            throw(ArgumentError("array_code for $(typeof(y)) must return an array of element type $(eltype(w)) and size $(size(w)), got " *
                (v isa AbstractArray ? "$(typeof(v)) of element type $(eltype(v)) and size $(size(v))" : "$(typeof(v))")))
        v
    end
end

# Each of the program's arguments among `inputs`, given in the structure it was traced with.
Base.@nospecializeinfer function argument_leaves(p, @nospecialize(inputs))
    positions = leaves(p.input_structure)
    xs = input_leaves(inputs)
    length(positions) == length(xs) || throw(ArgumentError("the program takes $(length(positions)) leaves, got $(length(xs))"))
    out = Vector{Any}(nothing, length(p.arguments))
    for (k, x) in zip(positions, xs)
        k === nothing || (out[k] = x)
    end
    out
end

function live(nodes, results)
    keep = falses(length(nodes))
    stack = collect(results)
    while !isempty(stack)
        id = pop!(stack)
        keep[id] && continue
        keep[id] = true
        append!(stack, nodes[id].inputs)
        nodes[id].op isa Carry && push!(stack, nodes[id].op.from)
    end
    keep
end

"""
    prune(program) -> Program

The program without the nodes its results do not read. Arguments stay.
"""
function prune(p::Program)
    keep = live(p.nodes, p.results)
    foreach(a -> keep[a] = true, p.arguments)
    all(keep) && return p
    new = zeros(Int, length(p.nodes))
    nodes = Node[]
    for (id, n) in enumerate(p.nodes)
        keep[id] || continue
        push!(nodes, Node(n.op, map(i -> new[i], n.inputs), n.dims, n.eltype, n.scalar, n.bits, n.prototype))
        new[id] = length(nodes)
    end
    Program(nodes, map(i -> new[i], p.arguments), map(i -> new[i], p.results), p.input_structure, p.output_structure,
        BitSet(new[i] for i in p.backward if keep[i]), p.writes, p.gradients)
end
