# A direct evaluation of the index level: every value materialized in its own
# shape, every read through its formula. It checks the lowering against the
# program interpreter.

# The value an indirect term reads, at the zero-based index it holds.
gather_from(arrays) = (v, i) -> arrays[v][(i .+ 1)...]

function read_operand(o::Read, x, arrays, graph)
    stored = arrays[o.value]
    graph.values[o.value].scalar && return stored
    stored[map(e -> evaluate_index(e, x, gather_from(arrays)) + 1, o.index)...]
end

read_operand(o::Literal, x, arrays, graph) = o.value
read_operand(o::IndexOperand{T}, x, arrays, graph) where {T} = T(evaluate_index(o.expr, x, gather_from(arrays)))

function materialize(o::Operand, dims, arrays, graph; scalar = false)
    scalar && return read_operand(o, (), arrays, graph)
    sample = read_operand(o, ntuple(_ -> 0, length(dims)), arrays, graph)
    out = Array{typeof(sample)}(undef, dims)
    for I in CartesianIndices(dims)
        out[I] = read_operand(o, Tuple(I) .- 1, arrays, graph)
    end
    out
end

# An array in the shape of value `v`, whose domain has no axes of extent one.
shaped(x, v::Value) = v.scalar ? x : (is_packed(v) ? reshape(collect(x), v.dims) : reshape(x, v.dims))

evaluate_value(d::Input, v, arrays, graph, arguments) = shaped(arguments[d.argument], v)
evaluate_value(d::ConstantArray, v, arrays, graph, arguments) =
    is_packed(v) && eltype(d.data) === UInt8 ? unpack_host(v.eltype, v.bits, d.data, v.dims) : d.data
evaluate_value(d::OneOf, v, arrays, graph, arguments) = arrays[first(d.forms).value]
evaluate_value(d::Unchosen, v, arrays, graph, arguments) = nothing
evaluate_value(d::Crossed, v, arrays, graph, arguments) = copy(materialize(d.operand, v.dims, arrays, graph; scalar = v.scalar))

# A definition holds its function and fold untyped (see `Pointwise`): each is
# passed on as an argument, so that the loop over the value's elements is
# compiled for it.
evaluate_value(d::Pointwise, v, arrays, graph, arguments) = evaluate_pointwise(d.f, d, v, arrays, graph)

function evaluate_pointwise(f::F, d, v, arrays, graph) where {F}
    apply(x) = convert(v.eltype, f(map(o -> read_operand(o, x, arrays, graph), d.operands)...))
    v.scalar && return apply(())
    out = Array{v.eltype}(undef, v.dims)
    for I in CartesianIndices(v.dims)
        out[I] = apply(Tuple(I) .- 1)
    end
    out
end

function evaluate_value(d::Reduction, v, arrays, graph, arguments)
    y = fold_array(d.fold, materialize(d.operand, d.iteration, arrays, graph), d.reduced)
    v.scalar ? only(y) : shaped(y, v)
end

evaluate_value(d::Definition, v, arrays, graph, arguments; first) = evaluate_value(d, v, arrays, graph, arguments)

# The state at each step: where it starts, at the first step and in a
# recurrence's first pass, before what it is carried from is computed; else
# that, one step back, or on for a state carried in reverse.
function evaluate_value(d::Carried, v, arrays, graph, arguments; first = false)
    out = Array{v.eltype}(undef, v.dims)
    start, back = d.reverse ? (v.dims[d.axis] - 1, 1) : (0, -1)
    for I in CartesianIndices(v.dims)
        x = Tuple(I) .- 1
        if first || x[d.axis] == start
            out[I] = read_operand(d.init, x, arrays, graph)
        else
            out[I] = read_operand(d.from, Base.setindex(x, x[d.axis] + back, d.axis), arrays, graph)
        end
    end
    out
end

function evaluate_value(d::Scan, v, arrays, graph, arguments)
    y = scan_array(d.fold, materialize(d.operand, v.dims, arrays, graph), d.axes, d.reverse, d.exclusive)
    v.scalar ? only(y) : y
end

# The elements in the iteration's order, each combined into the position its
# key names, from the contents the fold starts from.
evaluate_value(d::Keyed, v, arrays, graph, arguments) = evaluate_keyed(d.fold, d, v, arrays, graph)

function evaluate_keyed(fold::F, d, v, arrays, graph) where {F}
    x = materialize(d.operand, d.iteration, arrays, graph)
    g = d.guard === nothing ? nothing : materialize(d.guard, d.iteration, arrays, graph)
    gather = gather_from(arrays)
    states = d.into === nothing ? fill(fold_init(fold, v.eltype), v.dims) :
        map(e -> fold_lift(fold, convert(v.eltype, e)), materialize(d.into, v.dims, arrays, graph))
    for I in CartesianIndices(d.iteration)
        g !== nothing && !g[I] && continue
        at = map(e -> evaluate_index(e, Tuple(I) .- 1, gather) + 1, d.key)
        states[at...] = fold_combine(fold, states[at...], fold_lift(fold, convert(v.eltype, x[I])))
    end
    y = map(s -> fold_observe(fold, s), states)
    v.scalar ? only(y) : y
end

"""
    interpret(graph::IndexGraph, inputs...) -> flat results

Evaluate an index graph on the CPU, value by value.
"""
function interpret(graph::IndexGraph, inputs...)
    arguments = filter(is_input, leaves(inputs))
    arrays = Vector{Any}(undef, length(graph.values))
    regions = recurrence_regions(graph)
    id = 1
    while id <= length(graph.values)
        k = findfirst(r -> first(r) == id, regions)
        if k === nothing
            arrays[id] = evaluate_value(graph.values[id].definition, graph.values[id], arrays, graph, arguments)
            id += 1
            continue
        end
        # A recurrence's values, each over all its steps, once per step: each
        # pass makes one more step right, from its states one step back.
        region = regions[k]
        steps = maximum(v -> v.definition isa Carried ? v.dims[v.definition.axis] : 1, graph.values[region])
        for pass in 1:steps, v in region
            arrays[v] = evaluate_value(graph.values[v].definition, graph.values[v], arrays, graph, arguments; first = pass == 1)
        end
        id = last(region) + 1
    end
    map(eachindex(graph.results)) do k
        materialize(graph.results[k], graph.result_dims[k], arrays, graph; scalar = graph.result_scalar[k])
    end
end
