# Laws that give a value forms other than the program's own (see
# `Tempest.Compiler.with_forms`), as tests define them: a value's form is
# another spelling of what computes it, traced and lowered on its own and
# spliced into the graph being built, its arguments the values given.

# The values of `graph` added to `b`, each argument of `graph` the value of
# `b` that `arguments` gives it, and what its first result reads.
function spliced!(b, graph, arguments)
    ids = zeros(Int, length(graph.values))
    for (k, v) in enumerate(graph.values)
        d = v.definition
        ids[k] = d isa C.Input ? arguments[d.argument] : C.add!(b, C.remap(d, ids), v.dims, v.eltype, v.scalar)
    end
    C.remap(first(graph.results), ids)
end

lowered(f, args...) = C.rewrite(C.lower(trace(f, args...)))

# The program's first result computed as `spelling` computes it of the same
# arguments.
struct Respelled <: C.FormLaw
    spelling::C.IndexGraph
end

function C.forms!(law::Respelled, b, graph, id)
    first(graph.results) isa C.Read && first(graph.results).value == id || return nothing
    [spliced!(b, law.spelling, [b.ids[a] for a in graph.arguments])]
end

# Each result of a program of a matrix and a vector computed as `spelling`
# computes it of the matrix and the vector doubled, every result's form
# reading one vector doubled: the doubling is a form's of every result, and
# their sites are one.
struct Doubled <: C.FormLaw
    spelling::Vector{C.IndexGraph}
    doubled::Dict{UInt, Int}
end

Doubled(spelling) = Doubled(spelling, Dict{UInt, Int}())

function C.forms!(law::Doubled, b, graph, id)
    k = findfirst(o -> o isa C.Read && o.value == id, graph.results)
    k === nothing && return nothing
    matrix, vector = (b.ids[a] for a in graph.arguments)
    dims = b.values[vector].dims
    doubled = get!(law.doubled, objectid(b)) do
        C.add!(b, C.Pointwise(*, (C.Literal(2.0), C.Read(vector, C.identity_index(dims)))), dims, Float64)
    end
    [spliced!(b, law.spelling[k], [matrix, doubled])]
end
