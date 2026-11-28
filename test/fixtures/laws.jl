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
end

# Applied to one graph, the doubled vector its forms share once made.
struct DoubledOn
    spelling::Vector{C.IndexGraph}
    doubled::Base.RefValue{Int}
end

C.applied(law::Doubled, graph) = DoubledOn(law.spelling, Ref(0))

function C.forms!(law::DoubledOn, b, graph, id)
    k = findfirst(o -> o isa C.Read && o.value == id, graph.results)
    k === nothing && return nothing
    matrix, vector = (b.ids[a] for a in graph.arguments)
    dims = b.values[vector].dims
    law.doubled[] == 0 && (law.doubled[] = C.add!(b, C.Pointwise(*, (C.Literal(2.0), C.Read(vector, C.identity_index(dims)))), dims, Float64))
    [spliced!(b, law.spelling[k], [matrix, law.doubled[]])]
end

# Each value of `values`, by its id in the program's graph, computed by its
# own definition again and passed through `identity`: a second form equal to
# the program's own whatever it computes, a fold, a scan or a map of any
# element type, in two values where the program's own has one.
struct Twin <: C.FormLaw
    values::Set{Int}
end

function C.forms!(law::Twin, b, graph, id)
    id in law.values || return nothing
    v = graph.values[id]
    again = C.add!(b, C.remap(v.definition, b.ids), v.dims, v.eltype, v.scalar)
    whole = C.identity_index(v.dims)
    [C.Read(C.add!(b, C.Pointwise(identity, (C.Read(again, whole),)), v.dims, v.eltype, v.scalar), whole)]
end

# The values a twin may be given: those the program computes.
twinnable(graph) = [id for (id, v) in enumerate(graph.values) if v.definition isa Union{C.Pointwise, C.Reduction, C.Scan, C.Keyed}]

# Each value of `graph`, by its id, as `formed`, the graph with forms made of
# it, numbers the program's own form of it: the values of a site's forms sit
# between the program's own and the site (see `with_forms`), and the sites
# `graph` held are numbered before those made of it.
function own_ids(formed, graph)
    of_forms = falses(length(formed.values))
    # The sites `graph` held already are the program's values too.
    held = maximum((v.definition.site for v in graph.values if v.definition isa C.OneOf); init = 0)
    for (site, v) in enumerate(formed.values)
        v.definition isa C.OneOf && v.definition.site > held || continue
        of_forms[(first(v.definition.forms).value + 1):site] .= true
    end
    own = findall(!, of_forms)
    length(own) == length(graph.values) || error("the graph with forms holds $(length(own)) values of the program's, not $(length(graph.values))")
    own
end
