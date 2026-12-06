# A law that is a choice does not replace the values it matches: it adds its
# forms beside them, and their readers read a site (`OneOf`), whose form the
# planner is given (see `Inputs`). The graph holding every form is numbered
# once, so every plan of every choice is a plan of one graph, and what the
# planner is given names its values alike whichever forms are chosen; a
# plan computes the forms chosen, and the others are read by nothing that
# runs. A law applied during covering instead renumbers the graph with each
# rewrite taken, and every proposal pending and every decision kept would be
# remapped by it.

"""
A law that gives a value forms other than the program's own, each equal to
it, any of which the planner may compute in its place (see `forms!`); a
relative fold's law is another (`IR.Law`).
"""
abstract type FormLaw end

"""
    applied(law, graph) -> law applied

`law` as it applies to `graph`, before `with_forms` asks it of any value:
what it finds of the graph as a whole, and what the values it adds share
as one graph is rebuilt, are its own. A law that needs nothing is itself.
"""
applied(law::FormLaw, graph) = law

"""
    forms!(law applied, b::Builder, graph, id) -> Vector{Read} or nothing

The forms other than the program's own that a law applied to `graph` (see
`applied`) gives value `id`, their values added to `b`, which rebuilds the
graph and holds the new id of each value before `id` (`b.ids`): each a
value of `id`'s extents and element type, read whole. Nothing where the law
gives `id` none.
"""
function forms! end

"""
    rounds_as_program(law) -> Bool

Whether every form `law` gives rounds as the program's own: then a target
of any numerics admits it (see `form_laws`); otherwise only one that permits
rewrites that change rounding.
"""
rounds_as_program(::FormLaw) = false

# A law by its name, as a site and its proposals name it.
law_name(law::FormLaw) = string(nameof(typeof(law)))

"""
    with_forms(graph, laws) -> IndexGraph

`graph` with each value a law gives other forms made a site: the value as
the program computes it, then each form's values, then a value that is one
of them (`OneOf`), which the value's readers, results among them, read. A
value takes the forms of the first law that gives it any. A law applies to
the program's values, never to the forms another gives, so that a site
holds one law's forms of one value; a state is the recurrence's, and has
none. Sites whose forms share values, as two products would read one
bucketing of their rows, are one site: chosen apart, the values they share
would be paid for in each choice and computed for one.
"""
function with_forms(graph::IndexGraph, laws)
    isempty(laws) && return graph
    # Each site value, and the program's own value of it: the values between
    # are its other forms'.
    each = [applied(law, graph) for law in laws]
    sites = Pair{Int, Int}[]
    rebuilt, _ = rebuild(graph) do b, id
        v = graph.values[id]
        own = add!(b, remap(v.definition, b.ids), v.dims, v.eltype, v.scalar)
        v.definition isa Carried && return own
        whole = identity_index(v.dims)
        for (law, on) in zip(laws, each)
            forms = forms!(on, b, graph, id)
            forms === nothing && continue
            all(o -> o.index == whole && (b.values[o.value].dims, b.values[o.value].eltype) == (v.dims, v.eltype), forms) ||
                throw(ArgumentError("a form of $(law_name(law)) is not a value of the extents $(v.dims) and type $(v.eltype) read whole"))
            site = add!(b, OneOf(0, law_name(law), [Read(own, whole); forms]), v.dims, v.eltype, v.scalar)
            push!(sites, site => own)
            return site
        end
        own
    end
    # A graph no law gives forms is the program's, numbered as it was.
    isempty(sites) && return graph
    # A rewrite's note on a value is on the program's own form of it.
    owns = Dict(sites)
    map!(((v, note),) -> get(owns, v, v) => note, rebuilt.rewrites, rebuilt.rewrites)
    numbered_sites!(rebuilt, sites)
end

# Each site value of `graph` given its number, the sites whose forms read
# what another's added being one, numbered in the order of their first.
function numbered_sites!(graph::IndexGraph, applied)
    values = graph.values
    made = zeros(Int, length(values))
    for (a, (site, own)) in enumerate(applied)
        made[(own + 1):(site - 1)] .= a
    end
    parent = collect(eachindex(applied))
    root(a) = parent[a] == a ? a : (parent[a] = root(parent[a]))
    for (a, (site, own)) in enumerate(applied), w in (own + 1):(site - 1), o in operands(values[w].definition), r in read_values(o)
        made[r] == 0 || made[r] == a || (parent[root(made[r])] = root(a))
    end
    # Numbered after the sites the graph held before, which laws applied
    # earlier gave it.
    held = maximum((v.definition.site for v in values if v.definition isa OneOf && !(v.definition.site == 0)); init = 0)
    numbers = Dict{Int, Int}()
    for (a, (site, _)) in enumerate(applied)
        v = values[site]
        d = v.definition
        values[site] = Value(OneOf(held + get!(numbers, root(a), length(numbers) + 1), d.law, d.forms), v.dims, v.eltype, v.scalar, v.bits)
    end
    shapes = Dict{Int, Tuple{String, Int}}()
    for v in values
        d = v.definition
        d isa OneOf && get!(shapes, d.site, (d.law, length(d.forms))) != (d.law, length(d.forms)) &&
            throw(ArgumentError("site $(d.site) is of values whose forms share values but whose laws or counts of forms differ"))
    end
    graph
end

"""
    resolved(graph, forms) -> IndexGraph

`graph` with each site computed in the form `forms` chooses for it by its
number, and in form 1, the program's own, where it chooses none: each
reader of a site's value, results and the states carried from it among
them, reads that form instead. The ids stay the same, so that what the
planner is given names the values of every resolution alike. The site's
value, and each value of its forms that the forms chosen leave unread, is
`Unchosen`, reading nothing: a walk over the graph resolved sees what runs
of its sites alone, as one over a graph without sites sees what the program
computes. Read by the site still, a gradient's product the result reads
transposed was stored and copied, the site counted a second reader of it,
where without forms the product is computed transposed. A reader reads the
form, not the site's value made a copy of it, which a site read in several
places would store.
"""
function resolved(graph::IndexGraph, forms)
    any(v -> v.definition isa OneOf, graph.values) || return graph
    values = copy(graph.values)
    ids = collect(eachindex(values))
    for (id, v) in enumerate(values)
        d = v.definition
        d isa OneOf || continue
        ids[id] = remap(d.forms[get(forms, d.site, 1)], ids).value
        values[id] = Value(Unchosen(), v.dims, v.eltype, v.scalar, v.bits)
    end
    rerouted(o) = any(r -> ids[r] != r, read_values(o))
    for (id, v) in enumerate(values)
        d = v.definition
        if d isa Carried && (rerouted(d.init) || rerouted(d.from))
            values[id] = Value(Carried(remap(d.init, ids), remap(d.from, ids), d.axis, d.reverse), v.dims, v.eltype, v.scalar, v.bits)
        elseif !(d isa Carried) && any(rerouted, operands(d))
            values[id] = Value(remap(d, ids), v.dims, v.eltype, v.scalar, v.bits)
        end
    end
    r = IndexGraph(values, graph.arguments, Operand[remap(o, ids) for o in graph.results], graph.result_dims, graph.result_scalar,
        graph.result_eltype, graph.rewrites, graph.backward, graph.devices, graph.result_bits)
    running = running_values(r)
    for id in eachindex(r.values)
        running[id] || r.values[id].definition isa Union{Input, ConstantArray, Unchosen} ||
            (r.values[id] = Value(Unchosen(), values[id].dims, values[id].eltype, values[id].scalar, values[id].bits))
    end
    r
end

"""
    site_forms(graph) -> Dict(site => (law, forms))

Each site of `graph` by its number: the law that gives its forms and how
many it has, the program's own among them.
"""
function site_forms(graph::IndexGraph)
    found = Dict{Int, Tuple{String, Int}}()
    for v in graph.values
        d = v.definition
        d isa OneOf && (found[d.site] = (d.law, length(d.forms)))
    end
    found
end

# What runs of `graph` with `site` computed in its `form`th form and every
# other site in form 1, without copying or rewriting `graph`.
function running_values_for(graph::IndexGraph, site::Int, form::Int)
    values = graph.values
    live = falses(length(values))
    for o in graph.results, r in read_values(o)
        live[r] = true
    end
    changed = true
    while changed
        changed = false
        for id in length(values):-1:1
            live[id] || continue
            d = values[id].definition
            if d isa OneOf
                chosen = d.forms[d.site == site ? form : 1].value
                live[chosen] || (live[chosen] = true; changed = true)
                continue
            end
            for o in operands(d), r in read_values(o)
                live[r] || (live[r] = true; changed = true)
            end
            if d isa Carried
                for r in read_values(d.from)
                    live[r] || (live[r] = true; changed = true)
                end
            end
        end
    end
    for (id, v) in enumerate(values)
        v.definition isa OneOf && (live[id] = false)
    end
    live
end

"""
    form_values(graph, site, count, default_live) -> Vector{BitVector}, BitVector, BitVector

What runs of `graph` with `site` in each of its `count` forms and every
other site in the program's own (see `running_values`), and the values that
run in some of them and in all.
"""
function form_values(graph::IndexGraph, site, count, default_live = running_values_for(graph, 0, 1))
    live = Vector{BitVector}(undef, count)
    live[1] = default_live
    for k in 2:count
        live[k] = running_values_for(graph, site, k)
    end
    live, reduce(.|, live), reduce(.&, live)
end
