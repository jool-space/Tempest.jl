# What implementations see of a group: a `GroupView`, made from the plan when
# the cover asks for claims, estimates and builds.

"""
    group_view(plan, group) -> GroupView

The view of `group` implementations claim: its members and their terms, every
value it computes or reads, where it keeps its members, the bytes it moves,
and its reference kernels.
"""
function group_view(p::Plan, g::Group)
    graph = p.graph
    ms = members(g)
    roots = Term[g.terms[m] for m in ms if haskey(g.terms, m)]
    for (_, gt) in g.guards
        push!(roots, gt)
    end
    direct = direct_reads(graph, g)
    reads = copy(direct)
    seen = Set{Int}(ms)
    union!(seen, direct)
    for t in subterms(roots; nested = true)
        t isa Union{Load, Stat, Recomputed} && push!(seen, t.value)
    end
    # Fetch each value's mask and observed formulas once, reusing them both for
    # `ValueView` and for the inputs the masks read (`group_reads`).
    values = Dict{Int, ValueView}()
    sizehint!(values, length(seen))
    extra = Int[]
    mreads = Int[]
    in_group = Set{Int}(ms)
    for v in seen
        mask = masked(graph, v)
        obs = observed(graph, v)
        values[v] = value_view(p, v, mask, obs, get(g.guards, v, nothing))
        if mask !== nothing || obs !== nothing
            empty!(mreads)
            mask_reads_from!(mreads, graph, mask, obs)
            append!(extra, mreads)
            if v in direct || v in in_group
                union!(reads, mreads)
            end
        end
    end
    for u in extra
        haskey(values, u) || (values[u] = value_view(p, u))
    end
    setdiff!(reads, ms)
    places = Dict{Int, Union{Nothing, Tuple{Vararg{Affine}}}}(m => placement(graph, g, m) for m in ms)
    reference(target, buffers) = build_floor(target, p, g, buffers)
    GroupView(kind_name(g.kind), g.domain, copy(g.reductions), copy(g.outputs), g.terms, g.phase,
        primary_axes(graph, g), values, places, group_bytes(p, g, reads), reference)
end

"""
    group_views(plan) -> Vector{GroupView}
    group_views(prepared) -> Vector{GroupView}

The views of a plan's groups, or of the groups of the plan a prepared program
runs, in the plan's order: what a proposal reads of the plan it is given, and
what a package's precompile workload claims.
"""
group_views(p::Plan, groups = eachindex(p.groups)) = [group_view(p, p.groups[k]) for k in groups]
group_views(ex::Executable) = group_views(ex.plan)

function value_view(p::Plan, v, mask = masked(p.graph, v), obs = observed(p.graph, v), guard = nothing)
    val = p.graph.values[v]
    d = val.definition
    fold, reduced = d isa Union{Reduction, Keyed} ? (d.fold, folded_axes(d)) : d isa Scan ? (d.fold, ()) : (nothing, ())
    scan = d isa Scan ? (; d.reverse, d.exclusive) : nothing
    into = d isa Keyed && d.into !== nothing ? stored_term(d.into) : nothing
    carried = d isa Carried ? (; d.axis, from = stored_term(d.from), d.reverse) : nothing
    ValueView(val.eltype, val.dims, val.scalar, p.stored[v], fold, reduced, d isa Keyed, into, guard, scan, mask, obs, carried)
end
