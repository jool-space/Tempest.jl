# The decision procedure: which values are stored, which are recomputed inside
# their readers, and how the work groups into kernels.
# What is stored is decided first (storing.jl); then kernels form, one grown
# from each seed in turn: a group (groups.jl) takes a value where its term
# (terms.jl) stays inside the group's domain and no kernel would come to
# depend on itself (context.jl). Recurrences are in recurrences.jl, and
# planning again near a plan in replan.jl.

"""
What the planner is given: the sets of values fixed as groups, in order, the
folds recomputed where they are read, the maps stored apart, the sums
riding their recurrence's steps, in order, and the form computed at each
site, by its number (see `plan`). Inputs compose by `merge`, the sets and
sums of each after those before and the forms of each over those before:
what each of the cover's proposals changes (see `change`).
"""
struct Inputs
    fixed::Vector{Vector{Int}}
    recompute::Set{Int}
    store::Set{Int}
    ride::Vector{Int}
    forms::Dict{Int, Int}
end

Inputs(; fixed = Vector{Int}[], recompute = (), store = (), ride = (), forms = ()) =
    Inputs(collect(Vector{Int}, fixed), Set{Int}(recompute), Set{Int}(store), collect(Int, ride), Dict{Int, Int}(forms))

Base.merge(a::Inputs, b::Inputs) =
    Inputs([a.fixed; b.fixed], a.recompute ∪ b.recompute, a.store ∪ b.store, [a.ride; b.ride], merge(a.forms, b.forms))

"""
    plan(graph::IndexGraph; fixed = [], recompute = (), store = (), ride = (), forms = ()) -> Plan

Decide what is stored and form the kernels. Each set of values in `fixed`, a
candidate an implementation proposed, forms a group of its own, its folds
stored; the planner groups the rest around them. Each value in `recompute` is
recomputed where it is read instead of stored, and each map in `store` is
stored rather than recomputed where it is read. Each sum in `ride` rides the
steps of the recurrence whose cycle it reads (see `riding`): a fold of its
group, the values between computed at each step and not stored. Each site
`s => k` in `forms` is computed in its `k`th form, and every other in the
program's own (see `resolved`).
"""
function plan(graph::IndexGraph; fixed = Vector{Int}[], recompute = (), store = (), ride = (), forms = ())
    tally!(:plans)
    i = Inputs(; fixed, recompute, store, ride, forms)
    resolved_graph = with_stored_results(resolved(graph, i.forms))
    up = ancestors(resolved_graph)
    s = storing(Resolution(graph, i.forms, resolved_graph, up); i.recompute, i.store, i.ride)
    first(passes(Grounds(graph, s, up), s, i, Plain))
end

"""
What forming every plan of one resolution of a graph shares (see
`Resolution`), whatever else the planner is given: the resolution, the graph
as given and with its results stored, what runs, the results, each value's
ancestors, the values that read each, and through a gather too
(`followers`, those that run only), how many crossings each comes after
(`awaits`: what it waits for of other devices), the recurrences, and the
seeds of the kernels other than the fixed sets', in the order they form
(see `Seed`).
"""
struct Grounds
    resolution::Resolution
    source::IndexGraph
    graph::IndexGraph
    live::BitVector
    results::Set{Int}
    up::Vector{BitVector}
    users::Vector{Vector{Int}}
    followers::Vector{Vector{Int}}
    awaits::Vector{Int}
    recurrences::Vector{Cycle}
    seeds::Vector{Seed}
end

# The grounds of `source`, from what `storing` decided of it; `up`, the
# ancestors of the graph it resolved, where they are known already.
function Grounds(source::IndexGraph, s, up = ancestors(s.graph))
    graph, live = s.graph, s.live
    values = graph.values
    n = length(values)
    # Who reads each value, directly or through a gather: a group grows toward
    # them, so it never scans the values that cannot reach it.
    followers = [Int[] for _ in values]
    for id in 1:n, o in operands(values[id].definition), r in read_values(o)
        live[id] && push!(followers[r], id)
    end
    foreach(unique!, followers)
    recurring = s.resolution.recurring
    # Scans first, so that a fold along a scan's axes rides its sweep, wherever
    # it is in the graph; folds by key last, so that they join a group over
    # their iteration where one forms. Then the maps, constants and inputs
    # aside, which no kernel computes.
    folds = [filter(id -> values[id].definition isa Scan, 1:n); filter(id -> values[id].definition isa Reduction, 1:n);
        filter(id -> values[id].definition isa Keyed, 1:n)]
    maps = filter(id -> !(values[id].definition isa Union{Input, ConstantArray, Crossed}), 1:n)
    crossings = filter(id -> values[id].definition isa Crossed, 1:n)
    seeds = Seed[[RecurrenceSeed(k) for k in eachindex(recurring)]; [CrossingSeed(id) for id in crossings]; [FoldSeed(id) for id in folds];
        [MapSeed(id) for id in maps]]
    crossed = BitVector(v.definition isa Crossed for v in values)
    awaits = any(crossed) ? [count(up[id] .& crossed) for id in 1:n] : zeros(Int, n)
    Grounds(s.resolution, source, graph, live, s.results, up, s.resolution.users, followers, awaits, recurring, seeds)
end

"""
    Grounds(before::Grounds, s) -> Grounds

The grounds of what `storing` decided of `before`'s source in other forms
(`s`), from `before`'s: the ancestors and the masks (see `masked`) of each
value no value it reads, directly or through others, is defined otherwise
in `s` are `before`'s, and the rest are found again (see `defined_below`). A
change of forms changes the definitions of the readers of the sites it
changes and of the forms' values, and what is found by walking up from what
reads them alone: found whole, each form tried was a pass over every pair of
values, and the masks of every value its kernels read, four fifths of a
form's trial near the plan before. The two graphs number their values alike.
"""
function Grounds(before::Grounds, s)
    again = defined_below(s.graph, BitVector(a !== b for (a, b) in zip(before.graph.values, s.graph.values)))
    masks_inherited!(s.graph, before.graph, again)
    Grounds(before.source, s, ancestors_below(s.graph, before.up, again))
end

"""
    redefined(before::Grounds, grounds::Grounds) -> BitVector

The values that forming reads otherwise in `grounds` than in `before`,
grounds of one source in two resolutions of its sites: those defined
otherwise, those that run in one and not the other, and those read by other
values (`users`, `followers`). Nothing where the two are one.
"""
function redefined(before::Grounds, grounds::Grounds)
    n = length(grounds.graph.values)
    before === grounds && return falses(n)
    BitVector(before.graph.values[v] !== grounds.graph.values[v] || before.live[v] != grounds.live[v] ||
        before.users[v] != grounds.users[v] || before.followers[v] != grounds.followers[v] for v in 1:n)
end

"""
    passes(grounds, s, i::Inputs, context, before = nothing) -> (plan, first, second)

The plan of `i`, given what `storing` decided of it (`s`), its kernels formed
through a context of type `context` (see `Forming`), near the formations of
`before` where given (see `replay`); and the formation of each grouping
pass, nothing where the context does not record, the first where there was
no second.
"""
function passes(grounds::Grounds, s, i::Inputs, context, before = nothing; reject = nothing)
    stored = copy(s.stored)
    grouped = formation(grounds, context(Kernels(copy(stored), grounds.up)), i.fixed, s.riders, replay(before, grounds, 1, stored, i.fixed, s.riders); reject)
    p = trim_outputs!(grounds, grouped.kernels)
    n = length(grounds.graph.values)
    fixed_in = falses(n)
    for set in i.fixed, v in set
        fixed_in[v] = true
    end
    recomputed_by_reader = Int[]
    for id in 1:n
        p.stored[id] && !fixed_in[id] && recomputable(p, grounds.users, id, grounds.live, grounds.results, s.materialized) && push!(recomputed_by_reader, id)
    end
    regrouped = grouped
    if isempty(recomputed_by_reader)
        p = order_plan(grounds, grouped.kernels)
    else
        stored[recomputed_by_reader] .= false
        regrouped = formation(grounds, context(Kernels(stored, grounds.up)), i.fixed, s.riders, replay(before, grounds, 2, stored, i.fixed, s.riders); reject)
        trim_outputs!(grounds, regrouped.kernels)
        p = order_plan(grounds, regrouped.kernels)
    end
    # Within a preparation that verifies, every plan the cover tries.
    VERIFYING[] && verify(p)
    p, grouped.formation, regrouped.formation
end

"""
How one grouping pass formed its kernels, kept where its context records: what
was stored as it began, the sets fixed and the values riding each recurrence's
steps, by the recurrence's state; and each kernel as formed (see `Formed`),
in order, whether taken as it was from a formation before (`taken`), and its
place by its seed (`at`).
"""
struct Formation
    stored::Vector{Bool}
    fixed::Vector{Vector{Int}}
    riders::Dict{Int, Vector{Pair{Int, Meeting}}}
    formed::Vector{Formed}
    taken::Vector{Bool}
    at::Dict{Seed, Int}
end

Formation(cx::Plain, fixed, riders) = nothing
Formation(cx::Recording, fixed, riders) = Formation(copy(cx.kernels.stored), fixed, riders, Formed[], Bool[], Dict{Seed, Int}())

kept!(::Nothing, f, taken) = nothing
function kept!(record::Formation, f::Formed, taken)
    push!(record.formed, f)
    push!(record.taken, taken)
    record.at[f.seed] = length(record.formed)
    nothing
end

# Forming with no formation before: none taken, nothing to note of what
# changed (see `Replay`).
replay(::Nothing, grounds, pass, stored, fixed, riders) = nothing
taken(::Nothing, seed, cx) = nothing
grew!(::Nothing, f) = nothing
passed!(::Nothing, seed) = nothing

"""
    formation(grounds, cx, fixed, riders, near = nothing) -> (; kernels, formation)

The kernels of one grouping pass, formed through context `cx` from each seed
in turn (see `Seed`): a kernel of each set in `fixed`, of each recurrence,
with the values in `riders` riding its steps, then one grown from each fold and
each map no kernel holds yet. Where `near` replays the formation of a plan
before (see `Replay`), a kernel it formed from the same seed is taken as it
was where nothing its forming read differs; the rest form here. With them,
how they formed, where `cx` records.
"""
function formation(grounds::Grounds, cx::Forming, fixed, riders, near = nothing; reject = nothing)
    tally!(:groupings)
    record = Formation(cx, fixed, riders)
    for seed in Seed[[FixedSeed(k) for k in eachindex(fixed)]; grounds.seeds]
        if !starts(grounds, cx, seed)
            passed!(near, seed)
            continue
        end
        f = taken(near, seed, cx)
        if f === nothing
            tally!(:formed)
            if cx isa Plain
                g = grown(grounds, cx, seed, fixed, riders)
                reads = near === nothing ? nothing : grew!(near, seed, g, grounds.graph)
                formed!(cx, g, reads)
                reject !== nothing && reject(g, cx) && throw(NotAGroup(Int[]))
            else
                g, f = noted(() -> grown(grounds, cx, seed, fixed, riders), cx, grounds.graph, seed)
                formed!(cx, g, f === nothing ? nothing : f.reads)
                f === nothing || grew!(near, f)
                kept!(record, f, false)
            end
        else
            tally!(:reused)
            formed!(cx, Group(f.group.kind, f.group.domain, f.group.reductions, copy(f.group.outputs), f.group.terms, f.group.phase, f.group.guards), f.reads)
            kept!(record, f, true)
        end
    end
    (; kernels = cx.kernels, formation = record)
end

# Whether a kernel forms from `seed`: from a fixed set always; from a
# recurrence that runs; from a stored fold or map that runs and no kernel
# holds yet.
starts(grounds::Grounds, cx::Forming, seed::FixedSeed) = true
starts(grounds::Grounds, cx::Forming, seed::RecurrenceSeed) = grounds.live[first(grounds.recurrences[seed.at].states)]
starts(grounds::Grounds, cx::Forming, seed::Union{CrossingSeed, FoldSeed, MapSeed}) = grounds.live[seed.at] && !owned(cx, seed.at) && isstored(cx, seed.at)

# The kernel formed from `seed` (see `formation`).
grown(grounds::Grounds, cx::Forming, seed::FixedSeed, fixed, riders) = fixed_group(grounds.graph, grounds.awaits, cx, fixed[seed.at])
grown(grounds::Grounds, cx::Forming, seed::FoldSeed, fixed, riders) = grown_fold(grounds, cx, seed.at)
grown(grounds::Grounds, cx::Forming, seed::MapSeed, fixed, riders) = grown_map(grounds, cx, seed.at)

# A crossing's kernel copies it and takes nothing else.
function grown(grounds::Grounds, cx::Forming, seed::CrossingSeed, fixed, riders)
    g = Group(CrossingKind(), grounds.graph.values[seed.at].dims)
    try_add!(grounds.graph, cx, g, seed.at; fold = false)
    g
end

function grown(grounds::Grounds, cx::Forming, seed::RecurrenceSeed, fixed, riders)
    recurrence = grounds.recurrences[seed.at]
    g = recurrence_group(grounds.graph, cx, recurrence, get(riders, first(recurrence.states), Pair{Int, Meeting}[]))
    # What a recurrence computes at each step is its group's alone: a set
    # fixed apart holding any of it would be a second kernel writing it.
    held = filter(m -> owned(cx, m), members(g))
    isempty(held) || throw(NotAGroup(held))
    g
end

function depends_on_group(up::Vector{BitVector}, g::Group, w::Int)
    uw = up[w]
    @inbounds for m in g.reductions
        uw[m] && return true
    end
    @inbounds for m in g.outputs
        uw[m] && return true
    end
    false
end

# The kernel grown from fold or scan `id`.
function grown_fold(grounds::Grounds, cx::Forming, id)
    graph, followers = grounds.graph, grounds.followers
    values = graph.values
    d = values[id].definition
    g = d isa Scan ? Group(ScanKind(), values[id].dims) : Group(ReductionKind(), d.iteration)
    after = d isa Scan ? 0 : id
    try_add!(graph, cx, g, id; fold = true)
    # A group reaches what reads its members, and what reads what they
    # read. Of the latter, a value that depends on a member is passed
    # over: the last value stored on a path to it from the group would be
    # among its loads and depend on the group, so it joins only where
    # every such path runs through what the group computes, and then it
    # is reached from a member. The weights every step of a long program
    # reads would otherwise bring every later step to every group.
    up = grounds.up
    frontier = reach!(Int[], followers, cx, members(g), after)
    reach!(frontier, followers, cx, [r for m in members(g) for t in (haskey(g.guards, m) ? (g.terms[m], g.guards[m]) : (g.terms[m],)) for r in term_loads(cx, t)], after;
        skip = let up = up, grp = g; w -> depends_on_group(up, grp, w); end)
    # A pass visits the frontier in order; what a new member reaches above
    # the cursor is visited in this pass, the rest in the next.
    changed = true
    while changed
        changed = false
        k = 1
        while k <= length(frontier)
            other = frontier[k]
            k += 1
            grounds.live[other] && !owned(cx, other) && !(other in g.reductions) && !(other in g.outputs) || continue
            taken = joined(grounds, cx, g, other, id)
            taken === nothing && continue
            g = taken
            changed = true
            reach!(frontier, followers, cx, [other], after)
            reach!(frontier, followers, cx, [r for t in (haskey(g.guards, other) ? (g.terms[other], g.guards[other]) : (g.terms[other],)) for r in term_loads(cx, t)], after;
                skip = let up = up, grp = g; w -> depends_on_group(up, grp, w); end)
            k = searchsortedfirst(frontier, other) + 1
        end
    end
    g
end

# The kernel grown from stored map `id`, joined by the later ones over its
# domain that read it. One pass, where a fold's kernel grows by passes until
# one changes nothing (see `grown_fold`): what a map brings into reach reads
# it and so comes after it, above the cursor, and a map that could not join
# is not tried again. The two are kept apart for that: as one loop, either a
# group of maps would try again every map that had failed, work the scaling
# trials count, or the loop would ask each kind how to walk as well as what
# to take.
function grown_map(grounds::Grounds, cx::Forming, id)
    graph = grounds.graph
    values = graph.values
    values[id].definition isa Pointwise || error("value %$id has no kernel")
    g = Group(PointwiseKind(), values[id].dims)
    try_add!(graph, cx, g, id; fold = false)
    frontier = reach!(Int[], grounds.followers, cx, [id], id)
    k = 1
    while k <= length(frontier)
        other = frontier[k]
        k += 1
        grounds.live[other] && !owned(cx, other) || continue
        joined(grounds, cx, g, other, id) === nothing && continue
        reach!(frontier, grounds.followers, cx, [other], id)
    end
    g
end

# Insert into the sorted `frontier` the stored values after `seed` that read
# any of `from`, directly or through values a term computes in place: the
# only values whose terms can reach a group grown from `from`. Those `skip`
# names are passed over, and what reads them: what depends on a value that
# depends on the group's members does too.
function reach!(frontier, followers, cx::Forming, from, seed; skip = w -> false)
    pending, seen = collect(from), Set{Int}()
    while !isempty(pending)
        for w in followers[pop!(pending)]
            w in seen && continue
            push!(seen, w)
            skip(w) && continue
            if !isstored(cx, w)
                push!(pending, w)
            elseif w > seed
                k = searchsortedfirst(frontier, w)
                get(frontier, k, 0) == w || insert!(frontier, k, w)
            end
        end
    end
    frontier
end

# Try to add a fold or an output to a group. Its term must stay inside the
# group's domain, nothing it loads may depend on the group, nothing the group
# loads may depend on it, and no member may already load it. With
# `recomputing`, a fold joins a group whose folds would then cover different
# positions only where it shares what they recompute (see `mixes`).
function try_add!(graph, cx::Forming, g::Group, v; fold, recomputing = true)
    tally!(:tries)
    val = graph.values[v]
    # An output covers the domain, or the positions of the primary folds.
    index = fold ? identity_index(g.domain) : placement(graph, g, v)
    index === nothing && return false
    for m in g.reductions
        (v in term_loads(cx, g.terms[m]) ||
            (haskey(g.guards, m) && v in term_loads(cx, g.guards[m])) ||
            (keyed(graph, m) && v in keyed_reads(graph, m))) && return false
    end
    for m in g.outputs
        v in term_loads(cx, g.terms[m]) && return false
    end
    if keyed(graph, v)
        for kr in keyed_reads(graph, v)
            (kr in g.reductions || kr in g.outputs) && return false
        end
    end
    candidate = fold ? g : Group(g.kind, g.domain, g.reductions, push!(copy(g.outputs), v), g.terms, g.phase, g.guards)
    # What the term would load, from the graph before the term is built: most
    # candidates fail here, and a term inlines every value recomputed in it.
    loads = Set{Int}()
    if fold
        operand_reads!(loads, Set{Int}(), graph, cx, candidate, val.definition.operand)
        keyed(graph, v) && val.definition.guard !== nothing &&
            operand_reads!(loads, Set{Int}(), graph, cx, candidate, val.definition.guard)
    else
        value_reads!(loads, Set{Int}(), graph, cx, candidate, v)
    end
    reads = keyed(graph, v) ? append!(collect(loads), keyed_reads(graph, v)) : collect(loads)
    group = members(g)
    depends(graph, cx, reads, group) && return false
    gt = nothing
    t = try
        if fold
            keyed(graph, v) && val.definition.guard !== nothing &&
                (gt = operand_term(graph, cx, candidate, val.definition.guard, index, Domain(g.domain)))
            operand_term(graph, cx, candidate, val.definition.operand, index, Domain(g.domain))
        else
            value_term(graph, cx, candidate, v, index)
        end
    catch e
        e isa OutsideGroup || rethrow()
        return false
    end
    shared = Set{Int}()
    for m in g.reductions
        union!(shared, term_loads(cx, g.terms[m]))
        haskey(g.guards, m) && union!(shared, term_loads(cx, g.guards[m]))
    end
    for m in g.outputs
        union!(shared, term_loads(cx, g.terms[m]))
    end
    connected = !isempty(stats(t)) || (gt !== nothing && !isempty(stats(gt))) || any(in(shared), reads)
    isempty(g.reductions) || connected || return false
    fold && !mixes(graph, g, v, t; recomputing) && return false
    group_set = Set(group)
    group_reads = filter(!in(group_set), shared)
    for m in g.reductions
        keyed(graph, m) || continue
        for kr in keyed_reads(graph, m)
            kr in group_set || push!(group_reads, kr)
        end
    end
    depends(graph, cx, group_reads, (v,)) && return false
    push!(fold ? g.reductions : g.outputs, v)
    g.terms[v] = t
    gt === nothing || (g.guards[v] = gt)
    g.phase[v] = max(maximum(s -> g.phase[s], stats(t); init = 0),
        gt === nothing ? 0 : maximum(s -> g.phase[s], stats(gt); init = 0)) + (fold ? 1 : 0)
    true
end

# Group `g`, grown from `seed`, with `other` taken as its kind takes it (see
# `taking`), where the two come after the same crossings: a kernel waits
# for every value it reads of another device, so one holding a value that
# waits for a crossing and one that does not would keep back whatever on
# its device reads the second, and two devices that compute apart, joined
# where a number of one's is added to the other's, would run one after the
# other.
joined(grounds::Grounds, cx::Forming, g::Group, other, seed) =
    alike(grounds.awaits, (other, seed)) ? taking(g.kind, grounds, cx, g, other, seed) : nothing

"Whether `values` come after the same crossings (`awaits`), as the values of one kernel do (see `joined`)."
alike(awaits, values) = allequal(awaits[v] for v in values)

"""
    taking(kind, grounds, cx, g, other, seed) -> group or nothing

Group `g`, of `kind` and grown from the value `seed`, with value `other`
taken among its members: `g` itself, or a group over a wider domain in its
place; nothing where `other` may not join. What a kind's group may take is
the kind's rule; whether a value it may take fits is `try_add!`'s, the same
for every kind.
"""
function taking end

# A reduction's group takes a fold over its domain, or over positions a wider
# domain holds with its own, which the group is then over (see
# `joint_domain`); and a map after its seed.
function taking(::ReductionKind, grounds::Grounds, cx::Forming, g::Group, other, seed)
    graph = grounds.graph
    d = graph.values[other].definition
    d isa Pointwise && return other > seed && adds_to(graph.values, g, other) && try_add!(graph, cx, g, other; fold = false) ? g : nothing
    d isa Union{Reduction, Keyed} || return nothing
    domain = joint_domain(graph, g, other)
    domain === nothing && return nothing
    wider = domain == g.domain ? g : with_domain(g, domain)
    try_add!(graph, cx, wider, other; fold = true) ? wider : nothing
end

# A scan's group takes a scan of its sweep or a fold riding it (see
# `sweeps_with`), and a map after its seed that waits for no other sweep.
function taking(::ScanKind, grounds::Grounds, cx::Forming, g::Group, other, seed)
    graph = grounds.graph
    d = graph.values[other].definition
    d isa Pointwise && return other > seed && !awaits_sweep(grounds, cx, g, other) && adds_to(graph.values, g, other) &&
        try_add!(graph, cx, g, other; fold = false) ? g : nothing
    d isa Union{Reduction, Scan} && sweeps_with(graph, g, other) && try_add!(graph, cx, g, other; fold = true) ? g : nothing
end

# A group of maps takes a map over its domain that reads one of its members.
function taking(::PointwiseKind, grounds::Grounds, cx::Forming, g::Group, other, seed)
    graph = grounds.graph
    graph.values[other].definition isa Pointwise && graph.values[other].dims == g.domain || return nothing
    any(m -> grounds.up[other][m], members(g)) && adds_to(graph.values, g, other) && try_add!(graph, cx, g, other; fold = false) ? g : nothing
end

"""
Whether fold or scan `v` joins the sweep of scan group `g`, over its domain:
a scan along its axes in its direction, or a fold along them.
"""
function sweeps_with(graph, g::Group, v)
    d = graph.values[v].definition
    e = graph.values[first(g.reductions)].definition
    d isa Reduction && return d.iteration == g.domain && d.reduced == e.axes
    graph.values[v].dims == g.domain && d.axes == e.axes && d.reverse == e.reverse
end

"""
The domain of reduction group `g` with fold `v` among its folds: the group's
where `v` iterates over it; for a fold over other extents along axes it
keeps, alike along those it sums, the box that holds both, over which each
fold of the group is computed at its own positions (see `restricted` and
`mixes`); nothing otherwise. MLA's backward sums dV over the values' 64
features, and dK and dQ over the 96 of the queries and keys, each
recomputing the scores: one kernel recomputes them once.
"""
function joint_domain(graph, g::Group, v)
    d = graph.values[v].definition
    d.iteration == g.domain && return g.domain
    d isa Reduction && length(d.iteration) == length(g.domain) && all(k -> d.iteration[k] == g.domain[k], d.reduced) ||
        return nothing
    domain = map(max, d.iteration, g.domain)
    # A fold by key combines each element of the whole domain.
    domain == g.domain || all(r -> graph.values[r].definition isa Reduction, g.reductions) || return nothing
    domain
end

"Group `g` over `domain`, its members as they are."
with_domain(g::Group, domain) = Group(g.kind, domain, copy(g.reductions), copy(g.outputs), copy(g.terms), copy(g.phase), copy(g.guards))

"""
Whether fold `v`, of term `t`, may join reduction group `g`, whose domain
holds its positions: always, where every fold of the group then iterates
over the domain. A group whose folds cover different positions computes
each fold's term over the whole domain, as a tile does, and keeps it at the
fold's own positions; so each fold over fewer positions (`restricted`) sums
the group's primary axes and reads none of its folds, no member reads it,
and the outputs lie over the domain. What such a fold shares with the
others is the reason it shares their kernel: with `recomputing`, each one
recomputes a fold another fold of the group recomputes, as attention's dV,
dK and dQ recompute the scores. Shared, it is the same fold at positions
that move along no axis where either fold covers fewer than the domain: so
the work a fold does past its own positions is its own product's, as dV's
over 64 features where dK and dQ have 96, and not the shared fold's. An
MLP's weight gradients recompute its hidden layer too, at its units along
the axis where the other covers fewer: they stay apart. Without
`recomputing`, the group is a proposal's, which the cover prices.
"""
function mixes(graph, g::Group, v, t; recomputing)
    d = graph.values[v].definition
    narrowed = filter(r -> restricted(graph, g, r), g.reductions)
    d isa Reduction && d.iteration != g.domain && push!(narrowed, v)
    isempty(narrowed) && return true
    terms = Dict{Int, Term}(m => g.terms[m] for m in members(g))
    terms[v] = t
    axes = isempty(g.reductions) ? d.reduced : primary_axes(graph, g)
    all(r -> graph.values[r].definition.reduced == axes && isempty(stats(terms[r])), narrowed) || return false
    all(m -> isdisjoint(stats(terms[m]), narrowed), keys(terms)) || return false
    all(m -> placement(graph, g, m) !== nothing, g.outputs) || return false
    recomputing || return true
    folds = push!(copy(g.reductions), v)
    narrower(r) = (e = graph.values[r].definition.iteration; [k for k in eachindex(e) if e[k] != g.domain[k]])
    function recomputed(r, axes)
        Set(s.value for s in subterms((terms[r],); nested = true) if s isa Recomputed && !any(k -> mentions(s, k), axes))
    end
    shares(r, o) = (axes = [narrower(r); narrower(o)]; !isdisjoint(recomputed(r, axes), recomputed(o, axes)))
    all(r -> any(o -> o != r && shares(r, o), folds), narrowed)
end

# Whether map `v` waits for another sweep: it reads a scan of another
# sweep that has no kernel yet. That scan's group reads this one's values
# from storage, so a map that reads both can join it, and not this one.
awaits_sweep(grounds::Grounds, cx::Forming, g::Group, v) =
    any(s -> grounds.graph.values[s].definition isa Scan && !(s in g.reductions) && !owned(cx, s), findall(grounds.up[v]))

# Whether group `g` may take value `v`: anything but a step of an
# accumulation, which joins the group of a fold it adds. Through the step
# before it, every step would join the first one's group, which would load
# every term.
adds_to(values, g::Group, v) = !accumulates(values, v) || any(o -> o isa Read && o.value in g.reductions, values[v].definition.operands)

"A candidate whose values do not form one group."
struct NotAGroup <: Exception
    values::Vector{Int}
end

Base.showerror(io::IO, e::NotAGroup) = print(io, "the values ", join(map(v -> "%$v", e.values), " "), " do not form one group")

# The group of exactly the values in `set`, added in order: a reduction group
# over the domain of its folds, wherever they come in the set, or with no fold
# a pointwise group over the first value's domain. A candidate spanning
# several domains waits for groups that span them: a kernel is maps and folds
# over one domain, each fold at its own positions within it. Its values come
# after the same crossings, as a kernel grown from a seed (see `joined`): a
# fold of one device's backward fused with an update that waits for another
# device's gradient held the backward behind the crossing.
function fixed_group(graph, awaits, cx::Forming, set)
    values = graph.values
    all(v -> !owned(cx, v), set) && alike(awaits, set) || throw(NotAGroup(set))
    folds = filter(v -> values[v].definition isa Reduction, set)
    # Folds over other extents along axes they keep share the box that holds
    # them (see `joint_domain`).
    domain = isempty(folds) ? values[first(set)].dims : values[first(folds)].definition.iteration
    for v in folds
        extents = values[v].definition.iteration
        length(extents) == length(domain) && (domain = map(max, domain, extents))
    end
    g = isempty(folds) ? Group(PointwiseKind(), domain) : Group(ReductionKind(), domain)
    for v in set
        dv = values[v].definition
        added = if dv isa Reduction
            joint_domain(graph, g, v) == g.domain && try_add!(graph, cx, g, v; fold = true, recomputing = false)
        else
            dv isa Pointwise && isstored(cx, v) && try_add!(graph, cx, g, v; fold = false)
        end
        added || throw(NotAGroup(set))
    end
    g
end

"""
    trim_outputs!(grounds, k::Kernels) -> Plan

Leave each value only its own kernel reads unwritten, returning an unordered
plan over `k`'s kernels (enough for `recomputable`).
"""
function trim_outputs!(grounds::Grounds, k::Kernels)
    graph, stored, groups, owner = grounds.graph, k.stored, k.groups, k.owner
    n = length(graph.values)
    # A value only its own kernel reads need not be written.
    external = falses(n)
    for o in graph.results, r in read_values(o)
        external[r] = true
    end
    has_crossings = any(v -> v.definition isa Crossed, graph.values)
    for (j, g) in enumerate(groups)
        dr = get!(() -> direct_reads(graph, g), k.reads, j)
        for r in dr
            owner[r] != j && (external[r] = true)
        end
        if has_crossings
            for v in dr, r in mask_reads(graph, v)
                owner[r] != j && (external[r] = true)
            end
            for v in members(g), r in mask_reads(graph, v)
                owner[r] != j && (external[r] = true)
            end
        end
    end
    # The folds a fold over other than the primary axes reads stay stored: a
    # realization that completes it in a launch of its own loads them.
    for g in groups
        reds = g.reductions
        isempty(reds) && continue
        length(reds) == 1 && !keyed(graph, reds[1]) && continue
        for r in reds
            primary(graph, g, r) && continue
            for s in stats(g.terms[r])
                external[s] = true
            end
            if haskey(g.guards, r)
                for s in stats(g.guards[r])
                    external[s] = true
                end
            end
        end
    end
    for (j, g) in enumerate(groups)
        stepwise(g.kind) && continue
        for m in g.reductions
            external[m] || (stored[m] = false)
        end
        outs = g.outputs
        trimmed = false
        for i in length(outs):-1:1
            m = outs[i]
            external[m] && continue
            stored[m] = false
            deleteat!(outs, i)
            trimmed = true
        end
        trimmed && delete!(k.reads, j)
    end
    Plan(graph, stored, groups, owner)
end

"Order the trimmed kernels `k` topologically into a `Plan`."
function order_plan(grounds::Grounds, k::Kernels)
    order = order_groups(grounds.graph, k.groups, k.owner, k.reads)
    position = invperm(order)
    Plan(grounds.graph, k.stored, k.groups[order], map(o -> o == 0 ? 0 : position[o], k.owner))
end

"""
    kernels(grounds, k::Kernels) -> Plan

The plan of the kernels a pass formed, in an order where each runs after
what it reads, each value only its own kernel reads left unwritten.
"""
function kernels(grounds::Grounds, k::Kernels)
    trim_outputs!(grounds, k)
    order_plan(grounds, k)
end

# Kernels in an order where every stored value is written before it is read:
# in passes over the kernels in their order, each pass taking every kernel
# whose writers are taken, the ones it took already among them. A kernel's
# pass is found from its writers': a writer before it taken in the same
# pass, one after it in the pass before. So each kernel is looked at once,
# where passes repeated until all were taken looked at every kernel a pass,
# as many passes as the program has layers: 22 million times for the GPT
# step's 1354 kernels at 32 layers. The order the kernels of several devices
# run in is chosen once they are decided, by the times estimated for them
# (see `run_order`).
function order_groups(graph, groups, owner, reads = nothing)
    n = length(groups)
    tally!(:ordered, n)
    n <= 1 && return collect(1:n)
    deps_off = Vector{Int}(undef, n + 1)
    deps_data = Int[]
    sizehint!(deps_data, 2 * n)
    seen = zeros(Int, n)
    after_deg = zeros(Int, n)
    waiting = Vector{Int}(undef, n)
    has_crossings = any(v -> v.definition isa Crossed, graph.values)
    for k in 1:n
        deps_off[k] = length(deps_data) + 1
        dr = reads === nothing ? direct_reads(graph, groups[k]) : get(() -> direct_reads(graph, groups[k]), reads, k)
        deg = 0
        for r in dr
            d = owner[r]
            if d > 0 && d != k && seen[d] != k
                seen[d] = k
                push!(deps_data, d)
                after_deg[d] += 1
                deg += 1
            end
        end
        if has_crossings
            for v in dr, r in mask_reads(graph, v)
                d = owner[r]
                if d > 0 && d != k && seen[d] != k
                    seen[d] = k
                    push!(deps_data, d)
                    after_deg[d] += 1
                    deg += 1
                end
            end
            for v in members(groups[k]), r in mask_reads(graph, v)
                d = owner[r]
                if d > 0 && d != k && seen[d] != k
                    seen[d] = k
                    push!(deps_data, d)
                    after_deg[d] += 1
                    deg += 1
                end
            end
        end
        waiting[k] = deg
    end
    deps_off[n + 1] = length(deps_data) + 1
    after_off = Vector{Int}(undef, n + 1)
    total_edges = length(deps_data)
    pos = 1
    @inbounds for d in 1:n
        after_off[d] = pos
        pos += after_deg[d]
    end
    after_off[n + 1] = pos
    after_data = Vector{Int}(undef, total_edges)
    cursor = copy(after_off)
    @inbounds for k in 1:n
        for p in deps_off[k]:(deps_off[k + 1] - 1)
            d = deps_data[p]
            after_data[cursor[d]] = k
            cursor[d] += 1
        end
    end
    ready = Int[]
    sizehint!(ready, n)
    @inbounds for k in 1:n
        waiting[k] == 0 && push!(ready, k)
    end
    pass = ones(Int, n)
    done = 0
    @inbounds while !isempty(ready)
        k = pop!(ready)
        done += 1
        pk = 1
        for p in deps_off[k]:(deps_off[k + 1] - 1)
            d = deps_data[p]
            v = d < k ? pass[d] : pass[d] + 1
            v > pk && (pk = v)
        end
        pass[k] = pk
        for p in after_off[k]:(after_off[k + 1] - 1)
            j = after_data[p]
            waiting[j] -= 1
            waiting[j] == 0 && push!(ready, j)
        end
    end
    done == n || error("kernels depend on each other in a cycle")
    sort!(collect(1:n); by = k -> (pass[k], k))
end
