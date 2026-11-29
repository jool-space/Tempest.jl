# Planning again near a plan: the cover's trials each change what the planner
# is given by a few values (see `Inputs`), and most of a plan's kernels form
# from the same seeds reading the same state. A plan kept with how it formed
# (`Planned`) is formed again with a change (`replanned`) by taking each
# kernel whose forming read nothing the change makes differ, as it was, and
# forming the rest. What a kernel's forming read is what it read through its
# context (see `Forming`), and the comparison with planning whole, within a
# preparation that verifies, is what holds the two to one plan.

"""
    Planned(graph, i::Inputs) -> Planned

A plan of `graph` given `i`, with what each grouping pass of it formed and
what forming each kernel read (see `Formation`), so that a change to what it
is given forms again only the kernels the change reaches (see `replanned`).
"""
struct Planned
    plan::Plan
    inputs::Inputs
    grounds::Grounds
    storing::Any
    first::Formation
    second::Formation
end

function Planned(graph::IndexGraph, i::Inputs)
    tally!(:plans)
    resolved_graph = with_stored_results(resolved(graph, i.forms))
    up = ancestors(resolved_graph)
    s = storing(Resolution(graph, i.forms, resolved_graph, up); i.recompute, i.store, i.ride)
    grounds = Grounds(graph, s, up)
    p, first, second = passes(grounds, s, i, Recording)
    Planned(p, i, grounds, s, first, second)
end

"""
    replanned(p::Planned, change::Inputs) -> Planned

The plan of what `p` was given with `change` merged in, formed near `p`:
each kernel whose forming read nothing that differs is taken as `p` formed
it, and the rest form again (see `Replay`). Crosschecking (see
`crosschecking`), it is compared with the plan formed whole, and where they
differ it throws, naming the first kernel that differs and what forming it
whole read that the kernel taken had not. A change of the forms computed
changes what forming shares (`Grounds`), the values that run and read each,
of one resolution of the graph's sites: those of the new forms are found
from `p`'s, and a kernel that read a value they redefine forms again (see
`redefined`).
"""
function replanned(p::Planned, change::Inputs)
    i = merge(p.inputs, change)
    tally!(:plans)
    if i.forms == p.inputs.forms
        s = i.recompute == p.inputs.recompute && i.store == p.inputs.store && i.ride == p.inputs.ride ?
            p.storing : storing(p.grounds.resolution; i.recompute, i.store, i.ride)
        grounds = p.grounds
    else
        resolved_graph = with_stored_results(resolved(p.grounds.source, i.forms))
        # A result copied in one resolution and read as it is in another numbers
        # the two graphs apart, and nothing formed in one is of the other.
        length(resolved_graph.values) == length(p.grounds.graph.values) || return Planned(p.grounds.source, i)
        again = defined_below(resolved_graph, BitVector(a !== b for (a, b) in zip(p.grounds.graph.values, resolved_graph.values)))
        masks_inherited!(resolved_graph, p.grounds.graph, again)
        up = ancestors_below(resolved_graph, p.grounds.up, again)
        s = storing(Resolution(p.grounds.source, i.forms, resolved_graph, up); i.recompute, i.store, i.ride)
        grounds = Grounds(p.grounds.source, s, up)
    end
    plan, first, second = passes(grounds, s, i, Recording, p)
    q = Planned(plan, i, grounds, s, first, second)
    if crosschecking()
        whole = grounds === p.grounds ? grounds : Grounds(p.grounds.source, s)
        grounds.up == whole.up || error("the ancestors of a change of forms, found near those of the plan before, differ from those found whole")
        plan_whole, grouped, regrouped = passes(whole, s, i, Recording)
        agree(q, Planned(plan_whole, i, whole, s, grouped, regrouped), p)
    end
    q
end

"""
A grouping pass formed near the same pass of a plan before, as `formation`
takes it (see `taken`, `grew!` and `passed!`): the graph, that pass's
formation (`before`), the sets fixed and the sums riding here, and what differs from
it as the kernels form. The values whose storage differs (`restored`), and
that forming reads otherwise, the sites in other forms (`redefined`); the
members of the kernels formed so far there and not here (`lost`), and here
and not there (`gained`); all of them (`changed`, and in order `changes`);
and the members and reads of each kernel formed here unlike there
(`reformed`).
"""
struct Replay
    graph::IndexGraph
    before::Formation
    fixed::Vector{Vector{Int}}
    riders::Dict{Int, Vector{Pair{Int, Meeting}}}
    up::Vector{BitVector}
    restored::BitVector
    redefined::BitVector
    redefined_any::Bool
    lost::BitVector
    gained::BitVector
    changed::BitVector
    changes::Vector{Int}
    reformed::Vector{Tuple{Vector{Int}, Set{Int}}}
end

function replay(p::Planned, grounds::Grounds, pass, stored, fixed, riders)
    before = pass == 1 ? p.first : p.second
    n = length(stored)
    restored = BitVector(stored .!= before.stored)
    redefined_here = redefined(p.grounds, grounds)
    changed = restored .| redefined_here
    r = Replay(grounds.graph, before, fixed, riders, grounds.up, restored, redefined_here, any(redefined_here), falses(n), falses(n), changed,
        findall(changed), Tuple{Vector{Int}, Set{Int}}[])
    # A set fixed there and not here takes its kernel away.
    for k in (length(fixed) + 1):length(before.fixed)
        j = get(before.at, FixedSeed(k), 0)
        j == 0 || lose!(r, before.formed[j].group)
    end
    r
end

change!(r::Replay, v) = (r.changed[v] || (r.changed[v] = true; push!(r.changes, v)); nothing)
lose!(r::Replay, g::Group) = foreach(m -> (r.lost[m] = true; change!(r, m)), members(g))

function gain!(r::Replay, f::Formed)
    foreach(m -> (r.gained[m] = true; change!(r, m)), members(f.group))
    push!(r.reformed, (members(f.group), f.reads))
end

# The kernel formed there from `seed`, where its seed is the same here: the
# same set fixed, the same sums riding the same recurrence.
function formed_before(r::Replay, seed::Seed)
    j = get(r.before.at, seed, 0)
    j == 0 && return nothing
    f = r.before.formed[j]
    same_seed(r, seed, f) ? f : nothing
end

# Whether `seed` is here what it was there, where kernel `f` formed from it:
# a fixed seed the same set, a recurrence's the same values riding it.
same_seed(r::Replay, seed::FixedSeed, f::Formed) = r.before.fixed[seed.at] == r.fixed[seed.at]
same_seed(r::Replay, seed::Union{CrossingSeed, FoldSeed, MapSeed}, f::Formed) = true

function same_seed(r::Replay, seed::RecurrenceSeed, f::Formed)
    c = first(f.group.outputs)
    get(r.riders, c, Pair{Int, Meeting}[]) == get(r.before.riders, c, Pair{Int, Meeting}[])
end

"""
The kernel formed there from `seed`, where forming it here, through context
`cx`, would read nothing that differs.
"""
function taken(r::Replay, seed::Seed, cx)
    f = formed_before(r, seed)
    f !== nothing && unchanged(r, f, cx) ? f : nothing
end

"Kernel `f` formed here: where it is unlike the one formed there from its seed, what it changes."
function grew!(r::Replay, f::Formed)
    j = get(r.before.at, f.seed, 0)
    j != 0 && same_group(r.before.formed[j].group, f.group) && return
    gain!(r, f)
    j == 0 || lose!(r, r.before.formed[j].group)
    nothing
end

"No kernel formed here from `seed`: the one formed there, if any, is lost."
function passed!(r::Replay, seed::Seed)
    j = get(r.before.at, seed, 0)
    j == 0 || lose!(r, r.before.formed[j].group)
    nothing
end

"""
Whether forming `f` here, through context `cx`, reads what it read there.
Whether a kernel owns each value it looked at that of, and whether each
value it looked at that of is stored, are as they were where nothing
differs of them; what it read of a value's definition, and of what reads it,
is as it was where no value it holds, looked at or loads is redefined. Each walk of what depends on the group (see `Walk`) finds
what it found: one that found a dependence on a value it was asked about
finds it again, whatever kernels formed; one that found none finds none
where each kernel formed otherwise here, owning a value it covered, reads
only values it covered, as a kernel owning none of them, or owning them no
longer, only takes away; any other found what it did through kernels, and
finds it again where nothing it covered differs. A walk these leave in
doubt is asked again, of the kernels formed here.
"""
function unchanged(r::Replay, f::Formed, cx)
    any(v -> r.lost[v] != r.gained[v], f.owners) && return false
    any(v -> r.restored[v], f.stores) && return false
    # What forming read of a value defined, running or read otherwise here:
    # its members' definitions and readers, what it looked at, what it loads.
    redefined(v) = r.redefined[v]
    (any(redefined, members(f.group)) || any(redefined, f.stores) || any(redefined, f.owners) || any(redefined, f.reads)) && return false
    start = 1
    for w in f.walks
        roots = view(f.roots, start:w.stop)
        start = w.stop + 1
        (!r.redefined_any && w.found === direct) || alike(r, w, roots) || depends(r.graph, cx, w.reads, Set(w.group)) == (w.found !== apart_from) || return false
    end
    true
end

# Whether walk `w`, which looked at the ancestors of `roots`, finds here what
# it found there, as far as what differs tells without walking.
function alike(r::Replay, w::Walk, roots)
    covers(v) = any(x -> x == v || r.up[x][v], roots)
    !r.redefined_any && w.found === apart_from && return !any(((ms, rs),) -> any(covers, ms) && !all(covers, rs), r.reformed)
    fewer_changes_than_words = 64 * length(r.changes) < length(r.changed)
    for x in roots
        r.changed[x] && return false
        a = r.up[x]
        if fewer_changes_than_words
            any(v -> a[v], r.changes) && return false
        else
            any(k -> a.chunks[k] & r.changed.chunks[k] != 0, eachindex(a.chunks)) && return false
        end
    end
    true
end

# Of one kind by its name: a recurrence's kind holds what the recurrence is,
# which the members and terms compared here determine.
same_group(a::Group, b::Group) = kind_name(a.kind) === kind_name(b.kind) && a.domain == b.domain && a.reductions == b.reductions &&
    a.outputs == b.outputs && a.terms == b.terms && a.phase == b.phase

"""
Whether `q`, formed near plan `p`, is the plan formed whole (`whole`): each
pass's kernels as formed, in order, and the plan. Where not, an error names
the first kernel that differs, whether it was taken as `p` formed it, what
it noted that differs from when `p` formed it (whether a value is stored,
whether a kernel owns it), and what forming it whole read that it had not
noted.
"""
function agree(q::Planned, whole::Planned, p::Planned)
    for (pass, a, b, c) in ((1, q.first, whole.first, p.first), (2, q.second, whole.second, p.second))
        k = findfirst(j -> j > length(b.formed) || a.formed[j].seed != b.formed[j].seed ||
            !same_group(a.formed[j].group, b.formed[j].group), eachindex(a.formed))
        k === nothing && length(a.formed) == length(b.formed) && continue
        k === nothing && (k = length(a.formed) + 1)
        f, g = get(a.formed, k, nothing), get(b.formed, k, nothing)
        what = f === nothing ? "no kernel" : string("the kernel from ", f.seed, a.taken[k] ? ", taken as formed before" : ", formed again")
        noted = ""
        if f !== nothing && a.taken[k]
            # Whether a kernel owned each value it noted, there as it formed and here.
            owned_at(x, upto) = Set(m for j in 1:(upto - 1) for m in members(x.formed[j].group))
            there, here = owned_at(c, c.at[f.seed]), owned_at(a, k)
            noted = string("; of what it noted, the storage of ", filter(v -> a.stored[v] != c.stored[v], f.stores), " and the owner of ",
                filter(v -> (v in there) != (v in here), f.owners), " differ")
        end
        missed = f === nothing || g === nothing ? "" : string("; forming it whole read the storage of ", setdiff(g.stores, f.stores),
            ", the owners of ", setdiff(g.owners, f.owners), " and walked from ", setdiff(g.roots, f.roots), ", which it had not noted")
        error("a plan formed near another differs from the plan formed whole in grouping pass $pass at its kernel $k: ",
            what, " where whole there is ", g === nothing ? "none" : string("the kernel from ", g.seed), noted, missed)
    end
    a, w = q.plan, whole.plan
    a.stored == w.stored && a.owner == w.owner && length(a.groups) == length(w.groups) && all(splat(same_group), zip(a.groups, w.groups)) ||
        error("a plan formed near another differs from the plan formed whole, every kernel formed alike")
    nothing
end
