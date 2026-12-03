# Which groups there are: the cover. Implementations propose candidates of
# their own, sets of values grown from anchors that they accept; the planner
# offers its own joins of a stored value into the kernel that reads it, folds
# recomputed where they are read, and maps stored apart from a kernel a claim
# on which failed to build. A proposal replaces the generator's groups when
# the plan with it is cheaper, each compared on the groups that differ.

"""
    grow(graph, anchor, accept) -> Vector{Int}

A candidate grown from `anchor` along its readers: each step adds the first
reader of the set, in value order, with which `accept(set)` holds.
"""
function grow(graph, anchor, accept)
    users = readers(graph)
    set = [anchor]
    while true
        next = sort!(unique(u for v in set for u in users[v] if !(u in set)))
        k = findfirst(u -> accept([set; u]), next)
        k === nothing && return set
        push!(set, next[k])
    end
end

"A proposal the cover compared with its plan at the time, and whether it took it."
struct Considered
    proposal::Proposal
    implementation::Union{Nothing, Implementation} # nothing for the planner's own
    comparison::Comparison
    accepted::Bool
end

"""
What a plan's neighbourhoods need, found once per plan: the values each
group owns, where the planner forms each group (a fixed set's index, a fold's
seed or a pointwise seed), the groups that read each value, and the values
that read each.
"""
struct Around
    owned::Vector{Vector{Int}}
    places::Vector{Tuple{Symbol, Int}}
    reading::Vector{Vector{Int}}
    followers::Vector{Vector{Int}}
end

function graph_followers(graph::IndexGraph)
    followers = [Int[] for _ in graph.values]
    for (id, v) in enumerate(graph.values), o in operands(v.definition), r in read_values(o)
        push!(followers[r], id)
    end
    followers
end

function Around(p::Plan, sets, followers = graph_followers(p.graph))
    owned = [Int[] for _ in p.groups]
    for (v, k) in enumerate(p.owner)
        k == 0 || push!(owned[k], v)
    end
    fixed_at = zeros(Int, length(p.groups))
    for (i, s) in enumerate(sets)
        j = p.owner[first(s)]
        j > 0 && fixed_at[j] == 0 && (fixed_at[j] = i)
    end
    function place(j)
        i = fixed_at[j]
        i == 0 || return (:fixed, i)
        g = p.groups[j]
        seeded_at(g.kind, g, owned[j])
    end
    reading = [Int[] for _ in p.graph.values]
    for (j, g) in enumerate(p.groups), r in direct_reads(p.graph, g)
        push!(reading[r], j)
    end
    Around(owned, map(place, eachindex(p.groups)), reading, followers)
end

# Where group `g`, of its kind and owning `owned`, is seeded, by the value it grew from.
seeded_at(::ReductionKind, g::Group, owned) = (:fold, first(g.reductions))
seeded_at(::PointwiseKind, g::Group, owned) = (:pointwise, minimum(owned))
seeded_at(::RecurrenceKind, g::Group, owned) = (:recurrence, first(g.outputs))
seeded_at(::ScanKind, g::Group, owned) = (:scan, first(g.reductions))
seeded_at(::CrossingKind, g::Group, owned) = (:crossing, only(g.outputs))

# The stored values `v` reads, directly or through values not stored.
function loaded(p::Plan, v)
    found, pending, seen = Int[], [v], Set{Int}()
    while !isempty(pending)
        for o in operands(p.graph.values[pop!(pending)].definition), r in read_values(o)
            r in seen && continue
            push!(seen, r)
            p.stored[r] || p.owner[r] != 0 ? push!(found, r) : push!(pending, r)
        end
    end
    found
end

# The groups of `p` that value `v` reaches directly: its own, those owning
# what it loads, and those reading it, directly or through values not stored.
function reached(p::Plan, a::Around, v)
    v > length(p.owner) && return Int[]
    found = pushfirst!([p.owner[r] for r in loaded(p, v)], p.owner[v])
    pending, seen = [v], Set{Int}()
    while !isempty(pending)
        for w in a.followers[pop!(pending)]
            w in seen && continue
            push!(seen, w)
            push!(found, p.owner[w])
            p.stored[w] || push!(pending, w)
        end
    end
    filter!(!=(0), found)
end

# The groups of `p` that recomputing fold `v` reaches: its own, those owning
# what it loads, and those reading `v` directly, through values not stored, or
# through stored pointwise outputs of `v`'s own group (which `recomputed_where_read`
# turns unstored when `v` is recomputed, without walking past stored maps owned
# by other groups such as a residual stream).
function recompute_reached(p::Plan, a::Around, v)
    v > length(p.owner) && return Int[]
    values = p.graph.values
    ov = p.owner[v]
    found = pushfirst!([p.owner[r] for r in loaded(p, v)], ov)
    pending, seen = [v], Set{Int}()
    while !isempty(pending)
        for w in a.followers[pop!(pending)]
            w in seen && continue
            push!(seen, w)
            push!(found, p.owner[w])
            (!p.stored[w] || (ov != 0 && p.owner[w] == ov && values[w].definition isa Pointwise)) && push!(pending, w)
        end
    end
    filter!(!=(0), found)
end

# The groups of `p` that a change to value `v` could change: those it
# reaches, and those that could grow into it, reading what it loads; in a
# stack of layers the latter may span them all.
neighbours(p::Plan, a::Around, v) =
    v > length(p.owner) ? Int[] : [reached(p, a, v); (a.reading[r] for r in loaded(p, v))...]

proposal_neighbours(p::Plan, a::Around, q::Recompute) =
    Set([recompute_reached(p, a, q.value); (a.reading[r] for r in loaded(p, q.value))...])
proposal_neighbours(p::Plan, a::Around, q::Proposal) =
    Set(j for v in fixes(q) for j in neighbours(p, a, v))

# The groups of `p` that hold value `v`: its own, and those owning what it
# loads; a map no group owns is computed inside the groups that read it,
# directly or through values not stored, and is held by them. Without them a
# map's storing apart had one key in every plan, and its price in the
# starting plan passed for its price in the plan a storing taken had
# changed: in `w * log10.(1 .+ x .^ 2)`, storing `1 .+ x .^ 2` as well lost
# by 8% measured against the product computing everything, a margin a shared
# runner flipped, where against the plan storing the log10 map it loses by
# estimate.
held(p::Plan, a::Around, v) =
    v > length(p.owner) ? Int[] :
    p.owner[v] == 0 && !p.stored[v] ? reached(p, a, v) :
    filter!(!=(0), [p.owner[v]; [p.owner[r] for r in loaded(p, v)]])

"""
A proposal's key: its place in a plan, by the values it fixes, the groups
that hold them (`held`), in the order the planner forms them, and its values
among them, numbered as `canonical` numbers one group's. Proposals with one
key in the generator's plan are the same edit in identical layers, and are
planned once. The groups that read its stored values are not among them: in
a stack of layers those include a sum over every layer, such as an
optimizer's update of weights every layer reads, in which each layer's term
sits at a place of its own, and no two layers would be alike. The groups
that recompute a map no group owns are, being where it is computed.

The place is held by its number among the places of the cover's plans
(`Places`), and what the proposal does there, `edit`, as text whose values
the place names are numbered as the place numbers them, and the others after
(see `proposal_key`). Many proposals share a place, as each step of a loop
has many around the same groups, and a key that wrote its place out was as
long as those groups' text: a 64-step loop's gradient wrote 3.6 GB of keys
for 12,930 proposals in 260 places.
"""
struct ProposalKey
    place::Int
    edit::String
end

Base.:(==)(a::ProposalKey, b::ProposalKey) = a.place == b.place && a.edit == b.edit
Base.hash(k::ProposalKey, h::UInt) = hash(k.edit, hash(k.place, h))

"""
A place of proposals in a plan: its number among the cover's places, and the
number each value it mentions has in its text.
"""
struct Place
    number::Int
    numbers::Dict{Int, Int}
end

"""
The places of the proposals one cover weighs: each place's text, by its
number, alike in every plan the cover weighs; each plan's places, by the
groups around them; and each plan's groups' texts, each written once for
every place it is in.
"""
struct Places
    numbers::Dict{String, Int}
    found::IdDict{Plan, Dict{Vector{Int}, Place}}
    texts::IdDict{Plan, Dict{Int, String}}
end

Places() = Places(Dict{String, Int}(), IdDict{Plan, Dict{Vector{Int}, Place}}(), IdDict{Plan, Dict{Int, String}}())

# `text` with each value it mentions, `%v`, written `%k` for `k = number(v)`.
numbered_values(text, number) = replace(text, r"%\d+" => s -> string("%", number(parse(Int, SubString(s, 2)))))

# Each value `numbers` numbers, in the order of its number, with its type,
# shape and whether `p` stores it.
value_shapes(p::Plan, numbers) = join((string("%", k, " ", p.graph.values[v].eltype, p.graph.values[v].dims, p.stored[v] ? " stored" : "")
    for (v, k) in sort!(collect(numbers); by = last)), ", ")

# The place of groups `around` of plan `p`, in the order the planner forms
# them: their texts, each value numbered in the order they first mention it,
# and those values' shapes.
function proposal_place!(places::Places, p::Plan, around::Vector{Int})
    found = get!(() -> Dict{Vector{Int}, Place}(), places.found, p)
    get!(found, around) do
        texts = get!(() -> Dict{Int, String}(), places.texts, p)
        io = IOBuffer()
        foreach(j -> print(io, get!(() -> "| " * numbered_text(p, p.groups[j]), texts, j)), around)
        numbers = Dict{Int, Int}()
        text = numbered_values(String(take!(io)), v -> get!(numbers, v, length(numbers) + 1))
        Place(get!(places.numbers, string(text, "; ", value_shapes(p, numbers)), length(places.numbers) + 1), numbers)
    end
end

"""
    proposal_key(p, a, q, places) -> ProposalKey

The key of proposal `q` in plan `p`, whose neighbourhoods are `a`: its place
among `places`, and its edit, its values numbered as the place numbers them,
those it alone names after, with their shapes. Two proposals have one key
exactly where the text of their groups, edit and values' shapes, written
out and numbered together, is one: a place's text never holds the ` || `
each edit starts with, so where the place ends in that text is known.
"""
# The groups that determine a proposal's key: for `Recompute`, also the groups
# reading the fold through unstored values or stored pointwise outputs of its
# own group (`recompute_reached`), because recomputing a fold moves its work
# into its readers — changing a reader (e.g. storing a map between the fold and
# its consumer) changes what recomputing the fold does.
key_groups(p::Plan, a::Around, q::Recompute) =
    Set(recompute_reached(p, a, q.value))
key_groups(p::Plan, a::Around, q::Proposal) =
    reduce(union!, (held(p, a, v) for v in fixes(q)); init = Set{Int}())

function proposal_key(p::Plan, a::Around, q::Proposal, places::Places)
    around = key_groups(p, a, q)
    place = proposal_place!(places, p, sort!(collect(around); by = j -> a.places[j]))
    io = IOBuffer()
    key_text(io, p, q)
    print(io, " || ", join(map(v -> "%$v", fixes(q)), " "))
    added = Dict{Int, Int}()
    number(v) = get(() -> get!(added, v, length(place.numbers) + length(added) + 1), place.numbers, v)
    edit = numbered_values(String(take!(io)), number)
    ProposalKey(place.number, string(edit, "; ", value_shapes(p, added)))
end

"""
A proposal's edit: the groups its trial `t` forms that the plan `p` it
changes does not, and those of `p` it no longer forms, each in its
canonical form. The comparison of `t` with `p` is of these groups alone (see
`compare`), so proposals with one edit are priced alike; and a proposal in
each of a stack of identical layers has one, where the groups around it, a
sum over every layer among them, tell the layers apart. The plans' identities
are kept in `known` (see `identities!`).
"""
function edit_key(known, p::Plan, t::Plan)
    ids_p, in_p = identities!(known, p)
    ids_t, in_t = identities!(known, t)
    added = sort!([canonical(t, g) for (g, id) in zip(t.groups, ids_t) if !(id in in_p)])
    removed = sort!([canonical(p, g) for (g, id) in zip(p.groups, ids_p) if !(id in in_t)])
    string(join(added, " | "), " || ", join(removed, " | "))
end

# Every stored value of a kernel that another kernel reads, joined into the
# reader's group: a choice the planner's rules make, offered to the cover. A
# value of a recurrence's step stays its group's: joined, a second kernel
# wrote it, and a neural ODE's weights' gradient read it wrong in one
# preparation in three.
function joins(p::Plan, groups = eachindex(p.groups), a::Around = Around(p, Vector{Int}()))
    found = Join[]
    for k in groups
        g = p.groups[k]
        g.kind isa Union{ReductionKind, PointwiseKind} || continue
        for v in sort!(collect(direct_reads(p.graph, g)))
            j = p.owner[v]
            j == 0 || j == k || p.groups[j].kind isa RecurrenceKind || push!(found, Join(v, sort!([a.owned[k]; v])))
        end
    end
    found
end

# The stored maps of each kernel of maps that one other kernel alone reads,
# one of them at several positions: each kernel's a proposal to recompute
# them there (see `RecomputeMaps`). A map read at one position, as a
# product reads its factor, is not read shifted.
function shifted_maps(p::Plan, groups = eachindex(p.groups), a::Around = Around(p, Vector{Int}()))
    found = RecomputeMaps[]
    for k in groups
        g = p.groups[k]
        g.kind isa PointwiseKind || continue
        stored = [m for m in a.owned[k] if p.stored[m]]
        all(m -> p.graph.values[m].definition isa Pointwise, stored) || continue
        readers = unique(j for m in stored for j in a.reading[m] if j != k)
        length(readers) == 1 || continue
        reader = p.groups[only(readers)]
        positions(v) = unique(Tuple{Vararg{Affine}}[l.index for m in members(reader) if haskey(reader.terms, m) for l in loads(reader.terms[m]) if l.value == v])
        any(v -> length(positions(v)) > 1, stored) && push!(found, RecomputeMaps(stored))
    end
    found
end

# The maps a fold's sweep recomputes at more positions than they have, at
# each block of an axis they do not vary along, as a product recomputes the
# activation its operand reads for each block of the rows it writes; and the
# conversions each reads through, so that it may be stored narrower: each a
# proposal to store it (see `Store`). A map read once is recomputed where it
# is read, and no rule of the planner's stores it: Inkling's experts
# recomputed their softcapped activation in each of the down product's 18
# blocks of rows, 4957 μs, where stored it takes 2208.
function revisited_maps(p::Plan, groups = eachindex(p.groups))
    values = p.graph.values
    found = Set{Int}()
    unstored_map(v) = values[v].definition isa Pointwise && !p.stored[v]
    for g in view(p.groups, groups)
        g.kind isa ReductionKind || continue
        for r in Iterators.flatten((g.reductions, recomputed_in(g)))
            d = values[r].definition
            d isa Reduction || continue
            sweep = Domain(d.iteration)
            pending = Tuple{Int, Tuple{Vararg{Affine}}}[(o.value, o.index) for o in reads(d) if unstored_map(o.value)]
            # Each map at each index once: a map read along many paths, as
            # `x * sigmoid(x)` reads `x` twice, is as many.
            seen = Set(pending)
            while !isempty(pending)
                v, at = pop!(pending)
                if all(k -> d.iteration[k] == 1 || any(e -> mentions(e, k), at), eachindex(d.iteration))
                    for o in reads(values[v].definition)
                        unstored_map(o.value) || continue
                        next = (o.value, substituted(o.index, at, sweep))
                        next in seen || (push!(seen, next); push!(pending, next))
                    end
                    continue
                end
                of_recomputed_fold(p, v) && continue
                of_positions(values, v) && continue
                push!(found, v)
                while values[v].definition.f isa Cast && only(values[v].definition.operands) isa Read
                    v = only(values[v].definition.operands).value
                    unstored_map(v) || break
                    push!(found, v)
                end
            end
        end
    end
    sort!(collect(found))
end

# Whether map `v` reads a fold the plan recomputes, through maps it
# recomputes: a map of the fold's term, recomputed with it where it is read
# (see `recomputed_where_read`). Stored, it would hold what recomputing the
# fold spares storing: attention streamed, its scores recomputed in the
# weighted sum, stored its probabilities, two kernels and 2.6 MB where one
# kernel stores the output alone.
function of_recomputed_fold(p::Plan, v)
    values = p.graph.values
    pending, seen = [v], Set([v])
    while !isempty(pending)
        for o in reads(values[pop!(pending)].definition)
            u = o.value
            (p.stored[u] || u in seen) && continue
            values[u].definition isa Reduction && return true
            values[u].definition isa Pointwise || continue
            push!(seen, u)
            push!(pending, u)
        end
    end
    false
end

# Whether map `v` computes from positions and literals alone (see `of_positions`
# in `storing.jl`), which is cheaper to recompute where read than to store.
function of_positions(values, v)
    pending, seen = [v], Set([v])
    while !isempty(pending)
        d = values[pop!(pending)].definition
        d isa Pointwise || return false
        for o in operands(d)
            o isa Read || continue
            u = o.value
            u in seen && continue
            push!(seen, u)
            push!(pending, u)
        end
    end
    true
end

"""
Where the cover finds proposals in a plan: the groups it looks at, by their
indices; the values whose riding a recurrence's steps it looks at
(`values`), which reads their owner and storage; and whether it finds the
proposals of the graph as a whole (`graph`), the folds recomputed and the
sites' forms, which the forms chosen decide. Every other proposal reads a
group, and a group beside it in the pair a join or a recomputing of maps
names (see `region`).
"""
struct Region
    groups::Vector{Int}
    values::BitVector
    graph::Bool
end

# Every group and value of `p`, and the graph.
whole_plan(p::Plan) = Region(collect(eachindex(p.groups)), trues(length(p.graph.values)), true)

"""
What the cover has proposed, found by a lookup rather than by a pass over
the proposals before it, as many as a program has layers: each proposal,
and the sets of values the implementations' candidates and the joins fix.
Kept for the whole cover, so that a proposal found again in a plan an edit
reached is the one found before.
"""
struct Seen
    proposed::Set{Proposal}
    fixing::Set{Vector{Int}}
end

Seen() = Seen(Set{Proposal}(), Set{Vector{Int}}())
Base.copy(s::Seen) = Seen(copy(s.proposed), copy(s.fixing))

"""
    proposals(d, base, region = whole_plan(base), seen = Seen(); forms, choices) -> [(proposal, implementation or nothing)]

What the cover weighs against plan `base`, the generator's or one it
reached, found in `region`, each with what proposes it, nothing for the
planner's own: the implementations' candidates, the planner's joins of a
stored value into a kernel that reads it, its maps recomputed where they
are read shifted, its folds recomputed where an implementation recomputes
folds, its maps stored apart from a kernel that applies a function an
implementation cannot lower or a claim on which failed to build, or that a
fold's sweep recomputes at each block, its sums riding a recurrence's
steps, and each form of each site but the program's own (`choices`, see
`sites`). Its sites are in the forms `forms` chooses, as they are in `base`.
A candidate or a join whose set `seen` holds already, and a storing it
holds, is not proposed again.
"""
function proposals(d::Decider, base::Plan, region::Region = whole_plan(base), seen::Seen = Seen();
        forms = Dict{Int, Int}(), choices = sites(d.graph), a::Around = Around(base, Vector{Int}()))
    found = Tuple{Proposal, Union{Nothing, Implementation}}[]
    (; proposed, fixing) = seen
    for i in implementations(d.target), x in Base.invokelatest(candidates, i, d.target, base, region.groups)
        q = proposal(x)
        q in proposed && continue
        push!(found, (q, i))
        push!(proposed, q)
        push!(fixing, fixes(q))
    end
    for q in joins(base, region.groups, a)
        q.group in fixing && continue
        push!(found, (q, nothing))
        push!(fixing, q.group)
    end
    foreach(q -> push!(found, (q, nothing)), shifted_maps(base, region.groups, a))
    if region.graph && any_recomputes_folds(d.target)
        for v in sort!(collect(recomputable_folds(d.graph, d.kept; pinned = d.pinned, forms, max_consumers = 8)))
            push!(found, (Recompute(v), nothing))
        end
    end
    for g in view(base.groups, region.groups)
        !locked_out(d, base, g) && !unlowered(d, base, g) && continue
        for v in recomputed_maps(base, g)
            Store(v) in proposed && continue
            push!(found, (Store(v), nothing))
            push!(proposed, Store(v))
        end
    end
    for v in revisited_maps(base, region.groups)
        Store(v) in proposed && continue
        push!(found, (Store(v), nothing))
        push!(proposed, Store(v))
    end
    measures(d) && foreach(((v, within, how),) -> push!(found, (Ride(v, within, how), nothing)), rides(base, region.values))
    region.graph && foreach(q -> push!(found, (q, nothing)), choices)
    found
end

"""
    region(d, p, was, known, failed, changed_forms) -> Region

Where an edit taken, which reached plan `p` from plan `was`, can have made
proposals not found before: the groups of `p` it made or reshaped, the
groups that read a value one of those owns and those that own a value one of
those reads, since a join and a recomputing of maps are each of a pair of
groups, and the groups with a failure recorded since proposals were last
found, where `failed`, the failures then, are fewer than the decider's now;
the values whose owner or storage it changed, whose rides read them, or
every value where it made or reshaped a recurrence's group, which each
value riding reads, or where the graphs number their values apart; and the graph where it changed the forms chosen
(`changed_forms`). `known` holds the plans' groups' identities (see
`identities!`).
"""
# Whether an implementation that failed to build a claim on `g` has no
# remaining non-failed claims on `g`: storing a map of `g` apart may let it
# claim the rest, whereas a group where that implementation still has a working
# claim (e.g. a smaller tile after a larger one spilled) needs no splitting.
function locked_out(d::Decider, p::Plan, g::Group)
    fs = failures(d, p, g)
    isempty(fs) && return false
    claims = priced!(d, p, g)
    any(f -> !any(o -> o.implementation !== nothing && label(o.implementation) == f.implementation && !haskey(d.failed, o.key), claims), fs)
end

function region(d::Decider, p::Plan, was::Plan, known, failed, changed_forms, a::Around = Around(p, Vector{Int}()))
    ids, after = identities!(known, p)
    ids_was, before = identities!(known, was)
    made = [k for k in eachindex(p.groups) if !(ids[k] in before)]
    removed = [j for j in eachindex(was.groups) if !(ids_was[j] in after)]
    groups = Set(made)
    for k in made
        foreach(v -> union!(groups, a.reading[v]), a.owned[k])
        foreach(v -> p.owner[v] == 0 || push!(groups, p.owner[v]), direct_reads(p.graph, p.groups[k]))
    end
    for j in removed
        foreach(v -> v <= length(p.owner) && p.owner[v] != 0 && push!(groups, p.owner[v]), direct_reads(was.graph, was.groups[j]))
    end
    if length(d.failed) > failed
        foreach(k -> locked_out(d, p, p.groups[k]) && push!(groups, k), eachindex(p.groups))
    end
    owner(q, ids_q, v) = q.owner[v] == 0 ? nothing : ids_q[q.owner[v]]
    # Two graphs of other lengths, a result copied in one form and not in
    # the other, number their values apart.
    values = changed_forms || length(p.stored) != length(was.stored) || any(k -> p.groups[k].kind isa RecurrenceKind, made) ? trues(length(p.stored)) :
        BitVector(p.stored[v] != was.stored[v] || owner(p, ids, v) != owner(was, ids_was, v) for v in eachindex(p.stored))
    Region(sort!(collect(groups)), values, changed_forms)
end

"""
    cover(decider) -> (plan, considered)

The planner's groups, with every fold stored, and the proposals: those
implementations make, the planner's own joins of a stored value into the
kernel that reads it, the planner's own recomputing of a fold where it is
read (see `recomputable_folds`), where an implementation recomputes folds,
its own storing apart of each map of a kernel that applies a function an
implementation cannot lower, or that a claim failed to build, and of each
map a fold's sweep recomputes at more positions than it has (see `Store`),
and each form of each site but the program's own (see `sites`). Proposals
are weighed against the plan they are found in (see `weigh!`) and taken
greedily by estimated gain, then by their values, each when its proposer
claims the group it forms (any claim, or the floor, for a join; a claim of
an implementation that recomputes folds, for a fold recomputed). Proposals
whose trials change groups alike (`edit_key`) are one edit in identical
layers: priced once, and taken together (see `take_in_order!`). After each
edit taken, the proposals of the plan it reached are found again, and those
not found before are weighed in it (see `refind!`): a form's own follow-ups,
or a map a fold's sweep recomputes only once the fold is, exist only after
the step that makes them. Every proposal compared is returned, taken or
not. Folds the decider pins are recomputed in every plan, and those it
keeps are not proposed.
"""
function cover(d::Decider)
    clock = mark()
    # The generator's plan (see `generator_plan`), with how it formed its
    # kernels: a trial forms again only those its proposals reach.
    based = Planned(d.graph, Inputs(d))
    cv = Covering(d, based, lap!(:cover_start, clock))
    search!(d, based.plan)
    cv.clock = lap!(:cover_search, cv.clock)
    proposed = proposals(d, based.plan, whole_plan(based.plan), cv.seen; forms = based.inputs.forms, choices = cv.choices, a = around(cv, based.plan, cv.taken))
    foreach(((q, _),) -> push!(cv.proposed, q), proposed)
    cv.clock = lap!(:cover_proposals, cv.clock)
    weigh!(cv, based, proposed)
    take_in_order!(cv)
    # A trial planned ahead and not used is waited for, so none outlives the
    # cover; one that failed was of a plan the cover did not price.
    foreach(t -> try wait(t) catch end, cv.spawned)
    lap!(:cover_loop, cv.clock)
    cv.current.plan, cv.considered
end

"""
A proposal weighed in the plan it was found in: its estimated gain there,
the implementation that proposes it, nothing for the planner's own, its key
and its edit there (see `proposal_key`, `edit_key`), and the identities of
the groups there that a change to its values could change (`neighbours`):
where a class taken since no longer forms one of them, it has moved, and is
priced again in the plan then current.
"""
struct Weighed
    gain::Float64
    proposal::Proposal
    implementation::Union{Nothing, Implementation}
    key::ProposalKey
    edit::String
    around::Vector{GroupIdentity}
end

"""
The cover as it goes: the decider, the generator's plan and what its
storing decided (`start`, against which a set is first tried, see
`forms_one_group`), the sites' forms as proposals (`choices`), found once;
the plan current and the proposals taken to reach it, in order; every
proposal compared, taken or not (`considered`), every proposal ever
found (`proposed`), what the generators of proposals have proposed (`seen`)
and the failures recorded when they last did (`failed`); those weighed and not yet taken or refused, in the
order they are taken in (`pending`), each class of them by its edit
(`classes`); the identities of the current plan's groups (`kept`); the
comparisons by key (`priced`), the plans' group identities (`known`), the
places of proposals (`places`) and each plan's neighbourhoods
(`arounds`); the trials planned ahead by key and every task spawned; and
the clock of the cover's sections.
"""
mutable struct Covering
    const d::Decider
    const based::Planned
    const start::NamedTuple
    const choices::Vector{Choose}
    current::Planned
    const taken::Vector{Proposal}
    const considered::Vector{Considered}
    const proposed::Set{Proposal}
    const refused_recomputes::Set{Int}
    const seen::Seen
    failed::Int
    const pending::Vector{Weighed}
    const classes::Dict{String, Vector{Weighed}}
    kept::Set{GroupIdentity}
    const priced::Dict{ProposalKey, Union{Nothing, Tuple{Comparison, Union{Nothing, Implementation}}}}
    const known::IdDict{Plan, Tuple{Vector{GroupIdentity}, Set{GroupIdentity}}}
    const places::Places
    const arounds::IdDict{Plan, Around}
    const followers::IdDict{IndexGraph, Vector{Vector{Int}}}
    const ahead::Dict{ProposalKey, Task}
    const searched_ahead::Set{ProposalKey}
    const spawned::Vector{Task}
    clock::Any
end

function Covering(d::Decider, based::Planned, clock)
    # What the starting plan stores: a set that does not form one group
    # there, where a trial would first form it, is not tried. A set holding a
    # pinned fold changes what is stored.
    start = based.storing
    base = based.plan
    known = IdDict{Plan, Tuple{Vector{GroupIdentity}, Set{GroupIdentity}}}()
    _, kept = identities!(known, base)
    Covering(d, based, start, sites(d.graph), based, Proposal[], Considered[], Set{Proposal}(), Set{Int}(), Seen(), length(d.failed), Weighed[], Dict{String, Vector{Weighed}}(),
        kept, Dict{ProposalKey, Union{Nothing, Tuple{Comparison, Union{Nothing, Implementation}}}}(),
        known, Places(), IdDict{Plan, Around}(), IdDict{IndexGraph, Vector{Vector{Int}}}(), Dict{ProposalKey, Task}(), Set{ProposalKey}(), Task[], clock)
end

# The neighbourhoods of plan `p`, reached by taking `taken`.
around(cv::Covering, p::Plan, taken) = get!(cv.arounds, p) do
    Around(p, inputs(cv.d, taken).fixed, get!(() -> graph_followers(p.graph), cv.followers, p.graph))
end

# Whether `set` forms one group in the starting plan, or holds a pinned fold.
function forms_one_group(cv::Covering, set)
    isdisjoint(set, cv.d.pinned) || return true
    try
        # Trials run on several threads at once, and forming fills the
        # kernels' caches as it goes: each its own, the ancestors
        # shared. One shared had its dictionaries written at once.
        unowned = zeros(Int, length(cv.start.stored))
        k = Kernels(cv.start.stored, unowned, Group[], cv.based.grounds.up, Dict{Int, Set{Int}}(), Dict{Term, Vector{Int}}(), DependsWalk(length(unowned)))
        fixed_group(cv.start.graph, cv.based.grounds.awaits, Plain(k), set)
        true
    catch e
        e isa NotAGroup || rethrow()
        false
    end
end

# The plan `current`, reached by `taken`, with `qs` taken after them (see
# `replanned_taking`); nothing where they cannot be taken together, or a
# set first tried does not form one group.
function trial(cv::Covering, current::Planned, taken, qs)
    tally!(:trials)
    nests_recompute(current, qs) && return nothing
    if isempty(taken)
        sets = inputs(cv.d, qs).fixed
        length(sets) == 1 && !forms_one_group(cv, only(sets)) && return nothing
    end
    replanned_taking(current, taken, qs)
end

# Whether stored value `u` read by group `g` (which is `cx.kernels.groups[gid]`)
# could become recomputable into `g` in pass 2 (conservative: returns `false`
# only when `u` is guaranteed to stay stored, so `g` is invariant across
# `trim_outputs!` and pass 2).
function may_recompute_into(grounds::Grounds, materialized::BitVector, cx::Forming, g::Group, gid::Int, u::Int)
    values = grounds.graph.values
    v = values[u]
    v.definition isa Pointwise && v.dims == g.domain || return false
    (u in grounds.results || materialized[u]) && return false
    ou = cx.kernels.owner[u]
    ou > 0 && stepwise(cx.kernels.groups[ou].kind) && return false
    pending = Int[u]
    seen = Set{Int}(u)
    while !isempty(pending)
        w = pop!(pending)
        for usr in grounds.users[w]
            grounds.live[usr] && !(usr in seen) || continue
            push!(seen, usr)
            ow = cx.kernels.owner[usr]
            if ow == gid
                continue
            elseif ow > 0
                return false
            elseif cx.kernels.stored[usr] || !(values[usr].definition isa Pointwise)
                return false
            else
                push!(pending, usr)
            end
        end
    end
    true
end

# Early rejection predicate for a `Recompute(v)` trial: if a newly formed group
# `g` recomputes `v`, is guaranteed invariant across output trimming and pass 2,
# and no implementation that recomputes folds claims it, then `recomputed_claimed`
# is guaranteed to return `false` on the completed plan. Capped to checking at
# most a few invariant groups so priceable trials pay no extra claim queries.
function recompute_rejector(d::Decider, v::Int)
    recomputing = [i for i in implementations(d.target) if Base.invokelatest(recomputes_folds, i, d.target)]
    target = d.target
    checked = Ref(0)
    function reject(grounds::Grounds, s, g::Group, cx::Forming)
        checked[] >= 4 && return false
        isempty(g.outputs) && length(g.reductions) == 1 || return false
        v in recomputed_in(g) || return false
        graph = grounds.graph
        gid = length(cx.kernels.groups)
        rs = get(() -> direct_reads(graph, g), cx.kernels.reads, gid)
        for u in rs
            may_recompute_into(grounds, s.materialized, cx, g, gid, u) && return false
        end
        checked[] += 1
        p_tmp = Plan(graph, cx.kernels.stored, Group[g], cx.kernels.owner)
        view = claim_view(p_tmp, g)
        !any(i -> !isempty(Base.invokelatest(claims, i, target, view)), recomputing)
    end
end

# Like `trial`, returning only the `Plan` (skipping formation recording).
function trial_plan(cv::Covering, current::Planned, taken, qs)
    tally!(:trials)
    nests_recompute(current, qs) && return nothing
    if isempty(taken)
        sets = inputs(cv.d, qs).fixed
        length(sets) == 1 && !forms_one_group(cv, only(sets)) && return nothing
    end
    reject = length(qs) == 1 && first(qs) isa Recompute ? recompute_rejector(cv.d, first(qs).value) : nothing
    replanned_plan_taking(current, taken, qs; reject)
end

# A trial's plan alone, which is what is priced: how it formed is kept only
# for the plans taken, which trials form near.
plan_of(p) = p === nothing ? nothing : p.plan

# Whether plan `p`, a trial of proposal `q` of `i`, is priced: its kind can
# be (`priceable`), and `i`, where `q` is an implementation's, claims it.
function can_price(cv::Covering, p, q, i)
    p === nothing && return false
    i === nothing || claimant(cv.d, p, q, i) !== nothing || return false
    priceable(cv.d, p, q)
end

# The comparison of trial `p` of `q` with plan `current`, and the
# implementation that claims its group; nothing where it is not priced.
function priced_plan(cv::Covering, p, current, q, i, can = can_price(cv, p, q, i))
    can || return nothing
    (compare(cv.d, p, current, cv.known), i === nothing ? nothing : claimant(cv.d, p, q, i))
end

"""
    weigh!(cv, at::Planned, proposed)

Weigh each of `proposed`, `(proposal, implementation)` pairs found in plan
`at`, against it, and add those priced to the cover's pending ones in order.
Proposals alike in `at` (`proposal_key`) are planned once, the trials side
by side on the threads there are: a trial is pure, and planning is most of
the cover's time. What the implementations offer for the groups of the
trials priced is found side by side too (see `offer!`), as a trial is priced
by the groups it differs in.
"""
function weigh!(cv::Covering, at::Planned, proposed)
    p = at.plan
    a = around(cv, p, cv.taken)
    keyed = [(q, i, proposal_key(p, a, q, cv.places)) for (q, i) in proposed]
    firsts = Dict{ProposalKey, Proposal}()
    foreach(((q, _, k),) -> get!(firsts, k, q), keyed)
    cv.clock = lap!(:cover_keys, cv.clock)
    planned = Dict(k => let before = copy(cv.taken)
        Threads.@spawn(trial_plan(cv, at, before, Proposal[q]))
    end for (k, q) in firsts)
    trials = Dict{ProposalKey, Union{Nothing, Plan}}(k => fetch_result(t) for (k, t) in planned)
    # Whether each trial can be priced, by its key's first proposal as it
    # is priced below.
    pricing = Dict{ProposalKey, Bool}()
    foreach(((q, i, k),) -> haskey(pricing, k) || (pricing[k] = can_price(cv, trials[k], q, i)), keyed)
    _, shared = identities!(cv.known, p)
    trial_groups = [(trials[k], g) for k in unique(k for (_, _, k) in keyed) if pricing[k]
        for (g, id) in zip(trials[k].groups, first(identities!(cv.known, trials[k]))) if !(id in shared)]
    offer!(cv.d, trial_groups)
    cv.clock = lap!(:cover_trials, cv.clock)
    search_ahead!(cv.d, trial_groups)
    measure_ahead!(cv, p, [trials[k] for k in unique(k for (_, _, k) in keyed) if pricing[k] && !haskey(cv.priced, k)])
    cv.clock = lap!(:cover_search_ahead, cv.clock)
    ranked = Tuple{Float64, Proposal, Union{Nothing, Implementation}, ProposalKey}[]
    for (q, i, k) in keyed
        pricing[k] || continue
        x = get!(() -> priced_plan(cv, trials[k], p, q, i, true), cv.priced, k)
        x === nothing || push!(ranked, (x[1].old - x[1].new, q, i, k))
    end
    cv.clock = lap!(:cover_pricing, cv.clock)
    edits = Dict{ProposalKey, String}()
    for (gain, q, i, k) in ranked
        edit = get!(() -> edit_key(cv.known, p, trials[k]), edits, k)
        push!(cv.pending, Weighed(gain, q, i, k, edit, [group_identity(p, p.groups[j]) for j in proposal_neighbours(p, a, q)]))
    end
    # In order of gain, then of values; those weighed before first where
    # alike.
    sort!(cv.pending; by = w -> (-w.gain, fixes(w.proposal)))
    empty!(cv.classes)
    foreach(w -> push!(get!(() -> Weighed[], cv.classes, w.edit), w), cv.pending)
    cv.clock = lap!(:cover_edits, cv.clock)
    nothing
end

# Whether a class taken changed a group around `w` since it was weighed.
moved(cv::Covering, w::Weighed) = any(id -> !(id in cv.kept), w.around)

# The key of `w`'s proposal in the current plan.
current_key(cv::Covering, w::Weighed) = proposal_key(cv.current.plan, around(cv, cv.current.plan, cv.taken), w.proposal, cv.places)

# Any `Recompute(v)` already proposed that was neither taken nor waiting as a
# positive-gain or moved proposal is staying stored: folds that read it, held
# back by `recomputable_folds` while it was still a candidate, can now be
# proposed with it kept and taken/pending recomputations pinned so they can
# compete before lower-gain stores materialize their outputs.
function refind_recomputes!(cv::Covering)
    any_recomputes_folds(cv.d.target) || return false
    taken = cv.current.inputs.recompute
    pending_recompute = Set(w.proposal.value for w in cv.pending
        if w.proposal isa Recompute && (w.gain > 0.0 || moved(cv, w)))
    refused = Set(q.value for q in cv.proposed
        if q isa Recompute && !(q.value in taken) && !(q.value in pending_recompute))
    (isempty(refused) || refused == cv.refused_recomputes) && return false
    empty!(cv.refused_recomputes)
    union!(cv.refused_recomputes, refused)
    folds = recomputable_folds(cv.current.storing, union(cv.d.kept, refused);
        pinned = union(cv.d.pinned, taken, pending_recompute), max_consumers = 8)
    fresh = Tuple{Proposal, Union{Nothing, Implementation}}[
        (Recompute(v), nothing) for v in sort!(collect(folds))
        if !(Recompute(v) in cv.proposed) && !nests_recompute(cv.current, Proposal[Recompute(v)])]
    isempty(fresh) && return false
    foreach(((q, _),) -> push!(cv.proposed, q), fresh)
    weigh!(cv, cv.current, fresh)
    true
end

"""
    take_in_order!(cv)

Take the pending classes in order, each where its first proposal is pending:
those of a class whose groups around are as they were weighed keep their
price, and those moved are priced again in the current plan, by the first
of them. The current plan changes only when a class is taken, and few are:
the trials of the moved classes ahead are planned side by side against it,
and priced in order as they come. Those planned ahead of a class taken were
planned against a plan no longer current, and are not used. After a class
is taken, proposals are found again (see `refind!`).
"""
function take_in_order!(cv::Covering)
    while true
        while refind_recomputes!(cv); end
        isempty(cv.pending) && break
        class = pop!(cv.classes, first(cv.pending).edit)
        plan_ahead!(cv, class)
        search_moved_ahead!(cv, class)
        filter!(w -> w.edit != first(class).edit, cv.pending)
        was = cv.current
        taking = Considered[]
        for part in (filter(w -> !moved(cv, w), class), filter(w -> moved(cv, w), class))
            isempty(part) && continue
            w = first(part)
            x = moved(cv, w) ? price_ahead(cv, w) : cv.priced[w.key]
            x === nothing && continue
            c, j = x
            cs = [Considered(v.proposal, j, c, cheaper(c)) for v in part]
            cheaper(c) ? append!(taking, cs) : append!(cv.considered, cs)
        end
        isempty(taking) && continue
        take_class!(cv, taking)
        cv.kept = last(identities!(cv.known, cv.current.plan))
        cv.current === was && continue
        empty!(cv.ahead)
        empty!(cv.searched_ahead)
        cv.clock = lap!(:cover_loop, cv.clock)
        refind!(cv, was)
    end
end

# Take the proposals of one class, `taking`, each compared cheaper: together
# where they form a plan together, and otherwise one at a time, each
# compared with the plan as it then is; one that no longer forms a group is
# not compared.
function take_class!(cv::Covering, taking)
    p = trial(cv, cv.current, cv.taken, Proposal[c.proposal for c in taking])
    if p === nothing || !all(c -> can_price(cv, p.plan, c.proposal, c.implementation), taking)
        for t in taking
            p = trial(cv, cv.current, cv.taken, Proposal[t.proposal])
            can_price(cv, plan_of(p), t.proposal, t.implementation) || continue
            c = compare(cv.d, p.plan, cv.current.plan, cv.known)
            push!(cv.considered, Considered(t.proposal, t.implementation, c, cheaper(c)))
            cheaper(c) && (cv.current = p; push!(cv.taken, t.proposal))
        end
    else
        cv.current = p
        append!(cv.considered, taking)
        append!(cv.taken, [c.proposal for c in taking])
    end
    nothing
end

# Plan side by side, against the current plan, the trial of the first moved
# proposal of each of the classes from `class` on, as many as there are
# threads, that is not priced or planned already.
function plan_ahead!(cv::Covering, class)
    upcoming = [class]
    for w in cv.pending
        length(upcoming) >= Threads.nthreads() && break
        any(c -> first(c).edit == w.edit, upcoming) || push!(upcoming, cv.classes[w.edit])
    end
    for later in upcoming
        k = findfirst(w -> moved(cv, w), later)
        k === nothing && continue
        q = later[k].proposal
        key = current_key(cv, later[k])
        (haskey(cv.priced, key) || haskey(cv.ahead, key)) && continue
        t = let p = cv.current, before = copy(cv.taken)
            Threads.@spawn trial_plan(cv, p, before, Proposal[q])
        end
        cv.ahead[key] = t
        push!(cv.spawned, t)
    end
end

# The comparison of moved `w`'s trial with the current plan, by its key there.
function price_ahead(cv::Covering, w::Weighed)
    get!(cv.priced, current_key(cv, w)) do
        t = pop!(cv.ahead, current_key(cv, w), nothing)
        p = t === nothing ? trial_plan(cv, cv.current, cv.taken, Proposal[w.proposal]) : fetch_result(t)
        priced_plan(cv, p, cv.current.plan, w.proposal, w.implementation)
    end
end

"""
    refind!(cv, was)

The proposals of the current plan not found before, weighed in it (see
`weigh!`), found in the region the edit that reached it from `was`
changed (see `region`): elsewhere
the plan is as it was, and so are its proposals. Proposals are data, so
one found again in a plan an edit taken changed is the one found before,
which keeps its weighing and is priced again where it moved. Crosschecking,
those found over the whole plan are compared with them.
"""
function refind!(cv::Covering, was)
    p, forms = cv.current.plan, cv.current.inputs.forms
    a = around(cv, p, cv.taken)
    forms != was.inputs.forms && empty!(cv.refused_recomputes)
    within = region(cv.d, p, was.plan, cv.known, cv.failed, forms != was.inputs.forms, a)
    crosscheck = crosschecking() ? copy(cv.seen) : nothing
    found = proposals(cv.d, p, within, cv.seen; forms, choices = cv.choices, a)
    cv.failed = length(cv.d.failed)
    cv.clock = lap!(:cover_proposals, cv.clock)
    fresh = filter(((q, _),) -> !(q in cv.proposed), found)
    if crosscheck !== nothing
        everywhere = filter(((q, _),) -> !(q in cv.proposed), proposals(cv.d, p, whole_plan(p), crosscheck; forms, choices = cv.choices, a))
        Set(first.(everywhere)) == Set(first.(fresh)) ||
            error("the proposals found in the region an edit changed differ from those found in the whole plan: ",
                setdiff(Set(first.(everywhere)), Set(first.(fresh))), " found in the whole plan alone")
    end
    isempty(fresh) && return nothing
    foreach(((q, _),) -> push!(cv.proposed, q), fresh)
    weigh!(cv, cv.current, fresh)
end

# The groups by which the trials of a plan that are priced differ from it,
# searched together as the starting plan's are, by a decider that measures:
# each stage's kernels compile side by side for every trial, rather than group
# by group as each trial is priced.
search_ahead!(d::Decider, trial_groups) = times_claims(d) ? search_groups!(d, trial_groups) : nothing

# Build, in one burst, the unmeasured choices of every comparison of `p` with
# a plan in `trials` that `compare` will measure (`comparison_measured`),
# rather than building one comparison's 1–3 kernels at a time inside
# `measure_sides!`.
function measure_ahead!(cv::Covering, p::Plan, trials)
    d = cv.d
    (times_claims(d) && !isempty(trials)) || return nothing
    pending = Tuple{Plan, Group, Choice}[]
    for b in trials
        b === nothing && continue
        append!(pending, comparison_measured(d, b, p, cv.known))
    end
    build_unmeasured!(d, pending)
    nothing
end

# Fixed batch size for `search_moved_ahead!`, independent of `Threads.nthreads()`
# so which moved classes are searched together (and therefore what enters
# `d.record` before later comparisons) does not depend on thread count.
const MOVED_BATCH = 8

# When `take_in_order!` reaches a moved class with non-positive original gain,
# batch `search_ahead!` and `measure_ahead!` across a fixed window of upcoming
# moved classes with non-positive gain so their groups compile side by side
# rather than sequentially through `price_ahead`.
function search_moved_ahead!(cv::Covering, class)
    times_claims(cv.d) || return nothing
    first(class).gain <= 0.0 || return nothing
    k0 = findfirst(w -> moved(cv, w), class)
    k0 === nothing && return nothing
    key0 = current_key(cv, class[k0])
    (key0 in cv.searched_ahead || haskey(cv.priced, key0)) && return nothing
    upcoming = [class]
    for w in cv.pending
        length(upcoming) >= MOVED_BATCH && break
        w.gain <= 0.0 || continue
        any(c -> first(c).edit == w.edit, upcoming) && continue
        c = cv.classes[w.edit]
        any(u -> moved(cv, u), c) && push!(upcoming, c)
    end
    length(upcoming) > 1 || return nothing
    p = cv.current.plan
    _, shared = identities!(cv.known, p)
    tasks = Tuple{Proposal, Union{Nothing, Implementation}, Task}[]
    seen = Set{ProposalKey}()
    for later in upcoming
        k = findfirst(w -> moved(cv, w), later)
        k === nothing && continue
        w = later[k]
        key = current_key(cv, w)
        (key in seen || key in cv.searched_ahead || haskey(cv.priced, key)) && continue
        push!(seen, key)
        push!(cv.searched_ahead, key)
        t = get!(cv.ahead, key) do
            t = let cur = cv.current, before = copy(cv.taken), q = w.proposal
                Threads.@spawn plan_of(trial(cv, cur, before, Proposal[q]))
            end
            push!(cv.spawned, t)
            t
        end
        push!(tasks, (w.proposal, w.implementation, t))
    end
    ready = Plan[]
    for (q, i, t) in tasks
        b = fetch_result(t)
        can_price(cv, b, q, i) && push!(ready, b)
    end
    length(ready) > 1 || return nothing
    trial_groups = [(b, g) for b in ready for (g, id) in zip(b.groups, first(identities!(cv.known, b))) if !(id in shared)]
    search_ahead!(cv.d, trial_groups)
    measure_ahead!(cv, p, ready)
    nothing
end

each_value_fixed_once(proposals) = allunique(Iterators.flatten(fixes(x) for x in proposals))

"""
    plan_taking(d, proposals) -> Plan or nothing

The plan with `proposals` taken, in order (see `inputs`): the cover's trial
of them, and the plan it reached when they are those it took. Nothing where
two share a value or a set does not form one group.
"""
function plan_taking(d::Decider, proposals)
    each_value_fixed_once(proposals) || return nothing
    i = inputs(d, proposals)
    try
        plan(d.graph; fixed = i.fixed, i.recompute, i.store, i.ride, i.forms)
    catch e
        e isa NotAGroup || rethrow()
        nothing
    end
end

"""
    replanned_taking(current::Planned, taken, proposals) -> Planned or nothing

The plan `current`, which has `taken` taken, with `proposals` taken after
them, formed near it (see `replanned`); as `plan_taking`, nothing where two
share a value or a set does not form one group.
"""
function replanned_taking(current::Planned, taken, proposals)
    each_value_fixed_once(Iterators.flatten((taken, proposals))) || return nothing
    try
        replanned(current, change(proposals))
    catch e
        e isa NotAGroup || rethrow()
        nothing
    end
end

function replanned_plan_taking(current::Planned, taken, proposals; reject = nothing)
    each_value_fixed_once(Iterators.flatten((taken, proposals))) || return nothing
    try
        replanned_plan(current, change(proposals); reject)
    catch e
        e isa NotAGroup || rethrow()
        nothing
    end
end

function explain(io::IO, p::Plan, c::Considered)
    t = c.comparison
    μs(x) = string(round(1.0e6 * x; sigdigits = 3), " μs")
    times = c.accepted ? (t.new, t.old) : (t.old, t.new)
    why = string(" (the kernels that differ: ", μs(times[1]), " against ", μs(times[2]), ", ", t.how, ")")
    explain(io, c.proposal, c, why)
    nothing
end

# The maps a group recomputes where it reads them: the unstored maps its
# members read, directly or through other values it recomputes.
function recomputed_maps(p::Plan, g::Group)
    found, pending, seen = Int[], members(g), Set(members(g))
    while !isempty(pending)
        for o in operands(p.graph.values[pop!(pending)].definition), r in read_values(o)
            r in seen && continue
            push!(seen, r)
            p.stored[r] && continue
            p.graph.values[r].definition isa Pointwise && push!(found, r)
            push!(pending, r)
        end
    end
    sort!(found)
end

# Whether `g` applies a function an implementation the target uses cannot lower,
# cached per canonical group structure.
function unlowered(d::Decider, p::Plan, g::Group)
    get!(d.unlowered, option_key(d, p, g)) do
        view = claim_view(p, g)
        any(subterms(Term[view.terms[m] for m in members(view)]; nested = true)) do t
            t isa Apply && any(i -> !Base.invokelatest(lowers, i, d.target, t, view), implementations(d.target))
        end
    end
end

any_recomputes_folds(target) = any(i -> Base.invokelatest(recomputes_folds, i, target), implementations(target))

recomputed_in(g; nested = true) =
    Set(t.value for m in members(g) if haskey(g.terms, m) for t in subterms((g.terms[m],); nested) if t isa Recomputed)

# The starting plan: the program as written, every fold stored but those
# the decider pins to be recomputed.
generator_plan(d::Decider) = plan(d.graph; recompute = d.pinned, ride = d.rides)

# Whether every kernel of `p` that recomputes fold `v` is claimed by an
# implementation that recomputes folds on the decider's target: among the
# claims the implementations offer for its group (see `Offered`), which the
# plan's price is found from too.
function recomputed_claimed(d::Decider, p::Plan, v)
    recomputing = [i for i in implementations(d.target) if Base.invokelatest(recomputes_folds, i, d.target)]
    all(p.groups) do g
        v in recomputed_in(g) || return true
        any(((i, _, _, _),) -> i in recomputing, offered!(d, p, g).said)
    end
end

# The implementation that claims the groups a proposal of `i` forms (see
# `claimed`): `i`, or nothing.
function claimant(d::Decider, p::Plan, q, i)
    for set in claimed(q)
        v = first(set)
        p.owner[v] == 0 && return nothing
        isempty(Base.invokelatest(claims, i, d.target, group_view(p, p.groups[p.owner[v]]))) && return nothing
    end
    i
end
