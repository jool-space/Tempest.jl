# What the cover proposes: changes to what the planner is given, each kind
# defined here with all the cover and its decisions ask of it. An
# implementation's candidate is one or several sets of values, a group each
# (`Candidate`); the planner's own proposals join a stored value into the
# group of a kernel that reads it (`Join`), recompute a fold where it is
# read (`Recompute`) or maps in the one kernel that reads them
# (`RecomputeMaps`), store a map apart (`Store`), sum as a recurrence's
# steps run what they compute (`Ride`), and compute a site in another form
# than the program's own (`Choose`). A proposal is data, the values it is
# about by their places in the program's index graph, equal and hashed by
# what it holds.
#
# Each kind answers: what it changes of what the planner is given
# (`change`), from which the plan with it taken follows and nothing in the
# planner names a kind; the values it is about, which no other proposal
# taken with it may be about (`fixes`); its part of the key that tells
# proposals alike in identical layers (`key_text`); whether a plan with it
# taken can be priced (`priceable`); and how `explain` says it was taken
# (`explain`).

"A change the cover proposes to what the planner is given (see the kinds above)."
abstract type Proposal end

Base.:(==)(a::P, b::P) where {P <: Proposal} = all(f -> getfield(a, f) == getfield(b, f), fieldnames(P))
Base.hash(q::Proposal, h::UInt) = foldl((h, f) -> hash(getfield(q, f), h), fieldnames(typeof(q)); init = hash(typeof(q), h))

# What the planner is given (see `Inputs`) as decider `d` gives it: the folds
# it pins recomputed, the sums it was given riding.
Inputs(d::Decider) = Inputs(; recompute = d.pinned, ride = d.rides)

"What proposals taken in order change of what the planner is given."
change(proposals::AbstractVector) = foldl((i, q) -> merge(i, change(q)), proposals; init = Inputs())

"What decider `d`'s planner is given with `proposals` taken, in order."
inputs(d::Decider, proposals) = merge(Inputs(d), change(proposals))

"""
The values a proposal is about: the sets it fixes as groups, the fold or the
maps it recomputes, the map it stores apart, or the sum riding steps. No two
proposals taken together are about one value.
"""
function fixes end

# A plan with a proposal taken is priced unless its kind says otherwise.
priceable(::Decider, ::Plan, ::Proposal) = true

"""
An implementation's candidate: sets of values, each to form a group, one
set or several apart, proposed as one (see `candidates`), which the
implementation claims; and the maps the groups read, stored rather than
computed where they read them (`stored`), as a library's product reads its
factors where the program computes them in the product's kernel, each kept
a group of its own, which nothing claims (see `claimed`). Proposed
together, since neither alone forms the groups the implementation claims.

A trial is the plan the partition makes given what the proposals change
(see `replanned`), and a stored map left to the partition joins a kernel
that reads what it reads, as an epilogue: the 4B's gated norm, stored for
cuBLAS's output projection, joined the `in_proj_z` product it reads, which
cuBLAS then claimed no longer, and the trial took 168.8 μs against 131.8
where the norm kept apart takes 84. A candidate says what it means, the
product apart from what computes its factors.
"""
struct Candidate <: Proposal
    sets::Vector{Vector{Int}}
    stored::Vector{Int}
end

Candidate(sets) = Candidate(sets, Int[])

change(q::Candidate) = Inputs(; fixed = [q.sets; [[v] for v in q.stored]], store = q.stored)
fixes(q::Candidate) = [reduce(vcat, q.sets); q.stored]
function key_text(io, p::Plan, q::Candidate)
    length(q.sets) > 1 && print(io, " || apart ", join((join(map(v -> "%$v", set), " ") for set in q.sets), " | "))
    for v in q.stored
        d = p.graph.values[v].definition
        print(io, " || storing ", describe(d), " ")
        join(io, (sprint(show_operand, o) for o in operands(d)), ", ")
    end
end
function explain(io, q::Candidate, c, why)
    sets = join((join(map(v -> "%$v", set), " ") for set in q.sets), ", ")
    what = length(q.sets) > 1 ? "candidates " * sets * ", one kernel each," : "candidate " * sets
    stored = isempty(q.stored) ? "" : string(", ", join(map(v -> "%$v", q.stored), " "), " stored apart to be read as its factors,")
    c.accepted && println(io, what, " from ", label(c.implementation), stored, " replaces the generator's grouping", why)
end

"""
The sets a proposal fixes that its implementation claims, each a group of
its own in its trial: every set it fixes, but for a candidate's kept apart.
"""
claimed(q::Proposal) = change(q).fixed
claimed(q::Candidate) = q.sets

# An implementation's candidate as `candidates` returns it: a set of values,
# or several sets, or a proposal.
proposal(q::Proposal) = q
proposal(set::AbstractVector{<:Integer}) = Candidate([collect(Int, set)])
proposal(sets::AbstractVector) = Candidate([collect(Int, set) for set in sets])

"A stored value joined into the group of a kernel that reads it: a proposal of the planner's own."
struct Join <: Proposal
    value::Int
    group::Vector{Int}
end

change(q::Join) = Inputs(; fixed = [q.group])
fixes(q::Join) = q.group
key_text(io, ::Plan, q::Join) = print(io, " || join %", q.value)
explain(io, q::Join, c, why) =
    c.accepted && println(io, "%", q.value, " joins the kernel of %", first(v for v in q.group if v != q.value), ", which reads it", why)

"""
A fold recomputed where it is read instead of stored: a proposal of the
planner's own, priced where every kernel that recomputes it is claimed by an
implementation that recomputes folds.
"""
struct Recompute <: Proposal
    value::Int
end

change(q::Recompute) = Inputs(; recompute = (q.value,))
fixes(q::Recompute) = [q.value]
key_text(io, ::Plan, ::Recompute) = print(io, " || recompute")
priceable(d::Decider, p::Plan, q::Recompute) = recomputed_claimed(d, p, q.value)
explain(io, q::Recompute, c, why) = c.accepted && println(io, "%", q.value, " is recomputed where it is read", why)

# The folds that can be recomputed where they are read, as proposals for the
# cover (see `Recompute`): a fold that is not a result, an index of a gather,
# or in `kept`, whose every reader through maps is a fold over another domain,
# or over the same extents reading it elsewhere than where its group keeps it,
# as attention reads its scores when the features are as many as the keys (a
# fold that reads it there joins its group as a later phase instead). A fold
# recomputed inside a reader's sweep, at positions that move along its own
# reduced axes, does not recompute such a fold in turn: nested sweeps multiply
# the work past what a plan should price. Folds in `pinned`, recomputed
# already, are not proposed and nest as the selected do; folds in `kept`,
# stored, are not proposed and nest nothing. Counted as recomputed, the
# projections a training step's update replaces in place, which stay stored,
# kept attention's scores and their gradient from the proposals, and GPT-2's
# layer stored both, 201 MB each: 19.1 ms a layer's step, against 12.4 with
# both recomputed.
# Whether recomputing pays is the cover's decision, by cost.
recomputable_folds(graph::IndexGraph, kept = Set{Int}(); pinned = Set{Int}(), forms = Dict{Int, Int}(), max_consumers::Int = typemax(Int)) =
    recomputable_folds(storing(graph; forms), kept; pinned, max_consumers)

function recomputable_folds(s::NamedTuple, kept = Set{Int}(); pinned = Set{Int}(), max_consumers::Int = typemax(Int))
    graph, results, materialized = s.graph, s.results, s.materialized
    values = graph.values
    users = s.resolution.users
    selected = Set{Int}()
    sweeping = Set{Int}()
    for u in pinned
        u <= length(values) && values[u].definition isa Reduction || continue
        cs = fold_consumers(values, users, results, materialized, u; limit = max_consumers)
        (cs === nothing || !fold_hoisted(values, cs)) && push!(sweeping, u)
    end
    for v in eachindex(values)
        d = values[v].definition
        s.live[v] && d isa Reduction && !(v in results) && !materialized[v] && !(v in kept) && !(v in pinned) || continue
        consumers = fold_consumers(values, users, results, materialized, v; limit = max_consumers)
        consumers !== nothing && !isempty(consumers) || continue
        own = Tuple(var(k) for k in eachindex(d.iteration) if !(k in d.reduced))
        reads_elsewhere = all(((u, at),) -> values[u].definition.iteration != d.iteration || at != own, consumers)
        reads_elsewhere || continue
        hoisted = fold_hoisted(values, consumers)
        # Non-hoisted `Relative` (online-softmax) folds are kept stored: inner
        # recomputed folds do not run `live_steps` mask early-exit, and at small
        # extents eliminating a launch can price/measure cheaper at full extent
        # while dropping early exit and repeating the softmax per consumer tile.
        hoisted || (!(d.fold isa Relative) && !recomputes(values, v, sweeping, results, materialized) &&
            !any(u -> u > v && recomputes(values, u, (v,), results, materialized), sweeping)) || continue
        push!(selected, v)
        hoisted || push!(sweeping, v)
    end
    selected
end

fold_hoisted(values, consumers) =
    all(((u, at),) -> !any(k -> any(e -> mentions(e, k), at), values[u].definition.reduced), consumers)

# Whether adding `qs`'s `Recompute` proposals on top of `current` would make a
# non-hoisted recomputed fold read another non-hoisted recomputed fold through
# unstored maps (a nested sweep, as `recomputable_folds` excludes for batch sets).
function nests_recompute(current::Planned, qs)
    added = Int[q.value for q in qs if q isa Recompute]
    isempty(added) && return false
    already = current.inputs.recompute
    isempty(already) && length(added) == 1 && return false
    s = current.storing
    values, users, results, materialized = s.graph.values, s.resolution.users, s.results, s.materialized
    function hoisted(v)
        consumers = fold_consumers(values, users, results, materialized, v)
        consumers !== nothing && fold_hoisted(values, consumers)
    end
    sweeping_added = Set(v for v in added if v <= length(values) && values[v].definition isa Reduction && !hoisted(v))
    isempty(sweeping_added) && return false
    sweeping_already = Set(r for r in already if r <= length(values) && values[r].definition isa Reduction && !hoisted(r))
    all_sweeping = union(sweeping_already, sweeping_added)
    for v in sweeping_added
        others = setdiff(all_sweeping, (v,))
        !isempty(others) && recomputes(values, v, others, results, materialized) && return true
    end
    for r in sweeping_already
        recomputes(values, r, sweeping_added, results, materialized) && return true
    end
    false
end

# The folds fold `v` reaches through maps, with the index at which each reads
# it; nothing when a reader is neither, or when `v` fans out through maps into
# more than `limit` distinct consumer folds (e.g. a residual stream spanning a
# stack of layers, where recomputing `v` would unstore the stream and cascade
# across the stack).
function fold_consumers(values, users, results, materialized, v; limit::Int = typemax(Int))
    consumers = Tuple{Int, Tuple{Vararg{Affine}}}[]
    seen_folds = Set{Int}()
    pending = [(u, v, identity_index(values[v].dims)) for u in unique(users[v])]
    # Each reader at each index once: maps reading v along many paths,
    # as a gated update's step reads its state thrice, are as many.
    seen = Set(pending)
    while !isempty(pending)
        u, w, index = pop!(pending)
        du = values[u].definition
        domain = iteration_domain(values[u])
        for o in reads(du)
            o.value == w || continue
            at = substituted(index, o.index, domain)
            if du isa Reduction
                push!(consumers, (u, at))
                push!(seen_folds, u)
                length(seen_folds) > limit && return nothing
            elseif du isa Pointwise && !(u in results) && !materialized[u]
                for x in unique(users[u])
                    (x, u, at) in seen || (push!(seen, (x, u, at)); push!(pending, (x, u, at)))
                end
            else
                return nothing
            end
        end
    end
    consumers
end

# Whether fold `v` reads a fold of `selected` through maps that stay unstored.
# A map among `selected`, one the partition recomputes in the backward, is
# walked through like any other, since recomputing it nests no sweep. Taken
# for a fold, the widening of BFloat16 attention's rounded output, which its
# output's gradient reads, kept the sum over features of the probabilities'
# gradient from the proposals, and the training step stored that sum, as
# large as the scores: 1114 μs at TF32, against 777 proposed.
function recomputes(values, v, selected, results, materialized)
    pending, seen = [v], Set([v])
    while !isempty(pending)
        for o in reads(values[pop!(pending)].definition)
            u = o.value
            u in selected && values[u].definition isa Reduction && return true
            values[u].definition isa Pointwise && !(u in results) && !materialized[u] && !(u in seen) || continue
            push!(seen, u)
            push!(pending, u)
        end
    end
    false
end

"""
The maps a kernel stores, recomputed in the one kernel that reads them: a
proposal of the planner's own, for a kernel of maps another reads at shifted
positions, as a stencil reads its neighbours. A map read once at each
position is recomputed by its reader already (see `recomputable`); read at
several, it is stored, and the kernel that stores it costs a launch and a
round trip through memory where recomputing it costs a few operations at
each position read.
"""
struct RecomputeMaps <: Proposal
    values::Vector{Int}
end

change(q::RecomputeMaps) = Inputs(; recompute = q.values)
fixes(q::RecomputeMaps) = q.values
key_text(io, ::Plan, ::RecomputeMaps) = print(io, " || recompute maps")
explain(io, q::RecomputeMaps, c, why) =
    c.accepted && println(io, join(map(v -> "%$v", q.values), " "), " are recomputed in the kernel that reads them", why)

"""
A map stored apart rather than recomputed in the kernels that read it: a
proposal of the planner's own, for each map of a kernel that applies a scalar
function an implementation cannot lower (see `lowers`), or that a claim
failed to build, and for each map a fold's sweep recomputes at more
positions than it has (see `revisited_maps`). Stored apart, the map is
computed once, outside the kernels that read it: the rest of such a kernel
may be claimed, and a sweep reads the map where it computed it at each
block.
"""
struct Store <: Proposal
    value::Int
end

change(q::Store) = Inputs(; store = (q.value,))
fixes(q::Store) = [q.value]
# A stored map is inlined in the terms of the groups it reaches: its
# definition tells it from the group's other maps.
function key_text(io, p::Plan, q::Store)
    d = p.graph.values[q.value].definition
    print(io, " || store ", describe(d), " ")
    join(io, (sprint(show_operand, o) for o in operands(d)), ", ")
end
explain(io, q::Store, c, why) = c.accepted && println(io, "%", q.value, " is stored apart rather than recomputed where it is read", why)

"""
A value computed from a recurrence's steps, computed as they run rather
than after them from what they store (see `riding`): a proposal of the
planner's own. A sum over the steps adds each step's part as the steps run,
priced where the recurrence's step can be planned, since only the steps run
a step at a time add it: the steps compute each part where its operands are
fresh, and store only what else reads them; the sum after the steps reads
every step's, as a neural ODE's weight gradients read every evaluation's
activations. Small steps run fastest summed after, in a few kernels; large
ones, read once. A value along the steps, or of their last, is written by
the steps as they compute it, as a recurrent network's output at each step
and its state after the last are: what it reads of the steps need not be
stored for it, the states of every step among them where nothing else reads
them. A product a step computes once a step may run fastest after the steps
instead, over all of them at once. It is about what its steps compute for
the value too (`within`), which nothing else reads: a proposal taken with it
that made a kernel of one of them would make one whose work nothing reads,
beside the steps computing it. How it meets the steps is `how` (see
`Meeting`).
"""
struct Ride <: Proposal
    value::Int
    within::Vector{Int}
    how::Meeting
end

change(q::Ride) = Inputs(; ride = (q.value,))
fixes(q::Ride) = [q.value; q.within]
key_text(io, ::Plan, q::Ride) = print(io, " || ride ", q.how)
# A recurrence a sum rides runs only a step at a time.
function priceable(d::Decider, p::Plan, q::Ride)
    g = p.groups[p.owner[q.value]]
    isempty(g.reductions) || stepped_plan(d, p, g) !== nothing
end
explain(io, q::Ride, c, why) = println(io, "%", q.value, ridden(q.how, c.accepted), why)

# How `explain` words a ride, taken or not.
ridden(::Summed, accepted) =
    accepted ? " is summed as the steps of the recurrence it reads run" : " is summed after the steps of the recurrence it reads"
ridden(::Along, accepted) = accepted ? " is computed at each step of the recurrence it reads, as the steps run" :
    " is computed after the steps of the recurrence it reads, from what they store"
ridden(::AtLast, accepted) = accepted ? " is computed at the last step of the recurrence it reads, as the steps run" :
    " is computed after the steps of the recurrence it reads, from what the last stores"

# Whether `plan` is offered value `r` riding the steps as `how` says: a sum
# wherever it is; a member of the steps where a kernel of its own stores it,
# since only there does riding spare what it reads of the steps their
# storage.
offered(::Summed, p::Plan, r) = true
offered(::Union{Along, AtLast}, p::Plan, r) = p.owner[r] > 0 && p.stored[r]

"""
    riding_values(plan) -> values
    riding_sums(plan) -> values

The values of `plan` that could ride the steps of one of its recurrences:
computed apart from them, along them, at their last or over them, reading
the recurrence's cycle through values only they read (see `riding`), each
once; and of those, the sums over the steps.
"""
riding_values(p::Plan) = [r for (r, _, _) in rides(p)]
riding_sums(p::Plan) = [r for (r, _, how) in rides(p) if folded(how)]

# Each value of `plan` that could ride the steps of one of its recurrences,
# with the values the steps would compute for it, which nothing else reads,
# and how it meets the steps, where it is offered (see `offered`); of the
# values `among` holds alone, where given. Whether a value rides reads the
# graph, the recurrence's group, and the value's own owner and storage.
function rides(p::Plan, among = trues(length(p.graph.values)))
    graph = p.graph
    values = graph.values
    live = planned_live(p)
    found = Tuple{Int, Vector{Int}, Meeting}[]
    taken = Set{Int}()
    users, feeds = readers(graph), feeding(graph)
    # Each recurrence as its group holds it (see `Recurring`), in the order
    # of their states, as the graph's are found (see `recurrences`).
    stepping = sort!([k for (k, g) in enumerate(p.groups) if g.kind isa RecurrenceKind]; by = k -> first(p.groups[k].kind.recurring.cycle.states))
    for k in stepping
        recurrence = p.groups[k].kind.recurring.cycle
        after = (maximum(recurrence.from) + 1):length(values)
        any(r -> among[r], after) || continue
        reaching = reaching_from(graph, recurrence.values, users, feeds)
        # What a value reads between it and the cycle only it reads: a value
        # one of whose operands a later one reads too rides nothing, as each
        # layer after a recurrence's reads the one before.
        (; inside, reaches, users) = reaching
        apart(r) = all(o -> all(x -> !reaches[x] || x in inside || all(u -> u <= r || !live[u], users[x]), read_values(o)),
            operands(values[r].definition))
        for r in after
            among[r] && p.owner[r] != k && !(r in taken) && reaches[r] && apart(r) || continue
            rider = riding(graph, live, recurrence, r, reaching)
            rider !== nothing && offered(rider.how, p, r) || continue
            push!(found, (r, rider.between, rider.how))
            push!(taken, r)
        end
    end
    found
end

"""
A site computed in its form `form` rather than the program's own (see
`OneOf`), the forms of law `law`: a proposal of the planner's own, for each
form of each site but the program's own (see `sites`), and where a form holds
maps a fold's sweep recomputes across extra axes, a companion proposal that
stores the narrowest map of each cast chain apart (`store`) alongside choosing
the form. It is about the values of the forms it leaves unchosen, which no
plan with it taken computes, and any maps it stores, so that no proposal about
one of them is taken with it, and the values of the form it chooses are any
other proposal's to be about. The values only it computes (`chosen`) are its
key's, as a stored map's definition is a storing's.
"""
struct Choose <: Proposal
    site::Int
    form::Int
    law::String
    chosen::Vector{Int}
    unchosen::Vector{Int}
    store::Vector{Int}
end

Choose(site, form, law, chosen, unchosen) = Choose(site, form, law, chosen, unchosen, Int[])

change(q::Choose) = Inputs(; forms = (q.site => q.form,), store = q.store)
fixes(q::Choose) = isempty(q.store) ? q.unchosen : [q.unchosen; q.store]
function key_text(io, ::Plan, q::Choose)
    print(io, " || form ", q.form, " of ", q.law, " computing ", join(map(v -> "%$v", q.chosen), " "))
    isempty(q.store) || print(io, " || storing ", join(map(v -> "%$v", q.store), " "))
end
function explain(io, q::Choose, c, why)
    stored = isempty(q.store) ? "" : string(", storing ", join(map(v -> "%$v", q.store), " "), " apart")
    c.accepted && println(io, "site ", q.site, " is computed in form ", q.form, " of ", q.law, " rather than the program's own", stored, why)
end

# The narrowest unstored non-cast map of each cast chain inside `chosen` that a
# fold in `chosen` recomputes across extra axes (see `revisited_maps`): stored
# alongside choosing the form so the cover can weigh a form whose folds read an
# expensive activation (such as a bucketed MoE's gated activation) in one step,
# rather than losing to a greedy `Store` in the program's own form before the
# chosen form can store its own activation.
function revisited_in_form(graph::IndexGraph, chosen::Vector{Int}, of_positions::BitVector)
    values = graph.values
    in_form = Set(chosen)
    uses = Dict{Int, Int}()
    gathered = Set{Int}()
    for id in chosen
        d = values[id].definition
        for o in unique(operands(d))
            o isa Read && o.value in in_form && (uses[o.value] = get(uses, o.value, 0) + 1)
        end
        for o in operands(d), r in gathered_values(o)
            r in in_form && push!(gathered, r)
        end
        d isa Keyed && d.into !== nothing && foreach(r -> r in in_form && push!(gathered, r), read_values(d.into))
        d isa Crossed && (d.operand.value in in_form && push!(gathered, d.operand.value); push!(gathered, id))
    end
    unstored_map(v) = v in in_form && values[v].definition isa Pointwise && !(v in gathered) &&
        !fold_slice(values, values[v].definition) && (get(uses, v, 0) == 1 || widened(graph, values[v].definition))
    found = Set{Int}()
    for r in chosen
        d = values[r].definition
        d isa Reduction || continue
        sweep = Domain(d.iteration)
        pending = Tuple{Int, Tuple{Vararg{Affine}}}[(o.value, o.index) for o in reads(d) if unstored_map(o.value)]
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
            chain = Int[v]
            cur = v
            while values[cur].definition.f isa Cast && only(values[cur].definition.operands) isa Read
                nxt = only(values[cur].definition.operands).value
                unstored_map(nxt) || break
                push!(chain, nxt)
                cur = nxt
            end
            values[cur].definition.f isa Cast && continue
            of_positions[cur] && continue
            best = last(chain)
            for u in chain
                sizeof(values[u].eltype) < sizeof(values[best].eltype) && (best = u)
            end
            push!(found, best)
        end
    end
    sort!(collect(found))
end

"""
    sites(graph) -> Vector{Choose}

Each form of each site of `graph` but the program's own, in the order of
the sites' numbers, as a proposal to compute it (see `Choose`): the values
that run with that form and not with every form, and those that run with
another and not with it, the others in the program's own; and, where a form
holds maps a fold's sweep recomputes across extra axes, a companion proposal
storing the narrowest map of each cast chain apart.
"""
function sites(graph::IndexGraph)
    found = Choose[]
    forms = site_forms(graph)
    isempty(forms) && return found
    values = graph.values
    of_positions = falses(length(values))
    for id in eachindex(values)
        d = values[id].definition
        d isa Pointwise || continue
        all_elements(o -> o isa Literal || o isa IndexOperand || o isa Read && of_positions[o.value], d.operands) &&
            (of_positions[id] = true)
    end
    default_live = running_values_for(graph, 0, 1)
    for site in sort!(collect(keys(forms)))
        law, count = forms[site]
        live, some, every = form_values(graph, site, count, default_live)
        for k in 2:count
            chosen = findall(live[k] .& .!every)
            unchosen = findall(some .& .!live[k])
            push!(found, Choose(site, k, law, chosen, unchosen))
            stored = revisited_in_form(graph, chosen, of_positions)
            isempty(stored) || push!(found, Choose(site, k, law, chosen, unchosen, stored))
        end
    end
    found
end
