# The dead-twin check, check.jl's stages fwd_forms and grad_forms: the graph
# a program is planned from, as `setup` makes it, with every value it
# computes given a twin (see `Twin`). In the program's own forms it plans as
# the graph without forms does, compared in canonical form (see
# `canonical_plan`); in its twins, every site's and some sites' drawn, the
# plan verifies, computes what the graph does, and computes and stores
# nothing only the forms left unchosen compute; the cover's plan is the
# graph's where the cover keeps every program's own form; and the decisions
# the cover kept replay with no trial. The stage's result is the largest
# error of those plans' results against the program interpreted, or an
# error saying what differs.
isdefined(@__MODULE__, :Twin) || include(joinpath(@__DIR__, "..", "fixtures", "laws.jl"))
isdefined(@__MODULE__, :canonical_plan) || include(joinpath(@__DIR__, "..", "fixtures", "canonical.jl"))

# The values a plan's kernels compute or store, by the terms that mention them.
function computed_values(p)
    found = Set(findall(p.stored))
    for g in p.groups, (m, t) in g.terms
        push!(found, m)
        foreach(s -> push!(found, parse(Int, s.match[2:end])), eachmatch(r"%\d+", string(t)))
    end
    found
end

# The values only the forms `forms` leaves unchosen compute, and the sites.
function unchosen_values(formed, forms)
    chosen = Dict(forms)
    found = Int[]
    for (site, v) in enumerate(formed.values)
        d = v.definition
        d isa C.OneOf || continue
        own = first(d.forms).value
        push!(found, site)
        get(chosen, d.site, 1) == 1 ? append!(found, (own + 1):(site - 1)) : push!(found, own)
    end
    found
end

function planned_alike(what, formed, graph)
    canonical_plan(formed) == canonical_plan(graph) || error("in the program's own forms, $what differs from the graph's without forms")
end

# The plan `p` of `formed` in forms `forms`: verified, its results' error
# against `reference`, and an error where it computes or stores a value only
# a form left unchosen computes.
function chosen_error(p, formed, forms, args, reference)
    C.verify(p)
    computed = computed_values(p) ∩ unchosen_values(formed, forms)
    isempty(computed) || error("a plan in its twins computes or stores values of forms left unchosen: ", sort!(collect(computed)))
    leaves_err(C.execute(p, args...), reference)
end

decider_of(graph, d, ids = identity) = C.Decider(T.CPUTarget(), graph; recompute = Set{Int}(ids(collect(d.pinned))),
    keep = Set{Int}(ids(collect(d.kept))), ride = ids(sort!(collect(d.rides))), devices = d.devices)

function twinned_error(program, args, rng)
    d = C.setup(program; target = T.CPUTarget()).decider
    graph = d.graph
    formed = C.with_forms(graph, [Twin(Set(twinnable(graph)))])
    own = own_ids(formed, graph)
    ids(vs) = own[vs]
    twin = decider_of(formed, d, ids)
    reference = filter(!isnothing, C.leaves(C.interpret(program, args...)))
    # In the program's own forms.
    given, twin_given = C.Inputs(d), C.Inputs(twin)
    base = C.plan(graph; given.recompute, given.ride)
    planned_alike("the plan", C.plan(formed; twin_given.recompute, twin_given.ride), base)
    folds = C.recomputable_folds(graph, d.kept; pinned = d.pinned)
    C.recomputable_folds(formed, twin.kept; pinned = twin.pinned) == Set(ids(collect(folds))) ||
        error("in the program's own forms, the folds proposed recomputed differ from the graph's without forms")
    planned_alike("the plan with every fold recomputed that may be", C.plan(formed; recompute = ids(collect(union(folds, d.pinned))), twin_given.ride),
        C.plan(graph; recompute = union(folds, d.pinned), given.ride))
    sums = C.riding_sums(base)
    C.riding_sums(C.plan(formed; twin_given.recompute, twin_given.ride)) == ids(sums) ||
        error("in the program's own forms, the sums that may ride differ from the graph's without forms")
    isempty(sums) || planned_alike("the plan with every sum riding that may", C.plan(formed; twin_given.recompute, ride = ids(sums)),
        C.plan(graph; given.recompute, ride = sums))
    # In its twins.
    sites = sort!(collect(keys(C.site_forms(formed))))
    err = 0.0
    for forms in ([s => 2 for s in sites], [s => 2 for s in sites if rand(rng, Bool)])
        p = C.plan(formed; twin_given.recompute, twin_given.ride, forms)
        err = max(err, chosen_error(p, formed, forms, args, reference))
    end
    # The cover's, kept and replayed.
    withenv("TEMPEST_REPLAY" => "true", "TEMPEST_CACHE" => mktempdir(), "TEMPEST_CROSSCHECK" => "true") do
        decided = C.reach!(twin)
        chosen = [q.site => q.form for q in decided.reached.taken if q isa C.Choose]
        if isempty(chosen)
            own_cover = C.reach!(decider_of(graph, d))
            planned_alike("the cover's plan", decided.plan, own_cover.plan)
        else
            err = max(err, chosen_error(decided.plan, formed, chosen, args, reference))
        end
        C.store_reached(C.settled(decided.reached, twin))
        # Each decider replays, the preparation's and each of its recurrences' steps'.
        withenv("TEMPEST_CROSSCHECK" => "false") do
            before = C.reached_counts()
            again, counts, _ = C.tallied(() -> C.reach!(decider_of(formed, d, ids)))
            after = C.reached_counts()
            after.replayed > before.replayed && (after.covered - before.covered, counts[:trials]) == (0, 0) ||
                error("the decisions kept of a graph with forms are not replayed with no trial")
            again.reached.taken == decided.reached.taken && canonical_plan(again.plan) == canonical_plan(decided.plan) ||
                error("the decisions kept of a graph with forms replay another plan")
        end
    end
    err
end
