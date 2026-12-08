# How a group runs. Every implementation's claims on a group are estimated,
# as launches with the bytes they move, the flops they compute and the blocks
# they keep busy, and so is the floor's. Estimates within each other's error
# are close calls: they are measured at preparation and kept in the tuning
# record, and a measurement overrides the estimate only beyond the device's
# noise margin, so the choice is deterministic given the record. An
# implementation may stage its claims: the variants it offers of the claim
# that measured best are tried next, until the best has none new. Groups alike
# choose once. A claim that fails to build is no option once it has: the
# decider keeps it, and the cover plans again without it.

# Two estimates closer than this factor are a close call.
const ESTIMATE_ERROR = 1.5

"What `explain` calls what runs a group: an implementation, by its type, or the floor (`nothing`)."
label(i::Implementation) = string(nameof(typeof(i)))
label(::Nothing) = "floor"

"A way to realize a group: an implementation's claim, or the floor's (`nothing`)."
struct Choice
    implementation::Union{Nothing, Implementation}
    claim::Any
    estimate::Float64
    key::String
    borrowed::Bool # priced on another package's line, which bounds a time only from below
    order::Int # the claim's place among its implementation's claims on the group, its own ranking of them; a variant's is past its parent's
    variants::Vector{Any} # the claims its implementation offers once it measures best (see `Tempest.Compiler.Implement.variants`)
end

"""
What an implementation says of its claim on a group: the work the claim is
estimated at, and the claims it offers once this one measures best (see
`Tempest.Compiler.Implement.variants`). Of the claim, the target and the group
alone, and so found side by side (see `side_by_side`).
"""
struct Said
    work::Vector{Work}
    variants::Vector{Any}
end

said(target, implementation, claim, view) = Said(Base.invokelatest(estimate, implementation, claim, target, view),
    Any[Base.invokelatest(variants, implementation, target, view, claim)...])

"""
What the implementations offer for a group: each claim on it, in the
implementations' order, with its place among its implementation's claims and
what its implementation says of it (`Said`); the claims priced as choices,
once the rates they apply are fitted (see `price_all!`); and each variant of
an option priced as the search reaches it, with its key, by the option it
varies and its place among that option's variants. Claims, estimates and
prices are of the group, the target and the rates, not of the record: a
cover that runs again on a record written since, settling, finds them as
they were found, and grows each group's options from the record again (see
`search!`).
"""
struct Offered
    view::GroupView
    canonical::String
    said::Vector{Tuple{Implementation, Any, Int, Said}}
    claims::Vector{Choice}
    keys::Dict{Tuple{String, Int}, String}
    variants::Dict{Tuple{String, Int}, Choice}
    parents::Dict{String, String}
end

"An option that failed to build: what `explain` calls what runs it (see `label`), the group (by `canonical`), and why, in a line."
struct Failure
    implementation::String
    group::String
    reason::String
end

"""
What was chosen for a group, how, and the time measured for it, if any; and
the claims on it that failed to build, which are no options. A choice made
`:instead` of one that failed to build as the program was prepared is the
next option that built, the floor last.
"""
struct Decision
    choice::Choice
    options::Vector{Choice}
    how::Symbol # :only, :estimated, :measured or :instead
    measured::Union{Nothing, Float64}
    failed::Vector{Failure}
end

"""
    estimated(x) -> seconds

The seconds a group decided as `x` is estimated to take: its choice's
estimate, as the cover priced it, never a time measured; none for a group
without a decision. What orders the kernels as they run (see `run_order`).
"""
estimated(x::Decision) = x.choice.estimate
estimated(::Nothing) = 0.0

function Base.show(io::IO, d::Decision)
    print(io, "estimated ", round(1.0e6 * d.choice.estimate; sigdigits = 3), " μs")
    d.measured === nothing || print(io, ", measured ", round(1.0e6 * d.measured; sigdigits = 3), " μs")
    d.how === :measured && print(io, "; chosen by measurement among ", length(d.options))
    d.how === :estimated && length(d.options) > 1 && print(io, "; chosen by estimate among ", length(d.options))
    d.how === :instead && print(io, "; in place of the choice, which failed to build")
end

"""
What an executable's launches on one device share and nothing else uses,
by implementation: what `resources` made for each, as the first of its
launches is built, with the task on the device. An executable has one per
device its plan is on. A decider has its own, at home, for the claims it builds to time, which it
times one at a time; a recurrence's step's decider shares its preparation's.
"""
struct Resources
    target::Any
    made::Dict{Any, Any}
    lock::ReentrantLock
end

Resources(target) = Resources(target, Dict{Any, Any}(), ReentrantLock())

mutable struct Decider
    target::Any
    # Whether the target times kernels, asked once: the target's package
    # defines it, so code inferred before it loads would be compiled again.
    measurable::Bool
    graph::IndexGraph
    measure::Symbol
    rates::Rates
    calibration::Noted
    calibration_path::Union{Nothing, String}
    lines::Dict{Tuple{Symbol, Symbol}, Line}
    memories::Dict{Symbol, Memory}
    # The device each label of the graph stands for (see `Placement`), and
    # the link between each ordered pair of them a crossing takes.
    devices::Vector{Union{Nothing, Int}}
    links::Dict{Tuple{Int, Int}, Link}
    # Seconds per position of each scalar function on the device, measured
    # once, in each regime: streamed, swept in a product of a class, swept in
    # a product of a class that recomputes a fold.
    applied::Dict{Tuple{Symbol, Symbol, Any}, Float64}
    record::Noted
    record_path::Union{Nothing, String}
    # Folds pinned to be recomputed where they are read, in every plan, and
    # folds the cover keeps stored.
    pinned::Set{Int}
    kept::Set{Int}
    # Sums pinned to ride the steps of a recurrence, in every plan.
    rides::Set{Int}
    buffers::Vector{Any}
    built::Dict{String, Any}
    # What the claims it builds to time share (see `Resources`).
    resources::Resources
    # The choice for each group alike (by `canonical`): its rank among the
    # options, how it was made, and the time measured; and each group's decision.
    decided::Dict{String, Tuple{Int, Symbol, Union{Nothing, Float64}}}
    instances::Dict{Any, Decision}
    # Each group's options (by `option_key`, its canonical `Structure` for
    # non-recurrences and `GroupIdentity` for recurrences) as this cover
    # searches them, grown from the record; what the implementations offer for
    # each, found once in the preparation (see `Offered`); and each group's
    # cached option key.
    options::Dict{Any, Vector{Choice}}
    offered::Dict{Any, Offered}
    keys::Dict{Any, Any}
    unlowered::Dict{Any, Bool}
    # The claims that failed to build, by key.
    failed::Dict{String, Failure}
    # Each recurrence's step planned (by `group_identity`; see `stepped_plan`).
    stepped::Dict{Any, Any}
    # How many times the graph's kernels run: a recurrence's step's run once
    # per step (see `plan_step`).
    steps::Int
    # The options a decider measuring close calls would have timed where
    # this one, measuring nothing, decided without a time, by key; shared,
    # as the tables are, with a recurrence's step's decider.
    wanted::Set{String}
    # What times a launch, `(target, launch) -> seconds`: `timed`, or the
    # timer `decide!` is given, which a recurrence's step's decider shares.
    timer::Any
end

# A decider reads the rates file and the record as they are when it is made,
# and prices on the rates `calibration` holds: by default those fitted on this
# machine over those shipped for its device (see `known_rates`). Its graph's
# labels stand for `devices`, by default label 1 alone, at home.
function Decider(target, graph; measure = measuring(), recompute = (), keep = (), ride = (), steps = 1, calibration = known_rates(target, measure),
        devices = Union{Nothing, Int}[home_device(target)])
    dry = level(measure) === :dry
    path, calibration_path = dry ? (nothing, nothing) : (record_path(target), rates_path(target))
    device_rates = dry ? rates(target) : target_rates(target)
    measure_level = dry ? :dry : measurable(target) ? level(measure) : :none
    decider(target, measurable(target), graph, measure_level, device_rates, calibration, calibration_path, Noted(load_record(path)), path, devices;
        recompute, keep, ride, steps)
end

"""
A decider of a recurrence's step, planned within a preparation that decider
`parent` decides: of its target, measuring as it does, on its rates, and
reading its record and rates file, so that the step's decisions rest on what
the preparation's do, noting the options it wanted with the preparation's,
and building the claims it times with the preparation's resources.
"""
Decider(parent::Decider, graph::IndexGraph; steps) =
    decider(parent.target, parent.measurable, graph, parent.measure, parent.rates, parent.calibration, parent.calibration_path, parent.record, parent.record_path,
        parent.devices; steps, wanted = parent.wanted, timer = parent.timer, resources = parent.resources)

decider(target, measurable, graph, measure, rates, calibration, calibration_path, record, record_path, devices; recompute = (), keep = (), ride = (), steps = 1,
        wanted = Set{String}(), timer = timed, resources = Resources(target)) =
    Decider(target, measurable, graph, measure, rates, calibration, calibration_path, Dict{Tuple{Symbol, Symbol}, Line}(), Dict{Symbol, Memory}(),
        devices, Dict{Tuple{Int, Int}, Link}(), Dict{Tuple{Symbol, Symbol, Any}, Float64}(), record, record_path,
        Set{Int}(recompute), Set{Int}(keep), Set{Int}(ride), Any[], Dict{String, Any}(), resources, Dict{String, Tuple{Int, Symbol, Union{Nothing, Float64}}}(), Dict{Any, Decision}(),
        Dict{Any, Vector{Choice}}(), Dict{Any, Offered}(), Dict{Any, Any}(), Dict{Any, Bool}(), Dict{String, Failure}(), Dict{Any, Any}(), steps, wanted, timer)

# Forget every decision and each group's options as searched, so that the
# cover plans again from what the decider knows now: the claims that failed
# to build, and the times it measured, which it does not measure again. What
# the implementations offer for each group (see `Offered`) is not the
# record's, and is kept.
function forget_decisions!(d::Decider)
    empty!(d.decided)
    empty!(d.instances)
    empty!(d.options)
    empty!(d.wanted)
    d
end

# Keep an option on a group that failed to build: a claim, or the floor,
# which a decider builds to time it as it builds a claim, and which fails
# where the decider's buffers for it cannot be allocated (see `buffers!`).
fail!(d::Decider, p::Plan, g::Group, o::Choice, err) = d.failed[o.key] = Failure(label(o.implementation)::String, canonical(p, g), reason(err))

# Why a build failed, in a line: the first of its message's that does not
# only announce the lines after it, as "kernel compilation produced 2
# errors:" does.
function reason(err)
    lines = filter(!isempty, strip.(split(sprint(showerror, err), '\n')))
    isempty(lines) && return string(nameof(typeof(err)))
    String(lines[something(findfirst(l -> !endswith(l, ':'), lines), 1)])
end

"The claims on a group that failed to build."
function failures(d::Decider, p::Plan, g::Group)
    isempty(d.failed) && return Failure[]
    c = canonical(p, g)
    sort!([f for f in values(d.failed) if f.group == c]; by = f -> (f.implementation, f.reason))
end

# What is measured: nothing (`:none`), the claims of libraries, which build
# nothing (`:libraries`), those and the close calls (`:close`) or every
# option (`:all`); `:dry` touches no device at all, pricing claims on nominal
# rates and reading no record, for a preparation that builds nothing.
const MEASURE_LEVELS = (:dry, :none, :libraries, :close, :all)
level(measure::Bool) = measure ? :close : :none
function level(measure::Symbol)
    measure in MEASURE_LEVELS || throw(ArgumentError("measure is :none, :libraries, :close, :all or :dry, not :$measure"))
    measure
end

# `prepare`'s and `compile`'s default of what is measured: nothing, unless the
# environment's TEMPEST_MEASURE says otherwise, so that a preparation gives
# the plan the estimates pick, and what the record holds, and nothing after;
# measuring is asked for. The tests measure nothing unless a test asks, since
# a time taken beside other jobs on one device decides a close call by
# chance, and a test of the plan would then pass by chance.
function measuring()
    m = Symbol(get(ENV, "TEMPEST_MEASURE", "none"))
    m in (:none, :libraries, :close, :all) || throw(ArgumentError("TEMPEST_MEASURE is none, libraries, close or all, not $m"))
    m
end

# `compile`'s default of when a preparation that measures times its claims:
# before the first result (`:before`), unless the environment's TEMPEST_SEARCH
# says after it (`:after`). Where nothing is measured it means nothing.
function searching()
    s = Symbol(get(ENV, "TEMPEST_SEARCH", "before"))
    s in (:before, :after) || throw(ArgumentError("TEMPEST_SEARCH is before or after, not $s"))
    s
end

"Whether the decider may time claims and fit rates on its target: not when dry."
measures(d::Decider) = d.measure !== :dry && d.measurable

"Whether the decider times the claims it weighs: it measures the close calls, or every option."
times_claims(d::Decider) = d.measure in (:close, :all)

"Whether the decider times a library's claims, which build nothing: it does wherever it times any."
times_libraries(d::Decider) = d.measure in (:libraries, :close, :all)

"Whether the decider times no claim it would have to build a kernel for, and notes those it would have timed (see `Decider`'s `wanted`)."
builds_nothing_to_time(d::Decider) = d.measure in (:none, :libraries)

# A group within one preparation: its kind, members, terms and what it stores.
# One concrete type, so that the sets and tables of identities compile once.
struct GroupIdentity
    kind::Symbol
    domain::Tuple{Vararg{Int}}
    reductions::Vector{Int}
    outputs::Vector{Int}
    terms::Vector{Any}
    guards::Vector{Any}
    stored::Vector{Bool}
end

Base.:(==)(a::GroupIdentity, b::GroupIdentity) =
    a.kind == b.kind && a.domain == b.domain && a.reductions == b.reductions && a.outputs == b.outputs && a.terms == b.terms &&
    a.guards == b.guards && a.stored == b.stored
Base.hash(i::GroupIdentity, h::UInt) =
    hash(i.stored, hash(i.guards, hash(i.terms, hash(i.outputs, hash(i.reductions, hash(i.domain, hash(i.kind, h)))))))

group_identity(p::Plan, g::Group) = GroupIdentity(kind_name(g.kind), g.domain, copy(g.reductions), copy(g.outputs),
    Any[get(g.terms, m, nothing) for m in members(g)], Any[get(g.guards, m, nothing) for m in members(g)], Bool[p.stored[m] for m in members(g)])

# A fold in a group's key: its fold and axes, and a scan's direction.
fold_key(d::Reduction) = string(fold_name(d.fold), d.reduced)
fold_key(d::Scan) = string(fold_name(d.fold), d.axes, d.reverse ? " reversed" : "", d.exclusive ? " exclusive" : "")
fold_key(d::Keyed) = string(d.guard === nothing ? "" : "masked ", fold_name(d.fold), " by key ", d.key)

# A group as the plan numbers its values: its members in order, each with
# its term.
function numbered_text(p::Plan, g::Group)
    io = IOBuffer()
    print(io, g.kind, " ", g.domain)
    for m in members(g)
        v = p.graph.values[m]
        what = m in g.reductions ? fold_key(v.definition) : "value"
        when = haskey(g.guards, m) ? string(" when ", g.guards[m]) : ""
        print(io, "; %", m, " ", what, " ", v.eltype, v.dims, p.stored[m] ? " stored" : "", " = ", g.terms[m], when)
    end
    String(take!(io))
end

"The values a group mentions, in the order its text first mentions them: the order `canonical` numbers them in."
appearance(p::Plan, g::Group) = unique!([parse(Int, m.match[2:end]) for m in eachmatch(r"%\d+", numbered_text(p, g))])

# A group across programs: value numbers in order of appearance, with each
# value's type and shape.
function canonical(p::Plan, g::Group)
    numbers = Dict{String, Int}()
    text = replace(numbered_text(p, g), r"%\d+" => s -> string("%", get!(numbers, s, length(numbers) + 1)))
    shapes = map(sort!(collect(numbers); by = last)) do (s, k)
        v = p.graph.values[parse(Int, s[2:end])]
        string("%", k, " ", v.eltype, v.dims)
    end
    string(text, "; ", join(shapes, ", "))
end

# A choice's name in the tuning record: the target's numerics, the claim's
# record name and the group's canonical form. A recurrence on the floor runs
# a step at a time where it can, and the run is named by its step's kernels
# too, the choices their decisions made (see `stepped_plan`): its time is
# theirs, and a step decided otherwise is another run.
function choice_key(d::Decider, p::Plan, g::Group, implementation, claim, canon::String = canonical(p, g))
    function floor()
        sp = g.kind isa RecurrenceKind ? stepped_plan(d, p, g) : nothing
        sp === nothing && return "floor"
        string("stepped ", content_key([x === nothing ? "" : x.choice.key for x in sp.decisions]))
    end
    name = implementation === nothing ? floor() : Base.invokelatest(record_name, implementation, claim)
    replace(string(numerics(d.target), " ", name, " | ", canon), r"[\t\n]" => " ")
end

# The floor is split as the target splits it, except by a dry decider, which
# touches no device and prices it unsplit.
floor_splits(d::Decider) = d.measure === :dry ? (items, positions, adjacent) -> nothing :
    (items, positions, adjacent) -> floor_split(d.target, items, positions, adjacent)

function choice(d::Decider, p::Plan, g::Group, view, implementation, claim, order = 0,
        told = implementation === nothing ? Said(floor_estimate(p, g, floor_splits(d), floor_lanes(d.target)), Any[]) : said(d.target, implementation, claim, view),
        canon::String = canonical(p, g))
    work = told.work
    key = choice_key(d, p, g, implementation, claim, canon)
    memory = memory!(d, implementation === nothing ? :floor : package_name(implementation))
    lines = [w.flops + w.recomputed == 0 ? nothing : line!(d, package_name(implementation), w.factor) for w in work]
    price(w) = (regime, @nospecialize(f)) -> price!(d, regime, product_class(d.target, w.factor), f)
    own = implementation === nothing ? floor_seconds(g.kind, d, p, g) : nothing
    seconds_of = own === nothing ? sum(map((w, l) -> seconds(w, d.rates, memory, l, price(w)), work, lines); init = 0.0) : own
    o = Choice(implementation, claim, seconds_of, key,
        any(l -> l !== nothing && l.borrowed, lines), order, told.variants)
    own === nothing || return at_its_time(d, p, g, o, times_claims(d))
    implementation isa Library ? at_its_time(d, p, g, o, times_libraries(d)) : o
end

"""
    floor_seconds(kind, d, p, g) -> seconds or nothing

The price of the floor's run of group `g` where its kind prices it itself
rather than by its work: a recurrence run a step at a time where it can
(see `build_group`), at its steps' price, and a crossing over the link
between its devices; nothing for the rest.
"""
floor_seconds(::GroupKind, d::Decider, p::Plan, g::Group) = nothing
floor_seconds(::RecurrenceKind, d::Decider, p::Plan, g::Group) = stepped_seconds(d, p, g)
floor_seconds(::CrossingKind, d::Decider, p::Plan, g::Group) =
    crossing_seconds(link!(d, source_device(p, g), group_device(p, g)), value_bytes(p.graph.values[only(g.outputs)]))

"""
Whether a decider that measures times a group of a kind: every kind but a
crossing, which is priced by the link between its devices alone (see `link!`). The decider's buffers are at
home, where a crossing's copy would be a copy within one device, and every
plan the cover weighs crosses alike, as placement decides the crossings
before the cover, so that its time would rank nothing.
"""
timed(::GroupKind) = true
timed(::CrossingKind) = false

"""
A choice `o` whose estimate is replaced by its time in the record where one is
held, timed here when `timing` asks: a library's claim, which builds nothing,
or a floor its kind prices itself (see `floor_seconds`), as a recurrence's run
a step at a time, whose step's kernels were timed already and whose steps'
price (see `stepped_seconds`) stands where no time does.

A kernel's time in the record is taken alone, its data in memory (see
`time_launch`), so that it is one time wherever the kernel runs. A step
runs among the steps around it, each finding in the cache what the one
before brought, the weights it reads again, and its kernels' times alone
overstate the run: the neural ODE's gradient's recurrence, 100 steps of 13
kernels, priced so at 11.43 ms where it runs in 7.30. The run timed whole
is one time too, the group's as it runs, as a recurrence's single kernel's
is, and its key names the step's kernels (see `choice_key`).
"""
function at_its_time(d::Decider, p::Plan, g::Group, o::Choice, timing::Bool)
    timing && measure!(d, p, g, o)
    t = get(d.record, o.key, Inf)
    isfinite(t) || return o
    Choice(o.implementation, o.claim, t, o.key, o.borrowed, o.order, o.variants)
end

"""
Every claim on a group but those that failed to build, cheapest estimate
first; the floor when none is left, and beside them for a map whose kernel runs
once per step of a recurrence: there each is measured (see
`measured_ranks`), as the floor compiles once per shape and a step's kernel
runs as many times as there are steps. A stencil's step, which cuTile reads
through a gather at each shifted position, took 4.5 μs in cuTile and 2.2 on
the floor.
"""
function options(d::Decider, p::Plan, g::Group)
    # A recurrence's options rest on its step planned, which names and
    # prices its floor, and which the decisions reached keep (see `reached`).
    g.kind isa RecurrenceKind && stepped_plan(d, p, g)
    # A recurrence with sums riding its steps runs them only a step at a time.
    riders = g.kind isa RecurrenceKind && !isempty(g.reductions)
    os = riders ? Choice[] : filter(o -> !haskey(d.failed, o.key), priced!(d, p, g))
    times_claims(d) || isempty(os) || append!(os, filter(o -> !haskey(d.failed, o.key), standing(d, p, g, os)))
    if isempty(os) || d.steps > 1 && g.kind isa PointwiseKind
        off = riders ? nothing : get(d.offered, option_key(d, p, g), nothing)
        canon = off === nothing ? canonical(p, g) : off.canonical
        push!(os, choice(d, p, g, group_view(p, g), nothing, nothing, 0,
            Said(floor_estimate(p, g, floor_splits(d), floor_lanes(d.target)), Any[]), canon))
    end
    sort!(os; by = o -> o.estimate) # stable: ties keep the implementations' order
end

"""
Unmeasured, the option estimated best stands (see `choose`), of the claims
each implementation makes and the variants it offers of them: of each
implementation's claim estimated best, the variants it offers, and of the
one that takes its place the variants it offers in turn, as a measured
cover grows its options by the variants of the option it measured best (see
`growth`). A variant takes the place of the claim before it where its
estimate is lower by more than the estimate's error (see `estimate_error`).
The variant found stands at the first claim's order, beside the claims
among the options.
"""
function standing(d::Decider, p::Plan, g::Group, os, view = offered!(d, p, g).view, canon::String = offered!(d, p, g).canonical)
    found = Choice[]
    for i in unique(o.implementation for o in os if o.implementation !== nothing)
        best = argmin(o -> o.estimate, (o for o in os if o.implementation === i))
        work = said(d.target, i, best.claim, view).work
        seen = Set(o.key for o in os)
        from = best
        while true
            for c in from.variants
                told = said(d.target, i, c, view)
                v = choice(d, p, g, view, i, c, 1, told, canon)
                (v.key in seen || haskey(d.failed, v.key)) && continue
                push!(seen, v.key)
                margin = i isa Library && haskey(d.record, v.key) && haskey(d.record, best.key) ? 1 + d.rates.noise : estimate_error(d, i, work, told.work)
                v.estimate * margin < best.estimate && ((best, work) = (v, told.work))
            end
            best === from && break
            from = best
        end
        any(o -> o === best, os) || push!(found, best)
    end
    found
end

"""
The factor within which the estimates of two claims of `implementation`,
launches `a` and `b`, are not told apart: where the stepped form prices
every launch of both (see `stepped`), the error its fit leaves on the
package's memory (see `fit_step!`); otherwise `ESTIMATE_ERROR`, until the
form that prices them is fitted over what the package offers.
"""
estimate_error(d::Decider, implementation, a::Vector{Work}, b::Vector{Work}) =
    all(stepped, a) && all(stepped, b) ? memory!(d, package_name(implementation)).error : ESTIMATE_ERROR

# What groups alike share in `d.offered`, `d.options` and `d.instances`: a
# group's canonical `Structure` (so identical layers claim, price and decide
# once), or its `GroupIdentity` for a recurrence, whose floor holds a stepped
# plan of its own.
function option_key(d::Decider, p::Plan, g::Group)
    id = group_identity(p, g)
    g.kind isa RecurrenceKind && return id
    get!(d.keys, id) do
        structure(group_view(p, g))
    end
end

function option_key_and_view(d::Decider, p::Plan, g::Group)
    id = group_identity(p, g)
    g.kind isa RecurrenceKind && return (id, nothing)
    existing = get(d.keys, id, nothing)
    existing === nothing || return (existing, nothing)
    gv = group_view(p, g)
    s = structure(gv)
    d.keys[id] = s
    (s, gv)
end

# The view an implementation claims and estimates on: numbered by first
# appearance (`canonical_view`) so groups of one `Structure` share claims and
# options, or the group's own view for a recurrence.
claim_view(p::Plan, g::Group, view::GroupView = group_view(p, g)) =
    g.kind isa RecurrenceKind ? view : canonical_view(view)

# Translate a claim made on `canonical_view` to a group's own value ids.
remap_claim(implementation, claim, order) = claim
remap_claim(::Library, claim, order) = remap_binding(claim, order)

"What the implementations offer for a group (see `Offered`), found once by its canonical structure."
function offered!(d::Decider, p::Plan, g::Group)
    key, gv = option_key_and_view(d, p, g)
    get!(() -> offered(d, p, g, gv), d.offered, key)
end

"""
What the implementations offer for each of `groups`, `(plan, group)` each,
found for those it was not found for yet: side by side on the threads there
are, as a group's claims and estimates are of the group, the target and the
implementations alone (see `side_by_side`), and kept here, by the caller.
"""
function offer!(d::Decider, groups)
    fresh = Dict{Any, Tuple{Plan, Group, Union{Nothing, GroupView}}}()
    for (p, g) in groups
        key, gv = option_key_and_view(d, p, g)
        haskey(d.offered, key) || haskey(fresh, key) || (fresh[key] = (p, g, gv))
    end
    isempty(fresh) && return nothing
    keys_list = collect(keys(fresh))
    for (key, found) in zip(keys_list, side_by_side(k -> offered(d, fresh[k]...), keys_list, d.target))
        d.offered[key] = found
    end
    nothing
end

function offered(d::Decider, p::Plan, g::Group, gv::Union{Nothing, GroupView} = nothing)
    tally!(:options)
    view = gv === nothing ? claim_view(p, g) : claim_view(p, g, gv)
    canon = canonical(p, g)
    # The protocol is called in the latest world here and wherever the
    # compiler calls it, as a callback is: kernel packages add methods to it
    # as they load, and were a call to bind the one method a package saw
    # while it precompiled, the cover's code that package cached would be
    # void in every session where another package loaded too.
    # A crossing is a copy between devices, no kernel an implementation claims.
    implementing = crosses(g.kind) ? () : implementations(d.target)
    told = Tuple{Implementation, Any, Int, Said}[(i, c, k, said(d.target, i, c, view))
        for i in implementing for (k, c) in enumerate(Base.invokelatest(claims, i, d.target, view))]
    Offered(view, canon, told, Choice[], Dict{Tuple{String, Int}, String}(), Dict{Tuple{String, Int}, Choice}(), Dict{String, String}())
end

# A group's claims priced as choices, once.
function priced!(d::Decider, p::Plan, g::Group)
    found = offered!(d, p, g)
    if length(found.claims) < length(found.said)
        view, canon = found.view, found.canonical
        append!(found.claims, [choice(d, p, g, view, i, c, k, told, canon) for (i, c, k, told) in found.said])
    end
    found.claims
end

close_call(a, b) = max(a, b) <= ESTIMATE_ERROR * min(a, b)

"""
Choose how a group runs: the cheapest estimate, unless measurements of the
close calls disagree beyond the noise. Groups alike share one decision, their
canonical claims translated to each group's values when built.
"""
function decide(d::Decider, p::Plan, g::Group)
    key = option_key(d, p, g)
    get!(d.instances, key) do
        os = searched_options!(d, p, g)
        off = get(d.offered, key, nothing)
        canon = off === nothing ? canonical(p, g) : off.canonical
        k, how, measured = get!(() -> choose(d, os), d.decided, canon)
        Decision(os[k], os, how, measured, failures(d, p, g))
    end
end

"A group's options, found once by its canonical structure."
options!(d::Decider, p::Plan, g::Group) = get!(() -> options(d, p, g), d.options, option_key(d, p, g))

# A group's options, searched (see `search!`): searched already, or alike a
# group that was, the search grows them from the record and measures
# nothing. Claims that failed to build as they were measured are no options:
# the rest are found and searched again. The floor, the option of last
# resort, stays one where it failed so: its time is then infinite (see
# `build_option!`), and it loses every measurement, a plan that needs it
# every comparison.
function searched_options!(d::Decider, p::Plan, g::Group)
    key = option_key(d, p, g)
    os = options!(d, p, g)
    search!(d, [(p, g, os)])
    while any(o -> o.implementation !== nothing && haskey(d.failed, o.key), os)
        os = d.options[key] = options(d, p, g)
        search!(d, [(p, g, os)])
    end
    os
end

# The ranks among `os`, sorted by estimate, of the options a decision
# measures: every option under `:all`; otherwise those within the estimate's
# error of the best, every option when the best rests on a borrowed line,
# which bounds a time only from below, and every claim of the best's
# implementation once the record refutes the best's estimate (see
# `refuted`). An implementation's alternatives the estimate cannot rank, its
# output tiles at one depth, are estimated alike and so within its error;
# one estimated past it is ranked by it until a time shows the estimate
# wrong: the GPT step's products split four ways, estimated 3.0 to 4.4 times
# the best tile, measured 14 times and never fastest. None when the best
# stands alone, unless it has variants: then it is measured to seed their
# search. Where the kernels run once per step, the floor and the best claim
# are measured beside each other (see `options`).
function measured_ranks(d::Decider, os)
    best = first(os)
    alone = isempty(best.variants)
    length(os) == 1 && return d.measure === :all || !alone ? [1] : Int[]
    of_refuted_best(o) = o.implementation !== nothing && o.implementation === best.implementation && refuted(d, best)
    claimed = findfirst(o -> o.implementation !== nothing, os)
    beside_floor = d.steps > 1 && any(o -> o.implementation === nothing, os)
    beside(k, o) = beside_floor && (o.implementation === nothing || k == claimed)
    worth_measuring(k) = os[k].borrowed || close_call(os[k].estimate, best.estimate) || of_refuted_best(os[k]) || beside(k, os[k])
    ranks = d.measure === :all || best.borrowed ? collect(eachindex(os)) : filter(worth_measuring, eachindex(os))
    length(ranks) == 1 && alone ? Int[] : ranks
end

"""
Search how each of `pairs`, `(plan, group)` each, runs, all of them at once:
what implementations offer for them is found side by side (`offer!`), any
scalar functions they apply are priced together (`price_all!`), and each
stage's kernels compile side by side and are timed one at a time across every
undecided group (see `search!`), retrying together any group whose claim
failed to build. Groups alike share one search by `option_key`.
"""
function search_groups!(d::Decider, pairs)
    isempty(pairs) && return nothing
    offer!(d, pairs)
    times_claims(d) || return nothing
    price_all!(d, pairs)
    seen = Set{Any}()
    groups = Tuple{Plan, Group, Vector{Choice}}[]
    for (p, g) in pairs
        key = option_key(d, p, g)
        key in seen && continue
        push!(seen, key)
        haskey(d.decided, canonical(p, g)) && continue
        push!(groups, (p, g, options!(d, p, g)))
    end
    isempty(groups) && return nothing
    search!(d, groups)
    while true
        retry = Tuple{Plan, Group, Vector{Choice}}[]
        for (p, g, os) in groups
            any(o -> o.implementation !== nothing && haskey(d.failed, o.key), os) || continue
            key = option_key(d, p, g)
            os2 = d.options[key] = options(d, p, g)
            push!(retry, (p, g, os2))
        end
        isempty(retry) && break
        search!(d, retry)
        groups = retry
    end
    nothing
end

"""
Search how `p`'s groups run, all of them at once: each stage's kernels compile
side by side and are timed one at a time, for every group, rather than group
by group (see `search!` on groups); each decision then finds its options
searched. Groups decided already search nothing here. What the
implementations offer for the groups is found first, side by side (see
`offer!`), measuring or not.
"""
search!(d::Decider, p::Plan) = search_groups!(d, [(p, g) for g in p.groups])

"""
Search the options of each of `groups`, `(plan, group, options)` each, in
stages, all groups in each stage: the options a decision measures (see
`measured_ranks`) are built side by side and timed one at a time; then the
variants an implementation offers of each group's best measured option, and
of each within the noise of it (of every measured option, under `:all`); and
so on, until no group has a variant left to try. Each group's options grow by
what was tried, sorted by estimate, so that groups alike, searched again from
the record, grow alike. Under `:none`, the record alone is searched: what it
holds times is expanded, and nothing is measured.
"""
function search!(d::Decider, groups)
    while true
        pending = [(p, g, os[k]) for (p, g, os) in groups if timed(g.kind) for k in measured_ranks(d, os) if !haskey(d.record, os[k].key)]
        if !isempty(pending) && times_claims(d)
            build_unmeasured!(d, pending)
            foreach(((p, g, o),) -> measure!(d, p, g, o), pending)
        elseif builds_nothing_to_time(d)
            foreach(((_, _, o),) -> push!(d.wanted, o.key), pending)
        end
        grown = [growth(d, p, g, os) for (p, g, os) in groups]
        price_variants!(d, groups, grown)
        any(map(((p, g, os), new) -> expand!(d, p, g, os, new), groups, grown)) || break
    end
end

# The variants a group's options grow by: those of its best measured option,
# and of each within the noise of it (of every measured option under `:all`),
# that were not tried and did not fail to build, each `(option, place,
# claim)` by the option it varies and its place among that option's variants.
# A variant expands further only when it also improved on the option that
# introduced it beyond the noise, so multi-axis options stop once they plateau:
# across 34 variant-bearing groups in GPT small, LSTM small (with its stepped
# recurrence), BFloat16 attention (S 512 and 1024) and TF32 attention (S 256)
# on GB10, 0 `:all` winners sat behind a required neutral step (the synergistic
# `(workers, transposes)` pair is already offered in one hop), while allowing
# one neutral step timed up to 2.1× as many options (17 vs 8 on TF32 attention
# forward) for the same winners.
function growth(d::Decider, p::Plan, g::Group, os::Vector{Choice})
    grown = Tuple{Choice, Int, Any}[]
    timed = [(o, d.record[o.key]) for o in os if o.implementation !== nothing && haskey(d.record, o.key)]
    isempty(timed) && return grown
    best = minimum(last, timed)
    isfinite(best) || return grown
    found = offered!(d, p, g)
    function expands(o, t)
        d.measure === :all && return true
        t <= best / (1 - d.rates.noise) || return false
        parent = get(found.parents, o.key, nothing)
        parent === nothing && return true
        !haskey(d.record, parent) || t < (1 - d.rates.noise) * d.record[parent]
    end
    from = [o for (o, t) in timed if expands(o, t)]
    keys = Set(o.key for o in os)
    for o in from, (j, c) in enumerate(o.variants)
        key = get!(() -> choice_key(d, p, g, o.implementation, c, found.canonical), found.keys, (o.key, j))
        (key in keys || haskey(d.failed, key)) && continue
        push!(keys, key)
        get!(found.parents, key, o.key)
        push!(grown, (o, j, c))
    end
    grown
end

# Each variant `grown` holds for `groups` that was not priced before, priced
# and kept with what the implementations offer for its group (see
# `Offered`): what its implementation says of it found side by side (see
# `Said`), then priced here, in the groups' order and each group's, as the
# rates it applies are fitted on first need.
function price_variants!(d::Decider, groups, grown)
    seen = Set{Tuple{Any, Tuple{String, Int}}}()
    unpriced = Tuple{Plan, Group, Choice, Int, Any, Offered}[]
    for ((p, g, _), new) in zip(groups, grown), (o, j, c) in new
        at = (option_key(d, p, g), (o.key, j))
        found = offered!(d, p, g)
        haskey(found.variants, last(at)) || at in seen || (push!(seen, at); push!(unpriced, (p, g, o, j, c, found)))
    end
    told = side_by_side(((p, g, o, _, c, found),) -> said(d.target, o.implementation, c, found.view), unpriced, d.target)
    for ((p, g, o, j, c, found), t) in zip(unpriced, told)
        found.variants[(o.key, j)] = choice(d, p, g, found.view, o.implementation, c, o.order + 1, t, found.canonical)
    end
end

# Grow a group's options by the variants `grown` found for it (see `growth`),
# priced (see `price_variants!`); whether any were added. Groups alike share
# their options, and a variant one of them added is not added again. A
# variant's order is past its parent's: it is never an implementation's
# first claim.
function expand!(d::Decider, p::Plan, g::Group, os::Vector{Choice}, grown)
    found = offered!(d, p, g)
    keys = Set(o.key for o in os)
    added = false
    for (o, j, _) in grown
        at = (o.key, j)
        found.keys[at] in keys && continue
        push!(keys, found.keys[at])
        push!(os, found.variants[at])
        added = true
    end
    added && sort!(os; by = o -> o.estimate)
    added
end

# Every scalar function the claims on `p`'s groups apply, in every regime and
# class they apply it in, priced together where the rates file lacks it (see
# `fit_applied_all!`): the references are built side by side rather than two
# at a time on first need. A function the table does not name is priced as
# addition, as `price!` prices it. The claims and their work are those each
# group's options are priced from (see `Offered`), found once.
function price_all!(d::Decider, pairs)
    measures(d) || return nothing
    needs = Set{Tuple{Symbol, Symbol, Any}}()
    named(@nospecialize(f)) = applied_function(f)
    seen = Set{Any}()
    for (p, g) in pairs
        key = option_key(d, p, g)
        key in seen && continue
        push!(seen, key)
        for (_, _, _, told) in offered!(d, p, g).said, w in told.work
            class = product_class(d.target, w.factor)
            foreach(((f, _),) -> push!(needs, (:streamed, :any, named(f))), w.applied)
            foreach(((f, _),) -> push!(needs, (:swept, class, named(f))), w.swept)
            foreach(((f, _),) -> push!(needs, (:inner, class, named(f))), w.inner)
            foreach(((f, _),) -> push!(needs, (:stepped, :any, named(f))), w.stepped)
        end
    end
    key((regime, class, f)) = join(("applied", regime, class, APPLIED[findfirst(((_, g),) -> g == f, APPLIED)][1]), " ")
    unfitted = [n for n in needs if !haskey(d.applied, n) && !haskey(d.calibration, key(n))]
    isempty(unfitted) || fit_applied_all!(d, unfitted)
    nothing
end

price_all!(d::Decider, p::Plan) = price_all!(d, [(p, g) for g in p.groups])

# A claim's recorded local-memory spill, kept in the tuning record beside its
# time under `"spill " * key` (the same `key \t Float64` table, never colliding
# with a timed claim key, which begins with a precision tag). Writing it notes
# no change when the same byte count is already held, so a settled preparation
# replaying a least-spilling choice writes nothing to the record.
spill_key(key::String) = "spill " * key
recorded_spill(d::Decider, o::Choice) = get(d.record, spill_key(o.key), 0.0)

function record_spill!(d::Decider, o::Choice, spill::Int)
    k = spill_key(o.key)
    get(d.record, k, nothing) == Float64(spill) && return false
    keep!(d.record, d.record_path, k, spill)
    true
end

# The option `build_group` runs under the unmeasured spill rule, given the
# spills the record already holds: starting from `base` and scanning the other
# options in order before the floor, the first claim with no recorded spill,
# else the least-spilling claim within a close call of the current fallback.
function unmeasured_choice(d::Decider, os, base::Int)
    fallback = nothing
    for step in eachindex(os)
        k = step == 1 ? base : (step <= base ? step - 1 : step)
        o = os[k]
        o.implementation === nothing && break
        s = recorded_spill(d, o)
        s == 0.0 && return k
        if fallback === nothing || (close_call(o.estimate, os[fallback[2]].estimate) && s < fallback[1])
            fallback = (s, k)
        end
    end
    fallback === nothing ? base : fallback[2]
end

# The choice among options `os`, sorted by estimate and searched (see
# `search!`): the rank of the best estimate, unless a measurement beats its
# time beyond the noise, among every option the record holds a time for; how
# it was made; and the time measured, if any. Where no measurement decides it,
# recorded spills steer the choice as `build_group` would. A rank and not a
# claim, because claims hold value ids.
function choose(d::Decider, os)
    best = first(os)
    length(os) == 1 && return (1, :only, get(d.record, best.key, nothing))
    if isempty(measured_ranks(d, os))
        k = unmeasured_choice(d, os, 1)
        return (k, :estimated, get(d.record, os[k].key, nothing))
    end
    ranks = [k for (k, o) in enumerate(os) if haskey(d.record, o.key)]
    # The best estimate unmeasured among the first claims and the variants
    # that stand beside them (see `standing`).
    if !(1 in ranks)
        base = something(findfirst(o -> o.order <= 1, os), 1)
        return (unmeasured_choice(d, os, base), :estimated, nothing)
    end
    times = [d.record[os[k].key] for k in ranks]
    k = argmin(times)
    k = times[k] < (1 - d.rates.noise) * times[1] ? k : 1
    (ranks[k], :measured, times[k])
end

decisions(d::Decider, p::Plan) = [decide(d, p, g) for g in p.groups]

"""
How a plan compares with the one before it on the groups they do not share:
the time of each side, measured when every one of those groups is and the
sums differ beyond the noise, else estimated. `sides` holds each side's
groups, with their plans and decisions, as `(old, new)`.
"""
struct Comparison
    old::Float64
    new::Float64
    how::Symbol # :estimated or :measured
    sides::Tuple{Vector, Vector}
end

cheaper(c::Comparison) = c.new < c.old

# Each plan's group identities, and their set, kept in `known` across
# comparisons: the cover compares one plan with each of its trials.
identities!(known, p::Plan) = get!(known, p) do
    ids = [group_identity(p, g) for g in p.groups]
    (ids, Set(ids))
end::Tuple{Vector{GroupIdentity}, Set{GroupIdentity}}

# The sides of comparing plan `b` with plan `a`: the groups they do not share,
# searched and decided, their estimated sums, whether they are a close call,
# and whether the comparison measures them (a close call or one with a refuted
# estimate, never under `:dry`, and always under `:all`).
function comparison_sides(d::Decider, b::Plan, a::Plan, known = IdDict{Plan, Any}())
    ids_a, ia = identities!(known, a)
    ids_b, ib = identities!(known, b)
    only_a = [(a, g) for (g, id) in zip(a.groups, ids_a) if !(id in ib)]
    only_b = [(b, g) for (g, id) in zip(b.groups, ids_b) if !(id in ia)]
    search_groups!(d, [only_a; only_b])
    decided(side) = [(p, g, decide(d, p, g)) for (p, g) in side]
    da, db = decided(only_a), decided(only_b)
    ea = sum(x -> x[3].choice.estimate, da; init = 0.0)
    eb = sum(x -> x[3].choice.estimate, db; init = 0.0)
    close = close_call(ea, eb)
    measured = d.measure === :all || d.measure !== :dry && (close || any(x -> refuted(d, x[3].choice), [da; db]))
    (; da, db, ea, eb, close, measured)
end

# The choices a comparison of `b` with `a` will measure, or none when
# estimates decide it.
function comparison_measured(d::Decider, b::Plan, a::Plan, known = IdDict{Plan, Any}())
    s = comparison_sides(d, b, a, known)
    s.measured ? [(p, g, x.choice) for (p, g, x) in [s.da; s.db]] : Tuple{Plan, Group, Choice}[]
end

# Compare plan `b` with plan `a`. Close calls are measured, and so is a
# comparison where the record already refutes an estimate on either side, a
# kernel measured past its estimate's error: an estimate that misprices one
# kernel decides nothing. The log-sum-exp of GPT-2's attention recomputed in
# the two backward kernels that read it was estimated at 3.5 ms against 5.9
# for the kernels of the plan that stores it, when those two had been
# measured at 40 and 13 ms. A side measured is timed only until it has lost
# (see `measure_sides!`), and a side that lost so is decided against by what
# is known of it (see `stopped`); otherwise the measurements decide where
# they differ beyond the noise, and the estimates where not.
function compare(d::Decider, b::Plan, a::Plan, known = IdDict{Plan, Any}())
    tally!(:compared)
    s = comparison_sides(d, b, a, known)
    s.measured && measure_sides!(d, s.da, s.db, s.close)
    ta = [get(d.record, x[3].choice.key, nothing) for x in s.da]
    tb = [get(d.record, x[3].choice.key, nothing) for x in s.db]
    if !any(isnothing, ta) && !any(isnothing, tb)
        ma, mb = sum(ta; init = 0.0), sum(tb; init = 0.0)
        past(max(ma, mb), min(ma, mb), d.rates.noise) && return Comparison(ma, mb, :measured, (s.da, s.db))
    elseif s.measured
        c = stopped(d, s.da, s.db, s.close)
        c === nothing || return c
    end
    Comparison(s.ea, s.eb, :estimated, (s.da, s.db))
end

# Whether time `t` passes time `bound` beyond the noise, as one measurement
# beats another.
past(t, bound, noise) = t > (1 + noise) * bound

# What is known of the time a side of a comparison takes, `(plan, group,
# decision)` each: each group's time where the record holds one, and its
# estimate where not.
known_time(d::Decider, side) = sum(x -> get(d.record, x[3].choice.key, x[3].choice.estimate), side; init = 0.0)
# The least it can take: each group's time where the record holds one, and
# where not, in a close call nothing, its estimate ranking nothing there, and
# otherwise its estimate at the least its error allows.
least_time(d::Decider, side, close) = sum(x -> get(d.record, x[3].choice.key, close ? 0.0 : x[3].choice.estimate / ESTIMATE_ERROR), side; init = 0.0)

"""
Time the two sides of a comparison, `(plan, group, decision)` each, as far
as the comparison needs them (under `:all`, whole): the side known to be
faster first, whole, its time the bound of the other's; then the other's
groups, the dearest first, until the least it can take (see `least_time`)
passes that bound beyond the noise. It has lost then, and is timed no
further. A decider measuring nothing notes, as wanted, what it would have
timed.

A launch begun cannot be stopped, and one is timed whole, as many times as
`time_launch` takes it, so that the record holds only times taken alike: the
bound falls between launches, as whether a group's next is begun. Before its
first, a group's estimate is all that is known of it. In a close call
(`close`) that ranks nothing, and a side stops only where the groups it
has timed pass the bound, which whole it would pass too. Elsewhere the
comparison is measured because the record refuted an estimate on a side,
and a group whose own estimate would put its side past the bound even at
the least its error allows is not begun, as the cover leaves a call that
far apart to the estimates wherever none is refuted. Qwen3.5-4B's layer
output riding its delta rule's steps is a floor kernel of one item, priced
at 1.5e6 s against the 0.017 the plan that does not ride it was measured
at: timed whole, it ran for longer than the preparation lasts. In a close
call the estimates of the LSTM's steps' maps run up to 3.3 times their
times, and a side stopped by its estimates there lost a comparison whose
times it won, 16.2 μs against 17.2.
"""
function measure_sides!(d::Decider, da, db, close)
    times_claims(d) && build_unmeasured!(d, [(p, g, x.choice) for (p, g, x) in [da; db]])
    if d.measure === :all
        foreach(x -> measure_side!(d, x), [da; db])
        return
    end
    ahead, behind = known_time(d, da) <= known_time(d, db) ? (da, db) : (db, da)
    foreach(x -> measure_side!(d, x), ahead)
    bound = known_time(d, ahead)
    for x in sort(filter(x -> !haskey(d.record, x[3].choice.key), behind); by = x -> x[3].choice.estimate, rev = true)
        if past(least_time(d, behind, close), bound, d.rates.noise)
            tally!(:stopped)
            break
        end
        measure_side!(d, x)
    end
end

# Time the choice of a group on one side of a comparison, `(plan, group,
# decision)`, or note it wanted by a decider measuring nothing.
function measure_side!(d::Decider, (p, g, x))
    times_claims(d) && return measure!(d, p, g, x.choice)
    haskey(d.record, x.choice.key) || push!(d.wanted, x.choice.key)
    nothing
end

# A comparison one side of which was timed no further once it had lost (see
# `measure_sides!`): the other's time is in the record, and its own least
# (see `least_time`) passes that beyond the noise. It is decided against by
# what is known of each side, measured where its groups timed alone pass the
# other's time, else estimated; nothing where no side lost so.
function stopped(d::Decider, da, db, close)
    whole(side) = all(x -> haskey(d.record, x[3].choice.key), side)
    recorded(side) = sum(x -> get(d.record, x[3].choice.key, 0.0), side; init = 0.0)
    for (side, other) in ((da, db), (db, da))
        whole(other) && !whole(side) || continue
        bound = recorded(other)
        past(least_time(d, side, close), bound, d.rates.noise) || continue
        how = past(recorded(side), bound, d.rates.noise) ? :measured : :estimated
        return Comparison(known_time(d, da), known_time(d, db), how, (da, db))
    end
    nothing
end

# Whether the record holds a time for a choice beyond its estimate's error.
refuted(d::Decider, o::Choice) = haskey(d.record, o.key) && !close_call(d.record[o.key], o.estimate)

# Buffers for a group's reads and stored members, shared by every plan the
# decider considers (they number values alike), holding numbers as a
# program's are (`held_integers`, `held_floats!`), so that a kernel is timed
# as it runs on them and measuring reads nothing undefined.
function buffers!(d::Decider, p::Plan, g::Group)
    n = length(p.graph.values)
    length(d.buffers) < n && append!(d.buffers, fill(nothing, n - length(d.buffers)))
    for v in [collect(group_reads(p.graph, g)); filter(m -> p.stored[m], members(g))]
        d.buffers[v] === nothing || continue
        val = p.graph.values[v]
        def = val.definition
        d.buffers[v] = def isa ConstantArray ? upload(d.target, vec(collect(def.data))) :
            is_packed(val) ? zeroed!(allocate_storage(d.target, val)) :
            val.eltype <: Integer ? upload(d.target, held_integers(p.graph, v, val.eltype, storage_length(val))) :
            val.eltype <: AbstractFloat ? held_floats!(allocate(d.target, val.eltype, storage_length(val))) :
            zeroed!(allocate(d.target, val.eltype, storage_length(val)))
    end
    d.buffers
end

# A kernel's time depends on the numbers it reads where a function takes a
# path of its own for some of them: a division, `inv` or `sqrt` whose
# operand is zero, infinite, NaN or subnormal runs its exact slow path, and a
# kernel that divides in each step of its sweep took 2 to 3.6 times as long
# on zeros as on a program's numbers (a decoding step's down projection 717
# μs against 313), while `exp`, `log`, `tanh`, products, sums and the
# floor's kernels took as long on either; `x^3` took 18% less on ones than
# on spread numbers. A buffer of floats holds numbers spread from 1 to 2 in
# its type, as a program's activations and weights are spread, none of them
# zero, subnormal or infinite, each in the domain of `sqrt`, `log` and
# `inv`, and a step of a division away from none of those: the golden
# share's multiples, a period of a prime number of them, copied along the
# buffer by doubling, so that filling one costs a copy of its bytes.
const HELD_PERIOD = 4093

function held_floats!(x::AbstractVector{T}) where {T <: AbstractFloat}
    n = length(x)
    period = T[T(1 + mod(k * 0.6180339887498949, 1.0)) for k in 1:min(n, HELD_PERIOD)]
    copyto!(x, 1, period, 1, length(period))
    k = length(period)
    while k < n
        m = min(k, n - k)
        copyto!(x, k + 1, x, 1, m)
        k += m
    end
    x
end

# Inferred for no buffer type, which the target's package defines.
Base.@nospecializeinfer zeroed!(@nospecialize x) = (fill!(reinterpret(UInt8, x), 0x00); x)

# A kernel timed on a buffer reads it as data, and an integer as the program
# does. A bound compared with positions is at the far end of them, so that
# the sweep it bounds runs whole, as the estimate prices it: at one, a
# decoding step's length bounded its sweep to the first key, and the tile
# fastest there was chosen for every length. An index into an axis is
# spread over the axis, so that a gather reads and a scatter writes in as
# many places as it has elements rather than in one. Both lie in every axis
# the integer indexes; any other integer is one, inside any axis.
function held_integers(graph::IndexGraph, v, T, n)
    axes, bounds = integer_uses(graph, v)
    lo = maximum(first, axes; init = typemin(T))
    hi = minimum(last, axes; init = typemax(T))
    isempty(bounds) || return fill(T(clamp(first(bounds), lo, hi)), n)
    isempty(axes) && return fill(one(T), n)
    spread(T, lo, hi, n)
end

# The ranges of the axes integer value `u` indexes, and the integers at which
# each comparison of positions with it holds at every position.
function integer_uses(graph::IndexGraph, u)
    axes, bounds = Tuple{Int, Int}[], Int[]
    indexes!(e::Affine) = foreach(((a, _),) -> indexes!(a), e.terms)
    indexes!(a::Union{Div, Mod}) = indexes!(a.e)
    indexes!(::Var) = nothing
    function indexes!(a::Indirect)
        a.value == u && push!(axes, (a.lo, a.hi))
        foreach(indexes!, a.index)
    end
    for val in graph.values, (k, o) in enumerate(operands(val.definition))
        o isa Read && foreach(indexes!, o.index)
        o isa IndexOperand && indexes!(o.expr)
        o isa Read && o.value == u || continue
        b = holding_bound(val.definition, k, Domain(val.dims))
        b === nothing || push!(bounds, b)
    end
    axes, bounds
end

# The integer at which comparison `def`, its `k`th operand that integer and
# the other a position, holds at every position: the far end of them.
function holding_bound(def, k, d::Domain)
    def isa Pointwise && def.f in (<=, <, >=, >) && length(def.operands) == 2 && def.operands[3 - k] isa IndexOperand || return nothing
    lo, hi = affine_range(def.operands[3 - k].expr, d)
    holds(c) = all(x -> k == 1 ? def.f(c, x) : def.f(x, c), (lo, hi))
    ends = (hi, lo, hi + 1, lo - 1)
    ends[findfirst(holds, ends)]
end

# `n` integers spread over `lo:hi`, each once while there are as many as it
# holds: a stride coprime with its length, near the golden share of it, as
# Fibonacci hashing spreads keys.
function spread(T, lo, hi, n)
    m = hi - lo + 1
    s = max(1, round(Int, 0.618 * m))
    while gcd(s, m) != 1
        s += 1
    end
    [T(lo + mod((k - 1) * s, m)) for k in 1:n]
end

# An implementation's resources, made once: the launches are built side by
# side (`concurrently`), and making one may wait for the device.
resources!(r::Resources, i) = @lock r.lock get!(() -> Base.invokelatest(resources, i, r.target), r.made, i)

# Build a choice on `buffers`, with the executable's resources `r`.
function build_choice(target, p::Plan, g::Group, o::Choice, buffers, r::Resources)
    o.implementation === nothing && return floor_run(g.kind, target, p, g, buffers)
    view = group_view(p, g)
    claim = g.kind isa RecurrenceKind ? o.claim : remap_claim(o.implementation, o.claim, numbering(view))
    Base.invokelatest(build_claim, o.implementation, claim, target, view, buffers, resources!(r, o.implementation))
end

# Build a choice on the decider's buffers and resources, once, to measure it:
# its key names the group alike, so the first of them builds for all. A
# recurrence on the floor is measured as it runs, a step at a time where it can.
build_choice!(d::Decider, p::Plan, g::Group, o::Choice) = get!(d.built, o.key) do
    buffers = buffers!(d, p, g)
    stepped = o.implementation === nothing && g.kind isa RecurrenceKind ? build_stepped(d, p, g, buffers, d.resources) : nothing
    stepped === nothing ? build_choice(d.target, p, g, o, buffers, d.resources) : stepped
end

"""
A group's kernels, built on `buffers` with the executable's resources `r`,
and the decision that runs them: its choice, or, when that fails to build,
the next option that builds, the floor last, a decision made `:instead`.
The decider keeps each claim that fails (see `fail!`), so that the cover
plans the program again without it (see `prepare`).
"""
function build_group(d::Decider, p::Plan, g::Group, x, buffers, r::Resources)
    # A recurrence no claim takes runs a step at a time where its step is a
    # program of its own, rather than on the floor (see `build_stepped`).
    if g.kind isa RecurrenceKind && (x === nothing || x.choice.implementation === nothing)
        built = build_stepped(d, p, g, buffers, r)
        built === nothing || return (built..., x)
        isempty(g.reductions) || error("a recurrence with sums riding its steps runs only a step at a time")
    end
    (x === nothing || x.choice.implementation === nothing) && return (floor_run(g.kind, d.target, p, g, buffers)..., x)
    fallback = nothing
    wrote_spill = false
    for o in [x.choice; filter(!=(x.choice), x.options)]
        o.implementation === nothing && break
        # An option already known to spill no less than the current fallback
        # cannot beat it; skip without rebuilding it.
        if o !== x.choice && fallback !== nothing
            s = recorded_spill(d, o)
            s > 0.0 && !(close_call(o.estimate, fallback[2].estimate) && s < fallback[1]) && continue
        end
        built = try
            build_choice(d.target, p, g, o, buffers, r)
        catch err
            err isa InterruptException && rethrow()
            fail!(d, p, g, o, err)
            @warn "a claim failed to build; the next option runs the kernel, and the program is planned again without it" implementation = label(o.implementation) claim = o.claim exception = err maxlog = 1 _id = Symbol(o.key)
            nothing
        end
        built === nothing && continue
        # A choice made by time has already judged its spill.
        if !(o === x.choice && x.how === :measured)
            spill = Base.invokelatest(spill_bytes, first(built))
            if spill > 0
                if fallback === nothing || (close_call(o.estimate, fallback[2].estimate) && spill < fallback[1])
                    fallback = (spill, o, built)
                end
                wrote_spill |= record_spill!(d, o, spill)
                continue
            end
        end
        return (built..., o === x.choice ? x : Decision(o, x.options, :instead, nothing, failures(d, p, g)))
    end
    if fallback !== nothing
        _, o, built = fallback
        # Returning `:instead` when a different option won or a new spill was
        # recorded re-runs the cover so it settles on the recorded spills.
        return (built..., (o === x.choice && !wrote_spill) ? x : Decision(o, x.options, :instead, nothing, failures(d, p, g)))
    end
    floor = choice(d, p, g, group_view(p, g), nothing, nothing)
    (floor_run(g.kind, d.target, p, g, buffers)..., Decision(floor, x.options, :instead, nothing, failures(d, p, g)))
end

# Build an option to measure it. An option that fails to build, a claim or
# the floor, loses every comparison in this preparation; the record keeps
# only times.
function build_option!(d::Decider, p::Plan, g::Group, o::Choice)
    try
        first(build_choice!(d, p, g, o))
    catch err
        @debug "claim failed to build; it loses" o.implementation exception = err
        d.record[o.key] = Inf
        fail!(d, p, g, o, err)
        nothing
    end
end

# Build the options with no time yet, `(plan, group, option)` each,
# concurrently, so that their kernels compile side by side before they are
# timed one at a time, alone on the device.
function build_unmeasured!(d::Decider, options)
    unmeasured = unique(x -> x[3].key, filter(x -> timed(x[2].kind) && !haskey(d.record, x[3].key) && !haskey(d.built, x[3].key), options))
    isempty(unmeasured) && return nothing
    phase(() -> concurrently(((p, g, o),) -> build_option!(d, p, g, o), unmeasured, d.target), :burst)
end

function measure!(d::Decider, p::Plan, g::Group, o::Choice)
    timed(g.kind) || return
    haskey(d.record, o.key) && return
    launch = build_option!(d, p, g, o)
    launch === nothing && return
    t = phase(() -> d.timer(d.target, launch), :timing)
    keep!(d.record, d.record_path, o.key, t)
    nothing
end
