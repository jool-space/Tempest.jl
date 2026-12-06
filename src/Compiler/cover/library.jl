# Libraries (see `Implement.Library`): a template is traced and planned as a
# program of its own, every fold recomputed where it can be, and a group of a
# plan computes it when its members are the template's group's, term for
# term, the folds they recompute and their index formulas too, with each of
# the template's axes one or more of the group's and each of its arrays a
# strided view of a value the group reads or stores.
#
# A match is found in two passes. The first traces the template with axes of
# small distinct extents and finds which of the group's values and axes each
# of the template's arrays and axes is, literals aside, since a literal may
# depend on an extent (a mean's divisor, a scale of one over a root). The
# second traces it at the extents found and must give the same binding with
# every literal equal: what is claimed is what was compared, at its shape.

# Odd, so that no axis's reciprocal is exact: one over a power of two is a
# product, one over any other extent a quotient (see `map_definition`).
const PROBE_EXTENTS = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31)

# A template's argument as tracing sees it: a size and an element type.
struct Shape{T, N} <: AbstractArray{T, N}
    dims::NTuple{N, Int}
end

Base.size(s::Shape) = s.dims
Base.getindex(::Shape, i...) = throw(ArgumentError("a template's argument has no elements"))

# The axis names of a template, each once, in the order its inputs name them.
axis_names(t::Template) = Tuple(unique(n for axes in values(t.inputs) for n in axes))

# The extents a template is traced at to tell its group apart: a distinct one
# for each of its axes.
probe_extents(t::Template) = NamedTuple{axis_names(t)}(PROBE_EXTENTS[1:length(axis_names(t))])

# The rewrites a target permits, as a template is traced for it: none, those
# of the online softmax, or those and a backward reading a forward's sums
# rounded (see `CUDATarget`).
rewrite_policy(target) = permits_rewrites(target) ? (rounded_backward(target) ? :rounded : :online) : :none

# A template traced with inputs of element types `types` and axes of
# `extents`, a named tuple, rewritten where the target permits (`rewrites`,
# its `rewrite_policy`), and planned with every fold recomputed where it can
# be: its one group's view, and the values that are its inputs and its
# outputs, in order; nothing when it is not one group that stores its outputs.
Base.@nospecializeinfer function template_group(t::Template, rewrites::Symbol, @nospecialize(types), @nospecialize(extents))
    args = map((axes, T) -> Shape{T, length(axes)}(map(a -> extents[a], axes)), Tuple(values(t.inputs)), types)
    graph = lower(trace(t.f, args...))
    rewrites === :none || (graph = rewrite(graph; rounded = rewrites === :rounded))
    p = plan(graph; recompute = recomputable_folds(graph))
    length(p.groups) == 1 || return nothing
    g = group_view(p, only(p.groups))
    inputs = zeros(Int, length(t.inputs))
    for (v, val) in enumerate(p.graph.values)
        val.definition isa Input && (inputs[val.definition.argument] = v)
    end
    outputs = Int[]
    for o in p.graph.results
        o isa Read && o.value in members(g) && reads_in_shape(o.index, p.graph.values[o.value].dims) || return nothing
        push!(outputs, o.value)
    end
    length(outputs) == length(t.outputs) && allunique(outputs) && all(>(0), inputs) || return nothing
    (; group = g, inputs, outputs)
end

# Whether an index reads a value over its shape: the axes of extent one left
# out and the others in order.
function reads_in_shape(index, dims)
    variables = [e.terms[1].first.n for e in index if is_plain_variable(e)]
    all(e -> isconstant(e) ? e.constant == 0 : length(e.terms) == 1, index) &&
        issorted(variables; lt = <=) && length(variables) == count(>(1), dims)
end

is_plain_variable(e::Affine) = length(e.terms) == 1 && e.terms[1].second == 1 && e.terms[1].first isa Var

# A template's group, traced: by the template, with its code's definitions
# where no package's (see `definitions`).
const TEMPLATE_GROUPS = SessionTable{Key, Any}()
const TEMPLATE_IN_FLIGHT = SessionTable{Key, Task}()
const PROBE_GROUPS = SessionTable{Tuple{UInt, Vector{String}, Symbol}, Any}()

struct TemplateJob
    t::Template
    rewrites::Symbol
    types::Any
    extents::Any
end

(j::TemplateJob)() = template_group(j.t, j.rewrites, j.types, j.extents)

# The matches of the preparation running, a table each preparation makes as
# it is set up and holds, as it does its interned terms: matches are keyed by
# a group's terms, which one preparation shares, where equal terms of another
# are other objects, compared whole. Outside a preparation nothing is kept.
const MATCHES = Base.ScopedValues.ScopedValue{Union{Nothing, Dict{Key, Vector{Binding}}}}(nothing)
const MATCHES_LOCK = ReentrantLock()

# The template traced in Float32 at the probe's extents: what tells groups
# apart before any is matched.
function probe_group(t::Template, rewrites)
    key = (objectid(t), definitions((t,)), rewrites)
    asked = session()
    found = get(PROBE_GROUPS, key, missing)
    found === missing || return found
    get!(PROBE_GROUPS, key, cached_template_group(t, rewrites, ntuple(_ -> Float32, length(t.inputs)), probe_extents(t)), asked)
end

Base.@nospecializeinfer function cached_template_group(t::Template, rewrites::Symbol, @nospecialize(types), @nospecialize(extents))
    key = Key((objectid(t), definitions((t,)), rewrites, types, extents))
    found = get(TEMPLATE_GROUPS, key, missing)
    found === missing || return found
    asked = session()
    res = once!(TemplateJob(t, rewrites, types, extents), TEMPLATE_IN_FLIGHT, key)
    get!(TEMPLATE_GROUPS, key, res, asked)
end

# What the terms of a template's group (`a`) and a group (`b`) unify to: the
# value of `b` each value of `a` is, each load's and stored member's index on
# both sides and each index formula's, for the axes to be found from. A fold
# recomputed in a term adds the axes it reduces to its side's, after the
# domain's, each with its extent, the fold and where it is read (`extra`); its
# body numbers them after its reader's variables, which `vars` maps to the
# side's axes. The same fold recomputed again where it is read already, as
# attention's scores are in the weighted sum and beside it in the log-sum-exp
# a training forward keeps, reduces the axes its first copy added: its loads
# are the first copy's, and each array is one view.
mutable struct Unifier
    a::GroupView
    b::GroupView
    exact::Bool
    values::Dict{Int, Int}
    reads::Vector{Tuple{Int, Tuple{Vararg{Affine}}, Int, Tuple{Vararg{Affine}}}}
    formulas::Vector{Tuple{Affine, Affine}}
    extra::Tuple{Vector{Tuple{Int, Int, Any}}, Vector{Tuple{Int, Int, Any}}}
    vars::Tuple{Vector{Int}, Vector{Int}}
end

Unifier(a, b, exact) = Unifier(a, b, exact, Dict{Int, Int}(), [], [], ([], []),
    (collect(eachindex(a.domain)), collect(eachindex(b.domain))))

snapshot(u::Unifier) = (copy(u.values), length(u.reads), length(u.formulas), map(length, u.extra))
restore!(u::Unifier, (values, n, f, e)) =
    (u.values = values; resize!(u.reads, n); resize!(u.formulas, f); foreach(resize!, u.extra, e); u)

# The axes of side `i` (1 for the template's group): its domain's and the
# reduced axes of the folds its terms recompute.
side_domain(u::Unifier, i) = ((i == 1 ? u.a : u.b).domain..., map(first, u.extra[i])...)

# An index of side `i`'s term in the side's axes.
function side_index(u::Unifier, i, index)
    vars = u.vars[i]
    vars == eachindex(vars) && return index
    d = Domain(side_domain(u, i))
    substituted(index, map(var, vars), d)
end

function same_value!(u::Unifier, x, y)
    haskey(u.values, x) && return u.values[x] == y
    any(==(y), values(u.values)) && return false
    u.values[x] = y
    true
end

const COMMUTATIVE = (+, *, max, min)

# Unification is a search: a commutative function's operands unify in either
# order, and members with any members of their kind, and a choice that unifies
# may still fail later, when the axes are found. Each step takes what to do
# once it holds, `then`, and is true as soon as some choice makes `then` true,
# restoring what it bound otherwise. Each step wraps the next in a closure,
# nested as deep as the terms: specialized on it, each depth would compile
# anew.

function unify!(@nospecialize(then), u::Unifier, a::Term, b::Term)
    s = snapshot(u)
    found = if !u.exact && (x = scaled(a)) !== nothing && (y = scaled(b)) !== nothing
        # Literals aside, a quotient by one is a product by another.
        a.eltype === b.eltype && unify!(then, u, x, y)
    elseif a isa Apply
        b isa Apply && isequal(a.f, b.f) && a.eltype === b.eltype && length(a.args) == length(b.args) &&
            (unify_all!(then, u, a.args, b.args) ||
             length(a.args) == 2 && any(f -> f === a.f, COMMUTATIVE) && (restore!(u, s); unify_all!(then, u, a.args, (b.args[2], b.args[1]))))
    elseif a isa Load
        b isa Load && same_value!(u, a.value, b.value) &&
            (push!(u.reads, (a.value, side_index(u, 1, a.index), b.value, side_index(u, 2, b.index))); then())
    elseif a isa Stat
        b isa Stat && same_value!(u, a.value, b.value) && then()
    elseif a isa Lit
        b isa Lit && typeof(a.value) === typeof(b.value) && (!u.exact || isequal(a.value, b.value)) && then()
    elseif a isa Ix
        # Compared once the axes are found.
        typeof(a) === typeof(b) &&
            (push!(u.formulas, (only(side_index(u, 1, (a.expr,))), only(side_index(u, 2, (b.expr,))))); then())
    elseif a isa Recomputed
        b isa Recomputed && length(a.extents) == length(b.extents) && (!u.exact || a.extents == b.extents) &&
            same_kind(u, u.a.values[a.value], u.b.values[b.value]) && same_value!(u, a.value, b.value) &&
            unify_body!(then, u, a, b)
    else
        false
    end
    found || restore!(u, s)
    found
end

# The bodies of folds recomputed, their reduced axes the sides' next: each
# body's variables past its reader's are those axes, and what follows the
# fold reads its reader's variables again.
function unify_body!(@nospecialize(then), u::Unifier, a::Recomputed, b::Recomputed)
    outer = u.vars
    inner = map((1, 2), (a, b)) do i, t
        n = length(side_domain(u, i))
        at = (t.value, side_index(u, i, t.index))
        k = findfirst(x -> x[3] == at, u.extra[i])
        k === nothing || return [outer[i]; (n - length(u.extra[i]) + k) .+ (0:(length(t.extents) - 1))]
        append!(u.extra[i], ((e, t.value, at) for e in t.extents))
        [outer[i]; (n + 1):(n + length(t.extents))]
    end
    u.vars = inner
    found = unify!(u, a.body, b.body) do
        u.vars = outer
        r = then()
        u.vars = inner
        r
    end
    u.vars = outer
    found
end

# Values computed alike: of one type, stored or not alike, and folds of one
# kind, the numbers their observes compute with aside unless `exact`.
same_kind(u::Unifier, x, y) = x.eltype === y.eltype && x.stored == y.stored && x.scalar == y.scalar &&
    same_fold(x.fold, y.fold, u.exact) && x.keyed == y.keyed && x.into === nothing && y.into === nothing &&
    x.guard === nothing && y.guard === nothing && x.scan == y.scan

# Folds alike, the numbers their observes compute with aside unless `exact`,
# as a literal is: a mean's divisor moves into its fold's observe.
same_fold(a, b, exact) = exact ? isequal(a, b) : isequal(numbers_aside(a), numbers_aside(b))
numbers_aside(f::Relative) = Relative(f.law, numbers_aside(f.observe))
numbers_aside(f::GenericFold) = GenericFold(f.init, f.lift, f.combine, numbers_aside(f.observe), f.pullback)
numbers_aside(o::Composed) = Composed(o.f === (/) && any_element(a -> a isa Number, o.args) ? (*) : o.f,
    map_elements(a -> a isa Number ? typeof(a) : numbers_aside(a), o.args))
numbers_aside(x) = x

# The term a term scales by a literal, as a product or a quotient; or nothing.
function scaled(t::Term)
    t isa Apply && length(t.args) == 2 || return nothing
    x, y = t.args
    t.f === (/) && y isa Lit && return x
    t.f === (*) && y isa Lit && return x
    t.f === (*) && x isa Lit && return y
    nothing
end

function unify_all!(@nospecialize(then), u::Unifier, as, bs, i = 1)
    i > length(as) && return then()
    unify!(() -> unify_all!(then, u, as, bs, i + 1), u, as[i], bs[i])
end

# The members of the template's group, from the `i`th on, each unified with
# a member of the group not `used`.
function unify_members!(@nospecialize(then), u::Unifier, ms, ns, used, i = 1)
    i > length(ms) && return then()
    for (j, n) in enumerate(ns)
        used[j] && continue
        used[j] = true
        unify_member!(() -> unify_members!(then, u, ms, ns, used, i + 1), u, ms[i], n) && return true
        used[j] = false
    end
    false
end

function unify_member!(@nospecialize(then), u::Unifier, m, n)
    x, y = u.a.values[m], u.b.values[n]
    (m in u.a.reductions) == (n in u.b.reductions) && same_kind(u, x, y) && haskey(u.a.terms, m) == haskey(u.b.terms, n) ||
        return false
    s = snapshot(u)
    same_value!(u, m, n) || return false
    x.stored && push!(u.reads, (m, something(u.a.placement[m], ()), n, something(u.b.placement[n], ())))
    found = haskey(u.a.terms, m) ? unify!(then, u, u.a.terms[m], u.b.terms[n]) : then()
    found || restore!(u, s)
    found
end

# For each wide axis of side `i` of `u`, what reads or reduces it: the arrays
# (as `name`s them) whose addresses move along it, the members and recomputed
# folds (as `fold` names them) that reduce it, and the index formulas, by
# their place in `u.formulas`, that move with it. Nothing when an address is
# not affine.
function axis_uses(u::Unifier, i, reads, name, fold)
    g, dom = i == 1 ? u.a : u.b, side_domain(u, i)
    d = Domain(dom)
    uses = [(Set{Symbol}(), Set{Int}(), Set{Int}()) for _ in dom]
    for (v, index) in reads
        e = address(g.values[v], index, d)
        is_affine(e) || return nothing
        for k in eachindex(dom)
            dom[k] > 1 && coefficient(e, k) != 0 && push!(uses[k][1], name(v))
        end
    end
    for m in members(g), k in g.values[m].reduced
        push!(uses[k][2], fold(m))
    end
    for (k, (_, v)) in enumerate(u.extra[i])
        push!(uses[length(g.domain) + k][2], fold(v))
    end
    for (f, e) in enumerate(u.formulas), k in eachindex(dom)
        dom[k] > 1 && mentions(e[i], k) && push!(uses[k][3], f)
    end
    uses
end

# A template's array's axes as the template's axes it reads along them, at
# `index`: each a variable, or a constant along an axis of extent one (zero);
# nothing for any other index.
function template_axes(index, dims)
    axes = map(index, dims) do e, n
        n == 1 && return 0
        e.constant == 0 && is_plain_variable(e) || return nothing
        e.terms[1].first.n
    end
    any(isnothing, axes) || !allunique(filter(!iszero, collect(axes))) ? nothing : axes
end

# The bindings of template `t`, the `k`th of its library's, whose group `tg`
# was unified with group `g` in `u`. Each axis of the template's stands for
# the group's axes that the same arrays read, the same folds reduce and the
# same formulas move with, in the order the first array to read them strides
# along them, which every array must chain over. Axes of the template's used
# alike are interchangeable: the template computes the same whichever stands
# for which of the group's, as the query positions and the query heads that
# share a key head are in attention, and there is a binding for each way,
# each of their axes one of the group's at most. None when an axis of the
# group is none of the template's or an array is not one strided view.
function axis_bindings(t::Template, k, tg, g::GroupView, u::Unifier)
    a = tg.group
    names = Dict{Int, Symbol}()
    foreach((v, n) -> names[v] = n, tg.inputs, keys(t.inputs))
    foreach((v, n) -> names[v] = n, tg.outputs, t.outputs)
    image = Dict(y => x for (x, y) in u.values)
    treads = unique(Tuple{Int, Tuple{Vararg{Affine}}}[(x, i) for (x, i, _, _) in u.reads])
    greads = unique(Tuple{Int, Tuple{Vararg{Affine}}}[(y, j) for (_, _, y, j) in u.reads])
    allunique(first.(treads)) && allunique(first.(greads)) || return Binding[]
    tuses = axis_uses(u, 1, treads, v -> names[v], identity)
    guses = axis_uses(u, 2, greads, v -> names[image[v]], m -> image[m])
    (tuses === nothing || guses === nothing) && return Binding[]
    tdom, gdom = side_domain(u, 1), side_domain(u, 2)
    wide(dom) = [j for j in eachindex(dom) if dom[j] > 1]
    # Axes by their uses, in the order of the template's first of each.
    uses = unique(tuses[j] for j in wide(tdom))
    classes = [(Int[], Int[]) for _ in uses]
    for j in wide(tdom)
        push!(classes[findfirst(==(tuses[j]), uses)][1], j)
    end
    for kg in wide(gdom)
        c = findfirst(==(guses[kg]), uses)
        c === nothing && return Binding[]
        push!(classes[c][2], kg)
    end
    found = Binding[]
    for ways in Iterators.product((assignments(js, ks) for (js, ks) in classes)...)
        stands = Dict{Int, Vector{Int}}(j => copy(ks) for way in ways for (j, ks) in way)
        b = binding(t, k, tg, g, u, stands, names, treads, greads, gdom)
        b === nothing || push!(found, b)
    end
    # Those whose arrays are laid out as the template names their axes first.
    sort!(found; by = b -> sum(disorder, b.arrays))
end

# The ways the group's axes `ks` stand for the template's `js`, used alike:
# all of them for one, or each for a different one, the template's last
# axes first, as a group without a batch has positions and no heads.
function assignments(js, ks)
    length(js) == 1 && return [Dict(only(js) => copy(ks))]
    length(ks) <= length(js) || return Dict{Int, Vector{Int}}[]
    choices = sort!([c for c in Iterators.product(ntuple(_ -> js, length(ks))...) if allunique(c)]; by = c -> -sum(c; init = 0))
    [Dict(j => [ks[i] for i in eachindex(ks) if c[i] == j] for j in js) for c in choices]
end

# How many pairs of an array's axes wider than one stride against the order
# the template names them in.
function disorder(s::Strided)
    strides = [d for (n, d) in zip(s.size, s.strides) if n > 1]
    count(((i, j),) -> i < j && strides[i] > strides[j], Iterators.product(eachindex(strides), eachindex(strides)))
end

# The binding of the template's axes standing for the group's as `stands`
# says.
function binding(t::Template, k, tg, g::GroupView, u::Unifier, stands, names, treads, greads, gdom)
    a = tg.group
    d = Domain(gdom)
    index = Dict(greads)
    views = [(names[x], template_axes(i, a.values[x].dims), u.values[x]) for (x, i) in treads]
    any(v -> v[2] === nothing, views) && return nothing
    addresses = Dict(y => address(g.values[y], index[y], d) for (_, _, y) in views)
    all(is_affine, values(addresses)) || return nothing
    ordered = Set{Int}()
    for (_, axes, y) in views, j in axes
        j == 0 || j in ordered || (push!(ordered, j); sort!(stands[j]; by = kg -> abs(coefficient(addresses[y], kg))))
    end
    all(((x, y),) -> same_formula(x, y, stands, gdom, u.exact), u.formulas) || return nothing
    extent(j) = j == 0 ? 1 : prod(kg -> gdom[kg], stands[j]; init = 1)
    by_name = Dict{Symbol, Int}()
    found = Dict{Symbol, Strided}()
    for (n, axes, y) in views
        # Traced at the extents found, an input's axes of extent one are gone,
        # and with them which name each axis has.
        haskey(t.inputs, n) && length(axes) == length(t.inputs[n]) && for (name, j) in zip(t.inputs[n], axes)
            j == 0 || get!(by_name, name, j) == j || return nothing
        end
        e = addresses[y]
        strides = map(j -> j == 0 || isempty(stands[j]) ? 0 : group_stride(e, stands[j], gdom), axes)
        any(isnothing, strides) && return nothing
        found[n] = Strided(g.values[y].eltype, e.constant, map(extent, axes), strides, nothing, y)
    end
    order = (keys(t.inputs)..., t.outputs...)
    all(n -> haskey(found, n), order) || return nothing
    names_t = axis_names(t)
    extents = map(name -> haskey(by_name, name) ? extent(by_name[name]) : 1, names_t)
    Binding(k, NamedTuple{names_t}(extents), NamedTuple{order}(Tuple(found[n] for n in order)))
end

# Whether index formula `y` of a group is formula `x` of a template's group,
# each axis of the template's the group's it `stands` for, the first fastest:
# their constants aside unless `exact`, since a constant may be an extent.
function same_formula(x::Affine, y::Affine, stands, dom, exact)
    is_affine(x) && is_affine(y) && (!exact || x.constant == y.constant) || return false
    seen = 0
    for (v, c) in x.terms
        p = 1
        for k in get(stands, v.n, ())
            coefficient(y, k) == c * p || return false
            p *= dom[k]
            seen += 1
        end
    end
    seen == length(y.terms)
end

# Whether two groups may unify: of one kind, with as many folds and other
# members, which apply the same functions to as many loads.
function alike(a::GroupView, b::GroupView)
    shapes(x) = sort!([term_shape(x.terms[m]) for m in members(x) if haskey(x.terms, m)])
    a.kind === b.kind && length(a.reductions) == length(b.reductions) && length(a.outputs) == length(b.outputs) && shapes(a) == shapes(b)
end

# The bindings of a template's group, `tg` as `template_group` gives it, to a
# group of the plan, unified with literals compared (`exact`) or not; none
# when they differ.
function unify_group(t::Template, k, tg, g::GroupView, exact)
    tg !== nothing && alike(tg.group, g) || return Binding[]
    a = tg.group
    u = Unifier(a, g, exact)
    found = Binding[]
    unify_members!(u, members(a), members(g), falses(length(members(g)))) do
        all(v -> haskey(u.values, v), tg.inputs) || return false
        append!(found, axis_bindings(t, k, tg, g, u))
        !isempty(found)
    end
    found
end

"""
    match_template(template, k, target, group) -> bindings

The bindings of `group`, a `GroupView`, to `template`, the `k`th of its
library's: the template, traced at the extents and element types a binding
gives its axes and arrays, computes what the group does, term for term. Each
array has every axis its template names, of extent one where no axis of the
group stands for it. More than one when axes of the template are used alike.
"""
# Standard numeric types accepted by a template that does not declare `eltypes`.
const TEMPLATE_NUMERIC = Union{Base.IEEEFloat, BFloat16, Base.BitSigned, Base.BitUnsigned, Bool, Complex}

function template_accepts(t::Template, ::Type{T}) where {T}
    t.eltypes === nothing ? (T <: TEMPLATE_NUMERIC) : (T in t.eltypes)
end

function match_template(t::Template, k, target, g::GroupView)
    rewrites = rewrite_policy(target)
    probe = probe_extents(t)
    # Told apart from the template traced in Float32 before it is traced at
    # the group's types, which must be dense and accepted by the template.
    shape = probe_group(t, rewrites)
    shape === nothing || alike(shape.group, g) || return Binding[]
    ms = members(g)
    reads = unique(l.value for term in group_terms(g) for l in loads(term) if !(l.value in ms))
    all(v -> !is_packed(g.values[v]), reads) || return Binding[]
    types = unique(g.values[v].eltype for v in reads)
    !isempty(types) && all(T -> template_accepts(t, T), types) || return Binding[]
    for ts in Iterators.product(ntuple(_ -> types, length(t.inputs))...)
        found = Binding[]
        for b in unify_group(t, k, cached_template_group(t, rewrites, ts, probe), g, false)
            Tuple(b.arrays[n].eltype for n in keys(t.inputs)) == ts || continue
            exact = unify_group(t, k, cached_template_group(t, rewrites, ts, b.extents), g, true)
            any(e -> same_binding(e, b), exact) && push!(found, b)
        end
        isempty(found) || return found
    end
    Binding[]
end

# Bindings alike over their axes wider than one: the template traced at the
# extents found has none of the others.
view_key(s::Strided) = (s.eltype, s.offset, [(n, d) for (n, d) in zip(s.size, s.strides) if n != 1], s.value)
same_binding(a::Binding, b::Binding) =
    a.template == b.template && keys(a.arrays) == keys(b.arrays) && map(view_key, a.arrays) == map(view_key, b.arrays)

## The implementation a library is.

# A group's binding to each of the library's templates it computes, those
# the library supports, the first template's first; or, for a group of
# several folds each of which computes a template alone, alike but for where
# their arrays start, their bindings, when the library supports them as one.
function Implement.claims(l::Library, target, g)
    found = Any[b for b in bindings(l, target, g) if Base.invokelatest(supports, l, target, b)::Bool]
    isempty(found) || return found
    bs = instances(l, target, g)
    bs === nothing ? found : Any[bs]
end

# What makes instances alike: all but where their arrays start.
layout_key(b::Binding) = (b.template, b.extents, map(s -> (s.eltype, s.size, s.strides), b.arrays))

function instances(l::Library, target, g)
    length(members(g)) > 1 && isempty(g.outputs) || return nothing
    bs = Binding[]
    for m in members(g)
        b = bindings(l, target, member_view(g, m))
        isempty(b) && return nothing
        push!(bs, first(b))
    end
    allequal(map(layout_key, bs)) && Base.invokelatest(supports, l, target, bs)::Bool ? bs : nothing
end

# Fold `m` of a group as a group of its own over its own positions (see
# `own_domain`).
member_view(g, m) = GroupView(g.kind, own_domain(g, m), [m], Int[], Dict{Int, Term}(m => g.terms[m]), Dict{Int, Int}(m => get(g.phase, m, 1)),
    g.primary_axes, g.values, Dict{Int, Union{Nothing, Tuple{Vararg{Affine}}}}(m => g.placement[m]), g.bytes, g.reference)

# A group's binding to each of the library's templates it computes. Matched
# once per group's terms and arrays: alike layers are one match. A group of
# another kind, or with other numbers of folds and members than the template
# traced in Float32, is none of its, which the cover asks of every group it
# prices.
function bindings(l::Library, target, g)
    found = Binding[]
    # A template's group is over one domain, each of its folds over all of it.
    all(r -> own_domain(g, r) == g.domain, g.reductions) || return found
    for (k, raw) in enumerate(Base.invokelatest(templates, l, target))
        t = raw::Template
        shape = probe_group(t, rewrite_policy(target))
        shape === nothing || shape.group.kind === g.kind && length(shape.group.reductions) == length(g.reductions) &&
            length(shape.group.outputs) == length(g.outputs) || continue
        valued = sort!(Tuple{Int, DataType, Tuple{Vararg{Int}}, Bool}[(v, x.eltype, x.dims, x.stored) for (v, x) in g.values]; by = first)
        ms = members(g)
        key = Key(Any[objectid(t), k, rewrite_policy(target), g.kind, g.domain, ms,
            Any[get(g.terms, m, nothing) for m in ms], Any[g.values[m].guard for m in ms], Any[g.placement[m] for m in ms], valued])
        matches = MATCHES[]
        bs = matches === nothing ? missing : @lock MATCHES_LOCK get(matches, key, missing)
        if bs === missing
            bs = match_template(t, k, target, g)
            matches === nothing || @lock MATCHES_LOCK matches[key] = bs
        end
        append!(found, bs)
    end
    found
end

# A library recomputes folds where it reads them when a template's group does,
# as attention's recomputes its scores: the cover then proposes recomputing
# the folds of a plan, for the library to claim the groups that form.
Base.@nospecializeinfer Implement.recomputes_folds(@nospecialize(l::Library), target) = any(Base.invokelatest(templates, l, target)) do t
    tg = probe_group(t, rewrite_policy(target))
    tg !== nothing && !isempty(recomputed_in(tg.group))
end

# A library's launch moves the group's bytes and does the products its folds
# sum, in the type of their factors.
function Implement.estimate(::Library, b, target, g)
    flops, factor = 0.0, Float32
    for r in g.reductions
        fs = product_factors(g.values[r].fold, g.terms[r])
        fs === nothing && continue
        flops += 2.0 * prod(g.domain; init = 1)
        x = first(fs)
        factor = x isa Apply && x.f isa Cast ? term_eltype(only(x.args), g) : term_eltype(x, g)
    end
    [Work(g.bytes; flops, factor)]
end

# A claim is a binding, or instances' bindings; a library that defines its
# own of these methods need not say which.
Implement.record_name(l::Library, claim) = binding_name(l, claim)
binding_name(l, b::Binding) = string(nameof(typeof(l)), " ", b.template, " ",
    join((string(n, "=", e) for (n, e) in pairs(b.extents)), " "), " ",
    join((string(n, " ", s.eltype, " +", s.offset, " ", s.strides) for (n, s) in pairs(b.arrays)), ", "))
binding_name(l, bs::Vector{Binding}) = string(binding_name(l, first(bs)), " ×", length(bs))

Base.@nospecializeinfer Implement.build_claim(@nospecialize(l::Library), claim, target, g, buffers, resources) =
    Base.invokelatest(build, l, target, with_buffers(claim, buffers), resources)
with_buffers(b::Binding, buffers) =
    Binding(b.template, b.extents, map(s -> Strided(s.eltype, s.offset, s.size, s.strides, buffers[s.value], s.value), b.arrays))
with_buffers(bs::Vector{Binding}, buffers) = [with_buffers(b, buffers) for b in bs]
remap_binding(b::Binding, order) =
    Binding(b.template, b.extents, map(s -> Strided(s.eltype, s.offset, s.size, s.strides, s.buffer, order[s.value]), b.arrays))
remap_binding(bs::Vector{Binding}, order) = [remap_binding(b, order) for b in bs]

# A library proposes, for each template that is one fold, each fold that
# computes the template's term up to its factors (see `factors_stored`) and
# either shares a group with other values, a group recomputes it, or a
# factor is computed where the fold reads it: the cover plans the fold as a
# group of its own, its computed factors stored apart, which the library then
# claims or not. A product with work after it, which another kernel then
# does, and one with work before it, the factors that work computes stored,
# are one case: the fold's term is the template's, its factors aside. Folds
# of a group alike in their template and their factors are proposed together
# too, for the library to claim as one. Of a group it does not claim whole,
# it proposes the most folds that are instances of one template alike, when
# it supports them as one.
function Implement.candidates(l::Library, target, p::Plan, groups)
    folds = Any[]
    for raw in Base.invokelatest(templates, l, target)
        t = raw::Template
        tg = probe_group(t, rewrite_policy(target))
        (tg === nothing || members(tg.group) != tg.group.reductions || length(tg.group.reductions) != 1) && continue
        r = only(tg.group.reductions)
        push!(folds, (tg.group.values[r].fold, tg.group.terms[r]))
    end
    isempty(folds) && return Candidate[]
    # The factors fold `r` stores to compute a template's term, by the
    # first template whose term it computes; nothing where it computes none.
    function stored_for(r)
        d = p.graph.values[r].definition
        d isa Reduction || return nothing
        for (k, (fold, term)) in enumerate(folds)
            isequal(fold, d.fold) || continue
            s = factors_stored(term, p.graph, p.stored, d.operand)
            s === nothing || return (k, s)
        end
        nothing
    end
    found = Candidate[]
    seen = Set{Candidate}()
    propose!(sets, stored) = (q = Candidate(sets, stored); q in seen || (push!(seen, q); push!(found, q)))
    for k in groups
        grp = p.groups[k]
        grp.kind isa ReductionKind || continue
        folds_alike = Dict{Any, Vector{Int}}()
        ms = members(grp)
        for r in grp.reductions
            m = stored_for(r)
            m === nothing && continue
            length(ms) > 1 || !isempty(last(m)) || continue
            propose!([[r]], last(m))
            push!(get!(() -> Int[], folds_alike, m), r)
        end
        for ((_, stored), rs) in folds_alike
            length(rs) > 1 && propose!([sort(rs)], stored)
        end
        roots = group_terms(grp)
        for t in subterms(roots; nested = true)
            t isa Recomputed || continue
            m = stored_for(t.value)
            m === nothing || propose!([[t.value]], last(m))
        end
        length(grp.reductions) > 1 || continue
        g = group_view(p, grp)
        isempty(Implement.claims(l, target, g)) || continue
        classes = Dict{Any, Vector{Pair{Int, Binding}}}()
        for r in g.reductions
            b = bindings(l, target, member_view(g, r))
            isempty(b) || push!(get!(() -> Pair{Int, Binding}[], classes, layout_key(first(b))), r => first(b))
        end
        isempty(classes) && continue
        class = argmax(length, values(classes))
        length(class) > 1 && Base.invokelatest(supports, l, target, last.(class))::Bool && propose!([sort(first.(class))], Int[])
    end
    found
end

"""
    factors_stored(term, graph, stored, operand) -> maps or nothing

The maps to store for what `operand`, a fold's in `graph` (`stored` as a plan
stores its values), computes to be a template's fold's `term` read from
storage: nothing where it is not, up to its factors. The term's functions
are the operand's maps', conversions aside, either order of a commutative
function's arguments; each load of the term is a factor, which the operand
reads stored, or reads through conversions alone from a value stored, or
computes in a map of its own. A factor computed is stored where its
element type is narrowest, the reader's side on a tie, as a half-precision
product converts a factor the program rounded to its type: so a norm or an
activation before the template's term is a factor computed, as work after
it is not the fold's. The index of each read is the template's match's to
compare (see `match_template`) once the fold reads its factors stored.
"""
function factors_stored(term::Term, graph, stored, operand::Operand)
    found = Int[]
    factors_stored!(found, term, graph, stored, operand) ? unique!(found) : nothing
end

reads_unstored(stored, o) = o isa Read && !stored[o.value]

# A map of `graph` that converts a value the plan does not store.
function conversion(graph, stored, o)
    reads_unstored(stored, o) || return false
    d = graph.values[o.value].definition
    d isa Pointwise && d.f isa Cast
end

function factors_stored!(found, t::Term, graph, stored, o::Operand)
    t isa Apply && t.f isa Cast && return factors_stored!(found, only(t.args), graph, stored, o)
    t isa Load && return factor!(found, graph, stored, o)
    t isa Lit && return o isa Literal && typeof(o.value) === typeof(t.value)
    t isa Apply || return false
    while conversion(graph, stored, o)
        o = only(graph.values[o.value].definition.operands)
    end
    reads_unstored(stored, o) || return false
    d = graph.values[o.value].definition
    d isa Pointwise && isequal(d.f, t.f) && length(d.operands) == length(t.args) || return false
    n = length(found)
    all(k -> factors_stored!(found, t.args[k], graph, stored, d.operands[k]), eachindex(t.args)) && return true
    resize!(found, n)
    length(t.args) == 2 && any(f -> f === t.f, COMMUTATIVE) || return false
    all(((x, y),) -> factors_stored!(found, x, graph, stored, y), zip(t.args, reverse(d.operands))) && return true
    resize!(found, n)
    false
end

# A factor `o` reads: stored, or through conversions from a value stored,
# adds nothing; computed by a map, the map along its conversions whose type
# is narrowest; a fold recomputed, or no read, is no factor.
function factor!(found, graph, stored, o)
    chain = Int[]
    while reads_unstored(stored, o)
        push!(chain, o.value)
        conversion(graph, stored, o) || break
        o = only(graph.values[o.value].definition.operands)
    end
    o isa Read || return false
    stored[o.value] && return true
    graph.values[o.value].definition isa Pointwise || return false
    push!(found, chain[argmin([graph.values[v].bits for v in chain])])
    true
end

# What a fold's term applies, conversions aside and a quotient a product, and
# how many loads it reads.
function term_shape(t::Term)
    fs = sort!([objectid(s.f === (/) ? (*) : s.f) for s in subterms((t,)) if s isa Apply && !(s.f isa Cast)])
    (fs, count(s -> s isa Load, subterms((t,))))
end
