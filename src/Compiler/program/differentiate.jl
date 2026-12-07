# Reverse-mode differentiation at the program level. Derivative rules are
# ordinary Julia on handles: each records its nodes into the same tape, so the
# backward graph is program code, planned together with the forward. The
# cotangent of a node of tuples is the tuple of its components' cotangents,
# each a handle or `nothing`, as a tuple element is the tuple of its
# components (see `components`).

public gradient, withgradient, scalar_partials, stated_derivatives, stopgrad, differentiating

const Handle = Union{Traced, TracedArray}

h(tape, id) = Traced(tape, id)
lit(@nospecialize(x::Traced), v) = convert(node(x).eltype, v)

"""
    scalar_partials(f, y, xs...) -> tuple

The partial derivatives of `y = f(xs...)`, a function of numbers, with respect
to each argument: a handle or number per argument, or `nothing` where the
argument has none. `y` is the result, which a derivative such as `exp`'s
reuses; the arguments are handles, or numbers where they are constants.

    scalar_partials(::typeof(tanh), y, x) = (1 - y * y,)
    scalar_partials(::typeof(/), y, a, b) = (1 / b, -y / b)

The caller multiplies each partial into the cotangent of `y`: a condition
selects it where it holds, a reciprocal `1 / x` divides it by `x`, and a
partial no gradient needs is never computed. Define a method for a function
Tempest records whole, one that branches on its argument, say, to make it
differentiable, or for one whose code traces, to differentiate it by the
statement where it is broadcast, where the code's derivative at a branch is
not the function's.
"""
function scalar_partials(f, y, xs...)
    partials = stated_derivatives(f, y, xs...)
    partials === nothing && throw(ArgumentError("no derivative rule for $f; define Tempest.scalar_partials(::typeof($f), y, xs...)"))
    partials
end

"""
    stated_derivatives(f, y, xs...) -> tuple or nothing

The partial derivatives of `y = f(xs...)` with respect to each argument, as
`f`'s package states them through ChainRulesCore's `@scalar_rule`, `nothing`
for an argument with none; `nothing` for a function with no statement:
Flux's `xlogy`, NNlib's activations and SpecialFunctions' `erf` state theirs.
They are taken as the function's own where it has none of its own, for a
function whose code traces, whose derivative at a branch may not be the
function's, and for one recorded whole, whose code cannot be differentiated.
"""
function stated_derivatives(f, @nospecialize(y::Traced), @nospecialize(xs::Union{Traced, Number}...))
    applicable(derivatives_given_output, y, f, xs...) || return nothing
    partials_by_result = derivatives_given_output(y, f, xs...)
    length(partials_by_result) == 1 || return nothing
    map(d -> d isa AbstractZero ? nothing : d, only(partials_by_result))
end
stated_derivatives(f, y, xs...) = nothing

# A partial's contribution to its argument's cotangent, `g` times it: a
# constant one is `g`, a constant zero none, another constant one of `g`'s
# type (`1 / n` of an integer `n` is a Float64), a condition `g` where it
# holds; a reciprocal divides `g`, and a negation negates its contribution, so
# a derivative stated as `1 / x` costs what `g / x` does.
contribution(g, ::Nothing) = nothing
contribution(g, d::Number) = iszero(d) ? nothing : isone(d) ? g : isone(-d) ? -g : g * lit(g, d)
function contribution(g, d::Traced)
    n = node(d)
    n.eltype === Bool && return ifelse(d, g, zero(g))
    n.op isa Map{typeof(-)} && length(n.inputs) == 1 && return -contribution(g, h(d.tape, only(n.inputs)))
    n.op isa Map{typeof(inv)} && return g / h(d.tape, only(n.inputs))
    numerator = n.op isa Map{typeof(/)} ? d.tape.nodes[n.inputs[1]].op : nothing
    numerator isa Constant && isone(numerator.value) && return g / h(d.tape, n.inputs[2])
    g * d
end

# The result of a function with a stated derivative is the code's, but its
# derivative is the statement's.
scalar_partials(s::Stated, y, result, xs...) = (nothing, scalar_partials(s.f, y, xs...)...)

# Whether `f`'s derivative at `xs` is stated: by a method of its own, or by its
# package in a statement that runs on handles; one that branches on its
# argument leaves the derivative of the code.
function derivatives_stated(f, y, xs...)
    rule = which(scalar_partials, Tuple{Core.Typeof(f), Traced, map(Core.Typeof, xs)...})
    rule === which(scalar_partials, Tuple{Any, Any, Vararg{Any}}) || return true
    mark = length(y.tape.nodes)
    partials = try
        stated_derivatives(f, y, xs...)
    catch
        nothing
    end
    resize!(y.tape.nodes, mark)
    partials !== nothing
end

const NONDIFFERENTIABLE = (
    sign, floor, ceil, round, trunc, isnan, isinf, isfinite, signbit, !, <, <=, >, >=, ==, !=,
    isless, &, |, xor, rem, mod, div, fld, cld,
)
for f in NONDIFFERENTIABLE
    @eval scalar_partials(::typeof($f), y, xs...) = map(_ -> nothing, xs)
end

scalar_partials(::typeof(identity), y, x) = (1,)
scalar_partials(::Cast, y, x) = (1,)
scalar_partials(::typeof(+), y, a, b) = (1, 1)
scalar_partials(::typeof(-), y, a, b) = (1, -1)
scalar_partials(::typeof(-), y, a) = (-1,)
scalar_partials(::typeof(*), y, a, b) = (b, a)
scalar_partials(::typeof(/), y, a, b) = (1 / b, -y / b)
scalar_partials(::typeof(muladd), y, a, b, c) = (b, a, 1)
scalar_partials(::typeof(^), y, a, b::Traced) = (b * a^(b - 1), node(b).eltype <: Integer ? nothing : y * log(a))
scalar_partials(::typeof(^), y, a, b::Real) = (b * a^(b - 1), nothing)
scalar_partials(::typeof(exp), y, x) = (y,)
scalar_partials(::typeof(exp2), y, x) = (y * lit(y, log(2)),)
scalar_partials(::typeof(exp10), y, x) = (y * lit(y, log(10)),)
scalar_partials(::typeof(expm1), y, x) = (y + 1,)
scalar_partials(::typeof(log), y, x) = (1 / x,)
scalar_partials(::typeof(log2), y, x) = (1 / (x * lit(y, log(2))),)
scalar_partials(::typeof(log10), y, x) = (1 / (x * lit(y, log(10))),)
scalar_partials(::typeof(log1p), y, x) = (1 / (x + 1),)
scalar_partials(::typeof(sqrt), y, x) = (1 / (2 * y),)
scalar_partials(::typeof(cbrt), y, x) = (1 / (3 * y * y),)
scalar_partials(::typeof(abs), y, x) = (sign(x),)
scalar_partials(::typeof(abs2), y, x) = (2 * x,)
scalar_partials(::typeof(inv), y, x) = (-(y * y),)
scalar_partials(::typeof(sin), y, x) = (cos(x),)
scalar_partials(::typeof(cos), y, x) = (-sin(x),)
scalar_partials(::typeof(tan), y, x) = (1 + y * y,)
scalar_partials(::typeof(sinh), y, x) = (cosh(x),)
scalar_partials(::typeof(cosh), y, x) = (sinh(x),)
scalar_partials(::typeof(tanh), y, x) = (1 - y * y,)
scalar_partials(::typeof(asin), y, x) = (1 / sqrt(1 - x * x),)
scalar_partials(::typeof(acos), y, x) = (-(1 / sqrt(1 - x * x)),)
scalar_partials(::typeof(atan), y, x) = (1 / (1 + x * x),)
scalar_partials(::typeof(asinh), y, x) = (1 / sqrt(x * x + 1),)
scalar_partials(::typeof(acosh), y, x) = (1 / sqrt(x * x - 1),)
scalar_partials(::typeof(atanh), y, x) = (1 / (1 - x * x),)
function scalar_partials(::typeof(atan), y, a, b)
    u = a * a + b * b
    (b / u, -a / u)
end
function scalar_partials(::typeof(max), y, a, b)
    larger = a >= b
    (larger, !larger)
end
function scalar_partials(::typeof(min), y, a, b)
    smaller = a <= b
    (smaller, !smaller)
end
scalar_partials(::typeof(ifelse), y, c, a, b) = (nothing, c, !c)
scalar_partials(::typeof(copysign), y, a, b) = (ifelse(signbit(a) == signbit(b), one(y), -one(y)), nothing)
scalar_partials(::typeof(flipsign), y, a, b) = (ifelse(signbit(b), -one(y), one(y)), nothing)

# Constants among a map's inputs are plain numbers to its rule.
function rule_argument(tape, id)
    op = tape.nodes[id].op
    op isa Constant && op.value isa Number ? op.value : h(tape, id)
end

# A float argument narrower than the map's result `T` is read by its rule in
# `T`, as Julia's arithmetic promotes it before computing: `x / c` of a
# Float64 `x` and a Float32 `c` divides by `Float64(c)`, so its derivative
# `1 / c` is the reciprocal of that, where the rule given `c` itself would
# compute a Float32 reciprocal and widen it after, wrong in the eighth digit;
# `atan(a, b)`'s `a² + b²` and `c ^ x`'s `log(c)` are so too. Integers stay
# as they are: an integer power is not a float one.
function rule_argument(tape, id, T)
    x = rule_argument(tape, id)
    narrower(tape.nodes[id].eltype, T) ? convert(T, x) : x
end

"Whether `S` is a float narrower than the float `T`, which it promotes to."
narrower(S, T) = S <: AbstractFloat && T <: AbstractFloat && S !== T && promote_type(S, T) === T

function pullback(op::Map, n, id, g, tape)
    xs = map(i -> rule_argument(tape, i, n.eltype), n.inputs)
    map(d -> contribution(g, d), scalar_partials(op.f, h(tape, id), xs...))
end

# A component's cotangent is its tuple's there, and a tuple's are its
# components'.
pullback(::Map{Component{I}}, n, id, g, tape) where {I} =
    (ntuple(k -> k == I ? g : nothing, fieldcount(tape.nodes[only(n.inputs)].eltype)),)
pullback(::Map{typeof(tuple)}, n, id, g, tape) = g

# Cotangents summed, a tuple's component by component.
plus(a, b) = a === nothing ? b : b === nothing ? a : a isa Tuple ? map(plus, a, b) : a + b

"Whether elements of `T` have cotangents: floating-point numbers, and tuples with one among them."
differentiable(T) = T <: AbstractFloat || T <: Tuple && any(differentiable, fieldtypes(T))

reduce_handle(tape, x, axes; scalar) =
    h(tape, record!(tape, Reduce(SumFold(), axes), (x.id,), scalar ? () : ntuple(d -> d in axes ? 1 : node(x).dims[d], length(node(x).dims)), node(x).eltype; scalar))

expand(tape, g::Tuple, dims; scalar = false) = map(c -> c === nothing ? nothing : expand(tape, c, dims; scalar), g)
function expand(tape, g, dims; scalar = false)
    n = node(g)
    n.dims == dims && n.scalar == scalar && return g
    # A constant expands to a constant, which later rules can see through.
    n.op isa Constant && n.op.value isa Number && return h(tape, record!(tape, Constant(n.op.value), (), dims, n.eltype; scalar))
    h(tape, record!(tape, Map(identity), (g.id,), dims, n.eltype; scalar))
end

function pullback(op::Reduce, n, id, g, tape)
    x = h(tape, only(n.inputs))
    xn = node(x)
    contribution = fold_pullback(op.fold, x, h(tape, id), g, op.axes, n.scalar, tape)
    (expand(tape, contribution, xn.dims; scalar = xn.scalar),)
end

fold_pullback(::SumFold, x, y, g, axes, full, tape) = g
function fold_pullback(f::Relative, x, y, g, axes, full, tape)
    f.observe == LOGSUMEXP || throw(ArgumentError("no derivative rule for a relative fold observed by $(f.observe)"))
    g * exp(x - y)
end

# An extreme's cotangent goes to the element `findmax` or `findmin` finds,
# the first of equals, as Zygote's does: a fold of each element with its
# position finds it, and the position, an integer, is the same wherever the
# fold runs. Shared among the elements equal to the extreme, it compared
# each with an extreme computed elsewhere, and a recomputed element can
# differ in its last bit, as a sum's order does on a device: none was
# equal, and the cotangent was NaN.
function fold_pullback(f::Union{MaxFold, MinFold}, x, y, g, axes, full, tape)
    xn = node(x)
    T = xn.eltype
    largest = f isa MaxFold
    positions = h(tape, constant!(tape, reshape(1:prod(xn.dims), xn.dims)))
    pairs = record_map(tuple, x, positions)
    init = Initial{(largest ? typemin(T) : typemax(T), typemax(Int))}()
    where = GenericFold(; init, lift = identity, combine = Better{largest}(), observe = last)
    index = h(tape, record!(tape, Reduce(where, axes), (pairs.id,), node(y).dims, Int; scalar = full))
    cast(T, positions == index) * g
end

# A product's partial by one element is the product of the others, computed
# without dividing by zeros: with no zero in the slice it is the product over
# the element; with one zero it is the product of the rest at the zero.
function fold_pullback(::ProdFold, x, y, g, axes, full, tape)
    T = node(x).eltype
    is_zero = cast(T, x == zero(T))
    count = reduce_handle(tape, is_zero, axes; scalar = full)
    factors = x + is_zero
    rest = h(tape, record!(tape, Reduce(ProdFold(), axes), (factors.id,), node(y).dims, T; scalar = full))
    g * rest * (cast(T, count == 0) / factors + cast(T, count == 1) * is_zero)
end

function fold_pullback(f::GenericFold, x, y, g, axes, full, tape)
    f.pullback === nothing || return f.pullback(x, y, g, axes)
    each_element_pullback(f, x, y, g, axes, tape)
end

# A fold's derivative from its combine. The fold merges each element once,
# and its combine associates, so the state is
# `combine(combine(before, lift(x)), after)`, where `before` merges the
# elements before `x` along the reduced axes, in their linear order, and
# `after` those after it: two exclusive scans. The element's cotangent is the
# state's pulled back through those two combines and the lift, traced from
# their own code. In that order a `max` among the combine's components gives
# its cotangent to the first of equals, as a maximum's does: merged with the
# rest at once, each of equal elements found itself the larger and took it
# whole, so a maximum of one value twice counted its derivative twice. JAX
# differentiates a reduction by a function of the user's through that
# function applied in a tree of halves (`_reduce_jvp`), log₂ n levels each
# kept for the transpose; two scans keep one state per element.
function each_element_pullback(f::GenericFold, x, y, g, axes, tape)
    state = unobserved(f)
    xn, yn = node(x), node(y)
    s = f.observe === identity ? y :
        h(tape, record!(tape, Reduce(state, axes), (x.id,), yn.dims, fold_eltype(state, xn.eltype); scalar = yn.scalar))
    gs = f.observe === identity ? g : only(vjp!(tape, f.observe, (components(s),), g))
    before = scanned(tape, state, x, axes; exclusive = true)
    after = scanned(tape, state, x, axes; reverse = true, exclusive = true)
    only(vjp!(tape, e -> f.combine(f.combine(components(before), f.lift(e)), components(after)), (components(x),), gs))
end

# Scans.

"Handle `x` scanned by the fold `f` along `axes` (see `Accumulate`)."
scanned(tape, f, x, axes; reverse = false, exclusive = false) = h(tape, record!(tape, Accumulate(f, Tuple(axes), reverse, exclusive),
    (x.id,), node(x).dims, fold_eltype(f, node(x).eltype); scalar = node(x).scalar))

"""
The scan of a linear recurrence of vectors of `K` numbers, `v = M v′ + b`.
Its elements are the affine maps `v′ ↦ M v′ + b`, each the tuple of `M`'s
entries, column by column, then `b`'s; two compose the earlier first, and the
state is observed as its `b`, the recurrence from `v = 0`. A scan's
derivative is one, run the other way.
"""
struct Recurrence{K} <: Fold end

IR.fold_init(::Recurrence{K}, E) where {K} =
    ntuple(j -> j <= K * K && (j - 1) % K == (j - 1) ÷ K ? one(fieldtype(E, j)) : zero(fieldtype(E, j)), Val(K * K + K))
IR.fold_lift(::Recurrence, e) = e
function IR.fold_combine(::Recurrence{K}, a, b) where {K}
    entry(t, r, c) = t[(c - 1) * K + r]
    product = ntuple(j -> sum(l -> entry(b, (j - 1) % K + 1, l) * entry(a, l, (j - 1) ÷ K + 1), 1:K), Val(K * K))
    offset = ntuple(r -> sum(l -> entry(b, r, l) * a[K * K + l], 1:K) + b[K * K + r], Val(K))
    (product..., offset...)
end
IR.fold_observe(::Recurrence{K}, s) where {K} = ntuple(r -> s[K * K + r], Val(K))

pullback(op::Accumulate, n, id, g, tape) = (scan_pullback(op.fold, op, h(tape, only(n.inputs)), g, tape),)

"""
The cotangents of the inputs of the recurrence `n` (a `Loop` node, its inputs
as read anew), given its results' `cotangents`, by result: a recurrence over
the same steps, run the other way. Each of its steps runs the step again
from the state where it started, and pulls back through it the cotangent of
the state after it, carried from the step after, and of the step's results;
its results are the cotangents of the state before it, carried, of the
step's slices, and of what the step captures, summed over the steps. Each
step reads the arrays where the step it pulls back through read them, so
what it runs again is what that step computed, which the lowering finds
once.
"""
function loop_pullback(n, cotangents, tape)
    body = n.op.body
    step = body.program
    nstate, nscanned, steps = length(body.carried), length(body.sliced), body.steps
    inputs = collect(n.inputs)
    results = length(step.results) - nstate
    argument(k) = step.nodes[step.arguments[k]]
    differentiates(k) = differentiable(tape.nodes[inputs[k]].eltype)
    states = filter(differentiates, 1:nstate)
    scanned = filter(differentiates, (nstate + 1):(nstate + nscanned))
    captured = filter(differentiates, (nstate + nscanned + 1):length(inputs))
    array(x) = TracedArray(tape, x.id)
    # The state where each step starts, and each scanned array with its steps
    # last. Tracers of the program's element types and ranks, kept in vectors
    # of `Any`, so that what walks them compiles once.
    along = Any[]
    for j in 1:nstate
        a = argument(j)
        push!(along, TracedArray(tape, record!(tape, Loop(body, results + j), inputs, a.scalar ? (steps,) : (a.dims..., steps), a.eltype)))
    end
    for i in 1:nscanned
        x, k = TracedArray(tape, inputs[nstate + i]), body.sliced[i]
        push!(along, k == ndims(x) ? x : permutedims(x, (1:(k - 1)..., (k + 1):ndims(x)..., k)))
    end
    seeded = sort!(collect(keys(cotangents)))
    for r in seeded
        push!(along, array(cotangents[r]))
    end
    captures = Any[h(tape, inputs[k]) for k in (nstate + nscanned + 1):length(inputs)]
    function zeros_of(id)
        a = tape.nodes[id]
        z = constant!(tape, zero(a.eltype))
        a.scalar ? Traced(tape, z) : TracedArray(tape, record!(tape, Map(identity), (z,), a.dims, a.eltype))
    end
    handle_of(c, like) = c === nothing ? zeros_of(like.id) : node(like).scalar ? Traced(tape, c.id) : array(c)
    function back(carried, xs)
        k = 0
        slice(scalar) = (x = xs[k += 1]; scalar ? x[] : x)
        forward = Any[]
        for j in 1:(nstate + nscanned)
            push!(forward, slice(argument(j).scalar))
        end
        given = Dict{Int, Any}()
        for r in seeded
            given[r] = slice(step.nodes[step.results[r]].scalar)
        end
        seeds = Any[]
        for r in 1:results
            c = get(given, r, nothing)
            j = findfirst(==(r), body.carried)
            push!(seeds, j !== nothing && j in states ? plus(h(tape, carried[findfirst(==(j), states)].id), c === nothing ? nothing : h(tape, c.id)) :
                c === nothing ? nothing : h(tape, c.id))
        end
        arguments = Any[Any[h(tape, x.id) for x in forward]; captures]
        found = vjp!(tape, (a...) -> Tuple(replay!(tape, step, a)[1:results]), arguments, Tuple(seeds))
        Tuple(handle_of(found[k], k <= nstate + nscanned ? forward[k] : captures[k - nstate - nscanned]) for k in [states; scanned; captured])
    end
    start = Tuple(Any[Any[zeros_of(inputs[j]) for j in states]; fill(nothing, length(scanned) + length(captured))])
    (; stacked) = traced_loop(back, Tuple(Any[eachslice(x; dims = ndims(x)) for x in along]), start, true; reverse = !body.reverse)
    contributions = Any[nothing for _ in inputs]
    # The cotangent of the state the loop starts from, at the step it runs first.
    first_step = body.reverse ? steps : 1
    for (i, j) in enumerate(states)
        x = stacked[i]
        contributions[j] = h(tape, (ndims(x) == 1 ? x[first_step] : x[ntuple(_ -> Colon(), ndims(x) - 1)..., first_step]).id)
    end
    for (i, k) in enumerate(scanned)
        x, a = stacked[length(states) + i], body.sliced[k - nstate]
        m = ndims(x)
        contributions[k] = h(tape, (a == m ? x : permutedims(x, (1:(a - 1)..., m, a:(m - 1)...))).id)
    end
    for (i, k) in enumerate(captured)
        x, c = stacked[length(states) + length(scanned) + i], tape.nodes[inputs[k]]
        total = c.scalar ? sum(x) : reshape(sum(x; dims = ndims(x)), c.dims)
        contributions[k] = h(tape, total.id)
    end
    contributions
end

"The nodes of program `p` recorded on `inputs`, handles of its arguments: a handle of each of its results."
function replay!(tape, p::Program, inputs)
    at = zeros(Int, length(p.nodes))
    foreach((a, x) -> at[a] = x.id, p.arguments, inputs)
    for (id, n) in enumerate(p.nodes)
        n.op isa Argument && continue
        at[id] = record!(tape, n.op, map(i -> at[i], n.inputs), n.dims, n.eltype; scalar = n.scalar)
    end
    map(r -> h(tape, at[r]), p.results)
end

# A sum's prefixes: each element enters every prefix after it, so its
# cotangent is the sum of theirs, the scan of the cotangent the other way.
scan_pullback(::SumFold, op, x, g, tape) = scanned(tape, SumFold(), g, op.axes; reverse = !op.reverse, op.exclusive)

# Any other scan steps `s = combine(s′, lift(x))`, whose partials by the
# state before, `J`, and by the element are traced from the combine's own
# code at the exclusive prefix: `J` by one pullback per component of the
# state, the element's by one of the state's cotangent. That cotangent
# gathers what each result reads of its state and, through `J`, the next
# state's: a linear recurrence run the other way, the scan of `Recurrence`.
# Taken as `J` times the cotangent, its maps read no `J` of the next
# position. So a product's derivative is the prefix before each element
# times a recurrence by the elements, and a zero divides nothing; a
# maximum's passes where the prefix or the element holds it, the prefix on
# ties, as `max` does; and a linear recurrence's is a linear recurrence.
function scan_pullback(f::Fold, op, x, g, tape)
    S = fold_types(f, node(x).eltype).state
    k, T = fieldcount(S), promote_type(fieldtypes(S)...)
    # What each result reads of the state.
    o = observer(f)
    gs = o === nothing ? (g,) : o === identity ? g : only(vjp!(tape, o, (prefixes(tape, f, x, op),), g))
    before = prefixes(tape, f, x, op; exclusive = true)
    e = components(x)
    step(s, e) = fold_combine(f, s, fold_lift(f, e))
    unit = h(tape, constant!(tape, one(T)))
    columns = map(c -> first(vjp!(tape, step, (before, e), ntuple(j -> j == c ? unit : nothing, k))), 1:k)
    entry(c) = c === nothing ? zero(T) : cast(T, c)
    M = [entry(columns[c][r]) for c in 1:k for r in 1:k]
    gy = map(entry, gs)
    b = op.exclusive ? gy : ntuple(r -> sum(c -> M[(c - 1) * k + r] * gy[c], 1:k), k)
    later = components(scanned(tape, Recurrence{k}(), record_map(tuple, M..., b...), op.axes; reverse = !op.reverse, exclusive = true))
    last(vjp!(tape, step, (before, e), op.exclusive ? later : map(+, gy, later)))
end

# The states a scan of `x` by `f` reads, at each position: a tuple of handles,
# a builtin fold's one component as it observes it.
function prefixes(tape, f, x, op; exclusive = op.exclusive)
    state = unobserved(f)
    state === nothing && return (scanned(tape, f, x, op.axes; op.reverse, exclusive),)
    components(scanned(tape, state, x, op.axes; op.reverse, exclusive))
end

# A fold of functions observing its state as it is, and how it observes it;
# nothing for a builtin fold.
unobserved(f::GenericFold) = GenericFold(f.init, f.lift, f.combine, identity, nothing)
unobserved(f::InSequence) = (s = unobserved(f.fold); s === nothing ? nothing : InSequence(s))
unobserved(::Fold) = nothing
observer(f::GenericFold) = f.observe
observer(f::InSequence) = observer(f.fold)
observer(::Fold) = nothing

function pullback(op::Contract, n, id, g, tape)
    a, b = map(i -> TracedArray(tape, i), n.inputs)
    gg = TracedArray(tape, g.id)
    da = contract(gg, b, op.out, op.b, op.a)
    db = contract(a, gg, op.a, op.out, op.b)
    (h(tape, da.id), h(tape, db.id))
end

pullback(::Reshape, n, id, g, tape) =
    (h(tape, record!(tape, Reshape(), (g.id,), tape.nodes[only(n.inputs)].dims, node(g).eltype; scalar = tape.nodes[only(n.inputs)].scalar)),)

pullback(op::Permute, n, id, g, tape) =
    (h(tape, record!(tape, Permute(Tuple(invperm(op.perm))), (g.id,), tape.nodes[only(n.inputs)].dims, node(g).eltype)),)

# A selection and a scatter are each other's adjoints; their index arrays get
# no cotangent.
function pullback(op::Select, n, id, g, tape)
    inverse = inverse_selection(op, n, g, tape)
    inverse === nothing || return (h(tape, inverse), map(_ -> nothing, Base.tail(n.inputs))...)
    adjoint_selection(Scatter(op.indices), n, g, tape)
end
pullback(op::Scatter, n, id, g, tape) = adjoint_selection(Select(op.indices), n, g, tape)

# A write's cotangent reaches the old contents where no active element was
# written, and each active element written at its position. Where elements may
# land at one position (an index array that may repeat), it reaches the active
# element that landed, as JAX finds it: the elements' positions are written the
# same way (with the same guard), and each element reads back whether its own
# landed.
function pullback(op::Update, n, id, g, tape)
    u = update_inputs(op, n.inputs)
    vn = tape.nodes[u.values]
    T = node(g).eltype
    zero_v = expand(tape, h(tape, constant!(tape, zero(T))), vn.dims; scalar = vn.scalar)
    tail = u.guard === nothing ? u.indices : (u.indices..., u.guard)
    contents = record!(tape, Update(op.indices, op.guarded), (g.id, zero_v.id, tail...), n.dims, T)
    selection = Select(map(i -> i isa IndexInput ? IndexInput(i.input - 1) : i, op.indices))
    written = record!(tape, selection, (g.id, u.indices...), vn.dims, T; scalar = vn.scalar)
    if any(i -> may_repeat(tape.nodes[i]), u.indices)
        positions = constant!(tape, reshape(Int32(1):Int32(prod(vn.dims)), vn.dims))
        unwritten = expand(tape, h(tape, constant!(tape, Int32(0))), n.dims)
        landed = record!(tape, Update(op.indices, op.guarded), (unwritten.id, positions, tail...), n.dims, Int32)
        read_back = record!(tape, selection, (landed, u.indices...), vn.dims, Int32)
        own = record!(tape, Map(==), (read_back, positions), vn.dims, Bool)
        written = record!(tape, Map(ifelse), (own, written, zero_v.id), vn.dims, T)
    elseif u.guard !== nothing
        written = record!(tape, Map(ifelse), (u.guard, written, zero_v.id), vn.dims, T)
    end
    (h(tape, contents), h(tape, written), map(_ -> nothing, tail)...)
end

# Whether an index array may name one position twice: one traced with more
# than one element, or a constant with a repeated entry.
may_repeat(n::Node) = n.op isa Constant ? !allunique(n.op.value) : prod(n.dims; init = 1) > 1

# A selection of whole axes, each by a constant permutation or as it is, has
# the selection by the inverse permutations as its adjoint: a gather, which
# fuses, where a scatter would not. Nothing for any other selection.
Base.@nospecializeinfer function inverse_selection(@nospecialize(op), n, g, tape)
    x = tape.nodes[first(n.inputs)]
    length(op.indices) == length(x.dims) && n.dims == x.dims || return nothing
    inputs = [g.id]
    indices = map(enumerate(op.indices)) do (axis, i)
        i isa AbstractRange && i == 1:x.dims[axis] && return i
        i isa IndexInput || return nothing
        c = tape.nodes[n.inputs[i.input]].op
        c isa Constant && c.value isa AbstractVector && length(c.value) == x.dims[axis] && isperm(c.value) || return nothing
        push!(inputs, constant!(tape, invperm(c.value)))
        IndexInput(length(inputs))
    end
    any(isnothing, indices) && return nothing
    record!(tape, Select(Tuple(indices)), inputs, x.dims, node(g).eltype)
end

function adjoint_selection(op, n, g, tape)
    x, indices... = n.inputs
    xn = tape.nodes[x]
    (h(tape, record!(tape, op, (g.id, indices...), xn.dims, node(g).eltype; scalar = xn.scalar)), map(_ -> nothing, indices)...)
end

# A layout of tuples moves their components alike.
for L in (:Reshape, :Permute, :Select, :Scatter, :Update)
    @eval function pullback(op::$L, n, id, g::Tuple, tape)
        parts = map(c -> c === nothing ? nothing : pullback(op, n, id, c, tape), g)
        ntuple(k -> map(p -> p === nothing ? nothing : p[k], parts), length(n.inputs))
    end
end

pullback(::Union{Constant, Argument}, n, id, g, tape) = map(_ -> nothing, n.inputs)

# Undo broadcasting: sum a contribution over the axes its input was broadcast
# along, and give it the input's shape and element type.
function unbroadcast(tape, @nospecialize(c::Traced), input)
    target = tape.nodes[input]
    fitted(tape, c, (; target.dims, target.scalar, target.eltype))
end

function unbroadcast(tape, c::Tuple, input)
    target = tape.nodes[input]
    map(c, fieldtypes(target.eltype)) do x, T
        x === nothing || !differentiable(T) ? nothing : fitted(tape, x, (; target.dims, target.scalar, eltype = T))
    end
end

function fitted(tape, c, target)
    cn = node(c)
    if cn.dims != target.dims || (cn.scalar != target.scalar)
        if target.scalar || isempty(target.dims)
            if !isempty(cn.dims)
                c = reduce_handle(tape, c, Tuple(1:length(cn.dims)); scalar = true)
            end
            if !target.scalar
                c = h(tape, record!(tape, Reshape(), (c.id,), (), node(c).eltype))
            end
        else
            padded = ntuple(k -> get(target.dims, k, 1), length(cn.dims))
            axes = Tuple(k for k in 1:length(cn.dims) if padded[k] == 1 && cn.dims[k] != 1)
            isempty(axes) || (c = reduce_handle(tape, c, axes; scalar = false))
            node(c).dims == target.dims || (c = h(tape, record!(tape, Reshape(), (c.id,), target.dims, node(c).eltype)))
        end
    end
    node(c).eltype === target.eltype ? c : cast(target.eltype, c)
end

## Shifts a loss does not depend on.
#
# The log-sum-exp written out, `m + log(Σ exp(x - m))`, is the same for every
# `m` constant along the sum, the maximum or any other, and so is a softmax
# written with one, `exp(x - m) / Σ exp(x - m)`. So a value read only as such
# a shift has no derivative there, though the rules would compute one, and
# the maximum's own derivative after it: contributions that sum to zero. What
# a loss does as `m` moves by `c` is found from the nodes between them, by the
# exponential law of relative folds (see `Relative`): `exp` turns a shift into
# a factor and `log` a factor into a shift; shifts add, factors multiply; a
# sum along axes `c` is constant along keeps a factor, a maximum or a
# log-sum-exp a shift. Where the loss stays, `m` gets nothing from the nodes
# between, as JAX's `logsumexp` stops the gradient of its maximum, without a
# function written to stop it.
#
# The derivatives of the nodes between are the same at every shift too, so
# their rules read them at the normal shift, `m + log(s)` for `s` the sum of
# `exp(y - m)`, where `s` is one. Then the rules read `y` and the log-sum-exp
# alone, as a named log-sum-exp's rule does, and nothing reads the maximum and
# the sum apart: the rewrites make them one fold (see `rewrite`).

"How a value moves as `m` moves by `c`: by `k c`, or by the factor `exp(k c)`."
struct Shift
    k::Int
end
struct Factor
    k::Int
end
const STILL = Shift(0)

factor(k) = iszero(k) ? STILL : Factor(k)
shift_of(r::Shift) = r.k
shift_of(r) = nothing
factor_of(r::Factor) = r.k
factor_of(r::Shift) = iszero(r.k) ? 0 : nothing
factor_of(r) = nothing

# Under each map, how its value moves as its inputs move, or nothing for a
# move the laws do not say.
function moved(op::Map, rs, mdims)
    f = op.f
    # Rounding to an integer is not a shift: its derivative is zero.
    (f === identity || f isa Cast{<:AbstractFloat}) && return only(rs)
    if f === (+) || f === (-)
        ks = map(shift_of, rs)
        any(isnothing, ks) && return nothing
        return Shift(f(ks...))
    elseif f === (*) || f === (/)
        ks = map(factor_of, rs)
        any(isnothing, ks) && return nothing
        return factor(f === (*) ? +(ks...) : -(ks...))
    elseif f === exp
        k = shift_of(only(rs))
        return k === nothing ? nothing : factor(k)
    elseif f === log
        k = factor_of(only(rs))
        return k === nothing ? nothing : Shift(k)
    end
    nothing
end

# A fold moves as its operand does only along axes `c` is constant along.
function moved(op::Reduce, rs, mdims)
    all(a -> get(mdims, a, 1) == 1, op.axes) || return nothing
    r = only(rs)
    op.fold isa SumFold && return factor_of(r) === nothing ? nothing : r
    op.fold isa Union{MaxFold, MinFold} && return shift_of(r) === nothing ? nothing : r
    op.fold == Relative(Exponential(), LOGSUMEXP) && return shift_of(r) === nothing ? nothing : r
    nothing
end

moved(op, rs, mdims) = nothing

# How the nodes between `m` and the loss move as `m` moves, through the
# readers `readers` lists for each node, when the loss stays; nothing when it
# does not. A move the laws do not say reaches the loss, since every node that
# moves is read on the way to it.
function moves_from(tape, loss, m, readers)
    mdims = tape.nodes[m].dims
    moves = Dict{Int, Union{Shift, Factor}}(m => Shift(1))
    pending = BitSet(readers[m])
    while !isempty(pending)
        id = popfirst!(pending)
        n = tape.nodes[id]
        r = moved(n.op, map(i -> get(moves, i, STILL), n.inputs), mdims)
        r === nothing && return nothing
        moves[id] = r
        r === STILL || union!(pending, readers[id])
    end
    get(moves, loss, STILL) === STILL ? moves : nothing
end

# The sum of `exp(y - m)` among the nodes `moves` lists, shaped as `m` is, for
# a `y` that stays: the sum the normal shift makes one. Nothing without one.
function shifted_sum(tape, m, moves)
    shape = (tape.nodes[m].dims, tape.nodes[m].scalar)
    for id in sort!(collect(keys(moves)))
        n = tape.nodes[id]
        n.op isa Reduce && n.op.fold isa SumFold && (n.dims, n.scalar) == shape || continue
        e = tape.nodes[only(n.inputs)]
        e.op isa Map && e.op.f === exp || continue
        d = tape.nodes[only(e.inputs)]
        d.op isa Map && d.op.f === (-) && length(d.inputs) == 2 && d.inputs[2] == m &&
            get(moves, d.inputs[1], STILL) === STILL && return id
    end
    nothing
end

# The nodes `moves` lists recorded anew at the normal shift: each node's id,
# and the id it is read at. Nothing without a sum to normalize.
function normal_shift!(tape, m, moves)
    s = shifted_sum(tape, m, moves)
    s === nothing && return nothing
    # A number filling the node's shape, as the node's value.
    filling(n, x) = record!(tape, Constant(convert(n.eltype, x)), (), n.dims, n.eltype; scalar = n.scalar)
    at = Dict(m => (h(tape, m) + log(h(tape, s))).id, s => filling(tape.nodes[s], 1))
    for id in sort!(collect(keys(moves)))
        haskey(at, id) && continue
        n = tape.nodes[id]
        inputs = map(i -> get(at, i, i), n.inputs)
        at[id] = if n.op isa Map
            # Constants fold, and identities simplify, as when traced: the
            # sum's log is zero, and a quotient by it the dividend.
            xs = map(i -> rule_argument(tape, i), inputs)
            any(x -> x isa Traced, xs) ? record_map(n.op.f, xs...).id : filling(n, n.op.f(xs...))
        else
            record!(tape, n.op, inputs, n.dims, n.eltype; scalar = n.scalar)
        end
    end
    at
end

# The shifts the pass reads — nodes of `range` and nodes before `range` that a
# kept node of `range` reads — that the loss does not depend on, and the nodes
# their rules read anew, at the normal shift. A node between two shifts is read
# as it is.
function cancelled_shifts!(tape, loss, range, keep)
    readers = [Int[] for _ in tape.nodes]
    for id in range
        keep[id] || continue
        foreach(i -> push!(readers[i], id), tape.nodes[id].inputs)
    end
    shifts = BitSet()
    at = Dict{Int, Int}()
    for m in 1:last(range)
        (m in range || !isempty(readers[m])) && keep[m] && m != loss && tape.nodes[m].eltype <: AbstractFloat || continue
        moves = moves_from(tape, loss, m, readers)
        moves === nothing && continue
        push!(shifts, m)
        any(id -> haskey(at, id), keys(moves)) && continue
        normal = normal_shift!(tape, m, moves)
        normal === nothing || merge!(at, normal)
    end
    shifts, at
end

# The reverse pass from the scalar node `loss` over the nodes `range` of the
# tape, recorded into the tape: the cotangent of each node it reaches. Nodes
# before `range` are constants to it.
function reverse_pass!(tape, loss, range)
    first_appended = length(tape.nodes) + 1
    cotangents = reverse_pass_nodes!(tape, loss, range)
    union!(tape.backward, first_appended:length(tape.nodes))
    cotangents
end

function reverse_pass_nodes!(tape, loss, range)
    cotangents = Dict{Int, Any}()
    cotangents[loss] = h(tape, constant!(tape, one(tape.nodes[loss].eltype)))
    keep = live(tape.nodes, [loss])
    shifts, at = cancelled_shifts!(tape, loss, range, keep)
    pull!(tape, cotangents, range, keep, shifts, at)
end

# The cotangents in `cotangents` pulled back through the nodes `range` that
# `keep` holds, to every node they read.
function pull!(tape, cotangents, range, keep, shifts = BitSet(), at = Dict{Int, Int}())
    for id in reverse(range)
        n = tape.nodes[id]
        (keep[id] && haskey(cotangents, id)) || continue
        read_anew = Node(n.op, map(i -> get(at, i, i), n.inputs), n.dims, n.eltype, n.scalar, n.bits, n.prototype)
        contributions = if n.op isa Loop
            # A recurrence's results pull back together, at the first of them
            # the pass reaches: every reader of any of them comes after them all.
            loops = [j for j in range if keep[j] && haskey(cotangents, j) && tape.nodes[j].op isa Loop &&
                tape.nodes[j].op.body === n.op.body && tape.nodes[j].inputs == n.inputs]
            any(>(id), loops) ? map(_ -> nothing, n.inputs) :
                loop_pullback(read_anew, Dict(tape.nodes[j].op.result => cotangents[j] for j in loops), tape)
        else
            pullback(n.op, read_anew, get(at, id, id), cotangents[id], tape)
        end
        for (input, c) in zip(n.inputs, contributions)
            (c === nothing || input in shifts) && continue
            tape.nodes[input].op isa Constant && continue
            differentiable(tape.nodes[input].eltype) || continue
            cotangents[input] = plus(get(cotangents, input, nothing), unbroadcast(tape, c, input))
        end
    end
    cotangents
end

"""
    vjp!(tape, f, inputs, g) -> cotangents

The cotangents of `inputs`, each a handle or a tuple of handles, through
`f(inputs...)` recorded into the tape, given `g`, the cotangent of its result:
a handle, or for a tuple a tuple of handles and `nothing`. Rules that pull
back through code of the user's, a scan's combine say, call it.
"""
function vjp!(tape, f, inputs, g)
    start = length(tape.nodes) + 1
    result = f(inputs...)
    cotangents = Dict{Int, Any}()
    seed!(tape, cotangents, result, g)
    pull!(tape, cotangents, start:length(tape.nodes), trues(length(tape.nodes)))
    cotangent(x::Traced) = get(cotangents, x.id, nothing)
    map(x -> x isa Tuple ? map(cotangent, x) : cotangent(x), inputs)
end

# The cotangent of `result`, filled out to its shape; a number has none.
function seed!(tape, cotangents, result, g)
    g === nothing && return
    result isa Tuple && return foreach((r, c) -> seed!(tape, cotangents, r, c), result, g)
    result isa Traced || return
    c = expand(tape, g, node(result).dims; scalar = node(result).scalar)
    cotangents[result.id] = plus(get(cotangents, result.id, nothing), c)
end

# The cotangent of node `id`: zero where the pass did not reach it, and
# nothing unless its elements are floating-point numbers.
function cotangent!(tape, cotangents, id)
    a = tape.nodes[id]
    a.eltype <: AbstractFloat || return nothing
    get(cotangents, id) do
        z = h(tape, constant!(tape, zero(a.eltype)))
        a.scalar ? z : h(tape, record!(tape, Map(identity), (z.id,), a.dims, a.eltype))
    end
end

"""
    differentiate(program) -> Program

The program extended by its reverse pass. `program` must have one scalar
result, the loss. The new program returns the loss and, in the structure of the
inputs, the gradient with respect to every floating-point input (`nothing` for
other inputs), with each struct a named tuple of its fields' and each vector a
vector of its elements', at the inputs' contents before the program writes any
of them; its writes are the program's.

```jldoctest
julia> p = differentiate(trace(x -> sum(abs2, x), [1.0, 2.0, 3.0]));

julia> interpret(p, [1.0, 2.0, 3.0])
(14.0, [2.0, 4.0, 6.0])
```
"""
function differentiate(p::Program)
    tape = Tape(copy(p.nodes), copy(p.backward))
    # A loss no input reaches is a constant of the results, a node here.
    s = p.output_structure
    loss = s isa Kept && s.value isa Number ? constant!(tape, s.value) :
        s isa Int && length(p.results) == 1 + length(p.writes) ? p.results[s] : nothing
    loss !== nothing && tape.nodes[loss].scalar || throw(ArgumentError("differentiate needs a program with one scalar result"))
    cotangents = reverse_pass!(tape, loss, eachindex(p.nodes))
    results = [loss]
    of = Pair{Int, Int}[]
    function result(position)
        position === nothing && return nothing
        g = cotangent!(tape, cotangents, p.arguments[position])
        g === nothing && return nothing
        push!(results, g.id)
        push!(of, length(results) => position)
        length(results)
    end
    gradients = tangent(result, p.input_structure)
    writes = map(((r, a),) -> (push!(results, p.results[r]); length(results) => a), p.writes)
    # Rules may build what nothing reads, such as a constant operand's share.
    prune(Program(tape.nodes, p.arguments, results, p.input_structure, (1, gradients...), tape.backward, writes, of))
end

"""
    Tempest.gradient(f, args...) -> gradients

The gradient of `f(args...)`, a number, with respect to each argument, a tuple
with one per argument, in that argument's structure: an array for each
floating-point array, and `nothing` for anything else. Numbers are constants,
among a gradient's arguments as among a program's, so a number to
differentiate by is an array, `[x]` say. A struct's gradient is a named tuple
of its fields', and a vector's a vector of its elements'. It is Zygote's
`gradient`, and `withgradient` returns the value too.

In traced code it differentiates `f` where it is called, so a training step
is a function like any other, traced and prepared as one program (see
`withgradient`). What `f` closes over is a constant to the gradient.
"""
gradient(@nospecialize(f), @nospecialize(args...)) = withgradient(f, args...).grad

"""
    Tempest.withgradient(f, args...) -> (val = value, grad = gradients)

The value of `f(args...)`, a number, and its gradient with respect to each
argument, as `gradient` returns it, as Zygote's `withgradient` does. On Julia
arrays it traces the same in-program differentiation and interprets the
resulting program.

In traced code it differentiates `f` where it is called, so a training step
is a function like any other, traced and prepared as one program:

    function step(params, state, batch)
        loss, (grads,) = Tempest.withgradient(p -> loss_of(p, batch), params)
        new_params, new_state = adam(params, state, grads)
        (loss, new_params, new_state)
    end

What `f` closes over is a constant to the gradient.
"""
function withgradient(@nospecialize(f), @nospecialize(args...))
    # The program being traced: an argument's, or, when no argument is traced,
    # as for a layer without weights, the one of the values `f` closes over.
    # A handle an earlier trace left, in a `Ref` `f` closes over say, names
    # nothing (see `named`): read, it is refused.
    traced = filter(x -> x isa Union{Traced, TracedArray} && !stale(x), leaves((args, parts(f))))
    if isempty(traced)
        program = with_tape(tape -> first(traced_on(tape, (xs...) -> withgradient_on(tape, f, xs), args...)))
        return interpret(program, args...)
    end
    withgradient_on(first(traced).tape, f, args)
end

function withgradient_on(tape::Tape, @nospecialize(f), @nospecialize(args))
    # Each floating-point array enters as a node of its own, whose cotangent
    # the pass collects: the node the stand-in starts at, before `f` writes it.
    entered = Tuple{TracedArray, Any, Int}[]
    function stand_in(x)
        x isa TracedArray && x.tape !== tape && throw(ArgumentError("the arguments of a gradient must be traced by one program"))
        x isa AbstractArray{<:AbstractFloat} || return x
        id = x isa TracedArray ? x.id : constant!(tape, x)
        n = tape.nodes[id]
        s = TracedArray(tape, record!(tape, Map(identity), (id,), n.dims, n.eltype))
        push!(entered, (s, x, s.id))
        s
    end
    stand_ins = rebuild(stand_in, args)
    start = length(tape.nodes) + 1
    tape.gradients += 1
    value = f(stand_ins...)
    tape.gradients -= 1
    value isa Number && !(value isa Traced) && (value = Traced(tape, constant!(tape, value)))
    value isa Traced && value.tape === tape && node(value).scalar ||
        throw(ArgumentError("a gradient needs a function that returns a number, got $(typeof(value))"))
    # A loop the function ran is rolled first, its derivative a loop too. What
    # the program holds of the function's nodes after it stays: its value,
    # what it left in each stand-in, and what it wrote into an array it
    # closes over, as a layer leaves its state, which the arrays sharing that
    # memory hold: these are moved to the rolled nodes, which follow the
    # function's as they were, so that a value the function left where it
    # outlives it, in a `Ref` say, is still what it was (see `roll!`).
    held = [y for x in leaves((args, parts(f))) if x isa TracedArray && !stale(x) for y in sharing(x)]
    arrays = [first.(entered); held]
    if isempty(tape.steps)
        place = roll!(tape, start, [value.id; map(y -> y.id, arrays)])
        value = Traced(tape, place(value.id))
        foreach(y -> y.id = place(y.id), arrays)
    end
    mplace = mask_updates!(tape, start, [value.id; map(y -> y.id, arrays)])
    value = Traced(tape, mplace(value.id))
    foreach(y -> y.id = mplace(y.id), arrays)
    cotangents = reverse_pass!(tape, value.id, start:length(tape.nodes))
    gradients = tangent(stand_ins) do x
        k = findfirst(e -> e[1] === x, entered)
        k === nothing && return nothing
        g = cotangent!(tape, cotangents, entered[k][3])
        g === nothing && return nothing
        # The stand-in reads the array as it was when the gradient was taken.
        handle = TracedArray(tape, g.id)
        tape.adjoints[handle] = only(tape.nodes[entered[k][3]].inputs)
        handle
    end
    # What `f` wrote into a stand-in it writes into the argument, as `f`
    # would untraced; a constant of the program cannot change.
    for (s, x, id) in entered
        s.id == id && continue
        x isa TracedArray || throw(ArgumentError("a gradient's function writes into an array that is a constant of the program; make it an input"))
        write!(x, s.id)
    end
    (val = value, grad = gradients)
end

"""
    Tempest.Compiler.differentiating(x) -> Bool

Whether `x`, traced, is traced inside the function of a `Tempest.gradient`,
as a layer that trains differently from how it infers asks: NNlib's
`within_gradient` is this on traced arrays.
"""
differentiating(x::Handle) = x.tape.gradients > 0

"""
    Tempest.stopgrad(x) -> x

`x` itself, through which no gradient flows: a constant to every derivative
taken of the code it is in, of any order. `x` is a number, an array, or a
struct or tuple of them. Where `x` is used elsewhere, the gradient flows there.
A straight-through rounding is

    x .+ Tempest.stopgrad(round.(x) .- x)

rounded in value and the identity in derivative.
"""
stopgrad(x::Traced) = record_map(stopgrad, x)
stopgrad(x::TracedArray) = stopgrad.(x)
# Anything not traced is a constant already.
stopgrad(x) = rebuild(y -> y isa Handle ? stopgrad(y) : y, x)

scalar_partials(::typeof(stopgrad), y, x) = (nothing,)
