# Folds: reductions described without a schedule. A fold maps each element to a
# state tuple (`fold_lift`), merges states (`fold_combine`, the earlier state
# first) and maps the final state to the result (`fold_observe`);
# `fold_init(f, T)` is the identity state, exact: it masks padded lanes.
# Implementations of a reduction group its elements in any fixed order and
# interleave them, as a strided sweep does, so there `fold_combine` must be
# associative and commutative up to rounding. A scan keeps the order of its
# elements, so it needs associativity alone: a linear recurrence, a scan of
# pairs of a factor and an offset, has it and does not commute. The builtin
# folds have these laws, a `GenericFold` claims them, and a function given to
# Base's `mapreduce` is taken to have them. A function given to Base's
# `accumulate` claims none: Base combines its elements in sequence, from an
# `init` that need be no identity. Its fold is `InSequence`, and only a sweep
# that combines in sequence, as the floor's does, computes it. A write is a
# fold by key whose combine keeps the later element, `Overwrite`: where several
# land at one position one of them does, unspecified which, as in JAX, so it
# is taken to commute there; its state starts from the array's contents.

public Fold, SumFold, MaxFold, MinFold, ProdFold, Overwrite, Relative, Law, Exponential, Square, Statistic, Sum, Composed, LOGSUMEXP,
    GenericFold, InSequence,
    fold_init, fold_lift, fold_combine, fold_observe, fold_reduce, fold_types, lse_shift, HalfFloat

abstract type Fold end

function fold_init end
function fold_lift end
function fold_combine end
function fold_observe end

fold_name(f::Fold) = Symbol(lowercase(string(nameof(typeof(f)))))

"""
    fold_accumulator(f, T) -> Type

The type a fold over elements of type `T` accumulates in. Elements convert to it
before `fold_lift`, and the observed value rounds once to `fold_eltype(f, T)`.
Sums, products and relative folds of half-precision elements accumulate in
Float32, a tuple element component by component.
"""
fold_accumulator(::Fold, T) = T

function fold_types(f::Fold, T)
    A = fold_accumulator(f, T)
    init = fold_init(f, A)
    S = typeof(init)
    init isa Tuple && isbitstype(S) || throw(ArgumentError("fold $f: fold_init must return a tuple of bits values"))
    Base.promote_op(x -> fold_lift(f, x), A) === S &&
        Base.promote_op((a, b) -> fold_combine(f, a, b), S, S) === S ||
        throw(ArgumentError("fold $f: lift and combine must keep the state type $S"))
    R = Base.promote_op(s -> fold_observe(f, s), S)
    isconcretetype(R) || throw(ArgumentError("fold $f: observe must infer a concrete type, got $R"))
    # A half-precision fold rounds its result back to the element type; a
    # tuple element's, to the type of its first component.
    (; state = S, accumulator = A, observed = R, result = A === T ? R : T <: Tuple ? fieldtype(T, 1) : T)
end

fold_eltype(f::Fold, T) = fold_types(f, T).result

# What a fold of elements of type `T` gives of none: its initial state,
# observed, in the type of its result.
function fold_of_none(f::Fold, T)
    (; accumulator, result) = fold_types(f, T)
    convert(result, fold_observe(f, fold_init(f, accumulator)))
end

struct SumFold <: Fold end
fold_name(::SumFold) = :sum
fold_init(::SumFold, T) = (zero(T),)
fold_lift(::SumFold, x) = (x,)
fold_combine(::SumFold, a, b) = (a[1] + b[1],)
fold_observe(::SumFold, s) = s[1]

struct MaxFold <: Fold end
struct MinFold <: Fold end
fold_name(::MaxFold) = :maximum
fold_name(::MinFold) = :minimum
fold_init(::MaxFold, T) = (typemin(T),)
fold_init(::MinFold, T) = (typemax(T),)
fold_lift(::Union{MaxFold, MinFold}, x) = (x,)
fold_combine(::MaxFold, a, b) = (max(a[1], b[1]),)
fold_combine(::MinFold, a, b) = (min(a[1], b[1]),)
fold_observe(::Union{MaxFold, MinFold}, s) = s[1]

struct ProdFold <: Fold end
fold_name(::ProdFold) = :prod
fold_init(::ProdFold, T) = (one(T),)
fold_lift(::ProdFold, x) = (x,)
fold_combine(::ProdFold, a, b) = (a[1] * b[1],)
fold_observe(::ProdFold, s) = s[1]

"""
    Overwrite()

The fold of a write: its state is the element it took last. A write by key
starts each position from the array's contents there, so its initial state,
zero, is never observed where a write has contents.
"""
struct Overwrite <: Fold end
fold_init(::Overwrite, T) = (zero(T),)
fold_lift(::Overwrite, x) = (x,)
fold_combine(::Overwrite, a, b) = b
fold_observe(::Overwrite, s) = s[1]

"""
    Relative(law, observe)

A fold relative to a statistic of its own elements, in one pass. An element is
`(y, g...)`, or a number `y`, which is `(y, 1)`. The state is the statistic's
state over the elements so far and one sum of `g · φ(y - m)` for each `g`,
where `m` is the statistic and `φ` the law's function: for the `Exponential`
law, `exp(y - m)` against the maximum; for the `Square` law, `(y - m)^2`
against the mean. Each sum is relative to the statistic of the elements it
covers, and combining two states moves both to the statistic of their union
by the law's `rebase`: `exp` turns a difference of maxima into a factor, and a
sum of squares about a part's mean moves to the whole's by `n (μ_part - μ)^2`.
So softmax and the variance are each one pass, with no statistic computed
first. The result is `observe(law, state)`.

`logsumexp` is the exponential fold of a number observed as `m + log(sum)` (`LOGSUMEXP`);
the sums a softmax weighs, and the sums of squares about a mean, become
relative folds by rewrite (see `rewrite`).
"""
struct Relative{L, F} <: Fold
    law::L
    observe::F
end

abstract type Law end

"""
`exp(y - m)` against the maximum `m`. A sum relative to one maximum moves to a
larger one by the factor `exp(m_old - m_new)`. Exponentials are shifted by
zero when the maximum is infinite, so an empty or all `-Inf` slice sums to
zero, and a `+Inf` element to `+Inf`.
"""
struct Exponential <: Law end

"""
`(y - m)^2` against the mean `m`, whose state is the count and the sum. A sum
of squares about a part's mean moves to the mean of the whole by
`n_part (μ_part - μ)^2` (Welford's algorithm, as Chan combines it).
"""
struct Square <: Law end

law_function(::Exponential) = exp
law_function(::Square) = abs2

"""
    relative_over(law, T) -> Bool

Whether sums relative to the law's statistic fold elements of type `T`: the
law moves a sum to another statistic by real arithmetic, `exp(m_part - m)` or
`n (μ_part - μ)^2`, a float's, where an integer's differences wrap and its
quotients round, and the maximum of nothing is `-Inf`, which no integer holds.
"""
relative_over(::Law, ::Type{T}) where {T} = T <: AbstractFloat
statistic_name(::Exponential) = "maximum"
statistic_name(::Square) = "mean"

# The statistic's own fold: its identity, one element's state, the merge of
# two, and the statistic from the state.
statistic_init(::Exponential, T) = (T(-Inf),)
statistic_lift(::Exponential, y) = (y,)
statistic_combine(::Exponential, a, b) = (max(a[1], b[1]),)
statistic_of(::Exponential, s) = s[1]
statistic_init(::Square, T) = (zero(T), zero(T))
statistic_lift(::Square, y) = (one(y), y)
statistic_combine(::Square, a, b) = (a[1] + b[1], a[2] + b[2])
statistic_of(::Square, s) = s[2] / s[1]

"A state split into the statistic's part and the sums."
split_state(::Exponential, s) = ((s[1],), Base.tail(s))
split_state(::Square, s) = ((s[1], s[2]), Base.tail(Base.tail(s)))

# One element's sums, relative to its own statistic: `exp(y - y)` is one,
# `(y - y)^2` zero.
element_sums(::Exponential, y, gs) = gs
element_sums(::Square, y, gs) = map(zero, gs)

"A sum relative to the statistic of state `s`, moved to the statistic `m` of a larger set."
rebase(::Exponential, a, s, m) = a * exp(s[1] - lse_shift(m))
rebase(::Square, a, s, m) = ifelse(iszero(s[1]), a, a + s[1] * (s[2] / s[1] - m)^2)

lse_shift(m) = ifelse(isfinite(m), m, zero(m))

fold_name(f::Relative) = f.observe == LOGSUMEXP ? :logsumexp : Symbol("sum relative to the ", statistic_name(f.law))
fold_init(f::Relative, ::Type{T}) where {T <: Number} = (statistic_init(f.law, T)..., zero(T))
fold_init(f::Relative, ::Type{E}) where {E <: Tuple} =
    (statistic_init(f.law, fieldtype(E, 1))..., ntuple(i -> zero(fieldtype(E, i + 1)), Val(fieldcount(E) - 1))...)
fold_lift(f::Relative, y::Number) = (statistic_lift(f.law, y)..., element_sums(f.law, y, (one(y),))...)
fold_lift(f::Relative, e::Tuple) = (statistic_lift(f.law, e[1])..., element_sums(f.law, e[1], Base.tail(e))...)
function fold_combine(f::Relative, a, b)
    (sa, xs), (sb, ys) = split_state(f.law, a), split_state(f.law, b)
    s = statistic_combine(f.law, sa, sb)
    m = statistic_of(f.law, s)
    (s..., map((x, y) -> rebase(f.law, x, sa, m) + rebase(f.law, y, sb, m), xs, ys)...)
end
fold_observe(f::Relative, s) = f.observe(f.law, s)

# Observes: functions of the law and the state.

"The statistic itself: the maximum, or the mean."
struct Statistic end
(::Statistic)(law, s) = statistic_of(law, first(split_state(law, s)))

"The `i`th sum."
struct Sum
    i::Int
end
(o::Sum)(law, s) = last(split_state(law, s))[o.i]

"""
`f` of other observes and numbers: `Composed(/, (Sum(1), Sum(2)))` is the
quotient of two sums. Called with a state alone, it composes the observes of a
`GenericFold`, functions of the state.
"""
struct Composed{F, A <: Tuple}
    f::F
    args::A
end
(o::Composed)(law, s) = o.f(map(a -> a isa Number ? a : a(law, s), o.args)...)
(o::Composed)(s) = o.f(map(a -> a isa Number ? a : a(s), o.args)...)

Base.show(io::IO, ::Statistic) = print(io, "statistic")
Base.show(io::IO, o::Sum) = print(io, "sum ", o.i)
Base.show(io::IO, o::Composed) = print(io, o.f, "(", join(map_elements(repr, o.args), ", "), ")")

"The log-sum-exp: the maximum plus the log of the sum of exponentials relative to it."
const LOGSUMEXP = Composed(+, (Statistic(), Composed(log, (Sum(1),))))

"""
    fold_reduce(f) -> function or nothing

How to fold arrays of states along some of their axes at once, when `f` has a
faster way than combining them in pairs: a function of the state's components,
one array each, and the axes, that returns the folded components.
Implementations call it on their own arrays, such as tiles. A relative fold
takes the statistic first, so that each sum is moved once.
"""
fold_reduce(::Fold) = nothing
fold_reduce(f::Relative) = RebasedSums(f.law)

struct RebasedSums{L}
    law::L
end

# The statistic's state folded along `dims`, and the statistic from it, as arrays.
statistic_reduce(::Exponential, s, dims) = (maximum(s[1]; dims),)
statistic_reduce(::Square, s, dims) = (sum(s[1]; dims), sum(s[2]; dims))
statistic_array(::Exponential, s) = s[1]
statistic_array(::Square, s) = s[2] ./ s[1]

# `rebase` over arrays of states, lane by lane.
struct Rebase{L}
    law::L
end
(r::Rebase)(a, sm...) = rebase(r.law, a, Base.front(sm), last(sm))

function (r::RebasedSums)(states, dims)
    sa, xs = split_state(r.law, states)
    s = statistic_reduce(r.law, sa, dims)
    m = statistic_array(r.law, s)
    (s..., map(a -> sum(Rebase(r.law).(a, sa..., m); dims), xs)...)
end

"""
    GenericFold(; init, combine, lift = tuple, observe = only, pullback = nothing)

A fold from functions, given to `reduce` or `accumulate` where the operator
goes. `lift` maps an element to a state tuple, `combine` merges two, the
earlier first, and `observe` maps the last state to the result; `init` is a
state tuple or a function of the element type returning one. It claims what
Base cannot spell: that `combine` associates and commutes, up to rounding, and
`init` is its identity, so a reduction or a scan by it may group its elements
in any order. A function given to `accumulate` is combined in sequence
instead. `pullback(x, y, g, axes)`, when given, is the derivative rule of a
reduction by it.

```jldoctest
julia> recurrence = Tempest.GenericFold(; init = E -> (1.0, 0.0), lift = identity,
           combine = ((a1, b1), (a2, b2)) -> (a2 * a1, a2 * b1 + b2), observe = last);

julia> accumulate(recurrence, [(0.5, 1.0), (0.5, 1.0), (0.5, 1.0)])
3-element Vector{Float64}:
 1.0
 1.5
 1.75
```
"""
struct GenericFold{I, L, C, O, P} <: Fold
    init::I
    lift::L
    combine::C
    observe::O
    pullback::P
end

GenericFold(; init, combine, lift = tuple, observe = only, pullback = nothing) =
    GenericFold(init, lift, combine, observe, pullback)
fold_name(::GenericFold) = :fold
fold_init(f::GenericFold, T) = f.init isa Tuple ? f.init : f.init(T)
fold_lift(f::GenericFold, x) = f.lift(x)
fold_combine(f::GenericFold, a, b) = f.combine(a, b)
fold_observe(f::GenericFold, s) = f.observe(s)

const HalfFloat = Union{Float16, BFloat16}
fold_accumulator(::Union{SumFold, ProdFold, Relative}, ::Type{<:HalfFloat}) = Float32
fold_accumulator(::Relative, ::Type{E}) where {E <: Tuple} =
    any(S -> S <: HalfFloat, fieldtypes(E)) ? Tuple{map(S -> S <: HalfFloat ? Float32 : S, fieldtypes(E))...} : E

"""
    InSequence(fold)

`fold` combined in sequence, as Base's `accumulate` combines a function it is
given: from `init`, the state the sweep starts from, which need be no
identity, one element after another, by a combine that claims no law.
"""
struct InSequence{F <: Fold} <: Fold
    fold::F
end

fold_name(f::InSequence) = Symbol(fold_name(f.fold), " in sequence")
fold_accumulator(f::InSequence, T) = fold_accumulator(f.fold, T)
fold_init(f::InSequence, T) = fold_init(f.fold, T)
fold_lift(f::InSequence, x) = fold_lift(f.fold, x)
fold_combine(f::InSequence, a, b) = fold_combine(f.fold, a, b)
fold_observe(f::InSequence, s) = fold_observe(f.fold, s)

# Reference evaluation, through Base's reductions. Sums keep Base's pairwise
# order; elements convert to the accumulator and the result rounds once.
function fold_array(f::Fold, x::AbstractArray, axes::Tuple)
    T = eltype(x)
    (; accumulator, result) = fold_types(f, T)
    y = fold_elements(f, accumulator === T ? x : accumulator.(x), axes)
    result.(y)
end

# Along every axis, the left fold Base's `dims = :` is: along `dims` Base's
# loop is `@simd`, and its result changes with how the code is compiled (with
# coverage, say).
function fold_elements(f::Fold, x, axes)
    lift, combine, init = e -> fold_lift(f, e), (a, b) -> fold_combine(f, a, b), fold_init(f, eltype(x))
    states = all(in(axes), 1:ndims(x)) ? fill(mapreduce(lift, combine, x; init), map(_ -> 1, size(x))) :
        mapreduce(lift, combine, x; dims = axes, init)
    map(s -> fold_observe(f, s), states)
end

# A sum fold is `+`'s, which keeps a small integer's type where Base's `sum`,
# by `add_sum`, widens it: its overflow wraps.
fold_elements(::SumFold, x, axes) = reduce(+, x; dims = axes)

# A scan, the same keeping `axes`: each element the fold of those up to it in
# the axes' linear order, the first fastest; from the last down with
# `reverse`, and without the element itself with `exclusive`.
function scan_array(f::Fold, x::AbstractArray, axes::Tuple, reverse::Bool, exclusive::Bool)
    T = eltype(x)
    (; accumulator, result) = fold_types(f, T)
    y = scan_elements(f, accumulator === T ? x : accumulator.(x), axes, reverse, exclusive)
    result.(y)
end

scan_elements(f::Fold, x, axes, reverse, exclusive) = in_sequence(f, x, axes, reverse, exclusive)

# A sum along one axis keeps Base's `cumsum`, which sums a vector pairwise
# where its type rounds. Integers wrap rather than round, and are summed in
# sequence, by `+`, which keeps their type where `cumsum` widens it.
function scan_elements(f::SumFold, x, axes, reverse, exclusive)
    along_one_axis = length(axes) == 1 && !reverse && !exclusive
    rounds = !(Base.ArithmeticStyle(eltype(x)) isa Base.ArithmeticWraps)
    along_one_axis && rounds && return cumsum(x; dims = only(axes))
    in_sequence(f, x, axes, reverse, exclusive)
end

# Elements combined one after another, as Base's `accumulate` combines them.
function in_sequence(f::Fold, x, axes, reverse, exclusive)
    A = eltype(x)
    y = Array{fold_types(f, A).observed}(undef, size(x))
    along = CartesianIndices(ntuple(k -> k in axes ? size(x, k) : 1, ndims(x)))
    for K in CartesianIndices(ntuple(k -> k in axes ? 1 : size(x, k), ndims(x)))
        state = fold_init(f, A)
        for S in (reverse ? Iterators.reverse(along) : along)
            I = K + S - oneunit(S)
            exclusive && (y[I] = fold_observe(f, state))
            state = fold_combine(f, state, fold_lift(f, x[I]))
            exclusive || (y[I] = fold_observe(f, state))
        end
    end
    y
end
