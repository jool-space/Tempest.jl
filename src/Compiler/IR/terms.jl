# A kernel's body: scalar terms over the kernel's domain. Values the kernel
# recomputes are inlined, so a term mentions only loads of stored values,
# literals, index expressions, the kernel's own reductions and the folds it
# recomputes.

public Term, Load, ScopedLoad, Lit, Ix, Apply, Stat, Recomputed, Cast, term_eltype, subterms, loads, scoped_loads, reached_elements, sector_elements, SECTOR_BYTES, mentions,
    mentions_within, product_factors

abstract type Term end

"A stored value read at an index of the kernel's domain."
struct Load <: Term
    value::Int
    index::Tuple{Vararg{Affine}}
    # Compiled once, whatever the rank of the index.
    Load(value, @nospecialize(index)) = new(value, index::Tuple{Vararg{Affine}})
end

struct Lit{T} <: Term
    value::T
end

"An integer computed from the kernel's indices, converted to `T`."
struct Ix{T} <: Term
    expr::Affine
end

# Exact under IEEE arithmetic in either order, `min` and `max` included.
Base.@nospecializeinfer function commutative(@nospecialize(f))
    for g in (+, *, min, max, &, |, xor, ==, !=)
        g === f && return true
    end
    false
end

# `f` is untyped: terms are data to plan and emit, and an `Apply{typeof(f)}` would
# compile every method that handles terms again for each function applied.
# Its hash is computed once, from its parts' (see `Recomputed`), and it is
# interned (see `intern`). A commutative function's arguments are kept in one
# order (`term_order`), wherever the term is built: planned from the graph,
# or with its indices renamed, as a transposed fold's is.
# `mutable struct` with all `const` fields: an immutable `Apply` or `Recomputed`
# is already heap-allocated (untyped `f`, tuple of `Term`), and `mutable` makes
# `===` and `objectid` O(1) pointer identity instead of recursive structural
# walks over shared subterms.
mutable struct Apply <: Term
    const f::Any
    const args::Tuple{Vararg{Term}}
    const eltype::DataType
    const hash::UInt
    # The variables it mentions, from its parts' (see `variables`).
    const variables::UInt64
    # Compiled once, whatever the function and the arguments' number and kinds.
    Base.@nospecializeinfer function Apply(@nospecialize(f), @nospecialize(args::Tuple{Vararg{Term}}), eltype)
        commutative(f) && length(args) > 1 && (args = Tuple(sort!(collect(Term, args)::Vector{Term};
            lt = (@nospecialize(a), @nospecialize(b)) -> term_order(a, b) < 0, alg = InsertionSort)))
        intern(new(f, args, eltype, hash(f, hash(args, hash(eltype, 0x5d3e7a6b1c4f9e21))),
            mapreduce(variables, |, args; init = UInt64(0))))
    end
end

Base.hash(t::Apply, h::UInt) = hash(t.hash, h)

"A conversion to `T`, as a primitive with its own derivative rule."
struct Cast{T} end
(::Cast{T})(x) where {T} = T(x)
Base.show(io::IO, ::Cast{T}) where {T} = print(io, T)

"A reduction of the kernel, at the kernel's current position along its kept axes."
struct Stat <: Term
    value::Int
end

"""
A fold the kernel recomputes where it reads it, at `index`: the fold of value
`value`, whose operand is `body` over the reader's domain extended by the
fold's reduced axes, of `extents`, numbered after the domain's own variables.
"""
mutable struct Recomputed <: Term
    const value::Int
    const index::Tuple{Vararg{Affine}}
    const extents::Tuple{Vararg{Int}}
    const body::Term
    # Computed once, from its parts' hashes: a term hashed by its fields is
    # hashed whole at every lookup, and a fold recomputed at each read puts
    # its body in every reader's term, so that planning Qwen3.5-4B's step
    # with a projection recomputed took 23 s, most of it hashing.
    const hash::UInt
    const variables::UInt64
    Recomputed(value, index, extents, body) = intern(new(value, index, extents, body, hash((value, index, extents, body), 0x2b8f4c1d7e6a3095), variables(body)))
end

Base.hash(t::Recomputed, h::UInt) = hash(t.hash, h)

# Equal terms built in two preparations' interning tables (or outside one) share
# no subterm pointers; `same_term` visits each pair of subterms once instead of
# walking shared subterms along every path.
function same_term(a::Term, b::Term, seen::Set{Tuple{UInt, UInt}})
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa Apply
        a.hash == b.hash || return false
        pair = (objectid(a), objectid(b))
        pair in seen && return true
        a.f === b.f && a.eltype === b.eltype && length(a.args) == length(b.args) || return false
        for i in eachindex(a.args)
            same_term(a.args[i], b.args[i], seen) || return false
        end
        push!(seen, pair)
        return true
    elseif a isa Recomputed
        a.hash == b.hash || return false
        pair = (objectid(a), objectid(b))
        pair in seen && return true
        a.value == b.value && a.extents == b.extents && a.index == b.index && same_term(a.body, b.body, seen) || return false
        push!(seen, pair)
        return true
    else
        return isequal(a, b)
    end
end

Base.:(==)(a::Apply, b::Apply) = a === b || (a.hash == b.hash && a.f === b.f && a.eltype === b.eltype &&
    length(a.args) == length(b.args) && same_term(a, b, Set{Tuple{UInt, UInt}}()))
Base.isequal(a::Apply, b::Apply) = a == b

Base.:(==)(a::Recomputed, b::Recomputed) = a === b || (a.hash == b.hash && a.value == b.value &&
    a.extents == b.extents && a.index == b.index && same_term(a, b, Set{Tuple{UInt, UInt}}()))
Base.isequal(a::Recomputed, b::Recomputed) = a == b

# An order on terms by what they compute at the kernel's indices, never by
# the numbers of the values they read, so that groups alike up to the
# numbering of their values, as identical layers are whichever the program
# takes first, have one term and one kernel. The graph orders a value's
# operands by number, in the value's own indices, which a group's domain
# renames; ties keep that order. Values come first, then positions, then
# constants, as the graph orders operands. Compiled once, whatever the kinds
# of the two terms, which meet as a program's operands happen to.
function term_order(@nospecialize(a::Term), @nospecialize(b::Term))
    (a === b || a == b) && return 0
    r = cmp(term_rank(a), term_rank(b))
    r != 0 ? r : same_rank_order(a, b)
end

term_rank(::Load) = 0
term_rank(::Stat) = 1
term_rank(::Recomputed) = 2
term_rank(::Apply) = 3
term_rank(::Term) = 4
term_rank(::Ix) = 5
term_rank(::Lit) = 6

index_order(@nospecialize(a), @nospecialize(b)) = parts_cmp(map_elements(affine_key, a), map_elements(affine_key, b))
same_rank_order(a::Load, b::Load) = index_order(a.index, b.index)
same_rank_order(a::Ix{S}, b::Ix{T}) where {S, T} = (r = cmp(string(S), string(T))) != 0 ? r : parts_cmp(affine_key(a.expr), affine_key(b.expr))
same_rank_order(a::Lit, b::Lit) = cmp(string(typeof(a.value), " ", repr(a.value)), string(typeof(b.value), " ", repr(b.value)))
function same_rank_order(a::Apply, b::Apply)
    r = cmp(string(a.f), string(b.f))
    r != 0 && return r
    r = cmp(string(a.eltype), string(b.eltype))
    r != 0 && return r
    r = cmp(length(a.args), length(b.args))
    r != 0 && return r
    for k in 1:length(a.args)
        r = term_order(a.args[k], b.args[k])
        r != 0 && return r
    end
    0
end
function same_rank_order(a::Recomputed, b::Recomputed)
    r = index_order(a.index, b.index)
    r != 0 && return r
    r = cmp(a.extents, b.extents)
    r != 0 ? r : term_order(a.body, b.body)
end
same_rank_order(a::Term, b::Term) = 0

# Terms are interned as they are built: one equal to a term built before is
# that term. Each of the cover's trials plans the program again, building
# anew the terms of every group it leaves as it was, and `===` on equal terms
# built apart walks both whole: comparing the groups of two plans took most
# of preparing a chunked gated DeltaNet. Interned, their parts are the same
# objects, at which `===` stops at once. The table only saves time: a term
# not in it, as one built outside a preparation, is equal to its like by its
# fields.

"""
The terms one preparation interned, by hash, in 64 tables each under a lock
of its own, which the preparation's tasks share.
"""
struct Interned
    tables::Vector{Tuple{ReentrantLock, Dict{UInt, Vector{Term}}}}
end

Interned() = Interned([(ReentrantLock(), Dict{UInt, Vector{Term}}()) for _ in 1:64])

# The terms of the preparation running, a table each preparation makes as
# it is set up and holds: two preparations at once, on two tasks, intern
# apart, and neither's terms outlive it. Outside a preparation nothing is
# interned.
const INTERNED = Base.ScopedValues.ScopedValue{Union{Nothing, Interned}}(nothing)

function same_fields(u::Apply, t::Apply)
    u.f === t.f && u.eltype === t.eltype && length(u.args) == length(t.args) || return false
    for i in eachindex(u.args)
        a, b = u.args[i], t.args[i]
        (a === b || isequal(a, b)) || return false
    end
    true
end
same_fields(u::Recomputed, t::Recomputed) =
    u.value == t.value && u.extents == t.extents && u.index == t.index && (u.body === t.body || isequal(u.body, t.body))
same_fields(::Term, ::Term) = false

function intern(t::T) where {T <: Union{Apply, Recomputed}}
    interned = INTERNED[]
    interned === nothing && return t
    lock, table = interned.tables[t.hash % length(interned.tables) + 1]
    @lock lock begin
        alike = get!(() -> Term[], table, t.hash)
        k = findfirst(u -> same_fields(u, t), alike)
        k === nothing ? (push!(alike, t); t) : alike[k]::T
    end
end

"""
    revalued(t, number, renamed = Dict{Term, Term}()) -> Term

`t` with each value it names, as a load, a fold's statistic, a fold it
recomputes or a gather in an index does, numbered `number(value)` instead.
Each subterm is renamed once (`renamed`), so that a term sharing its parts
is walked as the graph it is, in the order a walk of `t` first reaches them.
"""
revalued(t::Term, number) = revalued(t, number, Dict{Term, Term}())
function revalued(t::Term, number, renamed::Dict{Term, Term})
    found = get(renamed, t, nothing)
    found === nothing || return found
    renamed[t] = revalued_parts(t, number, renamed)
end

revalued_parts(t::Load, number, renamed) = Load(number(t.value), map(e -> revalued(e, number), t.index))
revalued_parts(t::Lit, number, renamed) = t
revalued_parts(t::Ix{T}, number, renamed) where {T} = Ix{T}(revalued(t.expr, number))
revalued_parts(t::Stat, number, renamed) = Stat(number(t.value))
revalued_parts(t::Apply, number, renamed) = Apply(t.f, map_elements(a -> revalued(a, number, renamed), t.args), t.eltype)
revalued_parts(t::Recomputed, number, renamed) =
    Recomputed(number(t.value), map(e -> revalued(e, number), t.index), t.extents, revalued(t.body, number, renamed))

term_eltype(t::Load, graph) = graph.values[t.value].eltype
term_eltype(t::Lit, graph) = typeof(t.value)
term_eltype(::Ix{T}, graph) where {T} = T
term_eltype(t::Apply, graph) = t.eltype
term_eltype(t::Stat, graph) = graph.values[t.value].eltype
term_eltype(t::Recomputed, graph) = graph.values[t.value].eltype

# Every subterm once, operands before their users; with `nested`, also those
# of recomputed folds' bodies, which are over a longer domain. Terms for which
# `known` holds are left out, with their operands unless something else needs
# them.
function subterms(roots; nested = false, known = t -> false)
    seen = Dict{Term, Int}()
    order = Term[]
    function visit(t)
        (haskey(seen, t) || known(t)) && return
        if t isa Apply
            for a in t.args
                visit(a)
            end
        end
        nested && t isa Recomputed && visit(t.body)
        seen[t] = length(order) + 1
        push!(order, t)
    end
    foreach(visit, roots)
    order
end

loads(t::Term) = [s for s in subterms((t,); nested = true) if s isa Load]

# A load paired with the domain over which its index expressions are evaluated
# (for loads inside a `Recomputed` fold, the enclosing domain extended by the
# fold's own reduced extents).
struct ScopedLoad
    load::Load
    domain::Domain
end

# Every load in `roots`, paired with the domain it is read over.
function scoped_loads(roots, domain::Tuple{Vararg{Int}})
    found = ScopedLoad[]
    function visit(ts, extents)
        for s in subterms(ts)
            if s isa Load
                push!(found, ScopedLoad(s, Domain(extents)))
            elseif s isa Recomputed
                visit((s.body,), (extents..., s.extents...))
            end
        end
    end
    visit(roots, domain)
    found
end

"""
    reached_elements(ts::AbstractVector{ScopedLoad}, dims; run = 1, shared = true)
    reached_elements(ts, dims, domain; run = 1, shared = true)

The elements of a value of `dims` that loads `ts` (either `ScopedLoad`s with
their own domains, or bare `Load`s over `domain`) reach: along each axis, the
span of the positions their indices take there, one where they are held, as a
slice's index is, and no more than the positions each index visits, one for
each point of the domain's axes it mentions. The axes a load gathers along are
reached together, at the points of the domain's axes their indices mention,
those an index they gather through mentions among them: a table's rows
gathered at 64 tokens are 64, wherever in the table they lie. Those points are
keys that repeat: of the positions the gathered axes span, those that as many
keys drawn alike reach (see `distinct_keys`), when the blocks that read one
key share it (`shared`), as a product's tiles do through the cache; otherwise
every visit reads its own. Along the first axis, whose elements lie side by
side, a position reached brings in `run` of them, the elements memory moves at
once. Every element where an index mentions a variable past its domain's.
"""
function reached_elements(ts::AbstractVector{ScopedLoad}, dims; run = 1, shared = true)
    all(x -> length(x.domain) < 63 && mentions_within(x.load, length(x.domain)), ts) || return prod(dims; init = 1)
    gathered = [k for k in eachindex(dims) if any(x -> !isempty(indirect_values(x.load.index[k])), ts)]
    spans = map(eachindex(dims)) do k
        ranges = [affine_range(x.load.index[k], x.domain) for x in ts]
        min(Float64(dims[k]), Float64(maximum(last, ranges) - minimum(first, ranges) + 1))
    end
    brought(k) = k == 1 ? run : 1
    reached_along(k) = Int(min(spans[k], brought(k) * sum(x -> visited_positions(x.load.index[k], x.domain), ts; init = 0.0)))
    direct = prod(reached_along, setdiff(eachindex(dims), gathered); init = 1)
    isempty(gathered) && return direct
    span = prod(k -> spans[k], gathered; init = 1.0)
    points(x) = visited_positions(mapreduce(k -> variables(x.load.index[k]), |, gathered), x.domain)
    visits = brought(first(gathered)) * sum(points, ts; init = 0.0)
    direct * round(Int, shared ? distinct_keys(span, visits) : visits)
end

reached_elements(ts, dims, d::Domain; run = 1, shared = true) =
    reached_elements(ScopedLoad[ScopedLoad(t, d) for t in ts], dims; run, shared)

# The positions of `span` that `n` keys drawn alike from it reach, on average:
# Inkling's 16 tokens choose 8 of 128 experts each, 128 keys, and reach about
# 81 experts (73 for one seeded draw), where every key distinct counts 128.
distinct_keys(span, n) = span <= 1 ? min(span, n) : span * -expm1(n * log1p(-1 / span))

"The bytes memory moves at once: a sector."
const SECTOR_BYTES = 32

"The elements of width `bits` memory moves at once: a sector's (see `SECTOR_BYTES`)."
sector_elements(bits::Int) = max(1, (SECTOR_BYTES * 8) ÷ bits)
sector_elements(::Type{T}) where {T} = sector_elements(8 * sizeof(T))

# The positions an index takes over domain `d` at most: one for each point
# of the axes it mentions.
visited_positions(e, d::Domain) = visited_positions(variables(e), d)
visited_positions(bits::UInt64, d::Domain) = prod(n -> Float64(d.extents[n]), mentioned_axes(bits, length(d)); init = 1.0)
mentioned_axes(bits::UInt64, n) = (k for k in 1:n if bits & variable_bit(k) != 0)

"""
    product_factors(fold, term) -> (x, y) or nothing

The two factors whose products a fold of `term` sums: those of a sum of a
product; for an exponential fold of `(y, g...)`, the first `g` that is not
a constant, and `y`, whose `exp(y - m)` weighs it.
"""
product_factors(::Fold, t) = nothing
product_factors(::SumFold, t) = t isa Apply && t.f === (*) && length(t.args) == 2 ? t.args : nothing
function product_factors(::Relative{Exponential}, t)
    t isa Apply && t.f === tuple || return nothing
    i = findnext(a -> !(a isa Lit), t.args, 2)
    i === nothing ? nothing : (t.args[i], t.args[1])
end
product_factors(::Recomputed, t) = nothing

"The values a term reads from storage: those it loads, and those its formulas gather from."
function stored_reads(t::Term)
    reads = Int[]
    for s in subterms((t,); nested = true)
        if s isa Load
            push!(reads, s.value)
            foreach(e -> append!(reads, indirect_values(e)), s.index)
        elseif s isa Ix
            append!(reads, indirect_values(s.expr))
        end
    end
    reads
end

# The variables a term mentions, as bits: variable `n` at bit `n` up to 63,
# bit 64 for any after. A term reaching a load along many paths, as a chain
# of maps each reading the last twice does, is asked of each variable once
# per term, not once per path: an unrolled loop's gradient, walked as a tree,
# took longer than ten minutes to emit.
variable_bit(n::Int) = n < 64 ? UInt64(1) << (n - 1) : UInt64(1) << 63
"Whether term `t` mentions no axis past the first `n`."
mentions_within(t, n) = variables(t) < variable_bit(n + 1)
variables(a::Var) = variable_bit(a.n)
variables(a::Union{Div, Mod}) = variables(a.e)
variables(a::Indirect) = mapreduce(variables, |, a.index; init = UInt64(0))
variables(e::Affine) = mapreduce(t -> variables(t.first), |, e.terms; init = UInt64(0))
variables(t::Load) = mapreduce(variables, |, t.index; init = UInt64(0))
variables(t::Ix) = variables(t.expr)
variables(t::Union{Apply, Recomputed}) = t.variables
variables(::Union{Lit, Stat}) = UInt64(0)

"Whether term `t` depends on variable `n` of its domain."
mentions(t::Load, n) = any(e -> mentions(e, n), t.index)
mentions(t::Ix, n) = mentions(t.expr, n)
mentions(t::Union{Apply, Recomputed}, n) = n < 64 ? t.variables & variable_bit(n) != 0 :
    t.variables & variable_bit(n) != 0 && (t isa Apply ? any_element(a -> mentions(a, n), t.args) : mentions(t.body, n))
mentions(::Union{Lit, Stat}, n) = false
stats(t::Term) = [s.value for s in subterms((t,); nested = true) if s isa Stat]

# A term is shown as the tree it computes, but for a subterm it reaches
# along several paths that would be long written out: named `#k=` where it is
# first written, `#k` after. A chain of maps each reading the last twice
# would otherwise be written out in text doubling with each map, and a term's
# text is the key its kernel's times are recorded under.
const NAMED_TERM_SIZE = 64

struct TermNames
    sizes::Dict{Term, Int}
    paths::Dict{Term, Int}
    names::Dict{Term, Int}
end

children(t::Apply) = t.args
children(t::Recomputed) = (t.body,)
children(::Term) = ()

function TermNames(t::Term)
    sizes, paths = Dict{Term, Int}(), Dict{Term, Int}()
    # Each distinct subterm's size as a tree, saturating, and the paths to it.
    function visit(t)
        paths[t] = get(paths, t, 0) + 1
        haskey(sizes, t) && return sizes[t]
        sizes[t] = min(1 + sum(visit, children(t); init = 0), typemax(Int) ÷ 4)
    end
    visit(t)
    TermNames(sizes, paths, Dict{Term, Int}())
end

show_term(io, t::Load, _) = print(io, "%", t.value, "[", join(map(string, t.index), ", "), "]")
show_term(io, t::Lit, _) = print(io, repr(t.value))
show_term(io, t::Ix{T}, _) where {T} = print(io, T, "(", t.expr, ")")
show_term(io, t::Stat, _) = print(io, "⟨%", t.value, "⟩")
function show_term(io, t::Union{Apply, Recomputed}, n::TermNames)
    if n.sizes[t] > NAMED_TERM_SIZE && n.paths[t] > 1
        haskey(n.names, t) && return print(io, "#", n.names[t])
        n.names[t] = length(n.names) + 1
        print(io, "#", n.names[t], "=")
    end
    show_parts(io, t, n)
end
function show_parts(io, t::Recomputed, n)
    print(io, "⟪%", t.value, " = fold over ", join(t.extents, "×"), " of ")
    show_term(io, t.body, n)
    print(io, "⟫")
end
function show_parts(io, t::Apply, n)
    print(io, t.f, "(")
    for k in 1:length(t.args)
        k > 1 && print(io, ", ")
        show_term(io, t.args[k], n)
    end
    print(io, ")")
end
Base.show(io::IO, t::Term) = show_term(io, t, TermNames(t))
