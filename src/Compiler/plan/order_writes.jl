# Deterministic landing for parallel folds by key: on a target whose scatter
# runs elements in parallel (`!ordered_keyed_writes(target)`, such as CUDA),
# an `Overwrite` whose keys are not provably injective is rewritten so that
# the last active element in column-major iteration order lands — matching the
# CPU target and both interpreters on every write, unguarded or masked.
#
# For a non-injective overwrite, a `MaxFold` by key (`winner`) finds the
# maximum 1-based linear iteration position among active elements targeting
# each key over the closure of winner axes; an elementwise equality (`own`)
# marks the unique winning lane; and the overwrite runs guarded by `own`.
# Identical winners (same key, iteration and guard) are computed once.
# A write into `0` whose written value is already the 1-based linear position
# (such as `landed` in `pullback(op::Update)`) becomes a single `MaxFold`.

function expr_vars!(out::Set{Int}, e::Affine)
    for (a, _) in e.terms
        expr_vars!(out, a)
    end
    out
end
expr_vars!(out::Set{Int}, a::Var) = (push!(out, a.n); out)
expr_vars!(out::Set{Int}, a::Union{Div, Mod}) = expr_vars!(out, a.e)
function expr_vars!(out::Set{Int}, a::Indirect)
    for e in a.index
        expr_vars!(out, e)
    end
    out
end
expr_vars(e::Affine) = expr_vars!(Set{Int}(), e)

function operand_vars(o::Operand)
    out = Set{Int}()
    if o isa Read
        for e in o.index
            expr_vars!(out, e)
        end
    elseif o isa IndexOperand
        expr_vars!(out, o.expr)
    end
    out
end

# Whether an atom or affine expression depends only on variables in `known`.
fixed_in(a::Var, known::Set{Int}) = a.n in known
fixed_in(a::Union{Div, Mod}, known::Set{Int}) = fixed_in(a.e, known)
fixed_in(a::Indirect, known::Set{Int}) = all(e -> fixed_in(e, known), a.index)
fixed_in(e::Affine, known::Set{Int}) = all(t -> fixed_in(t.first, known), e.terms)

"""
    recovered_axes(values, key, iteration, unique_const) -> Set{Int}

Iteration axes uniquely determined by `key` over `iteration` (so two points
mapping to the same key must agree on every returned axis), found by iterating
a single sound fixed-point rule:
- extent-1 axes are trivially known;
- a formula with one unfixed `Var(j)` recovers `j`;
- a formula `c_j * Var(j) + rest` (plus fixed terms) whose unfixed `rest` has
  `affine_range` width `hi - lo < |c_j|` recovers `j` and adds `rest` to the
  worklist (rests on in-bounds index arrays, `IndexInput`'s contract);
- a formula with one unfixed `Indirect` into a `ConstantArray` whose entries
  are all unique adds its index expressions to the worklist;
- matching `Div(inner, d)` and `Mod(inner, d)` formulas add `inner`.
"""
function recovered_axes(values::Vector{Value}, key::Tuple{Vararg{Affine}}, iteration::Tuple{Vararg{Int}},
        unique_const::Dict{Int, Bool} = Dict{Int, Bool}())
    r = length(iteration)
    known = Set{Int}(j for j in 1:r if iteration[j] == 1)
    length(known) == r && return known
    dom = Domain(iteration)
    work = Affine[key...]
    seen_work = Set{Any}(affine_key(e) for e in work)
    function push_work!(e::Affine)
        k = affine_key(e)
        k in seen_work && return false
        push!(seen_work, k)
        push!(work, e)
        true
    end
    while true
        changed = false
        div_atoms = Dict{Tuple{Any, Int}, Affine}()
        mod_atoms = Dict{Tuple{Any, Int}, Affine}()
        for e in work
            unfixed = Pair{IR.Atom, Int}[t for t in e.terms if !fixed_in(t.first, known)]
            isempty(unfixed) && continue
            if length(unfixed) == 1
                a = unfixed[1].first
                if a isa Var
                    push!(known, a.n)
                    changed = true
                elseif a isa Indirect
                    val = values[a.value]
                    if val.definition isa ConstantArray && get!(() -> allunique(val.definition.data), unique_const, a.value)
                        for ie in a.index
                            push_work!(ie) && (changed = true)
                        end
                    end
                elseif a isa Div
                    div_atoms[(affine_key(a.e), a.d)] = a.e
                elseif a isa Mod
                    mod_atoms[(affine_key(a.e), a.d)] = a.e
                end
            else
                for (a, c) in unfixed
                    a isa Var || continue
                    j = a.n
                    rest = Affine(0, Tuple(t for t in unfixed if !(t.first isa Var && t.first.n == j)))
                    lo, hi = affine_range(rest, dom)
                    if Int128(hi) - Int128(lo) < abs(Int128(c))
                        push!(known, j)
                        push_work!(rest)
                        changed = true
                        break
                    end
                end
            end
        end
        for (pair, inner) in div_atoms
            haskey(mod_atoms, pair) && push_work!(inner) && (changed = true)
        end
        (!changed || length(known) == r) && break
    end
    known
end

# Closure of winner axes: an iteration axis is dropped only if it is in `known`
# and neither `guard` nor any kept key formula mentions it; a destination axis
# is kept iff its key formula mentions a kept iteration axis.
function winner_axes(key::Tuple{Vararg{Affine}}, iteration::Tuple{Vararg{Int}}, guard::Union{Nothing, Operand}, known::Set{Int})
    kept_iter = Set{Int}(j for j in eachindex(iteration) if !(j in known))
    guard !== nothing && union!(kept_iter, operand_vars(guard))
    key_vars = [expr_vars(e) for e in key]
    kept_dest = Set{Int}()
    while true
        changed = false
        for p in eachindex(key)
            p in kept_dest && continue
            if any(j -> j in kept_iter, key_vars[p])
                push!(kept_dest, p)
                for j in key_vars[p]
                    j in kept_iter || (push!(kept_iter, j); changed = true)
                end
            end
        end
        changed || break
    end
    sort!(collect(kept_iter)), sort!(collect(kept_dest))
end

# 1-based column-major linear position over `dims`.
function linear_position_expr(dims::Tuple{Vararg{Int}})
    d = Domain(dims)
    e = constant(1)
    stride = 1
    for k in eachindex(dims)
        e = add(e, scale(var(k), stride), d)
        stride *= dims[k]
    end
    e
end

# Substitute `subst` (over `dom`) into an operand's index/expression.
subst_operand(o::Read, @nospecialize(subst), dom::Domain) = Read(o.value, map_elements(e -> substitute(e, subst, dom), o.index))
subst_operand(o::IndexOperand{T}, @nospecialize(subst), dom::Domain) where {T} = IndexOperand{T}(substitute(o.expr, subst, dom))
subst_operand(o::Literal, @nospecialize(subst), dom::Domain) = o

# Replace value IDs in an expression or operand with their canonical equivalents.
canon_affine(e::Affine, canon_id::Dict{Int, Int}) =
    Affine(e.constant, map_elements(t -> canon_atom(t.first, canon_id) => t.second, e.terms))
canon_atom(a::Var, ::Dict{Int, Int}) = a
canon_atom(a::Div, canon_id::Dict{Int, Int}) = Div(canon_affine(a.e, canon_id), a.d)
canon_atom(a::Mod, canon_id::Dict{Int, Int}) = Mod(canon_affine(a.e, canon_id), a.d)
canon_atom(a::Indirect, canon_id::Dict{Int, Int}) =
    Indirect(get(canon_id, a.value, a.value), map_elements(e -> canon_affine(e, canon_id), a.index), a.lo, a.hi)

canon_operand(o::Read, canon_id::Dict{Int, Int}) =
    Read(get(canon_id, o.value, o.value), map_elements(e -> canon_affine(e, canon_id), o.index))
canon_operand(o::IndexOperand{T}, canon_id::Dict{Int, Int}) where {T} =
    IndexOperand{T}(canon_affine(o.expr, canon_id))
canon_operand(o::Literal, ::Dict{Int, Int}) = o

canon_operand_key(o::Operand, canon_id::Dict{Int, Int}) = (typeof(o), operand_key(canon_operand(o, canon_id)))

function canonical_value_key(d::Definition, dims, T, scalar, canon_id::Dict{Int, Int})
    if d isa Input
        (:input, d.argument, dims, T, scalar)
    elseif d isa ConstantArray
        data = d.data
        if data isa AbstractRange || length(data) <= 64
            (:const_val, typeof(data), data, dims, T, scalar)
        else
            (:const_id, objectid(data), dims, T, scalar)
        end
    elseif d isa Pointwise
        (:pw, d.f, map(o -> canon_operand_key(o, canon_id), d.operands), dims, T, scalar)
    elseif d isa Reduction
        (:red, d.fold, canon_operand_key(d.operand, canon_id), d.iteration, d.reduced, dims, T, scalar)
    else
        nothing
    end
end

# Whether `o` evaluates to the 1-based column-major linear position `1:prod(iteration)`
# (strictly positive and strictly increasing in iteration order), so an `Overwrite`
# into `Literal(0)` is equivalent to a single `MaxFold` by key.
function is_linear_positions(values::Vector{Value}, o::Operand, iteration::Tuple{Vararg{Int}}, ::Type{T}) where {T <: Integer}
    n = prod(Int128, iteration; init = Int128(1))
    n <= Int128(typemax(T)) || return false
    dom = Domain(iteration)
    want = linear_position_expr(iteration)
    if o isa IndexOperand
        return o.expr == want
    elseif o isa Read
        val = values[o.value]
        val.definition isa ConstantArray || return false
        data = val.definition.data
        eltype(data) <: Integer || return false
        length(data) == Int(n) || return false
        address(val, o.index, dom) == add(want, -1, dom) || return false
        if data isa Base.ReshapedArray && parent(data) isa AbstractUnitRange
            r = parent(data)
            return first(r) == 1 && last(r) == Int(n)
        elseif data isa AbstractUnitRange
            return first(data) == 1 && last(data) == Int(n)
        else
            return all(i -> @inbounds(data[i]) == i, 1:Int(n))
        end
    end
    false
end

"""
    order_keyed_writes(graph::IndexGraph) -> IndexGraph

Rewrite every `Keyed(Overwrite(), ...)` in `graph` whose keys are not provably
injective so that the last active element in column-major iteration order lands
regardless of parallel execution order. Provably injective writes are untouched,
identical winners (same key, iteration, and guard) are computed once, and a
write of 1-based linear positions into `0` (such as `landed` in `pullback`)
becomes a single `MaxFold` by key.
"""
function order_keyed_writes(graph::IndexGraph)
    unique_const_pre = Dict{Int, Bool}()
    any_non_injective = any(graph.values) do v
        d = v.definition
        d isa Keyed && d.fold isa Overwrite && !any(==(0), d.iteration) || return false
        length(recovered_axes(graph.values, d.key, d.iteration, unique_const_pre)) < length(d.iteration)
    end
    any_non_injective || return graph

    region_of = zeros(Int, length(graph.values))
    for (k, reg) in enumerate(recurrence_regions(graph)), id in reg
        region_of[id] = k
    end

    unique_const = Dict{Int, Bool}()
    canon_id = Dict{Int, Int}()
    canon_table = Dict{Any, Int}()
    winners = Dict{Any, Tuple{Int, Int}}()

    g, _ = rebuild(graph) do b, id
        v = graph.values[id]
        reg = region_of[id]
        d = remap(v.definition, b.ids)
        if !(d isa Keyed && d.fold isa Overwrite) || any(==(0), d.iteration)
            nid = add!(b, d, v.dims, v.eltype, v.scalar)
            if reg == 0
                ck = canonical_value_key(d, v.dims, v.eltype, v.scalar, canon_id)
                if ck !== nothing
                    canon_id[nid] = get!(canon_table, ck, nid)
                end
            end
            return nid
        end
        known = recovered_axes(b.values, d.key, d.iteration, unique_const)
        if length(known) == length(d.iteration)
            return add!(b, d, v.dims, v.eltype, v.scalar)
        end
        if d.into isa Literal && iszero(d.into.value) && v.eltype <: Integer &&
                is_linear_positions(b.values, d.operand, d.iteration, v.eltype)
            pos_op = IndexOperand(linear_position_expr(d.iteration), v.eltype)
            nid = add!(b, Keyed(MaxFold(), pos_op, d.iteration, d.key, Literal(zero(v.eltype)), d.guard), v.dims, v.eltype, v.scalar)
            push!(b.rewrites, nid => "ordered keyed write by maximum position")
            return nid
        end
        kept_iter, kept_dest = winner_axes(d.key, d.iteration, d.guard, known)
        winner_iter = Tuple(d.iteration[j] for j in kept_iter)
        dom_w = Domain(winner_iter)
        subst = ntuple(j -> (k = findfirst(==(j), kept_iter); k === nothing ? constant(0) : var(k)), length(d.iteration))
        if isempty(kept_dest)
            winner_dims = (1,)
            winner_key = (constant(0),)
        else
            winner_dims = Tuple(v.dims[p] for p in kept_dest)
            winner_key = Tuple(substitute(d.key[p], subst, dom_w) for p in kept_dest)
        end
        winner_guard = d.guard === nothing ? nothing : subst_operand(d.guard, subst, dom_w)
        P = prod(Int128, winner_iter; init = Int128(1)) < Int128(typemax(Int32)) ? Int32 : Int64
        ckey = map_elements(e -> canon_affine(e, canon_id), winner_key)
        cguard = winner_guard === nothing ? nothing : canon_operand(winner_guard, canon_id)
        wkey = (reg, winner_dims, winner_iter, map(affine_key, ckey), cguard === nothing ? nothing : (typeof(cguard), operand_key(cguard)), P)
        _, own_id = get!(winners, wkey) do
            pos_op = IndexOperand(linear_position_expr(winner_iter), P)
            wid = add!(b, Keyed(MaxFold(), pos_op, winner_iter, ckey, Literal(zero(P)), cguard), winner_dims, P, false)
            oid = add!(b, Pointwise(==, (Read(wid, ckey), pos_op)), winner_iter, Bool, false)
            (wid, oid)
        end
        guard_at_iter = Read(own_id, Tuple(var(j) for j in kept_iter))
        nid = add!(b, Keyed(Overwrite(), d.operand, d.iteration, d.key, d.into, guard_at_iter), v.dims, v.eltype, v.scalar)
        push!(b.rewrites, nid => "ordered keyed write by maximum position")
        nid
    end
    g
end
