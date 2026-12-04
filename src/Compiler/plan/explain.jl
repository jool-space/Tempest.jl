# What a plan decided, in words: each kernel, what it computes and reads.

public explain

function describe_value(graph, v)
    val = graph.values[v]
    string("%", v, " ", val.eltype, val.scalar ? "" : string(val.dims))
end

describe_fold(d::Reduction) = string(fold_name(d.fold), " over axes ", d.reduced)
describe_fold(d::Scan) = string("cumulative ", scan_summary(d.fold, d.axes, d.reverse, d.exclusive))
describe_fold(d::Keyed) = string(d.guard === nothing ? "" : "masked ", fold_name(d.fold), " by key [", join(map(string, d.key), ", "), "]",
    d.into === nothing ? "" : string(" into ", sprint(show_operand, d.into)))

"""
    Tempest.Compiler.structure(plan) -> (; kernels, stored, bytes)

What tests compare between plans: the number of kernels, the values written
to storage (inputs and constants apart), and their bytes.
"""
function structure(p::Plan)
    graph = p.graph
    stored = [id for id in eachindex(graph.values) if p.stored[id] && !(graph.values[id].definition isa Union{Input, ConstantArray})]
    bounded = count(g -> any(v -> !isempty(mask_reads(graph, v)), direct_reads(graph, g)) ||
        any(v -> !isempty(mask_reads(graph, v)), members(g)), p.groups)
    (kernels = length(p.groups), stored, bytes = sum(v -> value_bytes(graph.values[v]), stored; init = 0), bounded)
end

"""
    explain([io], c::Compiled)
    explain([io], ex::Executable)
    explain([io], plan)

Print what Tempest decided for a program. For each kernel: what it computes,
what it reads, and which values it stores or leaves to be recomputed where
they are read. For a prepared program, also the precision of its products,
the close calls measured between implementations, how values share storage,
which implementation runs each kernel, at what estimated or measured time,
and the claims on it that failed to build.

It describes what Tempest decided today; what it prints may change.
"""
function explain end

# The plan's size, in a line: kernels, and values stored and recomputed. A
# value that runs nowhere is recomputed nowhere: counted, a graph with forms
# counted those of every form left unchosen, and a lowered graph the values
# nothing reads.
function plan_summary(p::Plan)
    s = structure(p)
    recomputed = count(running_values(p.graph) .& .!p.stored)
    string(counted(s.kernels, "kernel"), "; ", counted(length(s.stored), "value"), " stored (",
        Base.format_bytes(s.bytes), "), ", recomputed, " recomputed where read")
end

Base.show(io::IO, p::Plan) = print(io, "Plan(", counted(length(p.groups), "kernel"), ")")

function Base.show(io::IO, ::MIME"text/plain", p::Plan)
    println(io, "Plan: ", plan_summary(p))
    print(io, "  explain(plan) shows each kernel")
end

function explain(io::IO, p::Plan)
    graph = p.graph
    println(io, plan_summary(p))
    for (v, note) in graph.rewrites
        println(io, "rewritten: ", describe_value(graph, v), ", ", note)
    end
    across_devices = !allequal(graph.devices)
    for (k, g) in enumerate(p.groups)
        reads = sort!(collect(group_reads(graph, g)))
        print(io, "kernel ", k, ": ", g.kind, " over ", g.domain, across_devices ? string(" on device ", group_device(p, g)) : "")
        println(io, isempty(reads) ? "" : string(", reads ", join(map(r -> "%$r", reads), " ")))
        explain_members(io, g.kind, p, g)
    end
end

function explain_members(io::IO, ::GroupKind, p::Plan, g::Group)
    graph = p.graph
    for r in sort(g.reductions; by = r -> (g.phase[r], r))
        when = haskey(g.guards, r) ? string(" when ", g.guards[r]) : ""
        println(io, "  phase ", g.phase[r], ": ", describe_value(graph, r), " = ", describe_fold(graph.values[r].definition), " of ", g.terms[r], when)
    end
    for m in g.outputs
        p.stored[m] || continue
        println(io, "  writes ", describe_value(graph, m), " = ", g.terms[m])
    end
end

function explain_members(io::IO, ::RecurrenceKind, p::Plan, g::Group)
    graph = p.graph
    for r in sort(g.reductions; by = r -> (g.phase[r], r))
        println(io, "  adds to ", describe_value(graph, r), " = ", describe_fold(graph.values[r].definition), " of ", g.terms[r], " at each step, riding the steps")
    end
    explain_recurrence(io, p, g)
end

function explain_members(io::IO, ::CrossingKind, p::Plan, g::Group)
    graph = p.graph
    c = only(g.outputs)
    from = crossed_from(graph, c)
    from_element = value_bytes(graph.values[from]) == value_bytes(graph.values[c]) ? "" : string(" from element ", crossed_offset(graph, c))
    println(io, "  copies ", describe_value(graph, from), " on device ", graph.devices[from], from_element, " to ", describe_value(graph, c),
        " on device ", graph.devices[c], ", ", Base.format_bytes(value_bytes(graph.values[c])))
end

# A recurrence's members: its states, which it carries from step to step and
# stores where something reads them, the values of its cycle it stores, and
# the values riding its steps, written at each or at the last.
function explain_recurrence(io::IO, p::Plan, g::Group)
    graph = p.graph
    (; places, axis) = g.kind.recurring
    states, cycle = g.kind.recurring.cycle.states, g.kind.recurring.cycle.values
    for m in g.outputs
        if m in states
            println(io, "  carries ", describe_value(graph, m), " from ", g.terms[m], p.stored[m] ? ", writing it at each step" : ", writing it at no step")
        elseif !p.stored[m]
            continue
        elseif m in cycle
            println(io, "  writes ", describe_value(graph, m), " = ", g.terms[m])
        else
            println(io, "  writes ", describe_value(graph, m), " = ", g.terms[m], last_step(places[m], axis) ? " at the last step" : " at each step",
                ", riding the steps")
        end
    end
end

explain(p::Plan) = explain(stdout, p)
