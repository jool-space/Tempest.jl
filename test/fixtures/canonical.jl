# A plan written out whole with its values numbered in the order they run,
# so that two plans compare equal where they compute alike though their
# graphs number values apart: a graph holding a law's forms numbers the
# program's values apart from the graph without them, and a plan of it in
# the program's own forms computes what the graph without forms does. A
# value that runs nowhere is `%-`; a plan that owns or stores one says so.

# Each value of `p`'s graph by its place among those that run, zero for one
# that runs nowhere.
function running_numbers(p)
    running = C.running_values(p.graph)
    numbers = zeros(Int, length(running))
    numbers[running] .= 1:count(running)
    numbers
end

function canonical_plan(p)
    numbers = running_numbers(p)
    number(v) = numbers[v] == 0 ? "-" : string(numbers[v])
    numbered(vs) = "[" * join(map(number, vs), ", ") * "]"
    renumbered(text) = replace(text, r"%\d+" => s -> "%" * number(parse(Int, s[2:end])))
    attempted(f) = try
        f()
    catch e
        e isa InterruptException && rethrow()
        "error: " * string(typeof(e)) * ": " * first(sprint(showerror, e), 400)
    end
    running = findall(>(0), numbers)
    io = IOBuffer()
    println(io, "values ", length(running))
    println(io, "stored ", numbered(findall(p.stored)))
    println(io, "owner ", [p.owner[v] for v in running])
    unrun = [v for v in eachindex(numbers) if numbers[v] == 0 && (p.owner[v] != 0 || p.stored[v])]
    isempty(unrun) || println(io, "owned or stored, running nowhere: ", length(unrun))
    for g in p.groups
        println(io, g.kind, " ", g.domain, " folds ", numbered(g.reductions), " outputs ", numbered(g.outputs))
        for m in sort!(collect(keys(g.terms)); by = v -> (numbers[v], v))
            at = attempted(() -> string(C.placement(p.graph, g, m)))
            println(io, "  %", number(m), " phase ", get(g.phase, m, -1), " at ", renumbered(at), " = ", renumbered(string(g.terms[m])))
        end
    end
    println(io, "structure ", renumbered(attempted(function ()
        s = C.structure(p)
        string((s.kernels, map(v -> "%$v", s.stored), s.bytes))
    end)))
    println(io, "storage ", attempted(function ()
        _, order, s = C.storage(p)
        pairs(ps) = join((string(number(a), " => ", number(b)) for (a, b) in ps), ", ")
        string("order ", order, " lifetimes ", s.lifetimes[running], " slots ", s.slots[running], " sizes ", s.sizes, " devices ", s.devices,
            " donated ", pairs(s.donated), " staged ", pairs(s.staged), " overwrites ", pairs(s.overwrites), " reused ", pairs(s.reused))
    end))
    println(io, renumbered(attempted(() -> sprint(C.explain, p))))
    String(take!(io))
end
