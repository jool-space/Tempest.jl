# A loop writing each slice of an axis at positions of its own, no two
# landing at one position, rolls as a map over the slices and one write of
# what the map computes (see `joined_write`).

# A cache (features, positions, heads, sequences) written at each sequence's
# own positions, a sequence at a time, as a transformer's step appends its
# keys; the sequences `b` at `step·b - shift`.
function appended(K, k, p; step = 1, shift = 0)
    K = copy(K)
    for b in axes(k, 4)
        K[:, p[:, b], :, step * b - shift] .= permutedims(k[:, :, :, b], (1, 3, 2))
    end
    K
end

keyed(g) = count(v -> v.definition isa C.Keyed, g.values)
loops(p) = count(n -> n.op isa C.Loop, p.nodes)

@testset "a loop's writes each landing apart are a map and one write" begin
    for B in (1, 2, 3, 5)
        K, k = data(3, 8, 2, B), data(3, 2, 2, B; scale = 0.3)
        p = Int32.(mod1.([3, 6] .+ 2 .* (1:B)', 8))
        loss(K, k, p) = sum(abs2, sin.(appended(K, k, p)))
        for program in (trace(appended, K, k, p), differentiate(trace(loss, K, k, p)))
            g = C.lower(program)
            @test agree(C.execute(recomputing(g), K, k, p), filter(!isnothing, C.leaves(interpret(program, K, k, p))))
        end
        # From two sequences the trace rolls them, a map and one write.
        program = trace(appended, K, k, p)
        g = C.lower(program)
        @test keyed(g) == 1 && (loops(program) > 0) == (B > 1)
        @test prod(only(C.plan(g).groups).domain) == 3 * 2 * 2 * B
    end
    K, k, p = data(3, 8, 2, 6), data(3, 2, 2, 3; scale = 0.3), Int32[1 4 2; 2 5 3]
    # Sequences a step apart other than one, and the writes of the gradient,
    # each along the sequences too.
    g = C.lower(trace((K, k, p) -> appended(K, k, p; step = 2, shift = 1), K, k, p))
    @test keyed(g) == 1
    @test agree(C.execute(recomputing(g), K, k, p), [appended(K, k, p; step = 2, shift = 1)])
    # Elements each write converts to the cache's type, a value per slice,
    # are stacked into one value over the slices, which the one write reads.
    Ks = single(K[:, :, :, 1:3])
    g = C.lower(trace(appended, Ks, k, p))
    @test keyed(g) == 1 && length(C.plan(g).groups) == 1
    @test C.execute(recomputing(g), Ks, k, p) == [appended(Ks, k, p)]
    # Writes into one sequence, where a later one may land where an earlier
    # did, stay in their order, as does a write whose contents something
    # reads before the next.
    into_one(K, k, p) = (K = copy(K); foreach(b -> K[:, p[:, b], :, 1] .= permutedims(k[:, :, :, b], (1, 3, 2)), 1:3); K)
    function read_between(K, k, p)
        K = copy(K)
        s = sum(K)
        for b in 1:3
            K[:, p[:, b], :, b] .= permutedims(k[:, :, :, b], (1, 3, 2)) .* s
            s = sum(K)
        end
        K
    end
    for f in (into_one, read_between)
        program = trace(f, K, k, p)
        g = C.lower(program)
        @test keyed(g) == 3
        @test agree(C.execute(recomputing(g), K, k, p), [f(K, k, p)])
    end
    # So the step a model writes its cache in, a sequence at a time or in
    # one statement over Cartesian indices, is one kernel's write, in place.
    cartesian(K, k, p) = (K = copy(K); K[:, :, CartesianIndex.(p, reshape(axes(p, 2), 1, :))] .= k; K)
    Kc = permutedims(K[:, :, :, 1:3], (1, 3, 2, 4))
    for (f, K) in ((appended, K[:, :, :, 1:3]), (cartesian, Kc))
        ex = prepare(trace(f, K, k, p), copy(K), k, p; target = T.CPUTarget(), replaces = (1 => 1,))
        @test count("overwrite by key", sprint(explain, ex)) == 1 && length(ex.storage.overwrites) == 1
        @test outputs(execute!(ex)) == f(K, k, p)
    end
end

@testset "opposite-order keyed writes do not fuse into a kernel cycle" begin
    function plain!(A, B, x, y, idx, idx2)
        A[idx] = x; A[idx2] = y
        B[idx2] = y; B[idx] = x
        sum(A) + sum(B)
    end
    fresh() = (Float64[1, 2, 3, 4, 5, 6], Float64[6, 5, 4, 3, 2, 1], Float64[10, 20, 30], Float64[40, 50, 60], Int32[2, 4, 5], Int32[4, 5, 6])
    ref_args = fresh()
    want = plain!(ref_args...)
    args = fresh()
    got = compile(plain!, args...; target = T.CPUTarget())(args...)
    @test got == want
    @test args[1] == ref_args[1]
    @test args[2] == ref_args[2]
end
