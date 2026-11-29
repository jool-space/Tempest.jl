# Writes at the program level: into the arrays a program allocates, as
# functional updates, and into its inputs, as writes into the caller's arrays.

# Writes into arrays a program allocates are functional updates: each write
# makes a new version of the array, later reads see the latest version, reads
# before a write keep what they read, and layouts share their array's memory.
@testset "functional updates" begin
    x, v = data(8, 6), data(3, 6; scale = 0.3)
    same(f, args...) = interpret(trace(f, args...), args...) == f(args...)
    @test same(x -> (y = similar(x); y .= 1; y[3, 2] = x[1]; y[CartesianIndex(4, 5)] = 7; y[11] = -1; y[:, 6] = x[:, 1]; y), x)
    @test same((x, v) -> (y = copy(x); y[2:4, :] = v; y[end, :] .= 2; y), x, v)
    @test same(x -> (y = fill!(similar(x, 10, 8), 0); y[1:2:8, end:-2:1] = x[1:4, 1:4]; y), x)
    @test same(x -> (y = fill!(similar(x, 7), 0.5); copyto!(y, 2, x, 5, 3); y), x)
    @test same(x -> (y = fill!(similar(x, 4, 5), 0.5); copyto!(y, 3, x, 5, 9); y), x)
    # Base's `stack` copies each slice in at its offset: the nodes it records
    # grow with the slices, where each copy moved a view of every copy before.
    recorded(n) = (count = Ref(0); trace(x -> (s = stack([x[:, mod1(t, 6)] for t in 1:n]); count[] = length(s.tape.nodes); s), x); count[])
    @test recorded(64) - recorded(32) == 2 * (recorded(32) - recorded(16))
    @test same(x -> stack([x[:, t] .+ t for t in 1:6]), x)
    @test same(x -> (y = similar(x, 6, 8); permutedims!(y, x, (2, 1)); map!(abs, y, y)), x)
    @test same(x -> (r = sum(x; dims = 1); r ./= size(x, 1); r), x)
    @test same(x -> (y = copy(x); a = sum(y); y[1, 1] = 100; (a, sum(y))), x)
    # Views, reshapes and transposes read the writes into their array, and
    # write into it.
    @test same(x -> (y = copy(x); w = view(y, 2:3, :); y .= 0; w .+ 1), x)
    @test same(x -> (y = zero(x); view(y, :, 2:3) .= x[:, 1:2]; reshape(y, 6, 8)[1, :] .= 5; transpose(y)[2, 1] = 9; y), x)
    @test same(x -> (y = copy(x); w = view(y, 2:7, :); view(w, 1:2, 3)[2] = -1; (y, w)), x)
    @test same(x -> (y = copy(x); w = PermutedDimsArray(y, (2, 1)); y .= 0; w[2, 1] = 3; (y, w .+ 1)), x)
    # A reshape of a reshape and a permutation of a permutation are layouts
    # of the array the first was made from, and the array itself where they
    # undo each other: they read its writes and write into it.
    @test same(x -> (y = copy(x); r = reshape(reshape(y, 6, 8), 4, 12); y[1, 1] = -1; r[4, 12] = 7; (y, r .+ 1)), x)
    @test same(x -> (y = copy(x); t = transpose(transpose(y)); t[2, 3] = 5; (y, t .+ 1)), x)
    @test same(x -> (y = copy(x); w = PermutedDimsArray(PermutedDimsArray(reshape(y, 2, 4, 6), (3, 1, 2)), (2, 1, 3)); w[1, 6, 4] = -2; (y, w .* 2)), x)
    itself = Ref((false, false))
    trace(x -> (itself[] = (reshape(reshape(x, 6, 8), 8, 6) === x, transpose(transpose(x)) === x); sum(x)), x)
    @test itself[] == (true, true)
    # `similar` holds zeros until written; Julia leaves them undefined.
    @test interpret(trace(x -> similar(x, 3, 2), x), x) == zeros(3, 2)
    # A copy is the array's contents now, in memory of its own.
    @test same(x -> (y = 2 .* x; z = copy(y); y[1] = 0; (y, z)), x)
    # Writes at positions arrays of integers select, constant or traced, and
    # at a traced integer: where two land at one position, the interpreter's
    # is the last, as Base's.
    @test same(x -> (y = copy(x); y[[1, 3, 3]] = [1, 2, 3]; y), x)
    @test same((x, i) -> (y = copy(x); y[i, 2:3] .= 7; y[i[2], 1] = -1; view(y, :, 4)[i] .= x[i, 5]; y), x, Int32[5, 2, 5])
    # A traced mask selects a number of elements known only when the program runs.
    @test_throws ArgumentError trace((x, m) -> (y = copy(x); y[m] .= 0; y), x, x .> 0)
    # An array the function allocates itself holds numbers, not the
    # program's values; one allocated from a traced array does.
    @test_throws ArgumentError trace(x -> (y = zeros(size(x)); y .= 2 .* x; y), x)
    @test_throws ArgumentError trace(x -> (y = zeros(Float32, size(x)); y[1] = x[1]; y), x)
    @test_throws ArgumentError trace(x -> (y = zeros(Float32, size(x)); y[1, 2] = sum(x); y), x)
    @test_throws ArgumentError trace(x -> (y = zeros(Float32, size(x)); view(y, :, 1)[CartesianIndex(2)] = x[1]; y), x)
    @test same(x -> (y = fill!(similar(x, size(x, 2)), 0); y .= x[1, :]; y), x)
end

# An array of another package's, with a broadcast style of its own and a
# `copyto!` for any destination of that style's broadcasts, as StaticArrays'
# and GPUArrays' arrays have.
struct Styled{T, N} <: AbstractArray{T, N}
    data::Array{T, N}
end
Base.size(a::Styled) = size(a.data)
Base.getindex(a::Styled, i::Int...) = a.data[i...]
struct StyledStyle{N} <: Broadcast.AbstractArrayStyle{N} end
StyledStyle{M}(::Val{N}) where {M, N} = StyledStyle{N}()
Base.BroadcastStyle(::Type{<:Styled{<:Any, N}}) where {N} = StyledStyle{N}()
Base.copyto!(dest::AbstractArray, bc::Broadcast.Broadcasted{<:StyledStyle}) = copyto!(dest, convert(Broadcast.Broadcasted{Nothing}, bc))

# Written into a traced array, its broadcast is the program's write, by the
# style the traced array gives the two together.
@testset "a broadcast of another array style written into a traced array" begin
    x, s = data(4, 3), Styled(data(4, 3; scale = 0.3))
    same(f, args...) = interpret(trace(f, args...), args...) == f(args...)
    @test same(x -> (y = similar(x); y .= s; y), x)
    @test same(x -> (y = copy(x); y .+= 2 .* s; y), x)
    @test same(x -> (y = copy(x); view(y, :, 2) .= s[:, 1]; y), x)
    @test same(x -> (y = similar(x); y .= x .* s; y), x)
    @test_throws ArgumentError trace(x -> (y = zeros(size(x)); y .= x .* s; y), x)
end

# An array of `CartesianIndex{N}` among other indices stands for `N` axes, as
# in Base: the array with those axes merged, at the linear indices it holds,
# traced or not, read and written.
@testset "Cartesian indices among others" begin
    x, p = data(3, 2, 8, 3), Int32[1 4 2; 2 5 3]
    same(f, args...) = interpret(trace(f, args...), deepcopy(args)...) == f(deepcopy(args)...)
    at(p) = CartesianIndex.(p, reshape(axes(p, 2), 1, :))
    @test same((x, p) -> x[:, :, at(p)], x, p)
    @test same((x, p) -> x[2, at(p), :], permutedims(x, (2, 3, 4, 1)), p)
    @test same(x -> x[:, :, [CartesianIndex(1, 2) CartesianIndex(3, 1)]], x)
    @test same(x -> x[2, [CartesianIndex(1, 2), CartesianIndex(2, 7)], 3], x)
    @test same(x -> x[:, [CartesianIndex(2), CartesianIndex(1)], 4, :], x)
    @test same((x, p) -> x[CartesianIndex.(1, 2, p, 3)], x, p)
    @test same((x, p) -> (y = copy(x); y[:, :, at(p)] .= 7; y), x, p)
    @test same((x, p) -> (y = zero(x); y[:, :, at(p)] .= x[:, :, 1:2, :]; y), x, p)
    @test same((x, p) -> (y = copy(x); y[1, :, at(p)] = x[2, :, 3:4, :]; y), x, p)
    @test same(x -> (y = copy(x); y[1, [CartesianIndex(1, 2), CartesianIndex(2, 7)], 2] .= -1; y), x)
    @test same((x, p) -> (y = copy(x); view(y, :, 1, at(p)) .+= 1; y), x, p)
    @test same((x, p) -> (x[:, :, at(p)] .= 0; x), x, p)
    # Taking the components of indices made from integers leaves no index of
    # another type: the selection gathers by the integers' linear index.
    lowered = C.lower(trace((x, p) -> x[:, :, at(p)], x, p))
    @test !any(v -> v.eltype <: CartesianIndex, lowered.values)
    @test_throws BoundsError trace(x -> x[:, :, [CartesianIndex(9, 1)]], x)
end

# A write into an input, or into anything that shares its memory, is a write
# into the caller's array: what the input holds when the program ends is a
# result that replaces it, and the interpreter leaves it in the caller's array,
# as the code does untraced.
@testset "writes into inputs" begin
    x = data(8, 6)
    function same(f, args...)
        mine, theirs = deepcopy(args), deepcopy(args)
        interpret(trace(f, args...), mine...) == f(theirs...) && mine == theirs
    end
    for f in (x -> (x[1] = 0; x), x -> (x .= 2; x), x -> (fill!(x, 1); x), x -> (copyto!(x, ones(8, 6)); x),
              x -> (view(x, :, 1) .= 0; x), x -> (vec(x)[2] = 1; x), x -> (x'[1, 2] = 3; x), x -> (reshape(x, 6, 8) ./= 2; x))
        @test same(f, x)
    end
    # Reads before a write keep the contents the program was given; the
    # written contents are a result after those `f` returns.
    @test same(x -> (s = sum(x); x .= 0.9 .* x .+ 0.1; (s, sum(x))), x)
    @test same(x -> (y = copy(x); x[2] = 0; y), x)
    p = trace((m, x) -> (m .= 0.9 .* m .+ 0.1 .* vec(sum(x; dims = 2)); sum(abs2, x)), data(8), x)
    @test p.writes == [2 => 1] && p.output_structure == 1
    # A gradient's function writes into its arguments, traced or run eagerly:
    # what it writes lands in the argument, and the gradient is at the
    # contents it was given.
    writes(p) = (p[1] = 0; sum(p))
    @test same(x -> T.gradient(writes, x), x)
    y = copy(x)
    @test only(T.gradient(writes, y)) == (g = ones(8, 6); g[1] = 0; g) && y == (z = copy(x); z[1] = 0; z)
    statistics(m, x) = (m .= 0.9 .* m .+ 0.1 .* vec(sum(x; dims = 2)); sum(abs2, x))
    m = data(8; scale = 0.3)
    mine = copy(m)
    value, (g,) = interpret(trace((m, x) -> T.withgradient(x -> statistics(m, x), x), m, x), mine, x)
    @test value ≈ sum(abs2, x) && g ≈ 2 .* x && mine ≈ 0.9 .* m .+ 0.1 .* vec(sum(x; dims = 2))
    # A gradient's function runs a loop and leaves its last state in an array
    # it closes over, as a recurrent layer leaves its state, which nothing
    # else of the program reads: the loop rolled, the array holds what the
    # last step computed. Rolling the function's loops kept what its value
    # and its arguments read, and the array was left at a node of no step.
    function recur!(s, W, u)
        h, outputs = s, []
        for t in axes(u, 2)
            h = tanh.(W * h .+ u[:, t])
            push!(outputs, h .* u[:, t])
        end
        s .= h
        sum(abs2, stack(outputs))
    end
    function recur(s, W, u)
        h, loss = s, 0.0
        for t in axes(u, 2)
            h = tanh.(W * h .+ u[:, t])
            loss += sum(abs2, h .* u[:, t])
        end
        loss
    end
    s, W, u = data(3), data(3, 3; scale = 0.2), data(3, 8; scale = 0.5)
    p = trace((s, W, u) -> T.withgradient(u -> recur!(s, W, u), u), s, W, u)
    @test any(n -> n.op isa C.Loop, p.nodes) && p.writes == [3 => 1]
    mine, theirs = copy(s), copy(s)
    value, (g,) = interpret(p, mine, W, u)
    @test value ≈ recur!(theirs, W, u) && mine ≈ theirs && g ≈ only(T.gradient(u -> recur(s, W, u), u))
    # A constant of the program cannot change.
    @test occursin("a constant of the program", message(() -> trace(x -> T.gradient(w -> (w .= 0; sum(x)), data(3)), x)))
end

@testset "writes through views and permutations with trailing singleton indices" begin
    a = data(4, 3)
    v = data(4, 1)
    f_view(a, v) = (y = copy(a); view(y, :, 2)[:, 1:1] = v; y)
    @test interpret(trace(f_view, a, v), a, v) == f_view(a, v)
    w = data(3, 4, 1)
    f_perm(a, w) = (y = copy(a); PermutedDimsArray(y, (2, 1))[:, :, 1:1] = w; y)
    @test interpret(trace(f_perm, a, w), a, w) == f_perm(a, w)
end
