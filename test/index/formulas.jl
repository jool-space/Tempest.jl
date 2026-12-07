# Index formulas: simplified divisions and remainders agree with `fld` and
# `mod` everywhere on their domain, and a small term below a common factor
# drops out.
@testset "index formulas" begin
    d = IR.Domain((4, 16, 3))
    e = IR.add(IR.var(1), IR.mul(IR.var(2), 4, d), d) # i1 + 4·i2, with i1 < 4
    @test IR.fdiv(e, 32, d) == IR.fdiv(IR.var(2), 8, d)
    @test IR.fmod(e, 32, d) == IR.add(IR.var(1), IR.mul(IR.fmod(IR.var(2), 8, d), 4, d), d)
    points = Iterators.product(0:3, 0:15, 0:2)
    for a in -3:6, b in (0, 2, 4, 8, 12), c in (0, 1, 6), k0 in -5:7, k in (2, 3, 4, 6, 8, 12, 32)
        e = IR.add(IR.add(IR.mul(IR.var(1), a, d), IR.mul(IR.var(2), b, d), d), IR.add(IR.mul(IR.var(3), c, d), k0, d), d)
        q, r = IR.fdiv(e, k, d), IR.fmod(e, k, d)
        @test all(x -> IR.evaluate_index(q, x) == fld(IR.evaluate_index(e, x), k) &&
                       IR.evaluate_index(r, x) == mod(IR.evaluate_index(e, x), k), points)
        # The two recombine to the expression they came from.
        @test IR.add(IR.mul(q, k, d), r, d) == e
    end
    # Digits of a number recombine into it, also when nested divisions have
    # composed: (i mod 32) + 32·((i ÷ 32) mod 2) + 64·(i ÷ 64) is i.
    d = IR.Domain((128,))
    i = IR.var(1)
    digits = [IR.fmod(i, 32, d), IR.mul(IR.fmod(IR.fdiv(i, 32, d), 2, d), 32, d), IR.mul(IR.fdiv(i, 64, d), 64, d)]
    @test foldl((a, b) -> IR.add(a, b, d), digits) == i
    @test IR.is_affine(foldl((a, b) -> IR.add(a, b, d), reverse(digits)))
end

# What a gather reaches: keys drawn from a span repeat, so the positions it
# reaches are those that many keys drawn alike reach, where the blocks reading
# a key share it; each visit where they read it apart. A formula's positions
# are those it visits.
@testset "the positions a gather reaches" begin
    d = IR.Domain((64, 8, 16)) # rows of an expert, 8 chosen of 128 by each of 16 tokens
    chosen = IR.Indirect(1, (IR.var(2), IR.var(3)), 0, 127)
    weights = IR.Load(2, (IR.var(1), IR.Affine(0, (chosen => 1,))))
    shared = IR.reached_elements((weights,), (64, 128), d)
    @test shared == 64 * round(Int, 128 * (1 - (1 - 1 / 128)^128))
    @test IR.reached_elements((weights,), (64, 128), d; shared = false) == 64 * 128
    @test IR.reached_elements((IR.Load(2, (IR.var(1), IR.var(3))),), (64, 128), d) == 64 * 16
    # Axes gathered through one index are reached together: each pair's slot
    # among 16 slots of 384 blocks is one visit, not one along each axis.
    slot = IR.Affine(0, (IR.Indirect(1, (IR.var(2), IR.var(3)), 0, 6143) => 1,))
    outputs = IR.Load(3, (IR.var(1), IR.fmod(slot, 16, d), IR.fdiv(slot, 16, d)))
    @test IR.reached_elements((outputs,), (64, 16, 384), d; shared = false) == 64 * 128
    # A load inside a recomputed fold is evaluated over its extended domain:
    # a gathered KV pool reaches only the referenced pages, not the full pool.
    recomp = IR.Recomputed(4, (IR.var(1),), (16,), IR.Load(5, (IR.var(4), IR.var(1), IR.Affine(0, (IR.Indirect(6, (IR.var(2), IR.var(3)), 0, 255) => 1,)))))
    scoped = IR.scoped_loads((recomp,), (32, 4, 2))
    @test length(scoped) == 1 && scoped[1] isa IR.ScopedLoad && scoped[1].domain == IR.Domain((32, 4, 2, 16))
    @test IR.reached_elements(scoped, (16, 32, 256); shared = false) == 16 * 32 * 8
end
