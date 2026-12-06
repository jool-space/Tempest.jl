<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/tempest-banner-dark.avif">
    <img alt="Tempest" src="docs/src/assets/tempest-banner-light.avif" width="90%">
  </picture>
</p>

Tempest compiles Julia array programs into graphs of fused GPU kernels.

A program is a function written with Base's arrays: broadcasts, folds, products, indexing. Tempest traces it once, differentiates it where it asks for a gradient, plans it into kernels and replays them as one CUDA graph. The function stays plain Julia and still runs as it is.

```julia
using TempestCUDA, CUDA

loss(w, b, x) = sum(abs2, tanh.(w' * x .+ b))

w = CUDA.randn(Float32, 32, 64)
b = CUDA.randn(Float32, 64)
x = CUDA.randn(Float32, 32, 16)

loss(w, b, x)    # as any Julia function

step = compile((w, b, x) -> Tempest.withgradient(loss, w, b, x), w, b, x)
l, (dw, db, dx) = step(w, b, x)    # five kernels, launched as one graph
```

`explain(step)` says what was planned, and why:

```
5 kernels; 6 values stored (18.254 KiB), 9 recomputed where read
kernel 1: reduction over (64, 16, 32), reads %1 %3
  phase 1: %5 Float32(64, 16) = sum over axes (3,) of *(%1[i3, i1], %3[i3, i2])
kernel 2: reduction over (64, 16), reads %2 %5
  phase 1: %9 Float32 = sum over axes (1, 2) of abs2(tanh(+(%2[i1], %5[i1, i2])))
⋮
%13 joins the kernel of %14, which reads it (the kernels that differ: 4.64 μs against 5.28 μs, measured)
⋮
  kernel 1: cuBLAS product 64×16 summing 32, TN, full precision (estimated 4.07 μs, measured 2.67 μs; chosen by measurement among 4)
  kernel 2: cuTile full 64×16, tile 64×16, occupancy 8: partial states grid (1,); merge grid (1,) (estimated 4.31 μs, measured 2.61 μs)
```

What to fuse, what to store and what to compute again, and which kernel runs each part are not rules written into the compiler. Tempest prices the options, measures the close ones on the device, and keeps what it decided for the next session.

Kernel packages such as cuTile, cuBLAS and cuDNN compete to run each part of a program, and whatever none of them claims runs on kernels Tempest generates itself. Loading a package changes how fast a program runs, never whether it runs.

## Status

Tempest is experimental, and unregistered. It targets NVIDIA GPUs, with a CPU interpreter for reference, on Julia 1.11 and later. Array sizes are fixed when a function is compiled, a branch on a value the program computes is refused in favour of `ifelse`, and a first compile takes from seconds to a minute or more.

The [documentation](docs/src/index.md) covers the API, [`examples`](examples) holds whole programs checked against a Float64 reference, and the repository's [issues](https://github.com/jool-space/Tempest.jl/issues) hold the docket of what the code is being measured against.
