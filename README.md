# CUDA Matrix Multiplication: Naive vs. Tiled Kernel

A compact CUDA C++ project comparing a baseline matrix-multiplication kernel with a shared-memory tiled implementation. It demonstrates a practical optimization workflow: establish a baseline, reduce repeated global-memory reads through tiling, and measure execution time and throughput.

## What it does

- Implements a naive CUDA kernel where each thread computes one output element.
- Implements a 16×16 tiled kernel using shared memory to reuse input values.
- Handles matrix dimensions that are not exact multiples of the tile size.
- Uses CUDA events for GPU-side timing and reports average milliseconds and GFLOP/s.
- Reports the detected GPU model.

## Requirements

- NVIDIA GPU and a compatible NVIDIA driver
- CUDA Toolkit with `nvcc`
- CMake 3.18 or newer
- A C++17-capable compiler

## Build

```bash
cmake -S . -B build
cmake --build build -j
```

## Run

```bash
./build/cuda_matmul_optimizer 1024 20
```

Arguments are matrix dimension and number of timed iterations. Defaults are `1024` and `20`.

## Example output format

```text
GPU: <detected NVIDIA GPU> | Matrix: 1024x1024 | Iterations: 20
naive      average=<time> ms, throughput=<rate> GFLOP/s
tiled      average=<time> ms, throughput=<rate> GFLOP/s
```

Actual results depend on GPU architecture, CUDA version, compiler flags, clocks, and system load. Run multiple times and compare on the same device. Do not treat sample or expected performance as a guaranteed speedup.

## Profiling ideas

Use NVIDIA Nsight Systems to inspect launch behavior and CUDA API overhead, then use NVIDIA Nsight Compute to compare memory throughput, occupancy, achieved bandwidth, and instruction efficiency between kernels. Record the GPU model, driver/toolkit versions, matrix size, and profiler settings when reporting results.

## Current limitations

- This is an educational benchmark, not a production GEMM implementation.
- It uses single-precision arithmetic and a fixed 16×16 tile.
- It does not include CPU reference validation, advanced boundary/stride layouts, tensor cores, or architecture-specific tuning.
- Benchmark numbers should be collected on the target GPU before making performance claims.

## Next improvements

1. Add correctness checks against a CPU reference implementation.
2. Benchmark multiple tile sizes and matrix dimensions.
3. Add warm-up and repeated-run statistics (median and standard deviation).
4. Experiment with coalescing, register blocking, and architecture-specific compiler settings.
5. Add Nsight profiling reports to document bottlenecks and optimization decisions.

## License

MIT License. See `LICENSE`.
