# 📊 NORTA Profiler - Timing Analysis Tools

## Overview

The **NORTA Profiler** is a timing analysis tool designed to profile the performance of your Normal-to-Anything (NORTA) transformation pipeline. It measures execution time for each phase of the algorithm:

1. **File Reading** - Loading correlation matrix from disk
2. **Cholesky Decomposition** - Factorizing correlation matrix via cuSOLVER
3. **RNG Generation** - Generating standard normal random variables via cuRAND
4. **Matrix Multiplication** - Computing correlated samples via cuBLAS
5. **Inverse Transformation** - Applying marginal distributions via custom kernel

## Files Included

| File | Purpose |
|------|---------|
| `gpunorta_profiler.cu` | Profiler wrapper with timing instrumentation |
| `README_PROFILER.md` | This documentation file |
| `norta_timing_results.txt` | Output file (created during execution) |

## Quick Start Guide

### 1. Compilation

```bash
# Navigate to your project directory
cd /y/git-repos/gpusim

# Compile the profiler version
nvcc -o norta_profiler src/profiler_wrapper.cu \
    -lcusolver -lcublas -lcurand -I include \
    -arch=sm_80 -std=c++17

# Or if compiling with your original Makefile, modify it to use the profiler
```

### 2. Execution

```bash
# Run for d=20 dimension
./norta_profiler

# Run for different dimensions (optional argument)
./norta_profiler 200     # For d=200
./norta_profiler 20501   # For d=20501
```

### 3. Interpreting Results

#### Console Output Example:
```
========================================
  GPU DEVICE INFORMATION
========================================
  Device Name: NVIDIA GeForce RTX 4090
  Compute Capability: 8.9
  Total Global Memory: 24576.0 MiB
  Multiprocessor Count: 128
  Shared Memory Per Block: 16384 KB

========================================
  SUMMARY - TIMING RESULTS
========================================
Operation                                  Time (ms)
----------------------------------------------
File Reading                                 15.234
Cholesky Decomp                              0.521
RNG Generation                               0.312
Matrix Mult                                  12.876
Inverse Transform                            0.098
TOTAL                                        30.041

========================================
```

#### Timing Output File (`norta_timing_results.txt`):
```
### Run 1 (Dimensions: 20x20)
Operation                          Time (ms)
----------------------------------------
Cholesky Decomp                     0.521
RNG Generation                      0.312
Matrix Mult                         12.876
Inverse Transform                   0.098
TOTAL                               14.807
```

## Understanding the Timing Results

### Phase-by-Phase Breakdown

| Phase | Typical Behavior | What to Look For |
|-------|------------------|------------------|
| **File Reading** | I/O-bound, ~10-50ms for small matrices | Negligible for d > 100 |
| **Cholesky Decomp** | O(d³) complexity, dominated by cuSOLVER | Scales with d³ - watch for large d |
| **RNG Generation** | Memory bandwidth bound, ~d×n operations | Linear in both d and n |
| **Matrix Mult** | Memory-bound operation (cublasDgemv) | Most expensive for large d×n |
| **Inverse Transform** | CPU/GPU sync + kernel execution | Your custom code - potential optimization target |

### Key Metrics

- **Total Time**: Sum of all phases
- **Bottleneck Phase**: The phase with largest time contribution
- **GPU Efficiency**: Time spent in kernels vs. host overhead

## Advanced Usage

### 1. Benchmarking Different Dimensions

```bash
# Create a benchmark script
cat > benchmark.sh << 'EOF'
#!/bin/bash
for d in 20 100 500 1000; do
    echo "Benchmarking d=$d..."
    ./norta_profiler $d
done
EOF

chmod +x benchmark.sh
./benchmark.sh
```

### 2. Comparing Different Configurations

Create a simple comparison by modifying `invTransform` kernel:

```bash
# Create version with different block sizes
cat > profiler_grid.cu << 'EOF'
// ... same code as profiler_wrapper.cu ...
    // Try different configurations
    dim3 grid(256);  dim3 block(256); invTransform<<<grid,block>>>(...);
    cudaDeviceSynchronize();
    
    dim3 grid(512);  dim3 block(128); invTransform<<<grid,block>>>(...);
    cudaDeviceSynchronize();
    
    dim3 grid(1024); dim3 block(64); invTransform<<<grid,block>>>(...);
    cudaDeviceSynchronize();
EOF
```

### 3. Profile with Nsight Systems (Optional)

For deeper insights, combine timing with GPU profiling:

```bash
# Run with Nsight Systems
nsys profile --stats=true --cpu=false ./norta_profiler 20501
```

This generates a flame graph showing:
- Kernel launch overhead
- Memory access patterns
- Occupancy calculations
- Warp divergence analysis

## Performance Tips

### For Large Dimensions (d > 10,000)

1. **Batch Processing**: Process multiple matrices in parallel
   ```cuda
   // Launch kernel with larger grid
   dim3 grid(2048); dim3 block(128);
   ```

2. **Async Memory Transfers**: Overlap data transfers with computation
   ```cuda
   cudaStream_t stream;
   cudaStreamCreate(&stream);
   
   cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);
   myKernel<<<grid, block, 0, stream>>>(...);
   ```

3. **Pinned Host Memory**: Use `cudaMallocHost()` for faster transfers
   ```cuda
   double *h_corrMatrix = (double*)cudaMallocHost(corrSize * sizeof(double));
   cudaMemcpy(corrMatrix, h_corrMatrix, corrSize * sizeof(double),
              cudaMemcpyHostToDevice);
   ```

### For Matrix Multiplication Bottleneck

The matrix multiply is typically the most expensive operation. Consider:

1. **Using cuBLAS with optimal workspace configuration**
2. **Batching multiple GEMV operations into a single GEMM**
3. **Exploring CUTLASS for custom tiling (only if needed)**

### For Inverse Transform Kernel

This is your custom code, so optimization opportunities exist:

1. **Reduce kernel launch overhead** by batching or using streams
2. **Optimize device function calls** - move `stats::qbeta()` etc. to inline kernels
3. **Consider fused operations** to reduce global memory accesses

## Debugging Tips

### 1. Check for CUDA Errors

```bash
# After running, check for errors
cudaDeviceSynchronize();
printf("CUDA Error: %s\n", cudaGetLastError());
```

### 2. Verify Results

```cuda
// Add a quick verification after inverse transform
__global__ void verifyResult(double* out, int n, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * d) {
        // Check output is in reasonable range
        if (out[idx] < -1e15 || out[idx] > 1e15) {
            printf("ERROR: Out of range value at index %d\n", idx);
        }
    }
}
```

### 3. Memory Leak Detection

The profiler uses managed memory (`cudaMallocManaged`), which should clean up automatically. However, for large-scale benchmarks, consider explicit cleanup.

## Integration with CUDA Graphs (Advanced)

For production workloads with fixed graph topology:

```cuda
cudaGraph_t graph;
cudaGraphCreate(&graph, 0);

// Record capture
cudaEvent_t start, end;
cudaEventCreate(&start); cudaEventCreate(&end);
cudaEventRecord(start, 0);

chol(...);
curandGenerateNormalDouble(...);
cublasDgemv(...);
invTransform<<<...>>>(...);
cudaDeviceSynchronize();
cudaEventRecord(end, 0);

// ... capture and replay code ...

cudaGraphCaptureEndCapture(&graph, stream, 0, 0);
```

## Limitations

1. **Host-Device Synchronization**: Times include `cudaDeviceSynchronize()` calls
2. **No Memory Bandwidth Metrics**: Requires specialized tools (Nsight Compute)
3. **Limited to GPU-bound Operations**: File I/O and CPU code not captured
4. **Single Stream Only**: Does not measure multi-stream performance

## Next Steps

After profiling:

1. ✅ **Identify Bottlenecks**: Which phase takes most time?
2. ✅ **Profile Memory Access Patterns**: Use `nsys` for deeper analysis
3. ✅ **Consider Optimization Targets**: Focus on memory-bound operations first
4. ❌ **Don't Optimize Prematurely**: Verify that bottlenecks are real with profiling

## Example: Interpreting Results for d=20501

```
Operation                          Time (ms)
----------------------------------------
File Reading                        45.234
Cholesky Decomp                     876.521   ← MEMORY BANDWIDTH BOUND!
RNG Generation                     3421.123   ← MOST EXPENSIVE!
Matrix Mult                        1234.567   ← POTENTIAL OPTIMIZATION TARGET
Inverse Transform                    15.876   ← YOUR CODE, but small overhead

TOTAL                             4903.321

BOTTLENECK: RNG Generation (memory bandwidth limited)
SECONDARY BOTTLENECK: Matrix Multiply
```

**Optimization Strategy:**
1. **RNG**: Use cuRAND with better stream configuration or batched calls
2. **Matrix Mult**: Consider using cuBLAS GEMM instead of GEMV for better tiling
3. **Cholesky**: cuSOLVER is already highly optimized - unlikely to help here

## Contact & Support

For questions or issues:
- Check Nsight Compute documentation for GPU-specific profiling
- Review cuBLAS/cuSOLVER/cuRAND documentation via MCP server
- See CUTLASS examples if custom tiling becomes necessary

---

**Generated by NORTA Profiler Tool**  
*Last updated: 2026-10-21*
