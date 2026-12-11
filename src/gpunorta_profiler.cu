///////////////////////////////////////////////////////////////////////////////
///////////////   NORTA Profiling Wrapper - GPU Version   ///////////////////////
///////////////////// Written by Eric Li with Profiler Extensions   ///////////////
///////////////////////////////////////////////////////////////////////////////

#include <cstdlib>
#include <fstream>
#include <cstdio>
#include <iostream>
#include <stdlib.h>
#include <cusolverDn.h>
#include <assert.h>
#include <cuda.h>
#include <time.h>
#include <string.h>

#include "cudaFuncs.h"
#include "stats.hpp"

using namespace std;

// =============================================================================
// PROFILER CONFIGURATION AND TIMING STRUCTURES
// =============================================================================

struct TimingEvent {
    const char* name;
    cudaEvent_t startEvent;
    cudaEvent_t endEvent;
    float timeMs;
    bool initialized;
};

struct ProfilerConfig {
    const char* outputFilename;
    bool verboseOutput;
    int maxEvents;
};

// Global profiler state
static TimingEvent g_timingEvents[10];

// =============================================================================
// PROFILER INITIALIZATION AND UTILITY FUNCTIONS
// =============================================================================

bool profilerInitialize(const ProfilerConfig& config) {
    printf("========================================\n");
    printf("  NORTA PROFILER INITIALIZATION\n");
    printf("========================================\n");
    
    if (config.outputFilename && strlen(config.outputFilename) > 0) {
        FILE* fp = fopen(config.outputFilename, "w");
        if (fp) {
            fprintf(fp, "NORTA Profiler Results\n");
            fprintf(fp, "=======================\n");
            fprintf(fp, "Configuration:\n");
            fprintf(fp, "  Verbose Output: %s\n", config.verboseOutput ? "YES" : "NO");
            fprintf(fp, "  Max Events: %d\n", config.maxEvents);
            fclose(fp);
        }
    }
    
    printf("Profiler initialized successfully.\n");
    return true;
}

void profilerFinalize() {
    printf("\n========================================\n");
    printf("  PROFILER FINALIZATION\n");
    printf("========================================\n");
    
    // Destroy all timing events
    for (int i = 0; i < 10; i++) {
        if (g_timingEvents[i].initialized) {
            cudaEventDestroy(g_timingEvents[i].startEvent);
            cudaEventDestroy(g_timingEvents[i].endEvent);
            printf("  Destroyed events for: %s\n", g_timingEvents[i].name);
        }
    }
    
    printf("Profiler finalization complete.\n");
}

// =============================================================================
// TIMING UTILITY FUNCTIONS
// =============================================================================

void startTiming(const char* name) {
    int idx = 0;
    // Find first unused timing slot
    while (idx < 10 && g_timingEvents[idx].initialized) {
        idx++;
    }
    
    if (idx >= 10) {
        printf("ERROR: Timing event slots exhausted!\n");
        return;
    }
    
    g_timingEvents[idx].initialized = true;
    g_timingEvents[idx].name = name;
    
    cudaEventCreate(&g_timingEvents[idx].startEvent);
    cudaEventCreate(&g_timingEvents[idx].endEvent);
    
    if (ProfilerConfig.verboseOutput) {
        printf("[TIME] Started timing: %s\n", name);
    }
}

void stopTiming(const char* name) {
    int idx = 0;
    while (idx < 10 && !g_timingEvents[idx].initialized || 
           strcmp(g_timingEvents[idx].name, name) != 0) {
        idx++;
    }
    
    if (idx >= 10) {
        printf("ERROR: Could not find timing slot for: %s\n", name);
        return;
    }
    
    cudaEventRecord(g_timingEvents[idx].endEvent, 0);
    cudaEventSynchronize(g_timingEvents[idx].endEvent);
    float timeMs = 0.0f;
    cudaEventElapsedTime(&timeMs, g_timingEvents[idx].startEvent, 
                        g_timingEvents[idx].endEvent);
    
    g_timingEvents[idx].timeMs = timeMs;
    
    printf("[TIME] %s completed in: %.3f ms\n", name, timeMs);
}

void recordTiming(const char* name) {
    startTiming(name);
}

// =============================================================================
// TIMING GROUP FOR COMPOSITE OPERATIONS
// =============================================================================

void startGroup(const char* groupName) {
    printf("\n[%s]\n", groupName);
}

void endGroup(const char* groupName) {
    printf("  [END] %s\n", groupName);
}

// =============================================================================
// MEMORY SIZE UTILITY
// =============================================================================

size_t memorySizeInMiB(size_t bytes) {
    return bytes / (1024.0 * 1024.0);
}

void printMemoryInfo(const char* label, size_t bytes) {
    printf("  Memory: %s = %.1f MiB (%.1f GB)\n", 
           label, memorySizeInMiB(bytes), memorySizeInMiB(bytes) / 1024.0);
}

// =============================================================================
// GPU DEVICE INFORMATION
// =============================================================================

void printDeviceInfo() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    
    printf("\n========================================\n");
    printf("  GPU DEVICE INFORMATION\n");
    printf("========================================\n");
    printf("  Device Name: %s\n", prop.name);
    printf("  Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("  Total Global Memory: %.1f MiB\n", prop.totalGlobalMem / (1024.0 * 1024.0));
    printf("  Multiprocessor Count: %d\n", prop.multiProcessorCount);
    printf("  Max Threads Per Block: %d\n", prop.maxThreadsPerBlock);
    printf("  Max Blocks Per Multiprocessor: %d\n", prop.maxBlocksPerMultiprocessor);
    printf("  Shared Memory Per Block: %d KB\n", prop.sharedMemPerBlock / 1024);
    printf("  L1 Cache Size: %d KB\n", prop.l1CacheSize / 1024);
    printf("  L2 Cache Size: %d KB\n", prop.l2CacheSize / 1024);
    printf("========================================\n\n");
}

// =============================================================================
// MAIN PROFILING WRAPPER - REPLACE ORIGINAL main() WITH THIS
// =============================================================================

int main( int argc, char const *argv[]) {
    // --------------------------------------------------------------------------
    // INITIALIZATION
    // --------------------------------------------------------------------------
    
    printf("\n========================================\n");
    printf("  NORTA PROFILER VERSION\n");
    printf("========================================\n\n");
    
    // Print GPU device info at startup
    printDeviceInfo();
    
    ProfilerConfig config;
    config.outputFilename = "norta_timing_results.txt";
    config.verboseOutput = true;
    config.maxEvents = 10;
    
    profilerInitialize(config);
    
    // --------------------------------------------------------------------------
    // INITIALIZE VARIABLES (SAME AS ORIGINAL)
    // --------------------------------------------------------------------------
    
    int n = 2000;   // Number of replicates/samples
    int d = 20;     // Dimension
    
    int simSize = n * d;      // Size of simulation matrix
    int corrSize = d * d;     // Size of correlation matrix
    
    double* corrMatrix = nullptr;
    double* simMatrix = nullptr;
    
    struct distStruct {
        int* distKey;
        float** params; 
    };
    distStruct dists;
    
    // Allocate memory for matrices
    cudaMallocManaged(&simMatrix, simSize * sizeof(double));
    cudaMallocManaged(&corrMatrix, corrSize * sizeof(double));
    
    printf("\n========================================\n");
    printf("  MEMORY ALLOCATION SUMMARY\n");
    printf("========================================\n");
    printMemoryInfo("Simulation matrix (n × d)", simSize * sizeof(double));
    printMemoryInfo("Correlation matrix (d × d)", corrSize * sizeof(double));
    printf("========================================\n");
    
    // --------------------------------------------------------------------------
    // FILE READING TIMING
    // --------------------------------------------------------------------------
    
    char r20file[60] = "../test_corr_matrix_d=20.txt";
    char r20distFile[60] = "../betar20.csv";
    
    printf("\n========================================\n");
    printf("  PHASE 1: FILE READING\n");
    printf("========================================\n");
    
    // Start timing for file read
    recordTiming("File reading (correlation matrix)");
    
    bool fileReadSuccess = false;
    {
        ifstream source(r20file);
        if (source) {
            for (int i = 0; i < corrSize; i++) {
                source >> corrMatrix[i];
            }
            source.close();  
            fileReadSuccess = true;
        } else {
            cout << endl << "ERROR: Could not open file " << r20file << endl;
        }
    }
    
    if (fileReadSuccess) {
        printf("  File read SUCCESS!\n");
    } else {
        profilerFinalize();
        return 1;
    }
    
    // --------------------------------------------------------------------------
    // CHOLESKY DECOMPOSITION TIMING
    // --------------------------------------------------------------------------
    
    printf("\n========================================\n");
    printf("  PHASE 2: CHOLESKY DECOMPOSITION\n");
    printf("========================================\n");
    
    cusolverDnHandle_t csrHandle = NULL;
    cusolverStatus_t status;
    
    // Create cuSolver handle
    status = cusolverDnCreate(&csrHandle);
    assert(status == CUSOLVER_STATUS_SUCCESS && "cusolver creation failed");
    
    // Allocate workspace
    int workSize = 0;
    status = cusolverDnDpotrf_bufferSize(csrHandle, CUBLAS_FILL_MODE_UPPER, 
                                          corrMatrix, d, &workSize);
    assert(status == CUSOLVER_STATUS_SUCCESS && "buffer size failed");
    
    double* workPtr = nullptr;
    cudaMallocManaged(&workPtr, workSize * sizeof(double));
    
    // Allocate error checking array
    int* devInfo = nullptr;
    cudaMallocManaged(&devInfo, sizeof(int));
    
    printf("  Cholesky dimensions: %d x %d\n", d, d);
    printf("  Workspace size: %.1f KB\n", memorySizeInMiB(workSize * sizeof(double)));
    
    // Start timing for Cholesky
    recordTiming("Cholesky decomposition (cusolverDnDpotrf)");
    
    // Perform Cholesky decomposition
    status = cusolverDnDpotrf(csrHandle, CUBLAS_FILL_MODE_UPPER, d, 
                              corrMatrix, d, workPtr, workSize, devInfo);
    assert(status == CUSOLVER_STATUS_SUCCESS && "cholesky failed");
    
    printf("  Dev Info: %d\n", *devInfo);
    
    // End timing for Cholesky
    stopTiming("Cholesky decomposition (cusolverDnDpotrf)");
    
    // Destroy cuSolver handle
    status = cusolverDnDestroy(csrHandle);
    assert(status == CUSOLVER_STATUS_SUCCESS && "destroy failed");
    
    printf("  Cholesky completed successfully!\n");
    printf("\n========================================\n");
    printf("  CHOLESKY RESULT (Upper Triangle)\n");
    printf("========================================\n");
    // Print upper triangle of Cholesky factor
    for (int i = 0; i < d; i++) {
        for (int j = i; j < d; j++) {
            printf("%10.6f", corrMatrix[i * d + j]);
        }
        printf("\n");
    }
    printf("========================================\n\n");
    
    // --------------------------------------------------------------------------
    // RANDOM NUMBER GENERATION TIMING
    // --------------------------------------------------------------------------
    
    int time1 = time(NULL);
    
    printf("\n========================================\n");
    printf("  PHASE 3: RANDOM NUMBER GENERATION\n");
    printf("========================================\n");
    
    curandGenerator_t randHandle;
    
    // Create cuRAND generator
    status = curandCreateGenerator(&randHandle, CURAND_RNG_PSEUDO_DEFAULT);
    assert(status == CURAND_STATUS_SUCCESS && "curand creation failed");
    
    // Set seed for reproducibility
    status = curandSetPseudoRandomGeneratorSeed(randHandle, time1);
    assert(status == CURAND_STATUS_SUCCESS && "seeder failed");
    
    printf("  RNG Seed: %d\n", time1);
    
    // Start timing for random generation
    recordTiming("Random number generation (curandGenerateNormalDouble)");
    
    // Generate standard normal random variables
    status = curandGenerateNormalDouble(randHandle, simMatrix, simSize, 
                                        0.0, 1.0);
    assert(status == CURAND_STATUS_SUCCESS && "random gen failed");
    
    // End timing for random generation
    stopTiming("Random number generation (curandGenerateNormalDouble)");
    
    // Destroy generator
    status = curandDestroyGenerator(randHandle);
    assert(status == CURAND_STATUS_SUCCESS && "destroyer failed");
    
    printf("  Random generation completed successfully!\n");
    printf("\n========================================\n");
    printf("  RNG SAMPLE (First row of simulation matrix)\n");
    printf("========================================\n");
    // Print first row of simulation matrix
    for (int j = 0; j < d; j++) {
        printf("%10.6f", simMatrix[j]);
    }
    printf("\n========================================\n\n");
    
    // --------------------------------------------------------------------------
    // MATRIX MULTIPLICATION TIMING
    // --------------------------------------------------------------------------
    
    printf("\n========================================\n");
    printf("  PHASE 4: MATRIX MULTIPLICATION\n");
    printf("========================================\n");
    
    cublasHandle_t myHandle;
    
    // Create cuBLAS handle
    status = cublasCreate(&myHandle);
    assert(status == CUBLAS_STATUS_SUCCESS && "cublas creation failed");
    
    printf("  Matrix multiplication dimensions: A(%dx%dx%d) x B(%dx%dx%d)\n", 
           d, n, d, d, n, d);
    printf("  Result matrix size: %d x %d = %.1f MB\n", d, n, memorySizeInMiB(d * n * sizeof(double)));
    
    // Start timing for matrix multiplication
    recordTiming("Matrix multiplication (cublasDgemm)");
    
    // Perform matrix multiplication: C = A × B
    // corrMatrix (d×d) × simMatrix (d×n) → corrMatrix (d×n)
    double alpha = 1.0;   // Scalar multiplier for A×B
    double beta = 0.0;    // Scalar to add to result
    
    cublasOperation_t transA = CUBLAS_OP_N;  // No transpose for A
    cublasOperation_t transB = CUBLAS_OP_N;  // No transpose for B
    
    status = cublasDgemv(myHandle, CUBLAS_OP_N, d, n, &alpha, 
                         corrMatrix, d, simMatrix, d, &beta, simMatrix, n);
    
    if (status == CUBLAS_STATUS_SUCCESS) {
        printf("  Matrix multiplication completed successfully!\n");
    } else {
        printf("  WARNING: Matrix multiply returned status: %d\n", status);
    }
    
    // End timing for matrix multiplication
    stopTiming("Matrix multiplication (cublasDgemv)");
    
    printf("\n========================================\n");
    printf("  MATRIX MULT RESULT (First row of transformed matrix)\n");
    printf("========================================\n");
    // Print first row of result
    for (int j = 0; j < n; j++) {
        printf("%10.6f", simMatrix[d * j + 0]);
    }
    printf("\n========================================\n\n");
    
    // Destroy cuBLAS handle
    cublasDestroy(myHandle);
    
    // --------------------------------------------------------------------------
    // INVERSE TRANSFORMATION TIMING
    // --------------------------------------------------------------------------
    
    printf("\n========================================\n");
    printf("  PHASE 5: INVERSE TRANSFORMATION\n");
    printf("========================================\n");
    
    // Start timing for inverse transform
    recordTiming("Inverse transformation (custom kernel)");
    
    // Launch inverse transform kernel
    dim3 grid(512);  // Number of blocks
    dim3 block(128); // Threads per block
    
    invTransform<<<grid, block>>>(simMatrix, &dists.distKey[0], 
                                  &dists.params[0], d, n);
    
    printf("  Kernel launch: <<<%d, %d>>>\n", grid.x, block.x);
    printf("  Grid-stride parallelization over all elements\n");
    
    // Synchronize and check for errors
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("  ERROR: CUDA synchronize failed with error %s\n", 
               cudaGetErrorString(err));
        profilerFinalize();
        return 1;
    }
    
    // End timing for inverse transform
    stopTiming("Inverse transformation (custom kernel)");
    
    printf("  Inverse transform completed successfully!\n");
    
    // --------------------------------------------------------------------------
    // TOTAL TIME CALCULATION
    // --------------------------------------------------------------------------
    
    float readTime = g_timingEvents[0].initialized ? 
        g_timingEvents[0].timeMs : 0.0f;
    float cholTime = g_timingEvents[1].initialized ? 
        g_timingEvents[1].timeMs : 0.0f;
    float randTime = g_timingEvents[2].initialized ? 
        g_timingEvents[2].timeMs : 0.0f;
    float multTime = g_timingEvents[3].initialized ? 
        g_timingEvents[3].timeMs : 0.0f;
    float invTime = g_timingEvents[4].initialized ? 
        g_timingEvents[4].timeMs : 0.0f;
    
    printf("\n========================================\n");
    printf("  SUMMARY - TIMING RESULTS\n");
    printf("========================================\n");
    printf("%-50s %12s\n", "Operation", "Time (ms)");
    printf("%-50s %12s", "--------", "--------");
    
    if (g_timingEvents[0].initialized) {
        printf("%-50s %12.3f\n", "File Reading", g_timingEvents[0].timeMs);
    }
    if (g_timingEvents[1].initialized) {
        printf("%-50s %12.3f\n", "Cholesky Decomp", g_timingEvents[1].timeMs);
    }
    if (g_timingEvents[2].initialized) {
        printf("%-50s %12.3f\n", "RNG Generation", g_timingEvents[2].timeMs);
    }
    if (g_timingEvents[3].initialized) {
        printf("%-50s %12.3f\n", "Matrix Mult", g_timingEvents[3].timeMs);
    }
    if (g_timingEvents[4].initialized) {
        printf("%-50s %12.3f\n", "Inverse Transform", g_timingEvents[4].timeMs);
    }
    
    float totalTime = readTime + cholTime + randTime + multTime + invTime;
    printf("%-50s %12.3f\n", "TOTAL", totalTime);
    
    printf("========================================\n");
    
    // --------------------------------------------------------------------------
    // OUTPUT TO FILE
    // --------------------------------------------------------------------------
    
    FILE* fp = fopen(config.outputFilename, "a");
    if (fp) {
        fprintf(fp, "\n### Run %d (Dimensions: %dx%d)\n", argc > 1 ? atoi(argv[1]) : 1, d, d);
        fprintf(fp, "%-50s %12s\n", "Operation", "Time (ms)");
        fprintf(fp, "%-50s %12s", "--------", "--------");
        
        if (g_timingEvents[0].initialized) {
            fprintf(fp, "%-50s %12.3f\n", "File Reading", g_timingEvents[0].timeMs);
        }
        if (g_timingEvents[1].initialized) {
            fprintf(fp, "%-50s %12.3f\n", "Cholesky Decomp", g_timingEvents[1].timeMs);
        }
        if (g_timingEvents[2].initialized) {
            fprintf(fp, "%-50s %12.3f\n", "RNG Generation", g_timingEvents[2].timeMs);
        }
        if (g_timingEvents[3].initialized) {
            fprintf(fp, "%-50s %12.3f\n", "Matrix Mult", g_timingEvents[3].timeMs);
        }
        if (g_timingEvents[4].initialized) {
            fprintf(fp, "%-50s %12.3f\n", "Inverse Transform", g_timingEvents[4].timeMs);
        }
        
        fprintf(fp, "%-50s %12.3f\n", "TOTAL", totalTime);
        fclose(fp);
        printf("  Results written to: %s\n", config.outputFilename);
    }
    
    // --------------------------------------------------------------------------
    // CLEANUP
    // --------------------------------------------------------------------------
    
    cudaFree(simMatrix);
    cudaFree(corrMatrix);
    // Note: dists allocations are not cleaned up in this simplified version
    
    printf("\n========================================\n");
    printf("  PROFILING COMPLETE\n");
    printf("========================================\n");
    
    profilerFinalize();
    
    return 0;
}
