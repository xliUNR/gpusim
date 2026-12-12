
//////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////
///////   This file contains cuda functions Implementation   /////////////////
//////////////////////////////////////////////////////////////////////////////

#include "cudaFuncs.h"
#include <cusolverDn.h>
#include <curand.h>
#include "math.h"
#include "stats.hpp"

#define STATS_GO_INLINE

//This function does the cholesky decomposition
/* 
  input parameters: inMat: input matrix
                    dim: dimension of matrix
                    uplo: matrix fill type
*/
void chol(double* inMat, int dim, cublasFillMode_t uplo ){
   //variables for cuSolver cholesky 
   cusolverDnHandle_t csrHandle = NULL;
   cusolverStatus_t status;
   bool TESTFLAG = false;
   //variables for workspace
   int workSize = 0;
   double* workPtr;

   int* devInfo; //used for error checking

   //allocate shared memory
   cudaMallocManaged( &devInfo, sizeof(int) );
   //create handle for library
   status = cusolverDnCreate( &csrHandle );
   //get buffer size
   status = cusolverDnDpotrf_bufferSize(csrHandle, uplo, dim, 
                                                   inMat, dim, &workSize );
   assert( status == CUSOLVER_STATUS_SUCCESS );
   //allocate memory for workspace
   cudaMallocManaged( &workPtr, workSize * sizeof(double) );
   
   //print starting matrix for error checking
   if(TESTFLAG){
     printf("\n Matrix before decomp: \n");
     for(int i = 0; i < dim; i++ ){
        for(int j = 0; j < dim; j++ ){
           printf(" %f", inMat[ i*dim + j ]);
        }
        printf("\n");
     }
   }   

   //This step calls the cholesky function from cuSolver
     /* Function parameters: 
     cusolverDnHandle_t: handle to cuSolver library
     cublasFillMode_t: Indicates of matrix A lower or upper part stored
     int: dimension of matrix A
     float*: pointer to input matrix
     int: leading dimension of 2D array used to store matrix
     float*:workspace pointer
     int: size of workspace
     int*: return for error checking
     */ 
  status = cusolverDnDpotrf(csrHandle, uplo, dim, inMat, dim, 
                                          workPtr, workSize, devInfo);
  
   assert( status == CUSOLVER_STATUS_SUCCESS );  

   const cudaError_t cholSync = cudaStreamSynchronize(0);
   if (cholSync != cudaSuccess) {
      fprintf(stderr, "Cholesky synchronization failed: %s\n", cudaGetErrorString(cholSync));
      exit(EXIT_FAILURE);
   }
   if (*devInfo != 0) {
      fprintf(stderr, "Cholesky factorization failed (info=%d)\n", *devInfo);
      exit(EXIT_FAILURE);
   }
   cudaFree(devInfo);
   cudaFree(workPtr);
  
  if(TESTFLAG){
    //print final results for checking
    printf("\n Matrix after decomp: \n");
     for(int i = 0; i < dim; i++ ){
        for(int j = 0; j < dim; j++ ){
           printf(" %f", inMat[ i*dim + j ]);
        }
        printf("\n");
     }
  } 

  //destroy cusolver handle
  status = cusolverDnDestroy( csrHandle );
  assert( status == CUSOLVER_STATUS_SUCCESS );
}


//This function generates pseudo random standard normal distribution
void normGen( double* outputPtr, size_t n, double mean, double stddev, int seed ){
   //declare variables
   curandGenerator_t randHandle;
   curandStatus_t status;
   //First must create generator and set options
   status = curandCreateGenerator( &randHandle, CURAND_RNG_PSEUDO_DEFAULT );
   assert( status == CURAND_STATUS_SUCCESS && "create generator");
   //This step calls the random number generator function from cuRand
   /* Function paramters:
      curandGenerator_t : handle to generator
      float * outputPtr : pointer to array storing numbers
      size_t num        : 
      double mean       : Given mean
      double stddev     : Given standard deviation
   */
   status = curandSetPseudoRandomGeneratorSeed( randHandle, seed );
   assert( status == CURAND_STATUS_SUCCESS && "seeder");

   status = curandGenerateNormalDouble( randHandle, outputPtr, n, mean, stddev );
   assert( status == CURAND_STATUS_SUCCESS && "curand function call");

   //print results for testing purposes
   /*printf("\n Psuedo random standard normal matrix: \n");
   for(int i = 0; i < 3; i++ ){
      for(int j = 0; j < 3; j++ ){
         printf(" %f", outputPtr[ i*n + j ]);
      }
      printf("\n");
   }*/
   status = curandDestroyGenerator( randHandle );
   assert( status == CURAND_STATUS_SUCCESS && "destroyer" );
}

//matrix mult
//C = alpha*op(A)op(B) + beta*C
//m is col of matrix B
//n is rows of matrix A
//k is rows of matrix A
void matMult( double* matA, double* matB, double* outMat, int m, int n, int k ){
  //declare variables
  cublasHandle_t myHandle;
  cublasStatus_t status;
  double zero = 0;
  double one = 1;
  //variables for if matrix is normal, transpose, or hermitian t.
  cublasOperation_t transa = CUBLAS_OP_T;

  cublasOperation_t transb = CUBLAS_OP_N;

  //create library instance
  status = cublasCreate( &myHandle );
  assert( status == CUBLAS_STATUS_SUCCESS );

  status = cublasDgemm( myHandle, transa, transb, m, n, k, &one, matB,
                                            k, matA, k, &zero, outMat, m );

  /*if( status == CUBLAS_STATUS_SUCCESS ){
    printf(" \n matrix mult success! \n");
  }
  else if( status == )*/
  assert( status == CUBLAS_STATUS_SUCCESS );

  //destroy cublas instance
  cublasDestroy( myHandle );
}


void triangularMult(const double* samples, const double* factor, double* output, int d, int n) {
  cublasHandle_t handle;
  const auto createStatus = cublasCreate(&handle);
  if (createStatus != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "cublasCreate failed (%d)\n", int(createStatus));
    exit(EXIT_FAILURE);
  }

  const double alpha = 1.0;
  // POTRF stores U in the upper triangle. The samples are the columns of Z.
  const auto multiplyStatus = cublasDtrmm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER,
                                        CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, d, n,
                                        &alpha, factor, d, samples, d, output, d);
  const auto destroyStatus = cublasDestroy(handle);
  if (multiplyStatus != CUBLAS_STATUS_SUCCESS || destroyStatus != CUBLAS_STATUS_SUCCESS) {
    fprintf(stderr, "TRMM failed (multiply=%d, destroy=%d)\n", int(multiplyStatus), int(destroyStatus));
    exit(EXIT_FAILURE);
  }
}

//function for testing calling stat library from kernel
__global__ void testFunc( double* inMat, int cols ){
  //int bidx, tid;
  //double temp;
  //printf(" \n cols %d", cols );
  //temp = stats::qnorm( inMat[ blockIdx.x * blockDim.x + threadIdx.x ] );
  //grid stride
  int a = 1;
  for( int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i+= blockDim.x*gridDim.x ){
    inMat[i] = stats::qpois(inMat[i], 1);
    printf("Index: %d | %f ", i, stats::qpois(inMat[i], 11.5) );
  }
  
}


namespace {

__device__ double nonzero(double x) {
  return fabs(x) < 1e-300 ? copysign(1e-300, x) : x;
}

// Modified Lentz evaluation of the incomplete-beta continued fraction.
__device__ double betaFraction(double a, double b, double x) {
  double c = 1.0;
  double d = 1.0 / nonzero(1.0 - (a + b) * x / (a + 1.0));
  double value = d;
  for (int m = 1; m <= 256; ++m) {
    const double twice = 2.0 * m;
    double term = m * (b - m) * x / ((a + twice - 1.0) * (a + twice));
    d = 1.0 / nonzero(1.0 + term * d);
    c = nonzero(1.0 + term / c);
    value *= c * d;
    term = -(a + m) * (a + b + m) * x / ((a + twice) * (a + twice + 1.0));
    d = 1.0 / nonzero(1.0 + term * d);
    c = nonzero(1.0 + term / c);
    const double change = c * d;
    value *= change;
    if (fabs(change - 1.0) <= 2e-14) return value;
  }
  return nan("");
}

__device__ double betaLowerQuantile(double p, double a, double b, double logBeta) {
  if (p == 0.0) return 0.0;
  if (b == 1.0) return exp(log(p) / a);
  if (a == 1.0) return -expm1(log1p(-p) / b);

  double lo = 0.0;
  double hi = 1.0;
  const double mean = a / (a + b);
  double x = fmin(exp((log(p) + log(a) + logBeta) / a), mean);
  if (x <= 0.0) x = mean;
  const double split = (a + 1.0) / (a + b + 2.0);

  // Keep Newton steps inside a bracket, and bisect when a step leaves it.
  for (int step = 0; step < 96; ++step) {
    const double logX = log(x);
    const double logComplement = log1p(-x);
    const double front = exp(a * logX + b * logComplement - logBeta);
    const double cdf = x < split
        ? front * betaFraction(a, b, x) / a
        : 1.0 - front * betaFraction(b, a, 1.0 - x) / b;
    if (!isfinite(cdf)) return nan("");

    const double residual = cdf - p;
    if (fabs(residual) <= 2e-13 * p) return x;
    if (residual < 0.0) lo = x;
    else hi = x;
    const double middle = lo + (hi - lo) * 0.5;
    if (hi - lo <= 2e-15) return middle;
    const double slope = exp((a - 1.0) * logX + (b - 1.0) * logComplement - logBeta);
    const double candidate = x - residual / slope;
    x = candidate > lo && candidate < hi ? candidate : middle;
  }
  return nan("");
}

__global__ void betaInverse(double* samples, const double3* shapes, int d, size_t count,
                            int* failed) {
  const size_t stride = size_t(blockDim.x) * gridDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
    const auto shape = shapes[i % d];
    const double z = samples[i];
    // Evaluate the smaller tail directly and reflect the Beta quantile on the right.
    const double p = normcdf(-fabs(z));
    const double value = z > 0.0 ? 1.0 - betaLowerQuantile(p, shape.y, shape.x, shape.z)
                                 : betaLowerQuantile(p, shape.x, shape.y, shape.z);
    if (!isfinite(value) || value < 0.0 || value > 1.0) atomicExch(failed, 1);
    samples[i] = value;
  }
}

} // namespace

cudaError_t launchBetaInverse(double* samples, const double3* shapes, int d, size_t count, int* failed) {
  constexpr int threads = 256;
  const size_t blocks = (count + threads - 1) / threads;
  betaInverse<<<blocks < 4096 ? blocks : 4096, threads>>>(samples, shapes, d, count, failed);
  return cudaGetLastError();
}

//function for inverse transform
__global__ void invTransform( double* simData, int* distArrPtr, 
                                              float** paramArr, int d, int n ){
  //printf(" d ; %d \n", d);
  //printf(" n ; %d \n", n);
 
  //Stride over blocks
  for(int i = blockIdx.x; i < n; i+=gridDim.x ){
    //stride over threads
    for(int j = threadIdx.x; j < d; j+=blockDim.x ){
      //first calculate cdf
      simData[ i*d + j ] = normcdf( simData[ i*d + j ] );
      //printf(" \n j value: %d i value: %d Uniq Val: %d value: %f", j, i, (i*d + j), simData[(i*d + j)] );
      //printf(" marginal key: %d", distArrPtr[j] );

      //Then transform to specified marginals
      simData[ i*d + j ] = invTransformHelper( simData[ i*d + j ], 
                                          distArrPtr[ j ], paramArr[ j ] );

    printf( "matrix elem: %d data: %f \n", (i*d +j), simData[ i*d + j ] );
    

    }
    //printf( "\n Value of i: %d", i );
    
  }
}


//helper function that calls stats package functions and returns calc'd value
__device__ double invTransformHelper( double val, int key, float* paramsArr ){
  double returnVal;
  //int nTrials = 7;
  switch( key ){
    case 0:
      //printf(" \n value: %f \n", val );
      //printf(" \n beta param val1: %f", paramsArr[0] );
      //printf(" \n beta param val2: %f", paramsArr[1] );
      returnVal = stats::qbeta( val, paramsArr[0], paramsArr[1] );
      //printf("\n hey 0 worked: %f", returnVal);
      break; 

    case 1:
      //nTrials = paramsArr[0];
      //returnVal = stats::qbinom( val, nTrials, paramsArr[1] );
      break;

    case 2:
      //printf(" \n cauchy param val: %f", paramsArr[0] );
      //printf(" \n cauchy param val: %f", paramsArr[1] );
      returnVal = stats::qcauchy( val, paramsArr[0], paramsArr[1] );
      //printf("hey 2 worked \n");
      break;  
    
    case 3:
      //printf(" \n value: %f \n", val );
      //printf(" \n chi-squared param val: %f", paramsArr[0] );
      //returnVal = stats::qchisq( val, paramsArr[0] );
      //printf("hey 3 worked \n");
      break;

    case 4:
      //printf(" \n exponential param val: %f", paramsArr[0] );
      returnVal = stats::qexp( val, paramsArr[0] );
      //printf("hey 4 worked: %f \n", returnVal);
      break;
      
    case 5:
      //printf(" \n f param val1: %f", paramsArr[0] );
      //printf(" \n f param val2: %f", paramsArr[1] );
      returnVal = stats::qf( val, paramsArr[0], paramsArr[1] );
      //printf("hey 5 worked %f \n", returnVal);
      break;
      
    case 6:
      //printf(" \n gamma param val1: %f", paramsArr[0] );
      //printf(" \n gamma param val2: %f", paramsArr[1] );
      //returnVal = stats::qgamma(0.5 , paramsArr[0], paramsArr[1] );
      //printf("hey 6 worked \n");
      break;
      
    case 7:
      //printf(" \n normal param val1: %f", paramsArr[0] );
      //printf(" \n normal param val2: %f", paramsArr[1] );      
      returnVal = stats::qnorm( val, paramsArr[0], paramsArr[1] );
      //printf("hey 7 worked \n");
      break;
      
    case 8:
      //printf(" \n log normal param val1: %f", paramsArr[0] );
      //printf(" \n log normal param val2: %f", paramsArr[1] );
      returnVal = stats::qlnorm( val, paramsArr[0], paramsArr[1] );
      //printf("hey 8 worked \n");
      break;
      
    case 9:
      //printf(" \n logistic param val1: %f", paramsArr[0] );
      //printf(" \n logistic param val2: %f", paramsArr[1] );
      returnVal = stats::qlogis( val, paramsArr[0], paramsArr[1] );
      //printf("hey 9 worked \n");
      break;
      
    case 10:
      //printf(" \n poisson param val1: %f", paramsArr[0] );
      //printf("\n Before: %f, param: %f", val, paramsArr[0] );
      returnVal = stats::qpois( val, paramsArr[0] );
      //printf("\n return val: %f", returnVal);
      break;
      
    case 11:
      //printf(" \n t param val1: %f", paramsArr[0] );
      returnVal = stats::qt( val, paramsArr[0] );
      //printf("hey 11 worked \n");
      break;
      
    case 12:
      //printf(" \n uniform param val1: %f", paramsArr[0] );
      //printf(" \n uniform param val2: %f", paramsArr[1] );
      returnVal = stats::qunif( val, paramsArr[0], paramsArr[1] );
      //printf("hey 12 worked \n");
      break; 

    case 13:
      //printf(" \n weibull param val1: %f", paramsArr[0] );
      //printf(" \n weibull param val2: %f", paramsArr[1] );
      returnVal = stats::qweibull( val, paramsArr[0], paramsArr[1] );
      //printf("hey 13 worked \n");
      break;                      
  }

  return returnVal;
}
