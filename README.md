# gpusim
A graphical processing unit accelerated NOrmal To Anything algorithm for high dimensional multivariate simulation

Project for CS791: GPU programming. <br />
This project implements NORTA transformations for generating random variables with given correlation matrix. <br />
Presented at ITNG 2019. Won best student paper award. </br>

Link to publication: https://link.springer.com/chapter/10.1007/978-3-030-14070-0_46

# How to use program:
makefile is in build folder. <br />
Executable is called gpusim <br />
Command line arguments are: <br />
                  \<correlation matrix file path> \<distributions file path> d n seed \<output file name> runtype inverseflag

d is the number of random variables in random vector (also dimension of corr matrix ) <br />
n is the number of simulation replicates <br />
seed is the seed used for random number generator<br />
output file name is the file name of the simulation matrix file that will be generated at the end of program <br />

runtype is an integer. 0 for sequential run, 1 for parallel GPU. <br />
inverseflag is an integer. 0 to not run inverse transform, 1 to run inverse transform. <br />

<br /> There is a space between each argument.

call goes like this: <br />
       gpusim ../test_corr_matrix_d=20501.txt ../betar20501.csv 20501 2000 154224 simOutputFile 0 0


## Binary correlation input

The correlation matrix argument to `gpusim` accepts the existing whitespace-separated text format or the binary format below. The CLI detects binary files by their header. The remaining arguments are the same for either format.

Build and run the converter from the repository root with a C++11 compiler:

```sh
c++ -std=c++11 -O2 src/corr_to_binary.cpp -o corr_to_binary
./corr_to_binary 20 test_corr_matrix_d=20.txt corr20.bin
```

On Windows, the converter can also be built in a Visual Studio Developer Command Prompt with `cl /EHsc /O2 src\corr_to_binary.cpp`.

Use a new output filename. The converter expects exactly `d*d` numbers in row order and preserves that order in the binary file. The binary format is the eight ASCII bytes `NORTAC01`, a little-endian unsigned 32-bit dimension, and `d*d` little-endian IEEE 754 binary64 values. The loader checks that the stored dimension matches the CLI argument and that the payload has the expected byte count.

To compare formats, use the same matrix, seed, and CLI options, then compare the `Correlation input (wall)` times in the GPU run profiles.

## Compare GPU multiplication methods

GPU runs use `cublasDgemm` by default. Append `--trmm` after `inverseflag` to try `cublasDtrmm`. Both apply the transpose of the upper Cholesky factor to the generated samples. Compare the multiplication timings and include the triangle cleanup time when assessing GEMM.

From the build directory, run both methods with the same inputs and seed.

```sh
./gpusim corr20501.bin betar20501.csv 20501 2000 154224 gemm.txt 1 0
./gpusim corr20501.bin betar20501.csv 20501 2000 154224 trmm.txt 1 0 --trmm
```

Place the input files in the build directory or supply their paths. The final numeric argument disables the inverse transform so the comparison measures generation of correlated normal samples. TRMM reads the upper Cholesky factor directly. The GEMM path clears the unused triangle before multiplying.

## GPU Beta inverse transform

With a GPU run and `inverseflag=1`, append `--gpu-inverse` after the positional arguments to apply the Beta inverse transform on the GPU. Every variable must have a `beta alpha beta` entry with positive, finite shape parameters. You can combine this option with `--trmm`. Omitting `--gpu-inverse` uses the CPU inverse transform when enabled.

```sh
./gpusim corr20501.bin betar20501.csv 20501 2000 154224 samples.txt 1 1 --trmm --gpu-inverse
```

The kernel maps each correlated normal through CUDA's double-precision normal CDF and a Beta quantile evaluated with a bracketed numerical solve. It updates the sample buffer in place. The profile reports the GPU inverse phase with CUDA events.
## Benchmarks and validation

These are single-run measurements on an NVIDIA GeForce RTX 3080 with CUDA 13.4. Each row compares two runs of the same workload. The large tests used 20,501 variables, 2,000 samples, seed 154224, and the synthetic correlation matrix described below. CUDA phases use CUDA events and input, output, and CPU inverse timings use wall-clock time. Speedups use the unrounded timings.

| Change and timing scope | Workload | Before | After | Speedup |
| --- | --- | ---: | ---: | ---: |
| Text to binary, correlation input | Large, GEMM, inverse off | 234.648 s | 2.13775 s | 109.76× |
| Text to binary, total through output | Large, GEMM, inverse off | 314.304 s | 81.964 s | 3.83× |
| GEMM to TRMM, multiply phase | Large, binary input, inverse off | 12.483 s | 3.268 s | 3.82× |
| GEMM to TRMM, triangle cleanup plus multiply | Large, binary input, inverse off | 13.2713 s | 3.268 s | 4.06× |
| CPU to GPU Beta inverse, inverse phase | 20 variables, 256 samples, TRMM | 531.089 ms | 9.23648 ms | 57.50× |
| CPU to GPU Beta inverse, total through output | 20 variables, 256 samples, TRMM | 673.987 ms | 119.197 ms | 5.65× |

The earlier managed-factor run with binary input, TRMM, and GPU Beta inverse spent 12.927 s in Cholesky, 0.070 s generating normals, 3.154 s in TRMM, and 1.654 s in the inverse transform. It took 70.977 s through file output, including 50.569 s writing text. The paired CPU-versus-GPU inverse comparison used the small workload. The full-size inverse run used the GPU only.

### Device-resident factor with TRMM

The CLI loads the correlation file into CUDA managed memory. With `--trmm`, it then allocates a device buffer, copies the matrix to that buffer, and releases the managed input. The same FP64 cuSOLVER `cusolverDnDpotrf` call factors the matrix in place. cuBLAS `cublasDtrmm` reads the factor from that same device buffer. If the device allocation runs out of memory, the CLI uses the managed buffer. The profile reports the allocation and upload time separately from Cholesky.

The paired runs used the large workload, binary input, seed 154224, `--trmm`, and `--gpu-inverse`. Each column is a single run on the RTX 3080.

| Phase | Managed factor | Device factor |
| --- | ---: | ---: |
| Factor allocation and upload | Included in managed-memory behavior | 0.463 s |
| Cholesky | 13.456 s | 7.324 s |
| Cholesky including explicit upload | 13.456 s | 7.786 s |
| TRMM | 3.332 s | 2.009 s |
| Wall time before text output | 21.322 s | 14.160 s |
| Wall time through text output | 71.529 s | 63.838 s |

The explicit copy plus factorization reduced the measured Cholesky time by 42%. CuPy also calls FP64 cuSOLVER `potrf` and starts Cholesky with the input already on the device. In a separate four-way test, putting only the solver workspace in device memory left Cholesky at 13.12 s. Putting the matrix in device memory brought it to 7.33 s with either workspace allocation.

### CuPy comparison

CuPy 14.2.0 used FP64 CUDA arrays, `cupy.linalg.cholesky`, standard-normal draws, dense matrix multiplication, `cupyx.scipy.special.ndtr`, and `betaincinv`. For lower Cholesky factor `L` and an `n × d` normal sample array `Z`, the CuPy transform was `betaincinv(alpha, beta, ndtr(Z @ L.T))`. The large run used the matrix and Beta parameters below. The low-dimensional run used the leading 32-by-32 block and first 32 shape pairs from the large workload.

| Workload | Metric | CuPy | gpusim with managed factor |
| --- | --- | ---: | ---: |
| 32 variables, 1,000,000 samples | Cholesky | 0.0002 s | 0.019 s |
| 32 variables, 1,000,000 samples | Normal CDF and Beta inverse | 13.574 s | 1.353 s |
| 32 variables, 1,000,000 samples | Summed compute phases | 13.59 s | 1.43 s |
| 20,501 variables, 2,000 samples | Cholesky | 7.489 s | 13.009 s |
| 20,501 variables, 2,000 samples | Normal CDF and Beta inverse | 13.556 s | 1.703 s |
| 20,501 variables, 2,000 samples | Summed compute phases | 24.89 s | 18.00 s |

These CuPy figures are medians of three low-dimensional runs and two high-dimensional runs after a small warm-up. The gpusim column is one earlier managed-factor run per workload. Summed phases exclude input setup, file output, and separately reported allocation. The newer device-factor Cholesky took 7.324 s before upload on the large workload.

### Verify the device-factor change

Build the managed-factor baseline from commit `d90b37d` and the device-factor version from this checkout. Run each executable with the same input and seed. With the two executables named `gpusim-managed` and `gpusim-device`, use:

```sh
./gpusim-managed corr20501.bin betar20501.csv 20501 2000 154224 managed.txt 1 1 --trmm --gpu-inverse
./gpusim-device corr20501.bin betar20501.csv 20501 2000 154224 device.txt 1 1 --trmm --gpu-inverse
sha256sum managed.txt device.txt
```

On PowerShell, use `Get-FileHash managed.txt, device.txt -Algorithm SHA256` for the hash check. The measured files were byte-identical and both had SHA-256 `1ecdb7384702b7002d251e8c7bff79ef9d0793818db2217c305cc3cde2593461`. The comparison counted 2,000 rows of 20,501 values and verified that all 41,002,000 saved values were finite and in `[0, 1]`. The two gpusim builds match at the CLI's text precision.

### Reproduce the runs

For the input format, multiply, and inverse comparisons below, use the same executable for both runs. Place the distribution files and the small correlation input in the working directory, or adjust the paths in the commands. To regenerate the large benchmark input, run this Python snippet. It writes the same symmetric, strictly diagonally dominant matrix, with a unit diagonal, 0.25 on the two adjacent diagonals, and zeros elsewhere. The text file is about 1.68 GB and its dense binary conversion is about 3.36 GB.

```python
d = 20501
zero, diagonal, adjacent = b"0   ", b"1   ", b".25 "
row = bytearray(zero * d + b"\n")
with open("corr20501.txt", "wb") as out:
    for i in range(d):
        entries = [(i, diagonal)]
        if i:
            entries.append((i - 1, adjacent))
        if i + 1 < d:
            entries.append((i + 1, adjacent))
        for j, token in entries:
            row[4*j:4*j+4] = token
        out.write(row)
        for j, _ in entries:
            row[4*j:4*j+4] = zero
```

```sh
./corr_to_binary 20501 corr20501.txt corr20501.bin
./gpusim corr20501.txt betar20501.csv 20501 2000 154224 samples-text.txt 1 0
./gpusim corr20501.bin betar20501.csv 20501 2000 154224 samples-bin.txt 1 0
./gpusim corr20501.bin betar20501.csv 20501 2000 154224 samples-trmm.txt 1 0 --trmm

./gpusim test_corr_matrix_d=20.txt betar20.csv 20 256 154224 beta-cpu.txt 1 1 --trmm
./gpusim test_corr_matrix_d=20.txt betar20.csv 20 256 154224 beta-gpu.txt 1 1 --trmm --gpu-inverse
./gpusim corr20501.bin betar20501.csv 20501 2000 154224 beta-gpu-full.txt 1 1 --trmm --gpu-inverse
```

The one-time text-to-binary conversion took 89.43 s in the measured run. Run the CLI commands sequentially and retain the printed profiles. Compare the correlation-input line for the input formats, the multiplication and triangle-cleanup lines for GEMM versus TRMM, and the inverse-transform line for the two Beta paths.

### Numerical checks and evidence

- **GEMM correctness.** For a 20-variable, 256-sample run, the saved GPU result agreed with a CPU Cholesky multiply to a maximum absolute error of 1.05e-5. The reference reused the same GPU normal samples, obtained from a same-seed identity-matrix run.
- **Text versus binary input.** Compare the two output files byte for byte, or compute both SHA-256 hashes. The measured run produced identical files. The shared SHA-256 was `7DECDDF61760A024C52D368729613560E400E1A112B6B49E752B719B8A3FAE5C`.
- **GEMM versus TRMM.** Capture the two output buffers as doubles before text formatting for the numerical comparison. The benchmark used a test build that wrote the raw double buffers. For each pair `a, b`, check `abs(a - b) <= 1e-10 + 1e-10 * max(abs(a), abs(b))`. All 41,002,000 pairs passed. The maximum absolute difference was 8.88e-16.
- **CPU versus GPU Beta inverse.** The 5,120 saved values in the small CLI run were identical. A separate full-precision kernel check compared all 25 shape pairs in `betar20501.csv` against Boost.Math's CPU Beta quantile at normal inputs of −9, −8, −7, −6, −5, −4, −2, −1, −0.1, 0, 0.1, 1, 2, 4, 5, 6, 7, 8, and 9. Use `ibeta_inv` for the lower tail and `ibetac_inv` for the upper tail with the smaller Gaussian tail probability. All 475 checks passed at an absolute tolerance of 1e-10. The maximum absolute error was 3.99e-14.
- **Full-size GPU Beta run.** Check that the output has 2,000 rows of 20,501 finite values in [0, 1]. All 41,002,000 values passed.
