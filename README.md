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

One RTX 3080 run per method with CUDA 13.4 and the same synthetic correlation matrix gave these timings.

| Phase | GEMM | TRMM |
| --- | ---: | ---: |
| Clear unused triangle | 0.79 s | skipped |
| Multiply | 12.48 s | 3.27 s |
| Cleanup plus multiply | 13.27 s | 3.27 s |

All 41,002,000 full-precision outputs passed the comparison with absolute and relative tolerances of 1e-10. The maximum absolute difference was 8.88e-16.
