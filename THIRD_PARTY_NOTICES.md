# Third-party notices

The MIT license in `LICENSE` applies to the project-authored Cuda Prime Prover
source code. It does not replace the licenses of the dependencies or compiler
runtime components described below.

The parser, CUDA arithmetic kernels, arithmetic orchestration, and proof
scheduler were implemented for this project. PFGW/PRST documentation and source
were consulted to understand behavior and mathematical algorithms; their
implementations are not bundled or copied into this source tree.

## Boost

The project uses Boost.Multiprecision and related Boost headers under the Boost
Software License 1.0. The release build uses Boost 1.83.

The complete license is in `LICENSES/BSL-1.0.txt`.
Upstream: <https://www.boost.org/>.

## NVIDIA CCCL: CUB, Thrust, and libcu++

The CUDA 13.3 build uses CCCL 3.3.3. CUB supplies the device-wide scan primitive;
the included headers also use CCCL's supporting facilities.

* CUB: BSD 3-Clause license.
* Thrust: Apache License 2.0, with the exceptions identified upstream.
* libcu++: Apache License 2.0 with LLVM Exceptions, with the additional notices
  identified upstream.

The complete upstream combined license is preserved verbatim in
`LICENSES/NVIDIA-CCCL-3.3.3.txt`. Additional CUB header copyright notices are
preserved in `LICENSES/CUB-COPYRIGHT-NOTICES.txt`. No modified CCCL headers are
vendored in this repository.

Upstream: <https://github.com/NVIDIA/cccl/tree/v3.3.3>.

## NVIDIA CUDA Runtime

The default release build statically links the CUDA Runtime. These NVIDIA
components retain their own terms and are not relicensed under MIT.

The applicable CUDA 13.3 license agreement is included in
`LICENSES/NVIDIA-CUDA-13.3-EULA.txt`. Its distribution provisions and Attachment A
cover the redistributable CUDA runtime libraries incorporated into applications.
The CUDA toolkit, compiler, and NVIDIA driver are not distributed as standalone
components in this project.

Official terms: <https://docs.nvidia.com/cuda/eula/index.html>.

## Host compiler runtime components

Windows executables are built using Microsoft Visual C++. Microsoft compiler
runtime components retain their applicable Microsoft terms; the project MIT
license does not relicense those components. The release does not bundle a
standalone Visual Studio installation or development tools.

Microsoft terms and redistribution information:
<https://visualstudio.microsoft.com/license-terms/> and
<https://learn.microsoft.com/en-us/visualstudio/releases/2026/redistribution>.

Linux builds use the system C/C++ runtime libraries. These libraries are not
bundled in the release archives and retain their own licenses.

## Optional validation tools

Python gmpy2/GMP, SymPy, and external PFGW executables are used only for optional
validation or comparison. They are not linked into Cuda Prime Prover, and their
packages or executables are not bundled with this release.
