#!/usr/bin/env bash
#SBATCH --job-name=build-relion
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=build-relion-%j.log
#
# Builds RELION 5 with CUDA where no site module gives one. Written for Munich
# (2026-12-21: no module system there, no relion_refine on PATH); nothing in it is
# Munich's own but the example placement below.
#
# Two steps, because a compute node may have no internet:
#
#   1. On the submit node:
#        bash scripts/build_relion.sh fetch PREFIX
#      makes PREFIX a conda environment with what RELION links against (Open MPI 5,
#      FFTW, libtiff, libpng, libjpeg, zlib), CMake below 4, since RELION 5.0.1
#      still uses CMake's FindCUDA, and gcc 12, then clones RELION's tag into
#      PREFIX/src. Run again on an environment that exists, it adds or changes what
#      differs.
#
#   2. As a job on a node with the CUDA toolkit, for example in Munich:
#        sbatch --partition=gpu_p --qos=gpu_normal --gres=gpu:a100_3g.20gb:1 \
#            scripts/build_relion.sh build PREFIX
#      compiles with that gcc 12 and the node's nvcc, installs into PREFIX, and
#      checks that the programs an export calls start, MPI included.
#
# Why gcc 12, and a define. Every .cu file of RELION stopped in CUDA 12.9's own
# headers (CCCL 2.8.2) with "use of built-in trait '__remove_reference(_Tp)' in
# function signature; use library traits instead" (cuda/std/__utility/forward.h:31,
# move.h:32): with Munich's system gcc 14.3.1 (job 45271686, Rocky Linux 10.2) and
# again with conda-forge's gcc 13.4.0 (job 45273612, 2026-12-21). CCCL keeps the
# built-in out of remove_reference_t for GCC, so it is not gcc's own parse that puts
# it there; most likely nvcc's front end, imitating a gcc that has the built-in (13
# and later), writes it into the code it hands to gcc. Not confirmed. Two things
# keep it out, both used: gcc 12 has no __remove_reference, and
# _LIBCUDACXX_USE_REMOVE_REFERENCE_T_FALLBACK, CCCL's own switch, makes
# remove_reference a plain template for any compiler. The sysroot is glibc 2.34,
# below the nodes' 2.39.
#
# Why Open MPI keeps off InfiniBand. conda-forge's Open MPI 5 prefers UCX, and UCX
# takes the nodes' InfiniBand, whose buffers must be locked in memory. A job here may
# lock 8 MB (ulimit -l 8192 on the submit node; Slurm hands its limits on to the job).
# Job 45274132 (2026-12-21) compiled and installed RELION with gcc 12 and the define,
# then its two MPI ranks wrote 3 million "ibv_reg_mr ... Cannot allocate memory"
# lines and neither printed its version. build therefore adds three lines to PREFIX's
# own Open MPI settings, read by every mpirun from PREFIX/bin and by no other MPI:
# point-to-point through ob1 over shared memory (TCP between nodes), and no UCX for
# one-sided calls. The ranks of one RELION job share a node here, where shared memory
# is the fast path anyway. With them job 45276398 passed every check below.
#
# After that an export needs only `export RELION5_HOME=PREFIX` in the shell it is
# submitted from: relion_commands.sh puts PREFIX/bin (RELION and mpirun) and
# PREFIX/lib on the paths.
#
# Environment:
#   RELION_TAG  default 5.0.1, the release max runs and the RELION 5 tutorial's era
#   CUDA_ARCH   default 80. RELION compiles -arch=sm_80, which carries compute_80
#               code too: an A100 runs it as is, an H100 after a JIT step at the
#               first start; a V100 or older card cannot run it at all
#   CUDA_HOME   default /usr/local/cuda-12, else /usr/local/cuda: needs bin/nvcc
#   CONDA       default conda; mamba takes the same arguments

set -euo pipefail

RELION_TAG=${RELION_TAG:-5.0.1}
CUDA_ARCH=${CUDA_ARCH:-80}

die() {
    echo "build_relion: $*" >&2
    exit 2
}

usage() {
    echo "usage: $0 fetch PREFIX   (submit node, needs internet)" >&2
    echo "       $0 build PREFIX   (a job on a node with the CUDA toolkit)" >&2
    echo "       $0 check PREFIX   (again, the checks that end a build)" >&2
    exit 2
}

[ $# -eq 2 ] || usage
step=$1
PREFIX=$2
case "$PREFIX" in
    /*) ;;
    *) die "PREFIX must be an absolute path, got '$PREFIX'" ;;
esac
SRC="$PREFIX/src/relion-$RELION_TAG"
BUILD="$PREFIX/build/relion-$RELION_TAG"

# What the exports and a tutorial-style chain call; the build is refused without them.
PROGRAMS="relion_refine relion_refine_mpi relion_tomo_subtomo relion_tomo_subtomo_mpi
relion_tomo_reconstruct_particle relion_tomo_reconstruct_particle_mpi
relion_tomo_refine_ctf relion_tomo_refine_ctf_mpi relion_tomo_align relion_tomo_align_mpi
relion_postprocess relion_mask_create relion_image_handler mpirun"

fetch() {
    command -v git >/dev/null || die "git not found"
    local conda=${CONDA:-conda}
    command -v "$conda" >/dev/null || die "$conda not found: set CONDA"

    # conda-forge only: its fftw holds the single- and double-precision libraries
    # RELION wants, and its Open MPI is relocated at install, so it runs without
    # activation.
    local packages=("cmake>=3.20,<4" make "openmpi=5" fftw libtiff libpng libjpeg-turbo
                    zlib "gcc_linux-64=12" "gxx_linux-64=12" "sysroot_linux-64=2.34")
    # The environment first, while PREFIX does not exist yet: conda asks before it
    # writes into a directory that holds something and is not an environment.
    if [ -d "$PREFIX/conda-meta" ]; then
        echo "environment already here: $PREFIX; adding what is missing"
        "$conda" install -y -p "$PREFIX" --override-channels -c conda-forge "${packages[@]}"
    else
        "$conda" create -y -p "$PREFIX" --override-channels -c conda-forge "${packages[@]}"
    fi

    if [ -d "$SRC/.git" ]; then
        echo "source already here: $SRC"
    else
        mkdir -p "$PREFIX/src"
        git clone --depth 1 --branch "$RELION_TAG" https://github.com/3dem/relion.git "$SRC"
    fi
    echo
    echo "next, as a job on a node with the CUDA toolkit:"
    echo "  sbatch <placement> $0 build $PREFIX"
}

build() {
    [ -d "$SRC" ] || die "no source in $SRC: run '$0 fetch $PREFIX' on the submit node first"
    [ -x "$PREFIX/bin/cmake" ] || die "no CMake in $PREFIX: run '$0 fetch $PREFIX' first"

    local cuda=${CUDA_HOME:-}
    if [ -z "$cuda" ]; then
        for candidate in /usr/local/cuda-12 /usr/local/cuda; do
            if [ -x "$candidate/bin/nvcc" ]; then
                cuda=$candidate
                break
            fi
        done
    fi
    [ -n "$cuda" ] && [ -x "$cuda/bin/nvcc" ] \
        || die "no nvcc on $(hostname) under ${cuda:-/usr/local/cuda-12 or /usr/local/cuda}: set CUDA_HOME"

    local python
    python=$(command -v python3 || true)

    # The environment's gcc 12, not the system's (see the top of this file).
    local cc="$PREFIX/bin/x86_64-conda-linux-gnu-gcc" cxx="$PREFIX/bin/x86_64-conda-linux-gnu-g++"
    [ -x "$cc" ] && [ -x "$cxx" ] \
        || die "no conda gcc in $PREFIX: run '$0 fetch $PREFIX' again on the submit node"
    local version
    version=$("$cxx" -dumpversion)
    [ "${version%%.*}" = 12 ] \
        || die "$cxx is gcc $version, not 12: run '$0 fetch $PREFIX' again on the submit node"
    local define=-D_LIBCUDACXX_USE_REMOVE_REFERENCE_T_FALLBACK

    # A clean PATH: CMake also searches the prefix of every PATH entry, and an
    # activated environment there could lend RELION another libtiff or another MPI.
    export PATH="$PREFIX/bin:$cuda/bin:/usr/local/bin:/usr/bin:/bin"
    unset LD_LIBRARY_PATH LIBRARY_PATH CPATH CMAKE_PREFIX_PATH CONDA_PREFIX CC CXX
    # The MPI compiler wrappers then use the same compilers as everything else.
    export OMPI_CC="$cc" OMPI_CXX="$cxx"

    # A build folder made with another compiler, CUDA or flags is started again:
    # CMake keeps the compiler and the cache of its first configuration, even when
    # the binary at the same path has changed version. A failed build with the same
    # stamp goes on where it stopped.
    local stamp="gcc $version | $(nvcc --version | tail -1) | sm_$CUDA_ARCH | $define"
    if [ -d "$BUILD" ] && [ "$(cat "$BUILD/build_relion.stamp" 2>/dev/null)" != "$stamp" ]; then
        echo "$BUILD was made with other settings: starting it again"
        rm -rf "$BUILD"
    fi
    mkdir -p "$BUILD"
    echo "$stamp" > "$BUILD/build_relion.stamp"

    echo "host: $(hostname)"
    echo "gcc: $("$cxx" --version | head -1)"
    echo "nvcc: $(nvcc --version | tail -1)"
    echo "CUDA_ARCH: $CUDA_ARCH, RELION $RELION_TAG, prefix $PREFIX"
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
        nvidia-smi -L
    fi

    local options=(
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_INSTALL_PREFIX="$PREFIX"
        -DCMAKE_PREFIX_PATH="$PREFIX"
        -DCMAKE_C_COMPILER="$cc"
        -DCMAKE_CXX_COMPILER="$cxx"
        # The installed programs find the environment's libraries without
        # LD_LIBRARY_PATH too.
        -DCMAKE_INSTALL_RPATH="$PREFIX/lib"
        -DMPI_C_COMPILER="$PREFIX/bin/mpicc"
        -DMPI_CXX_COMPILER="$PREFIX/bin/mpicxx"
        -DCUDA=ON
        -DCUDA_ARCH="$CUDA_ARCH"
        -DCUDA_TOOLKIT_ROOT_DIR="$cuda"
        -DCUDA_HOST_COMPILER="$cxx"
        # nvcc passes -D to its front end and to gcc alike; RELION's own CMake sets
        # only CUDA_NVCC_FLAGS_<BUILD TYPE>, so this one stays. The C++ files get it
        # too, in case one of them includes CUDA's headers.
        -DCUDA_NVCC_FLAGS="$define"
        -DCMAKE_CXX_FLAGS="$define"
        -DGUI=OFF
        -DFETCH_WEIGHTS=OFF
        -DFORCE_OWN_FFTW=OFF
    )
    # Only the Python wrappers (Blush, ModelAngelo, napari picking) read it; without
    # it RELION looks for a conda environment named relion-5.0 and warns.
    if [ -n "$python" ]; then
        options+=(-DPYTHON_EXE_PATH="$python")
    fi
    cmake -S "$SRC" -B "$BUILD" "${options[@]}"
    cmake --build "$BUILD" -j "${SLURM_CPUS_PER_TASK:-8}"
    cmake --install "$BUILD"
    mpi_settings
    check
}

# Open MPI without UCX (see the top of this file). conda may replace the file when it
# installs openmpi again; build writes the lines again then.
MPI_MARK="# build_relion.sh: no UCX, so no InfiniBand and no locked memory"
mpi_settings() {
    local conf="$PREFIX/etc/openmpi-mca-params.conf"
    if grep -qxF "$MPI_MARK" "$conf" 2>/dev/null; then
        echo "Open MPI settings already in $conf"
        return
    fi
    printf '%s\n' "" "$MPI_MARK" "pml = ob1" "btl = self,sm,tcp" "osc = ^ucx" >> "$conf"
    echo "Open MPI settings added to $conf"
}

check() {
    # The paths relion_commands.sh sets from RELION5_HOME, and nothing else.
    export PATH="$PREFIX/bin:/usr/local/bin:/usr/bin:/bin"
    export LD_LIBRARY_PATH="$PREFIX/lib"
    local missing=()
    for program in $PROGRAMS; do
        command -v "$program" >/dev/null || missing+=("$program")
    done
    [ ${#missing[@]} -eq 0 ] || die "built, but not in $PREFIX/bin: ${missing[*]}"
    if ldd "$PREFIX/bin/relion_refine_mpi" | grep "not found"; then
        die "relion_refine_mpi lacks the libraries above"
    fi
    local version
    version=$(relion_refine --version 2>&1) || die "relion_refine does not start: $version"
    echo "$version"
    grep -q "CUDA" <<<"$version" || die "relion_refine was built without CUDA"
    echo "locked memory a process may hold (ulimit -l): $(ulimit -l)"
    if grep -qxF "$MPI_MARK" "$PREFIX/etc/openmpi-mca-params.conf" 2>/dev/null; then
        echo "Open MPI keeps off UCX ($PREFIX/etc/openmpi-mca-params.conf)"
    else
        echo "Open MPI may take UCX: $PREFIX/etc/openmpi-mca-params.conf lacks build's lines"
    fi
    # RELION leaves without MPI_Finalize after --version, so mpirun's own exit status
    # says nothing; what counts is that both ranks print the version. Only the first
    # lines are shown: a failing transport can repeat its error millions of times.
    local ranks
    ranks=$(timeout 120 mpirun -n 2 --map-by :OVERSUBSCRIBE relion_refine_mpi --version 2>&1 \
        || true)
    echo "mpirun, 2 ranks ($(wc -l <<<"$ranks" | tr -d ' ') lines; the first 20):"
    head -n 20 <<<"$ranks"
    [ "$(grep -c "RELION version" <<<"$ranks" || true)" -ge 2 ] \
        || die "mpirun did not start relion_refine_mpi on 2 ranks (UCX errors above: run build again, which writes the Open MPI settings)"
    echo
    echo "RELION $RELION_TAG works from $PREFIX. Before submitting an export:"
    echo "  export RELION5_HOME=$PREFIX"
}

case "$step" in
    fetch) fetch ;;
    build) build ;;
    check) check ;;
    *) usage ;;
esac
