#!/usr/bin/env bash
# conda_dump_install.sh
# Usage: ./conda_dump_install.sh <source_env> <target_env>
set -euo pipefail

SOURCE_ENV="${1:?Usage: $0 <source_env> <target_env>}"
TARGET_ENV="${2:?Usage: $0 <source_env> <target_env>}"

DUMP_DIR="./env_dumps"
mkdir -p "$DUMP_DIR"

# ── 1. Detect hardware ───────────────────────────────────────────────────────
echo ""
echo "==> Detecting hardware..."

# Detect CUDA version from nvidia-smi
if command -v nvidia-smi &>/dev/null; then
  CUDA_VER=$(nvidia-smi | grep "CUDA Version" | awk '{print $NF}')
  CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
  CUDA_MINOR=$(echo "$CUDA_VER" | cut -d. -f2)
  echo "    CUDA detected: $CUDA_VER"

  # Map CUDA version to correct PyTorch pip index URL
  if [[ "$CUDA_MAJOR" -ge 12 && "$CUDA_MINOR" -ge 4 ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu124"
    TORCH_CUDA_TAG="cu124"
  elif [[ "$CUDA_MAJOR" -ge 12 && "$CUDA_MINOR" -ge 1 ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu121"
    TORCH_CUDA_TAG="cu121"
  elif [[ "$CUDA_MAJOR" -ge 11 && "$CUDA_MINOR" -ge 8 ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu118"
    TORCH_CUDA_TAG="cu118"
  else
    echo "    WARNING: CUDA $CUDA_VER may not have a matching PyTorch build — using cu118"
    TORCH_INDEX="https://download.pytorch.org/whl/cu118"
    TORCH_CUDA_TAG="cu118"
  fi
else
  echo "    No GPU detected — using CPU-only PyTorch"
  TORCH_INDEX="https://download.pytorch.org/whl/cpu"
  TORCH_CUDA_TAG="cpu"
fi

echo "    PyTorch index : $TORCH_INDEX"

# ── 2. Dump everything first ─────────────────────────────────────────────────
echo ""
echo "==> Dumping package lists from: $SOURCE_ENV"

# Python version
PYTHON_VER=$(conda run -n "$SOURCE_ENV" python -c \
  "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "    Python: $PYTHON_VER"

# Torch versions from source env
TORCH_VER=$(conda run -n "$SOURCE_ENV" conda list \
  | awk '$1=="torch" {print $2}' | head -1)
TORCHVISION_VER=$(conda run -n "$SOURCE_ENV" conda list \
  | awk '$1=="torchvision" {print $2}' | head -1)
TORCHAUDIO_VER=$(conda run -n "$SOURCE_ENV" conda list \
  | awk '$1=="torchaudio" {print $2}' | head -1)

echo "    Source torch versions: torch==$TORCH_VER torchvision==$TORCHVISION_VER torchaudio==$TORCHAUDIO_VER"

# Exact-match system packages pip can never install
EXACT_SYSTEM_PKGS='^(ca-certificates|ld_impl_linux-64|ld_impl_linux-32|libexpat|libzlib|libstdcxx-ng|libgcc-ng|libgomp|pthread-stubs|_openmp_mutex|_libgcc_mutex|wheel|setuptools|pip|packaging|tzdata|vcruntime140|vs2015_runtime)$'

# Prefix-match system packages pip can never install
SYSTEM_PKG_PATTERN='^(xorg-|libx|libgl|libglib|libuuid|libxcb|libxkb|libgomp|libgcc|libstdcxx|libffi|libpng|libtiff|libjpeg|libwebp|libssh|libcurl|libblas|liblapack|libopenblas|freetype|fontconfig|glib|gst-|gstreamer|gtk|qt-|qtbase|openssl|krb5|expat|zlib|bzip2|xz|zstd|lz4|snappy|icu|pcre|readline|ncurses|gettext|gmp|mpfr|mpc|sqlite|tk|curl|nss|nspr|libedit|libarchive|libev|libnsl|libtool|libsolv|libmamba|reproc|fmt|spdlog|tbb|dbus|at-spi|cairo|pango|harfbuzz|pixman|graphite|lame|mpg123|jack|pulseaudio|alsa|mesa|llvm|clang|gcc|gxx|binutils|make|cmake|pkg-config|patch|patchelf|m4|autoconf|automake|perl|ruby|lua|tcl|brotli|c-ares|libnghttp|libssh2|libdeflate|libuv|libvorbis|libogg|libflac|libopus|libsndfile|glog|gflags|double-conversion|flatbuffers|abseil|grpc|protobuf|re2|utf8proc|boost|eigen|hdf5|netcdf|proj|gdal|geos)'

# ML stack — install together for compatible version resolution
ML_STACK_PKGS=(
  "transformers"
  "sentence-transformers"
  "huggingface-hub>=1.3.0,<2.0.0"
  "datasets"
  "fsspec<=2026.7.0"
  "tokenizers"
  "accelerate"
)

# Conda packages — name only, exclude system/torch/ML stack
conda run -n "$SOURCE_ENV" conda list --no-pip \
  | awk 'NR>3 && $1 !~ /^(_|python$)/ { print $1 }' \
  | grep -vE '^(torch|torchvision|torchaudio|cuda-|nvidia-)' \
  | grep -vE "$SYSTEM_PKG_PATTERN" \
  | grep -vE "$EXACT_SYSTEM_PKGS" \
  | grep -vE '^(transformers|sentence-transformers|huggingface-hub|datasets|fsspec|tokenizers|accelerate)$' \
  > "$DUMP_DIR/conda_pkgs.txt"

# System-level packages for conda-forge
conda run -n "$SOURCE_ENV" conda list --no-pip \
  | awk 'NR>3 && $1 !~ /^(_|python$)/ { print $1 }' \
  | grep -vE '^(torch|torchvision|torchaudio|cuda-|nvidia-)' \
  | grep -E "$SYSTEM_PKG_PATTERN|$EXACT_SYSTEM_PKGS" \
  > "$DUMP_DIR/system_pkgs.txt" || true

# Pip packages — name only
conda run -n "$SOURCE_ENV" conda list \
  | awk '$4 == "pypi" { print $1 }' \
  | grep -vE '^(cuda-|nvidia-|torch|torchvision|torchaudio)' \
  | grep -vE "$SYSTEM_PKG_PATTERN" \
  | grep -vE "$EXACT_SYSTEM_PKGS" \
  | grep -vE '^(transformers|sentence-transformers|huggingface-hub|datasets|fsspec|tokenizers|accelerate)$' \
  > "$DUMP_DIR/safe_pip_pkgs.txt" || true

# Merge conda + pip into final install list
cat "$DUMP_DIR/conda_pkgs.txt" "$DUMP_DIR/safe_pip_pkgs.txt" \
  | sort -u \
  > "$DUMP_DIR/all_pip_install.txt"

echo ""
echo "==> Dump complete:"
echo "    PyTorch (pip, $TORCH_CUDA_TAG build) : torch==$TORCH_VER"
echo "    ML stack (pip, managed)              : ${ML_STACK_PKGS[*]}"
echo "    System pkgs (conda-forge)            : $(wc -l < "$DUMP_DIR/system_pkgs.txt" | tr -d ' ')"
echo "    Remaining pip pkgs                   : $(wc -l < "$DUMP_DIR/all_pip_install.txt" | tr -d ' ')"
echo ""

# ── 3. Clear cache ───────────────────────────────────────────────────────────
echo "==> Clearing conda/pip cache to force fresh downloads..."
conda clean --all --yes
pip cache purge 2>/dev/null || true
echo ""

# ── 4. Create target env ─────────────────────────────────────────────────────
echo "=========================================="
echo "==> Setting up: $TARGET_ENV"
echo "=========================================="

if conda info --envs | awk '{print $1}' | grep -qx "$TARGET_ENV"; then
  echo "    Environment already exists — skipping creation."
else
  echo "    Creating environment with Python $PYTHON_VER..."
  conda create -n "$TARGET_ENV" --yes --copy python="$PYTHON_VER"
fi

# ── 5. Install ───────────────────────────────────────────────────────────────

# [1/4] PyTorch via pip with correct hardware index URL
# This avoids the iJIT_NotifyEvent / wrong binary error
echo "    [1/4] Installing PyTorch (hardware-matched via pip)..."
conda run -n "$TARGET_ENV" pip install \
  --index-url "$TORCH_INDEX" \
  --extra-index-url https://pypi.org/simple \
  "torch==${TORCH_VER}" \
  "torchvision==${TORCHVISION_VER}" \
  "torchaudio==${TORCHAUDIO_VER}" \
  || {
    echo "    WARNING: Pinned torch versions not found — trying latest for $TORCH_CUDA_TAG..."
    conda run -n "$TARGET_ENV" pip install \
      --index-url "$TORCH_INDEX" \
      --extra-index-url https://pypi.org/simple \
      torch torchvision torchaudio \
      || echo "    WARNING: PyTorch install failed."
  }

# [2/4] System-level packages via conda-forge
if [[ -s "$DUMP_DIR/system_pkgs.txt" ]]; then
  echo "    [2/4] Installing system packages via conda-forge..."
  conda install -n "$TARGET_ENV" --yes --copy \
    -c conda-forge \
    $(tr '\n' ' ' < "$DUMP_DIR/system_pkgs.txt") \
    || {
      echo "    WARNING: Bulk system install failed — retrying one by one..."
      while IFS= read -r pkg; do
        [[ -z "$pkg" ]] && continue
        conda install -n "$TARGET_ENV" --yes --copy \
          -c conda-forge "$pkg" \
          || echo "    SKIPPED (system): $pkg"
      done < "$DUMP_DIR/system_pkgs.txt"
    }
else
  echo "    [2/4] No system packages to install."
fi

# [3/4] ML stack — one pip call so versions are resolved together
echo "    [3/4] Installing ML stack (compatible version resolution)..."
conda run -n "$TARGET_ENV" pip install \
  "${ML_STACK_PKGS[@]}" \
  || echo "    WARNING: ML stack install had issues."

# [4/4] Remaining packages — validate against PyPI first
echo "    [4/4] Installing remaining packages via pip..."

VALID_PKGS=""
INVALID_PKGS=""

while IFS= read -r pkg; do
  [[ -z "$pkg" ]] && continue
  if conda run -n "$TARGET_ENV" \
       pip index versions "$pkg" &>/dev/null 2>&1; then
    VALID_PKGS="$VALID_PKGS $pkg"
  else
    INVALID_PKGS="$INVALID_PKGS $pkg"
    echo "    NOT ON PYPI — skipping: $pkg"
  fi
done < "$DUMP_DIR/all_pip_install.txt"

if [[ -n "$VALID_PKGS" ]]; then
  conda run -n "$TARGET_ENV" pip install $VALID_PKGS \
    || {
      echo "    WARNING: Bulk pip install failed — retrying one by one..."
      for pkg in $VALID_PKGS; do
        conda run -n "$TARGET_ENV" pip install "$pkg" \
          || echo "    SKIPPED: $pkg"
      done
    }
fi

if [[ -n "$INVALID_PKGS" ]]; then
  echo ""
  echo "    Skipped (not on PyPI): $INVALID_PKGS"
fi

echo ""
echo "==> Done: $TARGET_ENV is ready."
echo "==> Run your script with:"
echo "    ./run_and_cleanup.sh <script.py> $TARGET_ENV"