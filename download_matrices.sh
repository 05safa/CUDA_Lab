#!/usr/bin/env bash
# download_matrices.sh
# Downloads sparse matrices for Session 2 SpMV tasks.
#
# The SuiteSparse herokuapp mirror is currently down.
# This script tries multiple sources in order:
#   1. ssgetpy  — pip-installable Python interface to SuiteSparse
#   2. Direct TAMU http mirror
#   3. Synthetic .mtx fallback (same row-length distribution)

set -euo pipefail
DEST=/work/matrices
mkdir -p "$DEST"
echo "=== Downloading sparse matrices for Session 2 ==="
echo "Destination: $DEST"
echo ""

# ── Method 1: ssgetpy ─────────────────────────────────────────
try_ssgetpy() {
    local name=$1 group=$2
    python3 -c "import ssgetpy" 2>/dev/null || pip install -q ssgetpy 2>/dev/null || return 1
    echo "  [ssgetpy] $group/$name ..."
    python3 - <<PYEOF 2>/dev/null
import ssgetpy, shutil, glob, os
results = ssgetpy.search(name="$name", group="$group", limit=1)
if not results: raise SystemExit("not found")
results[0].download(destpath="/tmp/ssget_dl", format="MM", extract=True)
mtx = glob.glob("/tmp/ssget_dl/**/*.mtx", recursive=True)
if not mtx: raise SystemExit("no mtx")
shutil.copy(mtx[0], "$DEST/$name.mtx")
print(f"  -> $DEST/$name.mtx")
PYEOF
}

# ── Method 2: direct TAMU HTTP ────────────────────────────────
try_wget() {
    local name=$1 group=$2
    local url="http://sparse.tamu.edu/MM/$group/$name.tar.gz"
    echo "  [wget] $url ..."
    wget -q --timeout=30 "$url" -O /tmp/${name}.tar.gz 2>/dev/null || return 1
    tar -xzf /tmp/${name}.tar.gz -C /tmp/ 2>/dev/null || return 1
    local mtx
    mtx=$(find /tmp/$name -name "*.mtx" 2>/dev/null | head -1) || return 1
    [ -z "$mtx" ] && return 1
    cp "$mtx" "$DEST/$name.mtx"
    rm -rf /tmp/$name /tmp/${name}.tar.gz
    echo "  -> $DEST/$name.mtx"
}

# ── Method 3: synthetic fallback ──────────────────────────────
generate_synthetic() {
    local name=$1
    echo "  [synthetic] Generating $name.mtx ..."
    python3 - "$name" "$DEST" << 'PYEOF'
import sys, random
name, dest = sys.argv[1], sys.argv[2]
random.seed(42)
if name == "cant_1":
    M, nnz_row = 62451, 27
    comment = "Synthetic cant_1: uniform ~27 nnz/row (FEM-like)"
else:
    M, nnz_row = 100000, 0   # irregular
    comment = "Synthetic rajat31: irregular rows (circuit-like)"

entries = []
if nnz_row > 0:
    for i in range(M):
        for c in random.sample(range(M), nnz_row):
            entries.append((i+1, c+1, random.uniform(0.1, 2.0)))
else:
    for i in range(M):
        k = max(1, int(200 / (1 + i * 200 / M)))
        for c in random.sample(range(M), min(k, M)):
            entries.append((i+1, c+1, random.uniform(0.1, 2.0)))

path = f"{dest}/{name}.mtx"
with open(path, "w") as f:
    f.write("%%MatrixMarket matrix coordinate real general\n")
    f.write(f"% {comment}\n")
    f.write(f"{M} {M} {len(entries)}\n")
    for r, c, v in entries:
        f.write(f"{r} {c} {v:.6f}\n")
print(f"  -> {path}  ({M}x{M}, {len(entries)} nnz)")
PYEOF
}

# ── Main ──────────────────────────────────────────────────────
download_one() {
    local name=$1 group=$2
    if [ -f "$DEST/$name.mtx" ]; then
        echo "  $name.mtx already exists, skipping."
        return
    fi
    echo "── $name ──"
    try_ssgetpy "$name" "$group" 2>/dev/null && return
    try_wget    "$name" "$group" 2>/dev/null && return
    echo "  Real matrix unavailable — using synthetic fallback."
    generate_synthetic "$name"
}

download_one "cant_1"  "Williams"
download_one "rajat31" "Rajat"

echo ""
echo "=== Done ==="
ls -lh "$DEST"/*.mtx 2>/dev/null
echo ""
echo "Run: make t1_t2_spmv && ./output/t1_t2_spmv"
