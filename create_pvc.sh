#!/usr/bin/env bash
# ============================================================
# create_pvc.sh — Create one PVC per student
#
# Usage:
#   ./create_pvc.sh alice bob carol dave
#   # or from a file:
#   ./create_pvc.sh $(cat students.txt)
# ============================================================

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: ./create_pvc.sh <student1> <student2> ..."
    exit 1
fi

for student in "$@"; do
    PVC="pvc-${student}"
    echo "Creating PVC: $PVC ..."
    kubectl apply -f - <<YAML
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: ${PVC}
spec:
  accessModes:
    - ReadWriteMany
  storageClassName: rook-cephfs
  resources:
    requests:
      storage: 50Gi
YAML
done

echo ""
echo "Done. PVCs created:"
kubectl get pvc | grep pvc-
