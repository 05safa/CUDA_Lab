#!/usr/bin/env bash
# ============================================================
# copy.sh — Copy a local file into a student's /work
#
# Usage:
#   ./copy.sh <student> <file>
#   ./copy.sh <student> <file> [destination inside /work]
#
# Examples:
#   ./copy.sh alice hello_world.cu
#   ./copy.sh alice my_data.csv /work/data/my_data.csv
# ============================================================

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: ./copy.sh <student> <file> [/work/destination]"
    exit 1
fi

STUDENT="$1"
SRC="$2"
FILENAME="$(basename "$SRC")"
DEST="${3:-/work/${FILENAME}}"
PVC="pvc-${STUDENT}"
COPIER="copier-${STUDENT}"

echo "[$STUDENT] Copying $SRC -> $DEST (PVC: $PVC)"

kubectl apply -f - <<YAML >/dev/null
apiVersion: v1
kind: Pod
metadata:
  name: ${COPIER}
spec:
  restartPolicy: Never
  containers:
    - name: copier
      image: busybox:1.36
      imagePullPolicy: IfNotPresent      
      command: ["sleep", "3600"]
      volumeMounts:
        - name: work
          mountPath: /work
      resources:
        requests:
          cpu: "4"
          memory: "8Gi"
        limits:
          cpu: "4"
          memory: "8Gi"          

  volumes:
    - name: work
      persistentVolumeClaim:
        claimName: ${PVC}
YAML

kubectl wait --for=condition=Ready pod/${COPIER} --timeout=60s >/dev/null
kubectl exec ${COPIER} -- mkdir -p "$(dirname "$DEST")"
kubectl cp "$SRC" "${COPIER}:${DEST}"
kubectl delete pod ${COPIER} --ignore-not-found >/dev/null

echo "Done."
