#!/usr/bin/env bash
# ============================================================
# run.sh — Compile and run a CUDA file for a specific student
#
# Usage:
#   ./run.sh <student> <file.cu> [extra nvcc flags]
#
# Examples:
#   ./run.sh alice hello_world.cu
#   ./run.sh alice my_kernel.cu -lcublas
# ============================================================

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: ./run.sh <student> <file.cu> [extra nvcc flags]"
    echo "Example: ./run.sh alice my_kernel.cu -lcublas"
    exit 1
fi

STUDENT="$1"
SRC="$2"
shift 2
EXTRA_FLAGS="${*:-}"

BASENAME="$(basename "$SRC" .cu)"
BINARY="./output/${BASENAME}"
PVC="pvc-${STUDENT}"
JOB_NAME="${STUDENT}-${BASENAME//_/-}"
JOB_NAME="${JOB_NAME,,}"           # lowercase
JOB_NAME="${JOB_NAME:0:52}"        # k8s name limit

echo "=== run.sh ==="
echo "  Student : $STUDENT  (PVC: $PVC)"
echo "  Source  : $SRC"
echo "  Binary  : $BINARY"
echo "  Job     : $JOB_NAME"
[[ -n "$EXTRA_FLAGS" ]] && echo "  Flags   : $EXTRA_FLAGS"
echo ""

# Delete any previous job with the same name
kubectl delete job "${JOB_NAME}" --ignore-not-found >/dev/null

kubectl apply -f - <<YAML
apiVersion: batch/v1
kind: Job
metadata:
  name: ${JOB_NAME}
spec:
  ttlSecondsAfterFinished: 300
  backoffLimit: 0
  template:
    spec:
      restartPolicy: Never
      tolerations:
        - key: "nvidia.com/gpu"
          operator: "Exists"
          effect: "NoSchedule"
      containers:
        - name: cuda
          image: nvidia/cuda:12.4.1-devel-ubuntu22.04
          command: ["/bin/bash", "-c"]
          args:
            - |
              set -e
              cd /work
              mkdir -p output
              echo "--- Compiling ${SRC} ---"
              nvcc -O3 -arch=sm_90 -lineinfo ${SRC} -o ${BINARY} ${EXTRA_FLAGS}
              echo "--- Running ${BINARY} ---"
              ${BINARY}
          resources:
            requests:
              nvidia.com/gpu: "1"
              cpu: "4"
              memory: "8Gi"
            limits:
              nvidia.com/gpu: "1"
              cpu: "4"
              memory: "8Gi"
          env:
            - name: PATH
              value: "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
            - name: LD_LIBRARY_PATH
              value: "/usr/local/cuda/lib64:/usr/local/lib"
          volumeMounts:
            - name: work
              mountPath: /work
      volumes:
        - name: work
          persistentVolumeClaim:
            claimName: ${PVC}
YAML

echo "Waiting for job to start ..."
kubectl wait --for=condition=Ready \
    pod -l "job-name=${JOB_NAME}" \
    --timeout=120s 2>/dev/null || true

kubectl logs -f "job/${JOB_NAME}" 2>/dev/null || true

echo ""
STATUS=$(kubectl get job "${JOB_NAME}" \
    -o jsonpath='{.status.conditions[0].type}' 2>/dev/null || echo "Unknown")
if [[ "$STATUS" == "Complete" ]]; then
    echo "=== Job completed successfully ==="
else
    echo "=== Job status: $STATUS ==="
    echo "Full logs: kubectl logs job/${JOB_NAME}"
fi
