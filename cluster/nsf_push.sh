#!/usr/bin/env bash
# Push a LeRobot dataset (data/lerobot_<version>) to NSF ACCESS storage on DeltaAI.
# Usage:  bash cluster/nsf_push.sh <v0|v1>
# EDIT NSF_USER / NSF_HOST below for your account. Re-running only sends what changed.
# (The "387MB" in the message below is copied from the original scripts; it is not
#  the actual size of every dataset.)
set -euo pipefail

VERSION="${1:?usage: bash cluster/nsf_push.sh <v0|v1>}"

NSF_USER="aabid"
NSF_HOST="dtai-login.delta.ncsa.illinois.edu"   # DeltaAI login node

# Destination: your scratch space (fast, big; fine for datasets)
DEST="~/lerobot_${VERSION}"

echo "Pushing data/lerobot_${VERSION} (387MB) -> ${NSF_USER}@${NSF_HOST}:${DEST}"
rsync -avz --progress \
  ~/magpie_control/data/lerobot_${VERSION}/ \
  "${NSF_USER}@${NSF_HOST}:${DEST}/"

echo
echo "Done. Verify on the cluster with:"
echo "  ssh ${NSF_USER}@${NSF_HOST} 'ls ${DEST}/meta && cat ${DEST}/meta/info.json | head -5'"
