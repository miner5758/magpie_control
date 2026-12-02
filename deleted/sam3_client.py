"""Client for the SAM3 segmentation server (servers/sam3/sam3_infer.py).

The server listens on a Unix socket. sam3_query() writes the RGB image to a
temporary JPEG, sends {"image": path, "query": text}, and returns the boxes,
scores and (optional) binary mask of the best match.

Moved verbatim from notebook cells 5 and 8, which held identical copies
(rollout step 6).
"""
import base64
import json
import os
import socket as _sock
import tempfile

import cv2
import numpy as np

from magpie_control import config as robot_config

SAM3_SOCK = robot_config.value("sam3.socket")  # /tmp/sam3.sock


def sam3_query(img_rgb, query, sock_path=SAM3_SOCK):
    tmp = tempfile.mktemp(suffix='.jpg')
    cv2.imwrite(tmp, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    try:
        with _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM) as s:
            s.connect(sock_path)
            s.sendall((json.dumps({'image': tmp, 'query': query}) + '\n').encode())
            raw = b''
            while True:
                chunk = s.recv(65536)
                if not chunk: break
                raw += chunk
        d = json.loads(raw.decode().strip())
        if 'error' in d: raise RuntimeError(d['error'])
        boxes  = np.array(d['boxes'],  dtype=float)
        scores = np.array(d['scores'], dtype=float)
        mask   = None
        if d.get('mask_b64') and len(boxes) > 0:
            raw2 = base64.b64decode(d['mask_b64'])
            h, w = d['mask_shape']
            mask = np.frombuffer(raw2, dtype=np.uint8).reshape(h, w).astype(bool)
        return boxes, scores, mask
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
