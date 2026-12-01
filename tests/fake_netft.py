"""A NetFT (ATI) stand-in on localhost UDP, for testing the force-sensor path offline.

Answers every one-sample request (the 'send_01' command OptoForce sends) with a
36-byte response in the real format, and ignores configuration commands.

- force_n: the (Fx, Fy, Fz) to report, in newtons; or set encode_request_number
  so Fz reports the request's index, which shows whether a reply is fresh;
- drop_requests: request indices that get no reply at all;
- late_requests: {index: delay_s} replies sent after a delay.
"""
import socket
import struct
import threading
import time

from magpie_control.hardware.ft_sensor import FORCE_DIV, TORQUE_DIV, OptoForceCmd

RESPONSE_FORMAT = struct.Struct("! 3I 6i")
SAMPLE_REQUEST = OptoForceCmd.COMMANDS["send_01"]


class FakeNetFT:
    def __init__(self, force_n=(0.0, 0.0, 0.0), encode_request_number=False):
        self.force_n = tuple(force_n)
        self.encode_request_number = encode_request_number
        self.drop_requests = set()
        self.late_requests = {}
        self.request_count = 0
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind(("127.0.0.1", 0))
        self._socket.settimeout(0.05)
        self.address = self._socket.getsockname()
        self._running = True
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _response(self, index):
        force_n = self.force_n
        if self.encode_request_number:
            force_n = (force_n[0], force_n[1], float(index))
        forces = [int(round(value * FORCE_DIV)) for value in force_n]
        torques = [int(round(0.0 * TORQUE_DIV))] * 3
        return RESPONSE_FORMAT.pack(index, index, 0, *forces, *torques)

    def _send_later(self, packet, client, delay_s):
        time.sleep(delay_s)
        self._socket.sendto(packet, client)

    def _serve(self):
        while self._running:
            try:
                request, client = self._socket.recvfrom(64)
            except socket.timeout:
                continue
            except OSError:
                return
            if request != SAMPLE_REQUEST:
                continue
            index = self.request_count
            self.request_count += 1
            if index in self.drop_requests:
                continue
            packet = self._response(index)
            if index in self.late_requests:
                threading.Thread(target=self._send_later, args=(packet, client, self.late_requests[index]),
                                 daemon=True).start()
                continue
            self._socket.sendto(packet, client)

    def close(self):
        self._running = False
        self._socket.close()
        self._thread.join(timeout=1.0)
