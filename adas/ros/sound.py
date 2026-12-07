"""Live warning sound for live_node: tone name -> raw s16le mono -> ffplay (WSLg). No adas import.

Only the newest tone counts. A writer thread feeds ffplay at wall-clock pace in 20 ms chunks, so the
callback never blocks and nothing queues up: lag = LEAD_S + pipe (4 KiB = 0.128 s) + ffplay's own buffer.
Silence when the tone is None, older than STALE_S (link lost, replay paused), or ffplay is gone.
"""
import shutil
import subprocess
import threading
import time

import numpy as np

# Copy of adas.hmi.cluster.TONES (name -> Hz, seconds on, period); test_sound asserts they are equal.
TONES = {"BRAKE": (1200.0, 0.10, 0.15), "FCW": (1000.0, 0.10, 0.25),
         "TAKEOVER": (800.0, 0.25, 0.50), "HANDS": (700.0, 0.30, 1.00),
         "LANE": (350.0, 0.10, 0.20), "SIDE": (500.0, 0.10, 0.50)}
SAMPLE_RATE = 16000
AMPLITUDE = 0.3
CHUNK = SAMPLE_RATE // 50      # 20 ms
LEAD_S = 0.04                  # how far ahead of the wall clock the writer may be
STALE_S = 0.5                  # a tone not renewed for this long is silence (PROPOSED)
PIPE_BYTES = 4096
F_SETPIPE_SZ = 1031            # Linux only; a failure just means a bigger pipe
FFPLAY = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-nostats", "-fflags", "nobuffer",
          "-flags", "low_delay", "-probesize", "32", "-analyzeduration", "0",
          "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "-"]


class Synth:
    """Chunks of the current tone; the pattern restarts when the tone changes (as cluster.tone_track)."""

    def __init__(self):
        self.prev, self.age = None, 0

    def chunk(self, tone, n=CHUNK):
        self.age = self.age + n if tone == self.prev and tone is not None else 0
        first = self.age - n if tone == self.prev else 0
        self.prev = tone
        if tone is None:
            return np.zeros(n, np.int16)
        f, on, period = TONES[tone]
        t = (max(first, 0) + np.arange(n)) / SAMPLE_RATE
        return (AMPLITUDE * 32767 * np.sin(2 * np.pi * f * t) * (t % period < on)).astype(np.int16)


class Player:
    """set(tone) is cheap and never blocks; a thread owns ffplay. log(msg) is called once on failure."""

    def __init__(self, log, cmd=None, clock=time.monotonic):
        self.log, self.cmd, self.clock = log, cmd or FFPLAY, clock
        self.tone, self.stamp = None, -1e9
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.proc = None
        self.max_write_s = 0.0
        if shutil.which(self.cmd[0]) is None:
            self.log(f"sound off: {self.cmd[0]} not found")
            return
        try:
            self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
            try:
                import fcntl  # Linux only; Windows runs the tests without a small pipe
                fcntl.fcntl(self.proc.stdin.fileno(), F_SETPIPE_SZ, PIPE_BYTES)
            except (ImportError, OSError):
                pass
        except OSError as e:
            self.log(f"sound off: cannot start {self.cmd[0]}: {e!r}")
            return
        threading.Thread(target=self._run, daemon=True).start()

    def set(self, tone):
        """The newest header's tone (None or unknown name = silence)."""
        with self.lock:
            self.tone, self.stamp = tone if tone in TONES else None, self.clock()

    def _current(self):
        with self.lock:
            return self.tone if self.clock() - self.stamp < STALE_S else None

    def _run(self):
        synth, sent, t0 = Synth(), 0, self.clock()
        try:
            while not self.stop.is_set():
                ahead = t0 + sent / SAMPLE_RATE - self.clock()
                if ahead > LEAD_S:
                    time.sleep(ahead - LEAD_S)
                    continue
                w = self.clock()
                self.proc.stdin.write(synth.chunk(self._current()).tobytes())
                self.proc.stdin.flush()
                took = self.clock() - w
                self.max_write_s = max(self.max_write_s, took)
                sent += CHUNK
                if took > 0.05:   # ffplay was busy starting: drop the missed time, do not queue it
                    t0, sent = self.clock(), 0
        except (OSError, ValueError) as e:
            if not self.stop.is_set():
                self.log(f"sound off: player stopped: {e!r}")

    def close(self):
        self.stop.set()
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            self.proc.terminate()
            try:
                self.proc.wait(1.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
