"""Live streaming must send every asynchronously written frame once, in order."""
from __future__ import annotations

import base64
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import handler  # noqa: E402


def _wav_b64() -> str:
    return base64.b64encode(b"RIFF").decode("ascii")


class _FakeWriterSDK:
    def __init__(self, *, delay_s: float = 0.0, burst_on_close: int = 0, close_error: bool = False, frames_per_chunk: int = 2):
        self.writer = None
        self.delay_s = delay_s
        self.burst_on_close = burst_on_close
        self.close_error = close_error
        self.frames_per_chunk = frames_per_chunk
        self.online_mode = True
        self._seq = 0
        self._threads: list[threading.Thread] = []
        self.closed = False

    def setup(self, *_a, **_k):
        return None

    def _emit(self, count: int) -> None:
        def run():
            if self.delay_s:
                time.sleep(self.delay_s)
            for _ in range(count):
                frame = np.zeros((8, 8, 3), dtype=np.uint8)
                frame[..., 0] = self._seq % 255
                frame[..., 1] = (self._seq * 3) % 255
                frame[0, 0, 2] = (self._seq * 7) % 255
                self._seq += 1
                self.writer(frame, fmt="rgb")

        thread = threading.Thread(target=run)
        self._threads.append(thread)
        thread.start()

    def run_chunk(self, _piece, _chunksize):
        self._emit(self.frames_per_chunk)

    def close(self):
        for thread in self._threads:
            thread.join(timeout=2)
        if self.burst_on_close:
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            for _ in range(self.burst_on_close):
                frame = np.zeros((8, 8, 3), dtype=np.uint8)
                frame[..., 0] = self._seq % 255
                frame[..., 1] = (self._seq * 3) % 255
                frame[0, 0, 2] = (self._seq * 7) % 255
                self._seq += 1
                self.writer(frame, fmt="rgb")
        self.closed = True
        if self.close_error:
            raise RuntimeError("close failed")


class LiveFrameDrainTests(unittest.TestCase):
    def setUp(self):
        self._backend = handler.load_backend
        self._source = handler._source_path
        self._audio = handler._load_audio_16k
        self._sdk = handler._STATE.get("sdk")
        handler.load_backend = lambda *_a, **_k: None
        handler._source_path = lambda *_a, **_k: Path("/tmp/face.png")
        handler._STATE["sdk"] = None

    def tearDown(self):
        handler.load_backend = self._backend
        handler._source_path = self._source
        handler._load_audio_16k = self._audio
        handler._STATE["sdk"] = self._sdk
        handler.CORNER_JOB.reset()

    def _run(self, sdk, chunks: int, samples: int, corner: float = 0.0):
        handler._STATE["sdk"] = sdk
        handler._load_audio_16k = lambda _path: (np.zeros(samples, dtype=np.float32), 16000)
        inp = {
            "face_id": "live-test",
            "audio_chunks": [_wav_b64() for _ in range(chunks)],
            "ditto_corner_lift": corner,
        }
        messages = list(handler.handle_live(inp))
        frames = [m for m in messages if m.get("jpeg_b64")]
        done = messages[-1]
        seqs = [m["seq"] for m in frames]
        self.assertEqual(seqs, list(range(1, len(frames) + 1)))
        self.assertTrue(done.get("done"))
        self.assertEqual(done["frames_sent"], len(frames))
        self.assertEqual(done["frames"], len(frames))
        return frames, done

    def test_frames_landing_during_yield_are_sent_once(self):
        sdk = _FakeWriterSDK(delay_s=0.03, frames_per_chunk=2)
        # One short chunk produces one piece; expected frames follow the mocked audio.
        handler._STATE["backend"] = "ditto"
        frames, done = self._run(sdk, chunks=1, samples=16000)
        self.assertEqual(done["frames_expected"], 25)
        self.assertEqual(done["frames_written"], sdk._seq)
        self.assertEqual(len(frames), min(sdk._seq, 25))
        self.assertEqual(len({m["jpeg_b64"] for m in frames}), len(frames))

    def test_burst_after_close_is_drained(self):
        sdk = _FakeWriterSDK(frames_per_chunk=1, burst_on_close=3)
        _frames, done = self._run(sdk, chunks=1, samples=6400)
        self.assertEqual(done["frames_written"], sdk._seq)
        self.assertEqual(done["frames_sent"], min(sdk._seq, done["frames_expected"]))
        self.assertGreaterEqual(done["frames_sent"], 3)

    def test_slow_writer_still_finishes(self):
        sdk = _FakeWriterSDK(delay_s=0.05, frames_per_chunk=1)
        _frames, done = self._run(sdk, chunks=1, samples=3200)
        self.assertEqual(done["frames_sent"], done["frames_written"])
        self.assertTrue(sdk.closed)

    def test_several_audio_chunks_keep_order(self):
        sdk = _FakeWriterSDK(delay_s=0.01, frames_per_chunk=1)
        frames, done = self._run(sdk, chunks=3, samples=3200)
        self.assertEqual([m["seq"] for m in frames], list(range(1, len(frames) + 1)))
        self.assertEqual(done["frames_sent"], len(frames))
        self.assertEqual(done["frames_written"], sdk._seq)

    def test_close_error_still_sends_written_frames(self):
        sdk = _FakeWriterSDK(frames_per_chunk=2, close_error=True)
        frames, done = self._run(sdk, chunks=1, samples=6400)
        self.assertIn("close failed", done.get("error", ""))
        self.assertEqual(done["frames_sent"], len(frames))
        self.assertEqual(done["frames_written"], sdk._seq)

    def test_corner_lift_on_and_off_send_the_same_count(self):
        counts = []
        for corner in (0.0, 0.7):
            sdk = _FakeWriterSDK(delay_s=0.01, frames_per_chunk=2)
            frames, done = self._run(sdk, chunks=1, samples=6400, corner=corner)
            counts.append(done["frames_sent"])
            self.assertEqual(done["frames_sent"], min(sdk._seq, done["frames_expected"]))
            self.assertEqual(len(frames), done["frames_sent"])
        self.assertEqual(counts[0], counts[1])

    def test_expected_frames_for_reference_clip(self):
        samples = int(round(15.69 * 16000))
        self.assertEqual(handler.live_expected_frames(samples), 393)

    def _pieces_for_splits(self, splits):
        chunksize = (3, 5, 2)
        audio = np.concatenate([np.full(n, i + 1, dtype=np.float32) for i, n in enumerate(splits)])
        buf = handler._LiveAudioBuffer(chunksize)
        pieces = []
        for i, n in enumerate(splits):
            start = sum(splits[:i])
            buf.add(audio[start:start + n])
            pieces.extend(buf.ready(final=i == len(splits) - 1))
        return pieces, handler.live_audio_pieces(audio, chunksize)

    def test_piece_sequence_matches_across_chunk_splits(self):
        splits = [
            [16000 * 4],
            [16000, 16000, 16000, 16000],
            [6400, 1280, 9000, 320],
            [100, 200, 50, 16000],
        ]
        for split in splits:
            got, expect = self._pieces_for_splits(split)
            self.assertEqual(len(got), len(expect), split)
            for a, b in zip(got, expect):
                np.testing.assert_array_equal(a, b)

    def test_sent_frames_are_the_first_expected_at_several_speeds(self):
        for delay in (0.0, 0.004, 0.02):
            sdk = _FakeWriterSDK(delay_s=delay, frames_per_chunk=1)
            frames, done = self._run(sdk, chunks=4, samples=4000)
            self.assertEqual(done["frames_sent"], min(done["frames_written"], done["frames_expected"]))
            self.assertEqual([m["seq"] for m in frames], list(range(1, len(frames) + 1)))

    def test_slow_but_progressing_close_completes(self):
        previous = handler.LIVE_CLOSE_IDLE_S
        handler.LIVE_CLOSE_IDLE_S = 0.25
        try:
            sdk = _FakeWriterSDK(delay_s=0.05, frames_per_chunk=1, burst_on_close=4)
            _frames, done = self._run(sdk, chunks=1, samples=3200)
            self.assertNotIn("stalled", done.get("error", ""))
            self.assertTrue(sdk.closed)
            self.assertEqual(done["frames_sent"], min(done["frames_written"], done["frames_expected"]))
        finally:
            handler.LIVE_CLOSE_IDLE_S = previous

    def test_stall_reports_error_and_blocks_the_next_job(self):
        previous = handler.LIVE_CLOSE_IDLE_S
        handler.LIVE_CLOSE_IDLE_S = 0.2
        started = threading.Event()
        release = threading.Event()

        class StallSDK(_FakeWriterSDK):
            def close(self):
                started.set()
                release.wait(2)
                super().close()

        try:
            sdk = StallSDK(frames_per_chunk=1)
            handler._STATE["sdk"] = sdk
            handler._STATE["ready"] = True
            handler._load_audio_16k = lambda _path: (np.zeros(3200, dtype=np.float32), 16000)
            messages = list(handler.handle_live({"face_id": "live-test", "audio_chunks": [_wav_b64()]}))
            done = messages[-1]
            self.assertIn("stalled", done.get("error", ""))
            self.assertTrue(done.get("refresh_worker"))
            self.assertFalse(handler._STATE["ready"])
            nxt = list(handler.handle_live({"face_id": "live-test", "audio_chunks": [_wav_b64()]}))
            self.assertTrue(nxt[-1].get("refresh_worker"))
            self.assertIn("still closing", nxt[-1].get("error", ""))
        finally:
            release.set()
            handler.LIVE_CLOSE_IDLE_S = previous
            if handler._LIVE_CLOSER is not None:
                handler._LIVE_CLOSER.join(timeout=2)
            handler._LIVE_CLOSER = None
            handler._STATE["ready"] = True
            handler._STATE["error"] = None

    def _collect_frames(self, messages):
        frames = []
        for msg in messages:
            if msg.get("jpeg_b64"):
                frames.append(msg["jpeg_b64"])
            for item in msg.get("jpeg_frames") or []:
                frames.append(item["jpeg_b64"])
        return frames

    def test_default_still_sends_one_frame_per_message(self):
        sdk = _FakeWriterSDK(frames_per_chunk=2)
        frames, done = self._run(sdk, chunks=1, samples=3200)
        self.assertTrue(all(m.get("jpeg_b64") for m in frames))
        self.assertEqual(done["telemetry"]["delivery"]["frame_group"], 1)
        self.assertEqual(done["telemetry"]["delivery"]["messages"], len(frames))

    def test_grouped_delivery_sends_every_frame_once(self):
        sdk = _FakeWriterSDK(delay_s=0.01, frames_per_chunk=2)
        handler._STATE["sdk"] = sdk
        handler._load_audio_16k = lambda _path: (np.zeros(6400, dtype=np.float32), 16000)
        messages = list(handler.handle_live({
            "face_id": "live-test",
            "audio_chunks": [_wav_b64(), _wav_b64()],
            "ditto_live_frame_group": 4,
            "ditto_live_group_hold_ms": 40,
        }))
        frames = self._collect_frames(messages)
        done = messages[-1]
        seqs = []
        for msg in messages:
            if msg.get("jpeg_b64"):
                seqs.append(msg["seq"])
            for item in msg.get("jpeg_frames") or []:
                seqs.append(item["seq"])
        self.assertEqual(seqs, list(range(1, len(frames) + 1)))
        self.assertEqual(len(frames), done["frames_sent"])
        self.assertEqual(len(set(frames)), len(frames))
        grouped = [m for m in messages if m.get("jpeg_frames")]
        self.assertTrue(grouped)
        self.assertLess(done["telemetry"]["delivery"]["messages"], done["frames_sent"])
        self.assertIn("pipeline_ms", done["telemetry"])

    def test_grouped_delivery_is_faster_with_per_message_delay(self):
        def consume(group):
            sdk = _FakeWriterSDK(frames_per_chunk=2)
            handler._STATE["sdk"] = sdk
            handler._load_audio_16k = lambda _path: (np.zeros(8000, dtype=np.float32), 16000)
            t0 = time.perf_counter()
            messages = []
            for msg in handler.handle_live({
                "face_id": "live-test",
                "audio_chunks": [_wav_b64()],
                "ditto_live_frame_group": group,
                "ditto_live_group_hold_ms": 20,
            }):
                messages.append(msg)
                if msg.get("jpeg_b64") or msg.get("jpeg_frames"):
                    time.sleep(0.02)
            return messages, time.perf_counter() - t0

        plain, plain_s = consume(1)
        grouped, grouped_s = consume(8)
        plain_frames = self._collect_frames(plain)
        grouped_frames = self._collect_frames(grouped)
        self.assertEqual(len(plain_frames), len(grouped_frames))
        self.assertEqual(len(set(grouped_frames)), len(grouped_frames))
        plain_msgs = sum(1 for m in plain if m.get("jpeg_b64") or m.get("jpeg_frames"))
        grouped_msgs = sum(1 for m in grouped if m.get("jpeg_b64") or m.get("jpeg_frames"))
        self.assertLess(grouped_msgs, plain_msgs)
        self.assertLess(grouped_s, plain_s)

    def test_grouped_close_error_still_flushes_frames(self):
        sdk = _FakeWriterSDK(frames_per_chunk=2, close_error=True)
        handler._STATE["sdk"] = sdk
        handler._load_audio_16k = lambda _path: (np.zeros(6400, dtype=np.float32), 16000)
        messages = list(handler.handle_live({
            "face_id": "live-test",
            "audio_chunks": [_wav_b64()],
            "ditto_live_frame_group": 4,
        }))
        frames = self._collect_frames(messages)
        done = messages[-1]
        self.assertIn("close failed", done.get("error", ""))
        self.assertEqual(len(frames), done["frames_sent"])
        self.assertEqual(done["frames_sent"], min(done["frames_written"], done["frames_expected"]))


if __name__ == "__main__":
    unittest.main()
