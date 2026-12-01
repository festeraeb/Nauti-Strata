import io
import os
import queue
import sys
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from serve import server
from serve.server import EngineSilent, GpuBusy, StrataEngine
from serve.server_parts.base import engine_frozen


class FakeProc:
    def __init__(self):
        self.pid = 99999
        self.stdin = io.StringIO()
        self.killed = False
        self.kill = mock.Mock(side_effect=self._mark_killed)
        self.wait = mock.Mock(return_value=0)
        self.returncode = None

    def _mark_killed(self):
        self.killed = True
        self.returncode = -9

    def poll(self):
        return self.returncode


class PhaseWatchdogTests(unittest.TestCase):
    def _bare_solo(self, silence_s=300.0):
        eng = StrataEngine.__new__(StrataEngine)
        eng.proc = FakeProc()
        eng.lines = queue.Queue()
        eng.slot_q = []
        eng.slot_busy = []
        eng.slot_claims = set()
        eng.slot_releasing = set()
        eng.slot_parked = set()
        eng.wlock = threading.Lock()
        eng.silence_s = silence_s
        eng.can_stop = False
        eng.ended = False
        eng.closing = False
        eng.last_err = None
        eng.silent_note = None
        eng.gpu_busy = None
        eng.gen = 1
        eng._last_output_at = time.monotonic()
        eng.sampling_keys = lambda s, hy4=False: ""
        eng.turn_key = lambda ids: ""
        eng.pen_from_key = lambda a, b: ""
        eng.eos_ids = []
        eng._parse_done = lambda line: setattr(eng, "last", {"finish": "length"})
        return eng

    def _bare_batched(self, batch=2, silence_s=300.0):
        eng = self._bare_solo(silence_s=silence_s)
        eng.batch = batch
        eng.slot_q = [queue.Queue() for _ in range(batch)]
        eng.slot_busy = [False] * batch
        eng.slot_held = [[] for _ in range(batch)]
        eng.slot_used = [0.0] * batch
        eng.slot_live = [None] * batch
        eng._orphan_seen = {}
        eng.slot_cv = threading.Condition()
        eng.waiting = 0
        eng.admitting = 0
        eng.wait_lens = []
        eng.arrivals = []
        eng.ctl_epoch = 0
        eng.ctl = threading.Lock()
        eng.info = {"batch_slots": batch}
        eng.SLOT_PARK_S = 0.05
        eng.ORPHAN_SLOT_S = 0.02
        eng.slot_gs = 0
        eng.slot_order = list(range(batch))
        eng.slot_group = [0] * batch
        eng.slot_groups = 1
        eng.par_counters = {"queued": 0, "queue_wait_s": 0.0}
        eng._ctl_erred = False
        eng._yielded = None
        eng.progress = None
        eng.progress_ms = 0
        eng.reused = 0
        eng.last = {"finish": "length"}
        eng._apply_bdone = lambda f: None
        return eng

    def test_engine_frozen_backward_compat_and_page_faults(self):
        self.assertTrue(engine_frozen((10.0, 100), (10.2, 100)))
        self.assertFalse(engine_frozen((10.0, 100), (13.0, 100)))
        self.assertFalse(engine_frozen((10.0, 100), (10.0, 100 + (8 << 20))))
        # 3-tuple with page faults progressing -> not frozen even if CPU/IO flat
        self.assertFalse(engine_frozen((10.0, 100, 1000), (10.1, 100, 2000)))
        # 3-tuple with flat page faults -> frozen
        self.assertTrue(engine_frozen((10.0, 100, 1000), (10.1, 100, 1050)))

    def test_page_fault_progress_prevents_false_503(self):
        eng = self._bare_solo(silence_s=300.0)
        faults = [1000]

        def act():
            faults[0] += 500
            return (12.0, 4096, faults[0])

        eng._activity = act
        cancel = threading.Event()
        cancel._fast_poll = True

        def push_later():
            time.sleep(0.6)
            eng.lines.put("T 42")
            eng.lines.put("DONE 1 1 1 1 length")

        threading.Thread(target=push_later, daemon=True).start()
        with mock.patch.object(server, "ENGINE_STALL_S", 0.25):
            toks = [x for x in eng.generate([1], 4, {}, cancel) if x is not None]
        self.assertEqual(toks, [42])
        eng.proc.kill.assert_not_called()

    def test_truly_frozen_engine_still_caught(self):
        eng = self._bare_solo(silence_s=300.0)
        eng._activity = lambda: (12.0, 4096, 5000)
        eng.lines.put("T 5")
        cancel = threading.Event()
        cancel._fast_poll = True
        with mock.patch.object(server, "ENGINE_STALL_S", 0.3):
            gen = eng.generate([1], 4, {}, cancel)
            self.assertEqual(next(gen), 5)
            with self.assertRaises(EngineSilent):
                for _ in gen:
                    pass
        eng.proc.kill.assert_called_once()

    def test_prefill_phase_gets_extended_stall_window(self):
        # During prefill, effective stall window is 2x ENGINE_STALL_S (2 * 0.4 = 0.8 s).
        # Output arriving at 0.55 s should NOT be killed; flat decode at 0.55 s WOULD be killed.
        eng_pre = self._bare_solo(silence_s=300.0)
        eng_pre._activity = lambda: (10.0, 0, 0)
        cancel = threading.Event()
        cancel._fast_poll = True

        def push_pre():
            time.sleep(0.55)
            eng_pre.lines.put("T 9")
            eng_pre.lines.put("DONE 1 1 1 1 length")

        threading.Thread(target=push_pre, daemon=True).start()
        with mock.patch.object(server, "ENGINE_STALL_S", 0.4):
            toks = [x for x in eng_pre.generate([1], 4, {}, cancel) if x is not None]
        self.assertEqual(toks, [9])
        eng_pre.proc.kill.assert_not_called()

        # Now test decode phase at the same 0.4 s stall_s -> killed before 0.7 s
        eng_dec = self._bare_solo(silence_s=300.0)
        eng_dec._activity = lambda: (10.0, 0, 0)
        eng_dec.lines.put("T 9")
        cancel2 = threading.Event()
        cancel2._fast_poll = True
        with mock.patch.object(server, "ENGINE_STALL_S", 0.4):
            gen = eng_dec.generate([1], 4, {}, cancel2)
            self.assertEqual(next(gen), 9)
            t0 = time.monotonic()
            with self.assertRaises(EngineSilent):
                for _ in gen:
                    pass
            self.assertLess(time.monotonic() - t0, 0.75)

    def test_silence_grace_extension_when_active(self):
        eng = self._bare_solo(silence_s=0.35)
        faults = [0]

        def act():
            faults[0] += 500
            return (12.0, 4096, faults[0])

        eng._activity = act
        cancel = threading.Event()
        cancel._fast_poll = True

        # Initial allow ~ 0.35 + 1/50 = 0.37 s. With active paging, grace extends up to +0.37 s (~0.74 s).
        # Token arriving at 0.48 s succeeds without EngineSilent!
        def push():
            time.sleep(0.48)
            eng.lines.put("T 11")
            eng.lines.put("DONE 1 1 1 1 length")

        threading.Thread(target=push, daemon=True).start()
        with mock.patch.object(server, "ENGINE_STALL_S", 0.0):
            toks = [x for x in eng.generate([1], 4, {}, cancel) if x is not None]
        self.assertEqual(toks, [11])
        eng.proc.kill.assert_not_called()

    def test_bgen_refusal_backoff_and_parked_not_reaped(self):
        eng = self._bare_batched(batch=2)
        eng.slot_busy[0] = True
        eng.slot_claims.add(0)
        eng._send = mock.Mock()
        eng._send_for = mock.Mock()

        # Park slot 1 with 0.12 s backoff; ORPHAN_SLOT_S is 0.02 s.
        eng._park_slot(1, delay_s=0.12)
        time.sleep(0.04)
        with eng.slot_cv:
            freed = eng._reap_orphan_slots()
        self.assertEqual(freed, [])
        self.assertTrue(eng.slot_busy[1])

        time.sleep(0.14)
        with eng.slot_cv:
            self.assertFalse(eng.slot_busy[1])

        # Simulate > 6 (e.g. 8) transient BGEN refusals -> succeeds because BGEN_REFUSALS_MAX == 16
        self.assertGreaterEqual(eng.BGEN_REFUSALS_MAX, 16)
        attempts = [0]

        def fake_send(msg):
            if msg.startswith("BGEN "):
                attempts[0] += 1
                if attempts[0] <= 8:
                    eng.lines.put("ERR BGEN: no such free slot 1")
                else:
                    slot = int(msg.split()[1])
                    eng.lines.put("T 21")
                    eng.lines.put("DONE 1 1 1 1 length")
                    eng.lines.put(f"BADM {slot} 1")
                    eng.slot_q[slot].put(f"BDONE {slot} 1 stop 1.0")

        eng._send = fake_send
        with mock.patch.object(eng, "_park_slot", wraps=lambda s, delay_s=None: StrataEngine._park_slot(eng, s, delay_s=0.01)):
            toks = [x for x in eng.generate_batched([1, 2], 4, {}, threading.Event()) if x is not None]
        self.assertEqual(toks, [21])
        self.assertEqual(attempts[0], 9)

        # Exceeding BGEN_REFUSALS_MAX still raises GpuBusy (503)
        eng2 = self._bare_batched(batch=2)
        eng2.slot_busy[0] = True
        eng2.slot_claims.add(0)
        eng2._send = lambda msg: eng2.lines.put("ERR BGEN: no such free slot 1") if msg.startswith("BGEN ") else None
        with mock.patch.object(eng2, "_park_slot", wraps=lambda s, delay_s=None: StrataEngine._park_slot(eng2, s, delay_s=0.005)):
            with self.assertRaises(GpuBusy):
                list(eng2.generate_batched([1, 2], 4, {}, threading.Event()))

    def test_win32_activity_excludes_soft_num_page_faults_and_linux_uses_majflt(self):
        # Windows: num_page_faults includes soft faults -> _activity() must omit element 3
        eng_win = self._bare_solo(silence_s=300.0)
        win_faults = [100]

        class FakeWinProc:
            def __init__(self, pid):
                self.pid = pid

            def cpu_times(self):
                return types.SimpleNamespace(user=5.0, system=1.0)

            def io_counters(self):
                return types.SimpleNamespace(read_bytes=1024, write_bytes=0)

            def memory_info(self):
                win_faults[0] += 1000
                return types.SimpleNamespace(num_page_faults=win_faults[0])

        fake_psutil_win = types.SimpleNamespace(Process=FakeWinProc)
        with mock.patch.dict(sys.modules, {"psutil": fake_psutil_win}), \
             mock.patch.object(server.sys, "platform", "win32"):
            s1 = eng_win._activity()
            s2 = eng_win._activity()
        self.assertEqual(s1, (6.0, 1024))
        self.assertEqual(s2, (6.0, 1024))
        self.assertTrue(engine_frozen(s1, s2))

        # Verify flat CPU/IO with growing soft faults triggers EngineSilent on Windows
        with mock.patch.dict(sys.modules, {"psutil": fake_psutil_win}), \
             mock.patch.object(server.sys, "platform", "win32"), \
             mock.patch.object(server, "ENGINE_STALL_S", 0.2):
            eng_win.lines.put("T 1")
            cancel = threading.Event()
            cancel._fast_poll = True
            gen = eng_win.generate([1], 4, {}, cancel)
            self.assertEqual(next(gen), 1)
            with self.assertRaises(EngineSilent):
                for _ in gen:
                    pass
        eng_win.proc.kill.assert_called_once()

        # Linux: /proc/<pid>/stat field 12 (majflt) is used, NOT minflt (field 10)
        eng_lin = self._bare_solo(silence_s=300.0)
        minflt = [100]
        majflt = [5]

        def fake_open(path, *args, **kwargs):
            if str(path) == f"/proc/{eng_lin.proc.pid}/stat":
                # fields after ") ": state ppid pgrp session tty tpgid flags minflt cminflt majflt
                return io.StringIO(f"{eng_lin.proc.pid} (strata) S 1 1 1 0 -1 0 {minflt[0]} 0 {majflt[0]} 0 0 0")
            raise FileNotFoundError(path)

        with mock.patch.dict(sys.modules, {"psutil": fake_psutil_win}), \
             mock.patch.object(server.sys, "platform", "linux"), \
             mock.patch("builtins.open", side_effect=fake_open):
            l1 = eng_lin._activity()
            minflt[0] += 5000   # soft minor faults jump -> majflt unchanged -> still frozen
            l2 = eng_lin._activity()
            majflt[0] += 400    # real hard major faults jump -> NOT frozen
            l3 = eng_lin._activity()
        self.assertEqual(l1, (6.0, 1024, 5))
        self.assertEqual(l2, (6.0, 1024, 5))
        self.assertTrue(engine_frozen(l1, l2))
        self.assertEqual(l3, (6.0, 1024, 405))
        self.assertFalse(engine_frozen(l1, l3))

        # macOS: uses pageins, NOT pfaults
        class FakeMacProc(FakeWinProc):
            def memory_info(self):
                return types.SimpleNamespace(pfaults=99999, pageins=17)

        fake_psutil_mac = types.SimpleNamespace(Process=FakeMacProc)
        with mock.patch.dict(sys.modules, {"psutil": fake_psutil_mac}), \
             mock.patch.object(server.sys, "platform", "darwin"):
            m1 = eng_win._activity()
        self.assertEqual(m1, (6.0, 1024, 17))

    def test_batched_slot_wedged_not_masked_by_other_slot_output_flat_activity(self):
        eng = self._bare_batched(batch=2)
        eng.slot_busy[0] = True
        eng.slot_claims.add(0)
        eng._activity = lambda: (10.0, 0)
        cancel = threading.Event()
        cancel._fast_poll = True
        stop_bg = threading.Event()

        def fake_send(msg):
            if msg.startswith("BGEN "):
                slot = int(msg.split()[1])
                eng.lines.put("T 30")
                eng.lines.put("DONE 1 1 1 1 length")
                eng.lines.put(f"BADM {slot} 1")

                def bump_other_slot():
                    while not stop_bg.is_set():
                        time.sleep(0.05)
                        eng._last_output_at = time.monotonic()

                threading.Thread(target=bump_other_slot, daemon=True).start()

        eng._send = fake_send
        t0 = time.monotonic()
        try:
            with mock.patch.object(server, "ENGINE_STALL_S", 0.25):
                with self.assertRaises(EngineSilent):
                    for _ in eng.generate_batched([1, 2], 4, {}, cancel):
                        pass
        finally:
            stop_bg.set()
        self.assertLess(time.monotonic() - t0, 1.0)
        eng.proc.kill.assert_called_once()

    def test_batched_slot_wedged_not_masked_by_active_slot0_cpu_progress(self):
        eng = self._bare_batched(batch=2)
        eng.slot_busy[0] = True
        eng.slot_claims.add(0)
        ticks = [10.0]

        def advancing_activity():
            ticks[0] += 2.0
            return (ticks[0], 0)

        eng._activity = advancing_activity
        cancel = threading.Event()
        cancel._fast_poll = True
        stop_bg = threading.Event()

        def fake_send(msg):
            if msg.startswith("BGEN "):
                slot = int(msg.split()[1])
                eng.lines.put("T 30")
                eng.lines.put("DONE 1 1 1 1 length")
                eng.lines.put(f"BADM {slot} 1")

                def bump_other_slot():
                    while not stop_bg.is_set():
                        time.sleep(0.05)
                        eng._last_output_at = time.monotonic()

                threading.Thread(target=bump_other_slot, daemon=True).start()

        eng._send = fake_send
        t0 = time.monotonic()
        try:
            with mock.patch.object(server, "ENGINE_STALL_S", 0.25):
                with self.assertRaises(EngineSilent):
                    for _ in eng.generate_batched([1, 2], 4, {}, cancel):
                        pass
        finally:
            stop_bg.set()
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(elapsed, 0.45)
        self.assertLess(elapsed, 1.2)
        eng.proc.kill.assert_called_once()

    def test_batched_slot_receiving_own_bt_stays_alive_under_long_delay(self):
        eng = self._bare_batched(batch=2)
        eng.slot_busy[0] = True
        eng.slot_claims.add(0)
        eng._activity = lambda: (10.0, 0)
        cancel = threading.Event()
        cancel._fast_poll = True

        def fake_send(msg):
            if msg.startswith("BGEN "):
                slot = int(msg.split()[1])
                eng.lines.put("T 30")
                eng.lines.put("DONE 1 1 1 1 length")
                eng.lines.put(f"BADM {slot} 1")

                def finish_slot():
                    for k in range(4):
                        time.sleep(0.15)
                        eng._last_output_at = time.monotonic()
                        eng.slot_q[slot].put(f"BT {slot} {31 + k}")
                    eng.slot_q[slot].put(f"BDONE {slot} 5 stop 1.0")

                threading.Thread(target=finish_slot, daemon=True).start()

        eng._send = fake_send
        with mock.patch.object(server, "ENGINE_STALL_S", 0.3):
            toks = [x for x in eng.generate_batched([1, 2], 8, {}, cancel) if x is not None]
        self.assertEqual(toks, [30, 31, 32, 33, 34])
        eng.proc.kill.assert_not_called()

    def test_bgen_refusal_race_reacquires_ctl_before_claim(self):
        eng = self._bare_batched(batch=2)
        eng.slot_busy[0] = True
        eng.slot_claims.add(0)
        eng._send_for = mock.Mock()
        ctl_locked_at_bgen = []
        refused_once = [False]
        orig_pick = eng.pick_slot
        pick_calls = [0]

        def racing_pick(prompt):
            pick_calls[0] += 1
            res = orig_pick(prompt)
            # Call #1: initial claim of slot 1.
            # Call #2: has_free check right after ERR BGEN (returns None).
            # Immediately free slot 0 before the retry loop checks pick_slot() so the old code
            # would claim slot 0 with holding=False and crash on self.ctl.release().
            if refused_once[0] and pick_calls[0] == 2:
                def release_slot0_after_ctl_drop():
                    # Wait briefly until generate_batched releases eng.ctl.
                    deadline = time.monotonic() + 1.0
                    while eng.ctl.locked() and time.monotonic() < deadline:
                        time.sleep(0.001)
                    with eng.slot_cv:
                        eng.slot_busy[0] = False
                        eng.slot_claims.discard(0)
                        eng.slot_cv.notify_all()
                threading.Thread(target=release_slot0_after_ctl_drop, daemon=True).start()
                time.sleep(0.02)
            return res

        def fake_send(msg):
            if msg.startswith("BGEN "):
                ctl_locked_at_bgen.append(eng.ctl.locked())
                slot = int(msg.split()[1])
                if not refused_once[0]:
                    refused_once[0] = True
                    eng.lines.put(f"ERR BGEN: no such free slot {slot}")
                else:
                    eng.lines.put("T 41")
                    eng.lines.put("DONE 1 1 1 1 length")
                    eng.lines.put(f"BADM {slot} 1")
                    eng.slot_q[slot].put(f"BDONE {slot} 1 stop 1.0")

        eng._send = fake_send
        with mock.patch.object(eng, "pick_slot", side_effect=racing_pick), \
             mock.patch.object(eng, "_park_slot", wraps=lambda s, delay_s=None: StrataEngine._park_slot(eng, s, delay_s=0.2)):
            toks = [x for x in eng.generate_batched([1, 2], 4, {}, threading.Event()) if x is not None]
        self.assertEqual(toks, [41])
        self.assertEqual(ctl_locked_at_bgen, [True, True])
        self.assertFalse(eng.ctl.locked())

    def test_engine_frozen_malformed_tuples_safe(self):
        self.assertFalse(engine_frozen((), (1.0, 0)))
        self.assertFalse(engine_frozen((1.0, 0), ()))
        self.assertFalse(engine_frozen((1.0,), (1.0, 0)))
        self.assertFalse(engine_frozen((1.0, 0), (1.0,)))

    def test_stall_check_deferred_base_respects_full_window(self):
        eng = self._bare_solo(silence_s=300.0)
        samples = iter([None, (1.0, 0, 0), (1.0, 0, 0), (1.0, 0, 0)])
        eng._activity = lambda: next(samples, (1.0, 0, 0))
        state: dict = {}
        stall_s = 0.25
        heard = time.monotonic()

        # First poll returns None while age < stall_s -> base stays unset.
        eng._stall_check(heard, state, stall_s, phase="decode")
        self.assertIsNone(state.get("base"))

        # Advance past stall_s, now _activity() recovers and captures base -> must grant full stall_s window.
        heard_past = time.monotonic() - 0.30
        eng._stall_check(heard_past, state, stall_s, phase="decode")
        self.assertEqual(state.get("base"), (1.0, 0, 0))
        self.assertGreaterEqual(state.get("next", 0.0), 0.30 + stall_s - 0.05)

        # 50 ms later (age = 0.35 < 0.55): must NOT fire premature EngineSilent.
        eng._stall_check(heard_past - 0.05, state, stall_s, phase="decode")
        eng.proc.kill.assert_not_called()

        # Once full window after deferred base capture elapses with frozen sample -> raises EngineSilent.
        with self.assertRaises(EngineSilent):
            eng._stall_check(heard_past - 0.30, state, stall_s, phase="decode")
        eng.proc.kill.assert_called_once()

    def test_stall_check_transient_none_resumes_detection(self):
        eng = self._bare_solo(silence_s=300.0)
        samples = iter([(1.0, 0, 0), None, (1.0, 0, 0)])
        eng._activity = lambda: next(samples, (1.0, 0, 0))
        state: dict = {}
        stall_s = 0.25
        t0 = time.monotonic()

        # Capture baseline at age ~ 0.
        eng._stall_check(t0, state, stall_s, phase="decode")
        self.assertEqual(state.get("base"), (1.0, 0, 0))

        # At age = 0.30 >= stall_s, _activity() transiently returns None -> must advance next finitely, not inf.
        eng._stall_check(t0 - 0.30, state, stall_s, phase="decode")
        self.assertNotEqual(state.get("next"), float("inf"))
        self.assertGreaterEqual(state.get("next", 0.0), 0.30 + stall_s - 0.05)
        eng.proc.kill.assert_not_called()

        # After next window elapses and _activity() recovers with frozen reading -> raises EngineSilent.
        with self.assertRaises(EngineSilent):
            eng._stall_check(t0 - 0.65, state, stall_s, phase="decode")
        eng.proc.kill.assert_called_once()


if __name__ == "__main__":
    unittest.main()
