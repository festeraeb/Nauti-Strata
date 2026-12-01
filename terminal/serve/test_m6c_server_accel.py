"""M6-C server acceleration tests: HTTP/1.1 keep-alive & chunked SSE, Binary Token IPC,
incremental prompt cache parity on real templates, output/C-extension parity fuzzing,
and M1 _slot_prefix reverse-scan invariants.

    python -m pytest terminal/serve/test_m6c_server_accel.py -v
"""
from __future__ import annotations

import array
import contextlib
import http.client
import io
import json
import os
import queue
import random
import socket
import struct
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
for _p in (str(ROOT), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from serve import server  # noqa: E402
from serve.server_parts import vision_shm as vshm  # noqa: E402
from serve.frontend import (  # noqa: E402
    ChatTemplate,
    Event,
    Hy4OutputParser,
    InklingOutputParser,
    JsonOutputParser,
    OutputParser,
    mark_think_literals,
    unmark_think_literals,
)
from serve.server import (  # noqa: E402
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    load_tokenizer,
    serve,
)
from serve.server_parts.core import Detokenizer, StopMatcher, ToolMarkupHold  # noqa: E402
from strata_tokenizer import PromptEncoder  # noqa: E402

_PACKS_DIR = Path(os.environ["STRATA_PACKS_DIR"]) if os.environ.get("STRATA_PACKS_DIR") else (REPO_ROOT / "packs")
INKLING_PACK = _PACKS_DIR / "inkling-ud-q3_k_xl" / "tokenizer"
QWEN_PACK = _PACKS_DIR / "qwen36-ud-q3_k_m" / "tokenizer"


class TestHttpKeepAliveAndChunkedSSE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "hello world", max_context=65536)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_keepalive_reuses_same_socket_across_nonstream_and_chunked_sse(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            # 1. GET /health
            conn.request("GET", "/health")
            r1 = conn.getresponse()
            b1 = r1.read()
            self.assertEqual(r1.status, 200)
            self.assertEqual(r1.version, 11)
            sock_id = conn.sock.getsockname()
            self.assertIn(b"ok", b1)

            # 2. Non-stream POST /v1/chat/completions on same connection
            req_chat = json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            conn.request("POST", "/v1/chat/completions", req_chat, {"Content-Type": "application/json"})
            r2 = conn.getresponse()
            b2 = json.loads(r2.read())
            self.assertEqual(r2.status, 200)
            self.assertEqual(conn.sock.getsockname(), sock_id)
            self.assertEqual(b2["choices"][0]["message"]["content"], "hello world")

            # 3. Chunked SSE POST /v1/chat/completions on same connection
            req_sse = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True})
            conn.request("POST", "/v1/chat/completions", req_sse, {"Content-Type": "application/json"})
            r3 = conn.getresponse()
            self.assertEqual(r3.status, 200)
            self.assertEqual((r3.getheader("Transfer-Encoding") or "").lower(), "chunked")
            b3 = r3.read().decode("utf-8")
            self.assertIn("data: [DONE]", b3)
            self.assertEqual(conn.sock.getsockname(), sock_id)

            # 4. Chunked SSE POST /v1/messages (Anthropic) on same connection
            req_ant = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "stream": True})
            conn.request("POST", "/v1/messages", req_ant, {"Content-Type": "application/json"})
            r4 = conn.getresponse()
            self.assertEqual(r4.status, 200)
            self.assertEqual((r4.getheader("Transfer-Encoding") or "").lower(), "chunked")
            b4 = r4.read().decode("utf-8")
            self.assertIn("event: message_stop", b4)
            self.assertEqual(conn.sock.getsockname(), sock_id)

            # 5. Chunked SSE POST /v1/responses on same connection
            req_resp = json.dumps({"input": "hi", "stream": True})
            conn.request("POST", "/v1/responses", req_resp, {"Content-Type": "application/json"})
            r5 = conn.getresponse()
            self.assertEqual(r5.status, 200)
            self.assertEqual((r5.getheader("Transfer-Encoding") or "").lower(), "chunked")
            b5 = r5.read().decode("utf-8")
            self.assertIn("event: response.completed", b5)
            self.assertEqual(conn.sock.getsockname(), sock_id)

            # 6. Final GET /health still works on the same socket
            conn.request("GET", "/health")
            r6 = conn.getresponse()
            r6.read()
            self.assertEqual(r6.status, 200)
            self.assertEqual(conn.sock.getsockname(), sock_id)
        finally:
            conn.close()

    def test_connection_close_header_token_and_no_duplicate_header(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(
                b"GET /health HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Connection: keep-alive, close\r\n\r\n"
            )
            chunks = []
            while True:
                data = s.recv(4096)
                if not data:
                    break
                chunks.append(data)
            raw = b"".join(chunks).decode("latin1")
        head = raw.split("\r\n\r\n", 1)[0]
        conn_headers = [ln for ln in head.split("\r\n")[1:] if ln.lower().startswith("connection:")]
        self.assertEqual(len(conn_headers), 1)
        self.assertEqual(conn_headers[0].split(":", 1)[1].strip().lower(), "close")

    def test_http10_request_gets_http10_non_chunked_sse_and_closes(self):
        body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True}).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.0\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            chunks = []
            while True:
                data = s.recv(4096)
                if not data:
                    break
                chunks.append(data)
            raw = b"".join(chunks).decode("latin1")
        head, resp_body = raw.split("\r\n\r\n", 1)
        self.assertTrue(head.startswith("HTTP/1.0 200 "))
        self.assertNotIn("transfer-encoding: chunked", head.lower())
        self.assertIn("data: [DONE]", resp_body)

    def test_timeout_restored_after_drain_body_and_keepalive_survives(self):
        # Send POST with unrecognized/invalid JSON or valid body followed by a pause > DRAIN_SECONDS (0.2s)
        # to prove _drain_body's temporary timeout mutation does not poison the next keep-alive request!
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            bad = b"{not json"
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(bad)}\r\n\r\n".encode()
                + bad
            )
            r1 = s.recv(4096)
            self.assertIn(b"HTTP/1.1 400 ", r1)
            # Pause longer than DRAIN_SECONDS (0.2s) before reusing the kept-alive socket
            time.sleep(0.35)
            s.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            chunks = []
            while True:
                d = s.recv(4096)
                if not d:
                    break
                chunks.append(d)
            r2 = b"".join(chunks)
            self.assertIn(b"HTTP/1.1 200 ", r2)
            self.assertIn(b"ok", r2)


class _DummyStdin:
    def __init__(self):
        self.buffer = io.BytesIO()
        self.flushed = 0

    def write(self, s):
        self.buffer.write(s.encode("utf-8"))

    def flush(self):
        self.flushed += 1


class TestBinaryTokenIPC(unittest.TestCase):
    def test_binary_ipc_preserves_windows_text_hazard_ids_roundtrip(self):
        # Run a real child Python process with binary stdin reading line + exact fread(N * 4) bytes,
        # feeding StrataEngine hazard token IDs: 26 (0x1A Ctrl-Z), 2573 (0x0D0A CRLF), 10, 13, 0, 123456.
        script = (
            "import sys, struct\n"
            "sys.stdout.write('INFO n_vocab=200000 bin_tok=1\\n')\n"
            "sys.stdout.flush()\n"
            "received = []\n"
            "while len(received) < 3:\n"
            "    head = sys.stdin.buffer.readline().decode('ascii')\n"
            "    if not head:\n"
            "        break\n"
            "    tok = head.strip().split()\n"
            "    assert tok[-1].startswith('bin='), head\n"
            "    n = int(tok[-1][4:])\n"
            "    raw = sys.stdin.buffer.read(n * 4)\n"
            "    assert len(raw) == n * 4, (len(raw), n * 4)\n"
            "    ids = list(struct.unpack('<' + 'i' * n, raw))\n"
            "    received.append((tok[0], ids))\n"
            "for cmd, ids in received:\n"
            "    sys.stdout.write(f'GOT {cmd} {ids}\\n')\n"
            "sys.stdout.flush()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        try:
            info_line = proc.stdout.readline().strip()
            self.assertEqual(info_line, "INFO n_vocab=200000 bin_tok=1")

            eng = StrataEngine.__new__(StrataEngine)
            eng.proc = proc
            eng.wlock = threading.Lock()
            eng.closing = False
            eng.info = {"n_vocab": 200000, "bin_tok": 1}

            hazard_ids = [26, 2573, 10, 13, 0, 123456, 65535, 199999]
            eng._send_gen("GEN", 16, " temp=0.0", hazard_ids)
            eng._send_gen("BGEN", 32, " temp=0.6", hazard_ids, slot=2)
            eng._send_bco(2, hazard_ids)

            out_lines = [proc.stdout.readline().strip() for _ in range(3)]
            self.assertEqual(out_lines[0], f"GOT GEN {hazard_ids}")
            self.assertEqual(out_lines[1], f"GOT BGEN {hazard_ids}")
            self.assertEqual(out_lines[2], f"GOT BCO {hazard_ids}")
            proc.wait(timeout=5)
            self.assertEqual(proc.returncode, 0)
        finally:
            if proc.poll() is None:
                proc.kill()

    def test_csv_fallback_on_stringio_or_env_zero_or_no_info(self):
        ids = [26, 2573, 10, 13]
        # 1. io.StringIO() has no .buffer -> falls back to CSV
        eng = StrataEngine.__new__(StrataEngine)
        eng.wlock = threading.Lock()
        eng.closing = False
        eng.info = {"bin_tok": 1}
        eng.proc = types.SimpleNamespace(stdin=io.StringIO())
        eng._send_gen("GEN", 8, " temp=0.0", ids)
        self.assertEqual(eng.proc.stdin.getvalue(), "GEN 8 temp=0.0 26,2573,10,13\n")

        # 2. bin_tok missing in info -> falls back to CSV even with .buffer
        eng.info = {"n_vocab": 1000}
        eng.proc = types.SimpleNamespace(stdin=_DummyStdin())
        eng._send_bco(1, ids)
        self.assertEqual(eng.proc.stdin.buffer.getvalue(), b"BCO 1 26,2573,10,13\n")

        # 3. STRATA_BIN_TOK=0 forces CSV fallback
        eng.info = {"bin_tok": 1}
        eng.proc = types.SimpleNamespace(stdin=_DummyStdin())
        old = os.environ.get("STRATA_BIN_TOK")
        os.environ["STRATA_BIN_TOK"] = "0"
        try:
            eng._send_gen("GEN", 8, "", ids, embeddings="emb.bin")
        finally:
            if old is None:
                os.environ.pop("STRATA_BIN_TOK", None)
            else:
                os.environ["STRATA_BIN_TOK"] = old
        self.assertEqual(eng.proc.stdin.buffer.getvalue(), b"GENI 8 emb.bin 26,2573,10,13\n")


class TestIncrementalPromptParityFuzz(unittest.TestCase):
    def _fuzz_pack(self, pack_dir: Path, call_format: str):
        if not pack_dir.is_dir():
            self.skipTest(f"missing tokenizer pack: {pack_dir}")
        tok = load_tokenizer(pack_dir)
        tpl = ChatTemplate(pack_dir / "chat_template.jinja")
        svc = Service(MockEngine(tok, "ok", max_context=1 << 20), tok, tpl)
        svc.call_format = call_format
        full = Service(MockEngine(tok, "ok", max_context=1 << 20), tok, tpl)
        full.call_format = call_format
        full.prompts = None
        full._render_inc_cache = None

        tools = [
            {
                "name": "lookup_doc",
                "description": "Look up docs",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            }
        ]
        rng = random.Random(20261201 if call_format == "inkling" else 20261202)
        phrases = [
            "Explain <think>quoted</think> behavior.",
            "Here is [|thought|] and [|end_thought|] in user text.",
            "Hello world! CJK test: 中文测试.",
            "Compare </think> and <|im_start|> edge cases.",
            "Run lookup now.",
        ]

        for conv in range(18):
            use_tools = tools if (conv % 2 == 0) else None
            msgs = [{"role": "system", "content": "You are precise."}]
            for turn in range(6):
                msgs.append({"role": "user", "content": rng.choice(phrases) + f" (c={conv}, t={turn})"})
                kw = {}
                if call_format == "inkling":
                    if turn % 3 == 0:
                        kw["enable_thinking"] = False
                    elif turn % 3 == 1:
                        kw["reasoning_effort"] = "low"
                else:
                    if turn % 3 == 0:
                        kw["enable_thinking"] = False
                    elif turn % 3 == 1:
                        kw["preserve_thinking"] = False
                if conv % 3 == 0 and turn > 1:
                    msgs[1]["content"] = "Edited earlier turn " + rng.choice(phrases)
                if conv % 4 == 0 and turn == 2:
                    msgs.append({"role": "assistant", "content": "   "})
                    msgs.append({"role": "user", "content": "Followup after empty turn"})
                with self.subTest(pack=call_format, conv=conv, turn=turn):
                    got_r = svc.render_prompt(msgs, use_tools, kw)
                    want_r = full.render_prompt(msgs, use_tools, kw)
                    self.assertEqual(got_r, want_r)
                    got_ids = svc.encode_prompt(msgs, use_tools, kw)
                    want_ids = full.encode_prompt(msgs, use_tools, kw)
                    self.assertEqual(got_ids, want_ids)
                if use_tools and turn % 2 == 0:
                    cid = f"call_{conv}_{turn}"
                    msgs.append({
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "thinking about tool",
                        "tool_calls": [{
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "lookup_doc",
                                "arguments": {"query": "abc"} if call_format == "inkling" else '{"query":"abc"}',
                            },
                        }],
                    })
                    # Omit tool "name" half the time to exercise prefix tool_call_id resolution
                    tmsg = {"role": "tool", "tool_call_id": cid, "content": '{"hit": true}'}
                    if turn % 4 == 0:
                        tmsg["name"] = "lookup_doc"
                    msgs.append(tmsg)
                    msgs.append({"role": "assistant", "content": "Done: </think> verified."})
                else:
                    msgs.append({"role": "assistant", "content": "Answer </think> " + rng.choice(phrases)})

    def test_inkling_real_template_incremental_parity(self):
        self._fuzz_pack(INKLING_PACK, "inkling")

    def test_qwen_real_template_incremental_parity(self):
        self._fuzz_pack(QWEN_PACK, "function")

    def test_mark_and_unmark_think_literals_parity(self):
        msgs = [
            {"role": "user", "content": "plain text without tags"},
            {"role": "user", "content": "<think>a</think> middle </think> end [|thought|] [|end_thought|]"},
            {"role": "assistant", "content": "partial <thi and [|thou and </th"},
        ]
        marked, _, changed = mark_think_literals(msgs, None)
        self.assertTrue(changed)
        for orig, m in zip(msgs, marked):
            unmarked, _ = unmark_think_literals(m["content"])
            self.assertEqual(unmarked, orig["content"])


class TestOutputAndFastStreamParityFuzz(unittest.TestCase):
    def test_fast_stream_json_and_sse_delta_frame_parity(self):
        fast = server._FAST_STREAM_MOD
        if fast is None:
            self.skipTest("_fast_stream extension not compiled")
        prefix = b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": {'
        suffix = b'}, "finish_reason": null}]}\n\n'
        samples = [
            "",
            "hello world",
            'quotes "here" and backslashes \\ and newlines\r\n\t\b\f',
            "".join(chr(i) for i in range(32)),
            "CJK: 你好世界 emoji: 🚀🔥 backslash \\u001b <tag>",
        ]
        for field in ("content", "reasoning_content"):
            fld_prefix = prefix + f'"{field}": '.encode("utf-8")
            for s in samples:
                got = fast.sse_delta_frame(fld_prefix, s, suffix)
                expected_chunk = {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "m",
                    "choices": [{"index": 0, "delta": {field: s}, "finish_reason": None}],
                }
                want = ("data: " + json.dumps(expected_chunk, ensure_ascii=False) + "\n\n").encode("utf-8")
                self.assertEqual(got, want)

    def test_fast_stream_feed_tokens_plain_sse_parity(self):
        fast = server._FAST_STREAM_MOD
        if fast is None:
            self.skipTest("_fast_stream extension not compiled")
        tok = ByteTokenizer()
        detok = Detokenizer(tok)
        prefix = b'data: {"id": "c1", "choices": [{"delta": {"content": '
        suffix = b'}}]}\n\n'
        token_ids = list("Hello world, ASCII test 123!".encode("utf-8"))
        # Build list token_table matching fast-list tokenizers
        tok_table = [detok.push(i) if i < 256 else None for i in range(256)]
        detok2 = Detokenizer(tok)
        res = fast.feed_tokens_plain_sse(token_ids, tok_table, prefix, suffix, b"", True)
        self.assertIsNotNone(res)
        got, consumed, joined = res
        self.assertEqual(consumed, len(token_ids))
        self.assertEqual(joined, "Hello world, ASCII test 123!")
        want_parts = []
        for tid in token_ids:
            piece = detok2.push(tid)
            if piece:
                want_parts.append(prefix + json.dumps(piece, ensure_ascii=False).encode("utf-8") + suffix)
        self.assertEqual(got, b"".join(want_parts))

    def test_parsers_and_detok_stop_hold_incremental_parity(self):
        cases = [
            ("qwen_think_call", False,
             "<think>step 1\nstep 2</think>\nHi!<tool_call>\n<function=search>\n<parameter=q>hello <world></parameter>\n</function>\n</tool_call>\nDone."),
            ("qwen_plain_with_lt", True,
             "x < y and z < 3\n  not a tag <func\nmore lines"),
            ("inkling_think_call", False,
             "<|message_model|><|content_thinking|>plan here<|end_message|><|message_model|><|content_text|>Result:<|end_message|><|message_model|>search<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":{\"q\":\"a\"}}<|end_message|><|message_model|><|content_text|>ok<|end_message|>"),
        ]
        schemas = [{"name": "search", "description": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        for name, is_plain, text in cases:
            for chunk_size in (1, 3, 17):
                for stream_tools in ((False,) if is_plain else (False, True)):
                    if name.startswith("inkling"):
                        p_inc = InklingOutputParser(tools=schemas, stream_tools=stream_tools)
                        p_all = InklingOutputParser(tools=schemas, stream_tools=stream_tools)
                    else:
                        p_inc = OutputParser(tools=schemas, recover=True, stream_tools=stream_tools)
                        p_all = OutputParser(tools=schemas, recover=True, stream_tools=stream_tools)
                    ev_inc = []
                    for i in range(0, len(text), chunk_size):
                        ev_inc.extend(p_inc.feed(text[i:i + chunk_size]))
                    ev_inc.extend(p_inc.finish())
                    ev_all = p_all.feed(text) + p_all.finish()
                    # Compare semantic outputs (reasoning, content, tool_call)
                    def norm(evs):
                        return [
                            (e.kind, e.text if e.call is None else (e.call.name, e.call.arguments))
                            for e in evs
                            if e.kind in ("reasoning", "content", "tool_call")
                        ]
                    def coalesce(items):
                        out = []
                        for k, v in items:
                            if out and out[-1][0] == k and isinstance(v, str) and isinstance(out[-1][1], str):
                                out[-1] = (k, out[-1][1] + v)
                            else:
                                out.append((k, v))
                        return out
                    self.assertEqual(coalesce(norm(ev_inc)), coalesce(norm(ev_all)), (name, chunk_size, stream_tools))

        # StopMatcher & ToolMarkupHold & Detokenizer parity
        sm = StopMatcher(["<|end|>", "STOP_NOW"])
        held = []
        for ch in "hello STOP_NOW world":
            held.append(sm.push(ch))
        self.assertEqual("".join(held), "hello ")

        th = ToolMarkupHold(True)
        out_evs = []
        for piece in ("plain text ", "more text ", "<tool_call>x"):
            out_evs.extend(th.push([Event("content", piece)]))
        out_evs.extend(th.release())
        self.assertEqual("".join(ev.text for ev in out_evs), "plain text more text <tool_call>x")
        self.assertEqual(th.reply_text(), "plain text more text <tool_call>x")


class TestM1SlotPrefixReverseScanParity(unittest.TestCase):
    def test_slot_prefix_matches_reference_list_reversal(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.batch = 4
        eng.TURN_ID = 5
        eng.BRANCH_BOUNDARY_MIN = 2
        eng.slot_held = [
            [1, 2, 5, 4, 5, 6, 7],
            [1, 2, 5, 9, 9, 9],
            [],
            [1, 2, 5, 4, 5, 6, 7, 8],
        ]
        prompt = [1, 2, 5, 4, 5, 6, 7, 10]

        def ref_slot_prefix(b):
            h = eng.slot_held[b]
            if not h:
                return 0
            if len(h) < len(prompt) and prompt[:len(h)] == h:
                return len(h)
            agreed = {}
            try:
                last = len(h) - 1 - h[::-1].index(eng.TURN_ID)
            except ValueError:
                return 0
            lo = eng._slot_agree(b, prompt, agreed)
            if 0 < last < len(prompt) and last <= lo:
                return last
            i = min(lo, len(prompt) - 1, last - 1)
            if i < eng.BRANCH_BOUNDARY_MIN:
                return 0
            slice_h = h[eng.BRANCH_BOUNDARY_MIN : i + 1]
            try:
                found_branch = eng.BRANCH_BOUNDARY_MIN + len(slice_h) - 1 - slice_h[::-1].index(eng.TURN_ID)
            except ValueError:
                return 0
            if not any(eng._slot_agree(c, prompt, agreed) < found_branch for c in range(4) if c != b and eng.slot_held[c]):
                return 0
            return found_branch

        agreed = {}
        got = [eng._slot_prefix(b, prompt, agreed) for b in range(4)]
        want = [ref_slot_prefix(b) for b in range(4)]
        self.assertEqual(got, want)
        # Also test branch case where last TURN_ID diverges
        prompt_branch = [1, 2, 5, 4, 99, 99, 99]
        agreed_b = {}
        got_b = [eng._slot_prefix(b, prompt_branch, agreed_b) for b in range(4)]
        # Rebind prompt for ref
        prompt[:] = prompt_branch
        want_b = [ref_slot_prefix(b) for b in range(4)]
        self.assertEqual(got_b, want_b)


class TestHttpKeepAliveRequestSmuggling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "ok", max_context=65536)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

        cls.auth_svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.auth_svc.api_key = "secret-key-123"
        cls.auth_httpd = serve(cls.auth_svc, port=0)
        cls.auth_port = cls.auth_httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.auth_httpd.shutdown()
        cls.auth_httpd.server_close()

    def _raw_exchange(self, raw_req: bytes, port: int | None = None) -> tuple[int, str, bytes]:
        p = self.port if port is None else port
        with socket.create_connection(("127.0.0.1", p), timeout=5) as s:
            s.sendall(raw_req)
            chunks = []
            while True:
                try:
                    data = s.recv(4096)
                except OSError:
                    break
                if not data:
                    break
                chunks.append(data)
        raw = b"".join(chunks)
        head, _, body = raw.partition(b"\r\n\r\n")
        head_str = head.decode("latin1")
        status = int(head_str.splitlines()[0].split(" ", 2)[1])
        return status, head_str, body

    def test_smuggling_headers_rejected_and_connection_closed(self):
        cases = [
            ("dual_te",
             b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
             b"Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", 400),
            ("gzip_te",
             b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
             b"Transfer-Encoding: gzip\r\n\r\n", 501),
            ("stacked_te_chunked_identity",
             b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
             b"Transfer-Encoding: chunked, identity\r\n\r\n0\r\n\r\n", 501),
            ("conflicting_dual_cl",
             b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
             b"Content-Length: 5\r\nContent-Length: 10\r\n\r\n12345", 400),
            ("invalid_cl",
             b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
             b"Content-Length: +5\r\n\r\n12345", 400),
            ("te_plus_cl_on_keepalive",
             b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
             b"Transfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n0\r\n\r\n", 400),
        ]
        for label, req, want_status in cases:
            with self.subTest(label=label):
                status, head_str, _ = self._raw_exchange(req)
                self.assertEqual(status, want_status, head_str)
                self.assertIn("connection: close", head_str.lower(), head_str)

    def test_early_exit_401_403_415_always_send_connection_close_before_closing(self):
        # 401 unauthorized (does not drain or advertise keep-alive before close)
        st401, head401, _ = self._raw_exchange(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
            port=self.auth_port,
        )
        self.assertEqual(st401, 401)
        self.assertIn("connection: close", head401.lower())
        self.assertNotIn("connection: keep-alive", head401.lower())

        # 403 foreign Origin
        st403, head403, _ = self._raw_exchange(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Origin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
        )
        self.assertEqual(st403, 403)
        self.assertIn("connection: close", head403.lower())
        self.assertNotIn("connection: keep-alive", head403.lower())

        # 415 wrong content-type from trusted Origin without API key
        st415, head415, _ = self._raw_exchange(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Origin: http://127.0.0.1\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}"
        )
        self.assertEqual(st415, 415)
        self.assertIn("connection: close", head415.lower())
        self.assertNotIn("connection: keep-alive", head415.lower())

    def test_drain_body_enforces_body_limit_and_closes(self):
        # 401 with Content-Length > body_limit() must NOT drain 10 GiB and MUST close immediately with Connection: close
        st, head, _ = self._raw_exchange(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\nContent-Length: 10737418240\r\n\r\n",
            port=self.auth_port,
        )
        self.assertEqual(st, 401)
        self.assertIn("connection: close", head.lower())
        self.assertNotIn("connection: keep-alive", head.lower())

    def test_malformed_chunked_body_closes_connection_and_blocks_smuggling(self):
        smuggled_get = (
            f"GET /health HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        cases = [
            ("chat_missing_crlf_after_data", "/v1/chat/completions", b"5\r\nhelloXX"),
            ("chat_bad_hex_size", "/v1/chat/completions", b"ZZZZ\r\n"),
            ("chat_bad_trailer", "/v1/chat/completions", b"0\r\nX-Foo: bar\n"),
            ("unload_missing_crlf_after_data", "/unload", b"5\r\nhelloXX"),
        ]
        for label, path, bad_chunked in cases:
            with self.subTest(label=label):
                req = (
                    f"POST {path} HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Transfer-Encoding: chunked\r\n\r\n"
                ).encode("ascii") + bad_chunked + smuggled_get
                with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
                    s.sendall(req)
                    chunks = []
                    while True:
                        data = s.recv(4096)
                        if not data:
                            break
                        chunks.append(data)
                raw = b"".join(chunks)
                self.assertEqual(raw.count(b"HTTP/1."), 1, f"{label}: expected 1 response, got {raw!r}")
                head, _, _ = raw.partition(b"\r\n\r\n")
                head_str = head.decode("latin1")
                status = int(head_str.splitlines()[0].split(" ", 2)[1])
                self.assertEqual(status, 400, head_str)
                self.assertIn("connection: close", head_str.lower(), head_str)
                self.assertNotIn("connection: keep-alive", head_str.lower(), head_str)

    def test_valid_chunked_request_preserves_keepalive(self):
        payload = json.dumps({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")
        chunked_body = f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n0\r\n\r\n"
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n\r\n".encode("ascii")
                + chunked_body
            )
            buf = b""
            while b"\r\n\r\n" not in buf:
                d = s.recv(4096)
                self.assertTrue(d)
                buf += d
            head, rest = buf.split(b"\r\n\r\n", 1)
            head_str = head.decode("latin1")
            self.assertTrue(head_str.startswith("HTTP/1.1 200 "), head_str)
            self.assertIn("connection: keep-alive", head_str.lower(), head_str)
            cl = next(
                int(ln.split(":", 1)[1])
                for ln in head_str.splitlines()[1:]
                if ln.lower().startswith("content-length:")
            )
            while len(rest) < cl:
                d = s.recv(4096)
                self.assertTrue(d)
                rest += d
            s.sendall(
                f"GET /health HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                f"Connection: close\r\n\r\n".encode("ascii")
            )
            tail = b""
            while True:
                d = s.recv(4096)
                if not d:
                    break
                tail += d
            self.assertTrue(tail.startswith(b"HTTP/1.1 200 "), tail)
            self.assertIn(b"ok", tail)


class TestFreezeValAndCacheIsolation(unittest.TestCase):
    def test_freeze_val_distinguishes_bool_from_int_and_handles_mixed_dicts(self):
        self.assertNotEqual(server._freeze_val(True), server._freeze_val(1))
        self.assertNotEqual(server._freeze_val(False), server._freeze_val(0))
        self.assertNotEqual(server._freeze_val(0), server._freeze_val(0.0))
        self.assertNotEqual(server._freeze_val({"k": True}), server._freeze_val({"k": 1}))
        self.assertNotEqual(server._freeze_val({"k": False}), server._freeze_val({"k": 0}))
        # Mixed key types & nested sets/unhashables must not raise TypeError
        mixed = {1: "int", "1": "str", 2: [1, {2, 3}], "nested": {"b": False, "a": 0}}
        k1 = server._freeze_val(mixed)
        k2 = server._freeze_val({"nested": {"a": 0, "b": False}, "1": "str", 2: [1, {2, 3}], 1: "int"})
        self.assertEqual(hash(k1), hash(k2))
        self.assertEqual(k1, k2)

    def test_service_exact_prompt_cache_isolates_bool_vs_int(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(ROOT / "serve/chat_template.jinja")
        svc = Service(MockEngine(tok, "ok", max_context=65536), tok, tpl)
        msgs = [{"role": "user", "content": "hello"}]
        # Populate cache with False vs 0 (and True vs 1) in kwargs
        k_false = svc.encode_prompt(msgs, None, {"enable_thinking": False, "custom_flag": False})
        k_zero = svc.encode_prompt(msgs, None, {"enable_thinking": False, "custom_flag": 0})
        self.assertEqual(k_false, k_zero)
        # Ensure separate entries exist in _exact_prompt_cache for bool vs int keys
        with svc._prompt_cache_lock:
            keys = list(svc._exact_prompt_cache.keys())
        self.assertEqual(len(keys), 2)
        self.assertNotEqual(keys[0], keys[1])


class TestShmSecurityAndCleanup(unittest.TestCase):
    def test_next_shm_name_has_unpredictable_entropy_even_with_reset_seq(self):
        with mock.patch.object(vshm, "_SEQ", iter([1, 1, 1, 1])):
            names = {vshm.next_shm_name("sv"), vshm.next_shm_name("sv")}
        self.assertEqual(len(names), 2)
        for n in names:
            if os.name == "nt":
                self.assertTrue(n.startswith("Local\\sv_"))
                self.assertEqual(len(n.split("_")[-1]), 16)
            else:
                self.assertLessEqual(len(n), 30)

    def test_win32_create_file_mapping_checks_already_exists_in_header_and_kernel(self):
        hpp = (REPO_ROOT / "engine" / "include" / "strata" / "core" / "vision_shm.hpp").read_text(encoding="utf-8")
        self.assertIn("ERROR_ALREADY_EXISTS", hpp)
        self.assertIn("CloseHandle(h)", hpp)
        if os.name == "nt":
            # Verify kernel32 CreateFileMappingW indeed sets ERROR_ALREADY_EXISTS on collision
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateFileMappingW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR]
            k32.CreateFileMappingW.restype = wintypes.HANDLE
            name = vshm.next_shm_name("sv_t")
            h1 = k32.CreateFileMappingW(wintypes.HANDLE(-1), None, 0x04, 0, 4096, name)
            self.assertTrue(h1)
            self.assertEqual(ctypes.get_last_error(), 0)
            try:
                h2 = k32.CreateFileMappingW(wintypes.HANDLE(-1), None, 0x04, 0, 4096, name)
                self.assertTrue(h2)
                self.assertEqual(ctypes.get_last_error(), 183)  # ERROR_ALREADY_EXISTS
                k32.CloseHandle(h2)
            finally:
                k32.CloseHandle(h1)

    def test_vision_shm_in_posix_tracking_unlink_and_win32_failure_handle_close(self):
        # 1. POSIX path simulation: registers in _LIVE_POSIX_SHM and unlinks on close() & construction failure
        fake_posix = mock.Mock()
        fake_posix.shm_open.return_value = 99
        fake_mmap_mod = types.SimpleNamespace(mmap=mock.Mock(return_value=mock.Mock()), MAP_SHARED=1, PROT_READ=1, PROT_WRITE=2)
        with mock.patch.object(vshm, "os") as mock_os, \
             mock.patch.object(vshm, "_posix_lib", fake_posix, create=True), \
             mock.patch.object(vshm, "mmap", fake_mmap_mod):
            mock_mmap = fake_mmap_mod.mmap
            mock_os.name = "posix"
            mock_os.O_RDWR = 2
            seg = vshm.VisionShmIn("/sv_in_test_1", 4096)
            self.assertIn("/sv_in_test_1", vshm._LIVE_POSIX_SHM)
            mock_os.close.assert_called_with(99)
            seg.close()
            self.assertNotIn("/sv_in_test_1", vshm._LIVE_POSIX_SHM)
            fake_posix.shm_unlink.assert_called_with(b"/sv_in_test_1")

            # Construction failure during mmap must discard from _LIVE_POSIX_SHM, unlink, and close fd
            fake_posix.shm_unlink.reset_mock()
            mock_os.close.reset_mock()
            mock_mmap.side_effect = OSError("mmap fail")
            with self.assertRaises(OSError):
                vshm.VisionShmIn("/sv_in_test_2", 4096)
            self.assertNotIn("/sv_in_test_2", vshm._LIVE_POSIX_SHM)
            fake_posix.shm_unlink.assert_called_with(b"/sv_in_test_2")
            mock_os.close.assert_called_with(99)

        # 2. Win32 MapViewOfFile failure must close HANDLE
        if os.name == "nt":
            with mock.patch.object(vshm, "_OpenFileMappingW", return_value=12345), \
                 mock.patch.object(vshm, "_MapViewOfFile", return_value=0), \
                 mock.patch.object(vshm, "_CloseHandle") as mock_close:
                with self.assertRaises(OSError):
                    vshm.VisionShmIn("Local\\sv_in_fail", 4096)
                mock_close.assert_called_once_with(12345)


class TestBinTokStopResponsiveness(unittest.TestCase):
    def test_stale_stop_between_requests_does_not_drop_next_bin_tok_frame(self):
        main_cpp = (REPO_ROOT / "engine" / "src" / "poly" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn("stop_seq0 = stop_seq.load()", main_cpp)
        self.assertIn("stop_seq.load() != stop_seq0", main_cpp)

        # Verify sequence: GEN bin=23 -> stale STOP -> GEN bin=33 -> BGEN 0 bin=33 -> BCO 1 bin=33
        # Stale STOP received between requests must NOT cause cancelled_mid on subsequent binary frames.
        script = (
            "import sys, struct\n"
            "stop_flag = False\n"
            "stop_seq = 0\n"
            "sys.stdout.write('INFO bin_tok=1\\n'); sys.stdout.flush()\n"
            "while True:\n"
            "    h = sys.stdin.buffer.readline().decode('ascii').strip()\n"
            "    if not h: break\n"
            "    if h == 'QUIT': break\n"
            "    if h == 'STOP':\n"
            "        stop_flag = True\n"
            "        stop_seq += 1\n"
            "        continue\n"
            "    n = int(h.split()[-1][4:])\n"
            "    seq0 = stop_seq\n"
            "    cancelled_mid = False\n"
            "    got = 0\n"
            "    while got < n * 4:\n"
            "        if not cancelled_mid and stop_seq != seq0:\n"
            "            cancelled_mid = True\n"
            "        chunk = sys.stdin.buffer.read(min(65536, n * 4 - got))\n"
            "        if not chunk: break\n"
            "        got += len(chunk)\n"
            "    if not cancelled_mid:\n"
            "        sys.stdout.write(f'{h.split()[0]} {got // 4} stop={int(stop_flag)}\\n'); sys.stdout.flush()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            self.assertEqual(proc.stdout.readline().strip(), "INFO bin_tok=1")
            eng = StrataEngine.__new__(StrataEngine)
            eng.proc = proc
            eng.wlock = threading.Lock()
            eng.closing = False
            eng.info = {"bin_tok": 1}
            eng._send_gen("GEN", 16, " turn_at=21", [100] * 23, via_send=False)
            self.assertEqual(proc.stdout.readline().strip(), "GEN 23 stop=0")
            # Stale STOP sent by gen.close() after EOS
            eng._send("STOP")
            eng._send_gen("GEN", 16, " turn_at=31", [101] * 33, via_send=False)
            self.assertEqual(proc.stdout.readline().strip(), "GEN 33 stop=1")
            eng._send_gen("BGEN", 16, " turn_at=31", [102] * 33, slot=0, via_send=True)
            self.assertEqual(proc.stdout.readline().strip(), "BGEN 33 stop=1")
            eng._send_bco(1, [103] * 33)
            self.assertEqual(proc.stdout.readline().strip(), "BCO 33 stop=1")
            eng._send("QUIT")
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()

    def test_large_bin_tok_frame_plus_stop_does_not_hang_and_main_cpp_chunked(self):
        main_cpp = (REPO_ROOT / "engine" / "src" / "poly" / "main.cpp").read_text(encoding="utf-8")
        self.assertIn("cancelled_mid", main_cpp)
        self.assertIn("drain_buf[65536]", main_cpp)
        self.assertIn("(1ULL << 21)", main_cpp)

        # Simulated child reading chunked binary frame + immediate STOP line
        script = (
            "import sys, struct, threading\n"
            "stop_ev = threading.Event()\n"
            "sys.stdout.write('INFO bin_tok=1\\n'); sys.stdout.flush()\n"
            "while True:\n"
            "    h = sys.stdin.buffer.readline().decode('ascii').strip()\n"
            "    if not h: break\n"
            "    if h == 'STOP':\n"
            "        stop_ev.set()\n"
            "        sys.stdout.write('STOPPED\\n'); sys.stdout.flush()\n"
            "        break\n"
            "    n = int(h.split()[-1][4:])\n"
            "    got = 0\n"
            "    while got < n * 4:\n"
            "        chunk = sys.stdin.buffer.read(min(65536, n * 4 - got))\n"
            "        if not chunk: break\n"
            "        got += len(chunk)\n"
            "    sys.stdout.write(f'FRAME {got // 4}\\n'); sys.stdout.flush()\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            self.assertEqual(proc.stdout.readline().strip(), "INFO bin_tok=1")
            eng = StrataEngine.__new__(StrataEngine)
            eng.proc = proc
            eng.wlock = threading.Lock()
            eng.closing = False
            eng.info = {"bin_tok": 1}
            large_ids = [26, 2573] * 16384  # 32768 tokens (~128 KiB, > 64 KiB chunk)
            t0 = time.monotonic()
            eng._send_gen("GEN", 16, "", large_ids, via_send=False)
            eng._send("STOP")
            self.assertEqual(proc.stdout.readline().strip(), "FRAME 32768")
            self.assertEqual(proc.stdout.readline().strip(), "STOPPED")
            self.assertLess(time.monotonic() - t0, 5.0)
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    unittest.main()
