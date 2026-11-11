#!/usr/bin/env python3
"""engine_bench: one comparison that every inference engine runs the same way.

    python3 tools/engine_bench.py --config engines.json --model lfm25-q4_0 --card c4-3B \
        --engines llama.cpp,lemonade-burn,nauti-strata [--reps 3] [--suite chat,decode,p2k,p8k,p16k,agent] \
        [--vram-budget-mib N] [--var k=v ...] [--label NAME] [--out DIR]
    python3 tools/engine_bench.py --table RUN_DIR          (rebuild a run's RESULTS.md from runs.jsonl)

For each engine named, in order, this starts the engine itself on ONE card (pinned by UUID, CUDA_DEVICE_ORDER=PCI_BUS_ID,
numactl-bound to the card's NUMA node), waits for its OpenAI-compatible API, sends the same suite through it, samples the
card's VRAM and the process tree's RAM the whole time, stops it and checks the card is empty again.  The NautiBurn scraper
is forced off in every engine's environment (it changes timing and llama.cpp's arithmetic).

Suite (greedy: temperature 0, thinking off; every engine gets byte-identical request texts):
  chat     three short questions, up to 128 new tokens: decode tok/s, time to first token
  decode   one long-answer request, up to 512 new tokens: steady decode tok/s
  p2k/p8k/p16k  fresh prompts of about 2k/8k/16k tokens (a per-rep nonce defeats prompt caches), 32 new tokens:
           prefill tok/s = prompt tokens / time to first token (client) and the engine's own figure when it reports one
  agent    a six-turn coding-agent session (system prompt with four tools described in text, five ~1,500-word code files
           added one per turn, canned assistant replies so every engine sees the same history): per-turn TTFT and the
           prompt tokens the engine reused from its cache
Per request: TTFT, total time, prompt/completion tokens, engine timings, sha256 of the output text.  Per engine session:
version (binary sha + commit + --version), load time, VRAM after load and peak, RAM peak (RSS and anonymous RSS of the
process tree), and greedy agreement with the reference engine (same sha, common-prefix share of the text).

"Add an engine" is a config entry (see tools/engine_bench.example.json): a command template, its environment, which
model architectures it loads, how to read its version, and optional files to write before start (a server config).
Placeholders in any string: {gguf} {port} {ctx} {threads} {uuid} {numa} {workdir} {tokenizer_dir} {card_total_mib}
{vram_budget_mib} {vram_reserve_mib} plus the engine's and the model's "vars" and --var overrides.

Output (append-only): <out>/runs.jsonl, one row per request and one per engine session; <out>/runs/<run_id>/ holds
RESULTS.md (the table), the engine logs, the exact config used and the prompt plan.  Prompt sizes are calibrated once per
model on the first engine of the first run and kept in <out>/plans/<model>.json, so later runs send the same texts.
Standard library only.
"""
from __future__ import annotations

import argparse
import datetime
import difflib
import hashlib
import json
import os
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SCHEMA = 1
SUITE_ALL = ("chat", "decode", "p2k", "p8k", "p16k", "agent")
PROMPT_TARGETS = {"p2k": 2048, "p8k": 8192, "p16k": 16384}
CHAT_MAX_TOKENS = 128
DECODE_MAX_TOKENS = 512
PROMPT_MAX_TOKENS = 32
AGENT_MAX_TOKENS = 64
AGENT_TURNS = 5
AGENT_WORDS = 1500

CHAT_PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List ten practical tips for learning a new language as an adult, one sentence each.",
)
DECODE_PROMPT = ("Write a long, detailed technical essay of at least 900 words on how a ship's magnetic compass works, "
                 "the errors it suffers (variation, deviation, heeling error) and how navigators correct for each. "
                 "Use several paragraphs and no lists.")
AGENT_SYSTEM = ("You are an autonomous coding agent working in the user's repository. You can read files, search the "
                "code, run shell commands and edit files. Think about what the user needs, act with the smallest change "
                "that solves it, and report what you did.")
AGENT_TOOLS = [
    {"name": "read_file", "description": "Read a file of the repository", "parameters": {"path": "string"}},
    {"name": "search", "description": "Search the repository for a regular expression", "parameters": {"pattern": "string"}},
    {"name": "run", "description": "Run a shell command in the repository and return its output", "parameters": {"cmd": "string"}},
    {"name": "edit_file", "description": "Replace a string in a file", "parameters": {"path": "string", "old": "string", "new": "string"}},
]
SCRAPER_ENV_OFF = {"NAUTIBURN_SCRAPE_CONF": "/nonexistent"}       # and NAUTIBURN_SCRAPE_DIR is removed


# ------------------------------------------------------------------------------------------------------- prompts
def word_salad(words: int, seed: int = 7) -> str:
    rng = random.Random(seed)
    vocab = ("river stone market lantern copper winter garden signal harbor needle orbit velvet canyon ember "
             "ledger quartz meadow anchor violet thunder").split()
    return " ".join(rng.choice(vocab) for _ in range(words))


def long_prompt(words: int, nonce: str) -> str:
    return (f"[bench {nonce}]\nHere is a list of words:\n{word_salad(words)}\n\n"
            "Summarize what kinds of words appear in the list, in five sentences.")


def code_file(words: int, seed: int) -> str:
    """Deterministic Rust-looking source of about `words` words (stable across hosts and Python versions)."""
    rng = random.Random(1000 + seed)
    names = "buffer index layer expert route cache slot token weight shard queue stream device host frame".split()
    types = "u32 u64 usize f32 f16 Vec<f32> &[u8] Option<usize> Result<(),Error>".split()
    out, n = [], 0
    while n < words:
        a, b, c = rng.choice(names), rng.choice(names), rng.choice(names)
        t = rng.choice(types)
        kind = rng.randrange(5)
        if kind == 0:
            line = f"/// Returns the {a} of the {b}, or None when the {c} is empty."
        elif kind == 1:
            line = f"pub fn {a}_{b}(&self, {c}: {t}) -> {rng.choice(types)} {{"
        elif kind == 2:
            line = f"    let {a} = self.{b}.get({c}).copied().unwrap_or_default();"
        elif kind == 3:
            line = f"    if {a}.len() > {rng.randrange(2, 4096)} {{ return Err(Error::{b.capitalize()}); }}"
        else:
            line = "}"
        out.append(line)
        n += len(line.split())
    return "\n".join(out)


def agent_messages(turn: int, rep: int) -> list[dict]:
    """The session up to and including user turn `turn` (0 = the opening instruction), canned assistant replies."""
    tools_text = "\n".join(json.dumps(t, sort_keys=True) for t in AGENT_TOOLS)
    msgs = [{"role": "system", "content": f"{AGENT_SYSTEM}\nTools (described only, do not call them):\n{tools_text}\n"
                                          f"(session r{rep})"},
            {"role": "user", "content": "I will show you files from a project one at a time. After each file, answer in "
                                        "one or two sentences what it is for. Do not call tools."}]
    for t in range(1, turn + 1):
        msgs.append({"role": "assistant", "content": "Understood." if t == 1 else f"Noted: src/part{t - 2}.rs read."})
        msgs.append({"role": "user", "content": f"File src/part{t - 1}.rs:\n{code_file(AGENT_WORDS, t - 1)}\n\n"
                                                "What is this file for? Two sentences."})
    return msgs


# ---------------------------------------------------------------------------------------------------------- HTTP
def http_get(base: str, path: str, timeout: float = 10):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        body = r.read()
        return r.status, body


THINK_TAGS = re.compile(r"</?think>")


def normalize(text: str) -> str:
    """Output text for agreement checks: <think> tags dropped (one engine streams them raw, another splits the reasoning
    into reasoning_content), surrounding whitespace trimmed."""
    return THINK_TAGS.sub("", text).strip()


def chat(base: str, model: str, messages: list, max_tokens: int, timeout: float = 3600, think: bool = False) -> dict:
    body = {"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0, "top_k": 1, "seed": 0,
            "messages": messages, "stream_options": {"include_usage": True}}
    if not think:
        body.update({"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}})
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, text, usage, timings, err, pieces, finish = None, [], None, None, None, 0, None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                d = line[5:].strip()
                if d == "[DONE]":
                    break
                try:
                    j = json.loads(d)
                except ValueError:
                    continue
                if j.get("error"):
                    err = str(j["error"])[:300]
                for ch in j.get("choices") or []:
                    dl = ch.get("delta") or {}
                    piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                    for tc in dl.get("tool_calls") or []:     # a front end that parses tool calls out of the text
                        fn = tc.get("function") or {}
                        piece += (fn.get("name") or "") + (fn.get("arguments") or "")
                    if piece:
                        if first is None:
                            first = time.perf_counter() - t0
                        pieces += 1
                        text.append(piece)
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                if j.get("usage"):
                    usage = j["usage"]
                if j.get("timings"):
                    timings = j["timings"]
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {e.read()[:200]!r}"
    except Exception as e:                              # noqa: BLE001
        err = repr(e)[:300]
    total = time.perf_counter() - t0
    out = normalize("".join(text))
    u, t = usage or {}, timings or {}
    gen = u.get("completion_tokens") or t.get("predicted_n") or pieces
    ptoks = u.get("prompt_tokens")
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = t.get("cache_n")
    if ptoks is None and t.get("prompt_n") is not None:
        ptoks = t["prompt_n"] + (cached or 0)
    dec = round((gen - 1) / (total - first), 2) if first is not None and gen and gen > 1 and total > first else None
    pre = round(ptoks / first, 1) if first and ptoks else None
    return {"ok": err is None and first is not None, "err": err, "ttft_s": None if first is None else round(first, 4),
            "total_s": round(total, 4), "prompt_tokens": ptoks, "cached_tokens": cached, "completion_tokens": gen,
            "finish": finish, "decode_tps": dec, "prefill_tps": pre,
            "engine_decode_tps": t.get("predicted_per_second"), "engine_prefill_tps": t.get("prompt_per_second"),
            "sha": hashlib.sha256(out.encode()).hexdigest()[:16], "chars": len(out), "text": out}


# -------------------------------------------------------------------------------------------------- card + memory
def smi(*args: str) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=30).stdout


def card_used_mib(uuid: str) -> int | None:
    try:
        return int(smi(f"--id={uuid}", "--query-gpu=memory.used", "--format=csv,noheader,nounits").strip())
    except (ValueError, subprocess.SubprocessError, OSError):
        return None


def card_thermal(uuid: str) -> tuple[int | None, int | None, bool]:
    """(temperature C, SM clock MHz, thermal slowdown active) of the card now."""
    try:
        q = smi(f"--id={uuid}", "--query-gpu=temperature.gpu,clocks.sm,clocks_throttle_reasons.hw_thermal_slowdown,"
                "clocks_throttle_reasons.sw_thermal_slowdown", "--format=csv,noheader,nounits").strip().split(", ")
        return int(q[0]), int(q[1]), any(x.strip() == "Active" for x in q[2:4])
    except (ValueError, IndexError, subprocess.SubprocessError, OSError):
        return None, None, False


def card_info(uuid: str) -> dict:
    q = smi(f"--id={uuid}", "--query-gpu=name,pci.bus_id,memory.total,driver_version,clocks.max.sm",
            "--format=csv,noheader,nounits").strip().split(", ")
    keys = ("name", "pci_bus_id", "memory_total_mib", "driver", "sm_clock_max_mhz")
    d = dict(zip(keys, q))
    try:
        d["memory_total_mib"] = int(d["memory_total_mib"])
    except (KeyError, ValueError):
        pass
    return d


def card_apps(uuid: str) -> list[str]:
    out = smi("--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader")
    return [ln for ln in out.splitlines() if uuid in ln]


def tree_pids(root: int) -> list[int]:
    pids, todo = [], [root]
    while todo:
        p = todo.pop()
        pids.append(p)
        try:
            for task in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{task}/children") as f:
                    todo += [int(x) for x in f.read().split()]
        except OSError:
            pass
    return pids


def tree_rss_mib(root: int) -> tuple[float, float]:
    rss = anon = 0
    for p in tree_pids(root):
        try:
            with open(f"/proc/{p}/status") as f:
                for ln in f:
                    if ln.startswith("VmRSS:"):
                        rss += int(ln.split()[1])
                    elif ln.startswith("RssAnon:"):
                        anon += int(ln.split()[1])
        except OSError:
            pass
    return rss / 1024, anon / 1024


class Sampler(threading.Thread):
    """VRAM of the card and RSS of the engine's process tree, every `period` s; peaks per phase."""

    def __init__(self, uuid: str, pid: int, period: float = 0.5):
        super().__init__(daemon=True)
        self.uuid, self.pid, self.period = uuid, pid, period
        self.phase = "load"
        self.peaks: dict[str, dict] = {}
        self.stop_ev = threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            v = card_used_mib(self.uuid)
            rss, anon = tree_rss_mib(self.pid)
            temp, clk, hot = card_thermal(self.uuid)
            pk = self.peaks.setdefault(self.phase, {"vram_mib": 0, "rss_mib": 0.0, "anon_mib": 0.0, "temp_max_c": 0,
                                                    "sm_mhz_min": None, "thermal_slowdown_samples": 0, "samples": 0})
            pk["samples"] += 1
            pk["temp_max_c"] = max(pk["temp_max_c"], temp or 0)
            if clk is not None and (pk["sm_mhz_min"] is None or clk < pk["sm_mhz_min"]):
                pk["sm_mhz_min"] = clk
            pk["thermal_slowdown_samples"] += int(hot)
            pk["vram_mib"] = max(pk["vram_mib"], v or 0)
            pk["rss_mib"] = max(pk["rss_mib"], round(rss))
            pk["anon_mib"] = max(pk["anon_mib"], round(anon))
            self.stop_ev.wait(self.period)


# --------------------------------------------------------------------------------------------------------- config
def subst(obj, vals: dict):
    if isinstance(obj, str):
        return re.sub(r"\{(\w+)\}", lambda m: str(vals[m.group(1)]) if m.group(1) in vals else m.group(0), obj)
    if isinstance(obj, list):
        return [subst(x, vals) for x in obj]
    if isinstance(obj, dict):
        return {k: subst(v, vals) for k, v in obj.items()}
    return obj


def file_sha(path: str, cache: dict) -> str | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = f"{path}:{st.st_size}:{int(st.st_mtime)}"
    if key not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(1 << 22), b""):
                h.update(blk)
        cache[key] = h.hexdigest()[:16]
    return cache[key]


def engine_version(spec: dict, vals: dict, env: dict, cache: dict) -> dict:
    v = subst(spec.get("version") or {}, vals)
    out = {}
    for f in v.get("files", []):
        try:
            mt = datetime.datetime.fromtimestamp(os.stat(f).st_mtime, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        except OSError:
            mt = None
        out.setdefault("files", []).append({"path": f, "sha16": file_sha(f, cache), "mtime": mt})
    for g in v.get("git", []):
        r = subprocess.run(["git", "-C", g, "log", "-1", "--format=%h %cI %s"], capture_output=True, text=True)
        b = subprocess.run(["git", "-C", g, "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True)
        out.setdefault("git", []).append({"dir": g, "branch": b.stdout.strip(), "head": r.stdout.strip()[:120]})
    if v.get("cmd"):
        try:
            r = subprocess.run(v["cmd"], capture_output=True, text=True, timeout=60, env=env)
            out["cmd_out"] = " | ".join(ln.strip() for ln in (r.stdout + r.stderr).splitlines() if ln.strip())[-300:]
        except (OSError, subprocess.SubprocessError) as e:
            out["cmd_out"] = f"error: {e}"
    if v.get("note"):
        out["note"] = v["note"]
    return out


def free_port(start: int) -> int:
    for p in range(start, start + 200):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("no free port")


# ---------------------------------------------------------------------------------------------------------- runner
class Run:
    def __init__(self, args, cfg: dict):
        self.args, self.cfg = args, cfg
        self.out = Path(args.out or cfg.get("out") or "engine-bench-out")
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}-{args.model}-{args.card}" + (f"-{args.label}" if args.label else "")
        self.dir = self.out / "runs" / self.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "logs").mkdir(exist_ok=True)
        self.jsonl = self.out / "runs.jsonl"
        self.card = cfg["cards"][args.card]
        self.model = cfg["models"][args.model]
        self.suite = [s for s in (args.suite.split(",") if args.suite else SUITE_ALL) if s]
        self.think = bool(self.model.get("think", False))   # a model whose template cannot turn thinking off
        self.vcache_path = self.out / ".version-cache.json"
        try:
            self.vcache = json.loads(self.vcache_path.read_text())
        except (OSError, ValueError):
            self.vcache = {}
        self.plan_path = self.out / "plans" / f"{args.model}.json"
        self.plan = None
        if self.plan_path.exists():
            self.plan = json.loads(self.plan_path.read_text())
        (self.dir / "config.json").write_text(json.dumps({"argv": sys.argv, "config": cfg}, indent=1))

    def log(self, msg: str):
        line = f"{datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(self.dir / "run.log", "a") as f:
            f.write(line + "\n")

    def emit(self, row: dict):
        row = {"schema": SCHEMA, "run_id": self.run_id, **row}
        with open(self.jsonl, "a") as f:
            f.write(json.dumps(row) + "\n")

    # -- calibration: words per token target, once per model, kept for every later run
    def calibrate(self, base: str, model_id: str, engine: str):
        pts = []
        for words in (400, 1600):
            r = chat(base, model_id, [{"role": "user", "content": long_prompt(words, "cal")}], 1, think=self.think)
            pts.append(r.get("prompt_tokens"))
        if not all(pts) or pts[1] <= pts[0]:
            raise RuntimeError(f"calibration failed on {engine}: {pts}")
        slope = (pts[1] - pts[0]) / 1200
        overhead = pts[0] - 400 * slope
        self.plan = {"calibrated_on": engine, "tokens_per_word": round(slope, 4), "overhead": round(overhead, 1),
                     "words": {k: int((v - overhead) / slope) for k, v in PROMPT_TARGETS.items()},
                     "date": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        self.plan_path.parent.mkdir(parents=True, exist_ok=True)
        self.plan_path.write_text(json.dumps(self.plan, indent=1))
        self.log(f"  prompt plan calibrated on {engine}: {self.plan['tokens_per_word']} tokens/word -> {self.plan['words']}")

    def items(self):
        """(item_id, suite, rep, messages, max_tokens) in the order they are sent."""
        reps = self.args.reps
        for s in self.suite:
            if s == "chat":
                for rep in range(reps):
                    for i, p in enumerate(CHAT_PROMPTS):
                        yield f"chat-q{i}", s, rep, [{"role": "user", "content": p}], CHAT_MAX_TOKENS
            elif s == "decode":
                for rep in range(reps):
                    yield "decode", s, rep, [{"role": "user", "content": DECODE_PROMPT}], DECODE_MAX_TOKENS
            elif s in PROMPT_TARGETS:
                words = self.plan["words"][s]
                for rep in range(reps):
                    yield f"{s}-r{rep}", s, rep, [{"role": "user", "content": long_prompt(words, f"{s} r{rep}")}], PROMPT_MAX_TOKENS
            elif s == "agent":
                for rep in range(reps):
                    for t in range(AGENT_TURNS + 1):
                        yield f"agent-r{rep}-t{t}", s, rep, agent_messages(t, rep), AGENT_MAX_TOKENS
            else:
                raise SystemExit(f"unknown suite item {s}")

    def engine_vals(self, name: str, spec: dict, port: int, workdir: Path) -> dict:
        total = self.card_total
        budget = self.args.vram_budget_mib
        vals = {"gguf": self.model["gguf"], "port": port, "ctx": self.args.ctx or self.model.get("ctx", 20480),
                "threads": self.args.threads or self.cfg.get("threads", 8), "uuid": self.card["uuid"],
                "numa": self.card["numa"], "workdir": str(workdir), "tokenizer_dir": self.model.get("tokenizer_dir", ""),
                "card_total_mib": total, "vram_budget_mib": budget or total,
                "vram_reserve_mib": max(256, total - budget) if budget else 512, "engine": name}
        vals.update(self.cfg.get("vars", {}))
        vals.update(spec.get("vars", {}))
        vals.update(self.card.get("vars", {}))           # the node's own paths (binaries, libraries) for this card
        vals.update(self.model.get("vars", {}))
        if budget:
            vals.update((self.model.get("budget_vars") or {}).get(str(budget), {}))
        for kv in self.args.var or []:
            k, _, v = kv.partition("=")
            vals[k] = v
        # vars may refer to each other once ({exe} inside {bin_dir}/...)
        return {k: subst(v, vals) if isinstance(v, str) else v for k, v in vals.items()}

    def run_engine(self, name: str):
        spec = self.cfg["engines"][name]
        uuid = self.card["uuid"]
        base_row = {"type": "session", "think": self.think, "engine": name, "ours": bool(spec.get("ours")), "model": self.args.model,
                    "card": self.args.card, "uuid": uuid, "vram_budget_mib": self.args.vram_budget_mib, "scraper": "off",
                    "label": self.args.label, "host": socket.gethostname()}
        archs = spec.get("archs", ["*"])
        if "*" not in archs and self.model.get("arch") not in archs:
            self.log(f"{name}: skipped, it does not load arch {self.model.get('arch')}")
            self.emit({**base_row, "skipped": f"does not load arch {self.model.get('arch')}"})
            return
        if spec.get("budget_only") and not self.args.vram_budget_mib:
            self.log(f"{name}: skipped, it is a VRAM-budget arm and no --vram-budget-mib was given")
            self.emit({**base_row, "skipped": "budget-only arm"})
            return
        if self.args.vram_budget_mib and not spec.get("budget"):
            self.log(f"{name}: skipped, no VRAM-budget knob in its config entry")
            self.emit({**base_row, "skipped": "no VRAM budget knob"})
            return
        used, apps = card_used_mib(uuid), card_apps(uuid)
        if used is None or used >= 64 or apps:
            self.log(f"{name}: card {self.args.card} busy ({used} MiB, {apps}): not starting")
            self.emit({**base_row, "skipped": f"card busy {used} MiB"})
            return
        workdir = self.dir / "work" / name
        workdir.mkdir(parents=True, exist_ok=True)
        port = free_port(int(self.cfg.get("port_base", 18700)))
        vals = self.engine_vals(name, spec, port, workdir)
        env = dict(os.environ)
        env.pop("NAUTIBURN_SCRAPE_DIR", None)
        env.update(SCRAPER_ENV_OFF)
        env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid})
        env.update({k: str(v) for k, v in subst(spec.get("env", {}), vals).items()})
        cmd = subst(spec["cmd"], vals)
        if self.args.vram_budget_mib:
            b = spec["budget"]
            cmd += subst(b.get("args", []), vals)
            env.update({k: str(v) for k, v in subst(b.get("env", {}), vals).items()})
        for fname, content in (spec.get("files") or {}).items():
            body = subst(content, vals)
            (workdir / fname).write_text(json.dumps(body, indent=1) if not isinstance(body, str) else body)
        numa = ["numactl", f"--cpunodebind={self.card['numa']}", f"--membind={self.card['numa']}"] if self.card.get("numa") is not None else []
        full = numa + cmd
        version = engine_version(spec, vals, env, self.vcache)
        self.vcache_path.write_text(json.dumps(self.vcache))
        knobs = {k: v for k, v in env.items() if k.startswith(("LB_", "STRATA_", "GGML_", "LLAMA_", "CUDA_", "NAUTIBURN"))}
        logf = open(self.dir / "logs" / f"{name}.log", "w")
        self.log(f"{name}: starting on {self.args.card} ({uuid[:12]}) port {port}: {' '.join(full)[:300]}")
        t0 = time.time()
        proc = subprocess.Popen(full, env=env, cwd=str(workdir), stdout=logf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        sampler = Sampler(uuid, proc.pid)
        sampler.start()
        base = f"http://127.0.0.1:{port}"
        session = {**base_row, "version": version, "cmd": full, "env_knobs": knobs, "port": port,
                   "load1_start": os.getloadavg()[0]}
        try:
            model_id = self.wait_ready(base, proc, spec, float(self.args.ready_timeout))
            session["load_s"] = round(time.time() - t0, 1)
            time.sleep(1.0)
            session["vram_after_load_mib"] = card_used_mib(uuid)
            sampler.phase = "suite"
            self.log(f"{name}: ready in {session['load_s']} s as '{model_id}', {session['vram_after_load_mib']} MiB on the card")
            warm = chat(base, model_id, [{"role": "user", "content": "Say hello in five words."}], 16, think=self.think)
            session["cold"] = {k: warm.get(k) for k in ("ok", "err", "ttft_s", "total_s", "decode_tps", "completion_tokens")}
            if not warm["ok"]:
                raise RuntimeError(f"warm-up request failed: {warm['err']}")
            if self.plan is None and any(s in PROMPT_TARGETS for s in self.suite):
                self.calibrate(base, model_id, name)
            n_ok = n_err = 0
            fails_in_row: dict[str, int] = {}
            for item, suite, rep, msgs, mt in self.items():
                long_failed = any(fails_in_row.get(k, 0) >= 2 for k in PROMPT_TARGETS)
                larger = (suite in PROMPT_TARGETS) or (suite == "agent" and not item.endswith("-t0"))
                if fails_in_row.get(suite, 0) >= 2 or (long_failed and larger):
                    # two failures in a row skip the rest of that suite; a long-prompt suite that failed twice also
                    # skips every other long prompt (an engine that cannot hold 2k will not hold 16k)
                    self.emit({"type": "request", "engine": name, "model": self.args.model, "card": self.args.card,
                               "item": item, "suite": suite, "rep": rep, "max_tokens": mt, "ok": False,
                               "err": "skipped: earlier long prompts failed twice", "label": self.args.label})
                    n_err += 1
                    continue
                r = chat(base, model_id, msgs, mt, think=self.think)
                fails_in_row[suite] = 0 if r["ok"] else fails_in_row.get(suite, 0) + 1
                text = r.pop("text")
                row = {"type": "request", "engine": name, "model": self.args.model, "card": self.args.card,
                       "item": item, "suite": suite, "rep": rep, "max_tokens": mt, **r,
                       "text_head": text[:160], "label": self.args.label}
                self.texts.setdefault(name, {}).setdefault(item, text)
                self.emit(row)
                if r["ok"]:
                    n_ok += 1
                else:
                    n_err += 1
                    self.log(f"  {item} rep {rep}: ERROR {r['err']}")
                if suite != "chat" or rep == 0:
                    self.log(f"  {item:14s} rep {rep}: ttft {r['ttft_s']} s, prompt {r['prompt_tokens']} "
                             f"(cached {r['cached_tokens']}), gen {r['completion_tokens']}, "
                             f"prefill {r['prefill_tps']} tok/s, decode {r['decode_tps']} tok/s, sha {r['sha']}")
                if n_err >= 3 and n_ok == 0:
                    raise RuntimeError("three failed requests and none worked")
            session.update(requests_ok=n_ok, requests_err=n_err)
        except KeyboardInterrupt as e:
            session["error"] = f"interrupted ({e})"
            self.interrupted = True
        except Exception as e:                          # noqa: BLE001
            session["error"] = repr(e)[:400]
            self.log(f"{name}: FAILED: {e}")
            try:
                with open(self.dir / "logs" / f"{name}.log") as f:
                    tail = f.readlines()[-6:]
                session["log_tail"] = [ln.rstrip()[:200] for ln in tail]
            except OSError:
                pass
        finally:
            sampler.stop_ev.set()
            sampler.join(timeout=5)
            session["peaks"] = sampler.peaks
            session["vram_peak_mib"] = max((p["vram_mib"] for p in sampler.peaks.values()), default=None)
            session["rss_peak_mib"] = max((p["rss_mib"] for p in sampler.peaks.values()), default=None)
            session["anon_peak_mib"] = max((p["anon_mib"] for p in sampler.peaks.values()), default=None)
            su = sampler.peaks.get("suite", {})
            session["temp_max_c"] = su.get("temp_max_c")
            session["thermal_slowdown_pct"] = round(100 * su.get("thermal_slowdown_samples", 0) / max(1, su.get("samples", 0)), 1)
            session["load1_end"] = os.getloadavg()[0]
            self.stop(proc)
            logf.close()
            left = None
            for _ in range(60):
                left = card_used_mib(uuid)
                if left is not None and left < 64:
                    break
                time.sleep(1)
            session["vram_left_after_stop_mib"] = left
            session["wall_s"] = round(time.time() - t0, 1)
            self.emit(session)
            self.sessions.append(session)
            self.log(f"{name}: stopped; card back to {left} MiB; peak VRAM {session['vram_peak_mib']} MiB, "
                     f"RSS {session['rss_peak_mib']} MiB")

    def wait_ready(self, base: str, proc, spec: dict, timeout: float) -> str:
        t0 = time.time()
        path = spec.get("ready", "/v1/models")
        while time.time() - t0 < timeout:
            if proc.poll() is not None:
                raise RuntimeError(f"engine exited with {proc.returncode} during load")
            try:
                st, body = http_get(base, path, timeout=5)
                if st == 200:
                    st2, b2 = http_get(base, "/v1/models", timeout=10)
                    data = json.loads(b2).get("data") or []
                    if data:
                        return data[0].get("id") or "model"
            except Exception:                           # noqa: BLE001
                pass
            time.sleep(2)
        raise RuntimeError(f"not ready after {timeout:.0f} s")

    @staticmethod
    def stop(proc):
        """SIGINT to the engine's process group and every process of its tree (a front end may start its engine in a
        session of its own), SIGKILL whatever is left after 30 s."""
        pids = tree_pids(proc.pid)
        for sig in (signal.SIGINT, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except OSError:
                pass
            for p in pids:
                try:
                    os.kill(p, sig)
                except OSError:
                    pass
            for _ in range(30):
                if proc.poll() is not None and not any(os.path.exists(f"/proc/{p}") and p != proc.pid for p in pids):
                    break
                time.sleep(1)
            else:
                continue
            break
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass

    def go(self):
        self.texts: dict[str, dict] = {}
        self.interrupted = False
        self.sessions: list[dict] = []
        self.card_total = card_info(self.card["uuid"]).get("memory_total_mib") or 16384
        self.log(f"run {self.run_id}: model {self.args.model} ({self.model['gguf']}), card {self.args.card} "
                 f"{card_info(self.card['uuid'])}, engines {self.args.engines}, suite {self.suite}, reps {self.args.reps}, "
                 f"VRAM budget {self.args.vram_budget_mib or 'none'}; scraper off")
        for name in self.args.engines.split(","):
            self.run_engine(name.strip())
            if self.interrupted:
                self.log("interrupted: the remaining engines are not run")
                break
        (self.dir / "texts.json").write_text(json.dumps(self.texts, indent=1))
        write_table(self.out, self.run_id, self.cfg.get("reference", "llama.cpp"))
        self.log(f"results: {self.dir / 'RESULTS.md'}  rows: {self.jsonl}")


# ----------------------------------------------------------------------------------------------------------- table
def med(xs):
    v = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(v), 2) if v else None


def f(x, d=1):
    if x is None:
        return "-"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def prefix_share(a: str, b: str) -> float:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n / max(1, max(len(a), len(b)))


def write_table(out: Path, run_id: str, reference: str, merge: list[str] | None = None, dest: Path | None = None):
    """RESULTS.md of one run, or of several (`merge`: run ids whose engine sessions join the table; a later session of
    the same engine name replaces an earlier one)."""
    ids = [run_id] + list(merge or [])
    rows = [json.loads(ln) for ln in open(out / "runs.jsonl") if any(f'"run_id": "{i}"' in ln for i in ids)]
    last = {}
    for r in rows:
        if r["type"] == "session":
            last[r["engine"]] = r["run_id"]
    rows = [r for r in rows if last.get(r.get("engine")) == r["run_id"]]
    reqs = [r for r in rows if r["type"] == "request"]
    sess = [r for r in rows if r["type"] == "session"]
    rdir = out / "runs" / run_id
    texts = {}
    for i in ids:
        try:
            for e, t in json.loads((out / "runs" / i / "texts.json").read_text()).items():
                if last.get(e) == i:
                    texts[e] = t
        except (OSError, ValueError):
            pass
    if merge:
        run_id = " + ".join(ids)
    engines = [s["engine"] for s in sess]
    ref = reference if reference in texts else (engines[0] if engines else None)
    L = [f"# Engine bench {run_id}", "",
         "Every number below was **measured** in this run by tools/engine_bench.py (no estimates). NautiBurn scraper OFF in "
         "every engine. Greedy (temperature 0), identical request texts. Prefill tok/s = prompt tokens / "
         "client time to first token (engine's own figure in brackets when it reports one); decode tok/s = (tokens-1) / "
         "(total - TTFT), client side. Medians over reps. Thinking off unless the model line says think=True (a template "
         "with no off switch); <think> tags are stripped before output shas are compared.", ""]
    if sess:
        s0 = sess[0]
        L += [f"model `{s0['model']}`, card `{s0['card']}` ({s0['uuid'][:12]}), VRAM budget "
              f"{s0.get('vram_budget_mib') or 'none (whole card)'}, host {s0.get('host')}, label {s0.get('label')}, "
              f"think={s0.get('think', False)}", ""]
    hdr = ("| engine | ours | load s | VRAM load / peak MiB | RSS peak MiB (anon) | chat dec tok/s | chat TTFT s | "
           "decode-512 tok/s | p2k prefill | p8k prefill | p16k prefill | agent turn TTFT s | agent cache reuse % | max C / thermal slowdown % of suite | "
           f"sha = {ref} | text prefix agree % | self-consistent |")
    L += [hdr, "|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|"]
    for s in sess:
        e = s["engine"]
        if s.get("skipped"):
            L.append(f"| {e} | {'yes' if s.get('ours') else 'no'} | skipped: {s['skipped']} |" + " |" * 14)
            continue
        R = [r for r in reqs if r["engine"] == e and r["ok"]]

        def g(suite, key):
            return med(r[key] for r in R if r["suite"] == suite)

        def pf(suite):
            c, e2 = g(suite, "prefill_tps"), g(suite, "engine_prefill_tps")
            return "-" if c is None else (f"{c:.0f}" + (f" [{e2:.0f}]" if e2 else "") + f" @{g(suite, 'prompt_tokens'):.0f}")
        ag = [r for r in R if r["suite"] == "agent" and not r["item"].endswith("-t0")]
        reuse = None
        if ag and any(r.get("cached_tokens") is not None for r in ag):
            reuse = 100 * sum(r.get("cached_tokens") or 0 for r in ag) / max(1, sum(r.get("prompt_tokens") or 0 for r in ag))
        same = tot = 0
        shares = []
        if ref and e != ref:
            for item, t in (texts.get(e) or {}).items():
                rt = (texts.get(ref) or {}).get(item)
                if rt is None:
                    continue
                tot += 1
                same += int(t == rt)
                shares.append(prefix_share(t, rt))
        by_item = {}
        for r in R:
            by_item.setdefault(r["item"], set()).add(r["sha"])
        selfc = sum(1 for v in by_item.values() if len(v) == 1)
        err = f" ERROR {s.get('error')}" if s.get("error") else ""
        L.append("| " + " | ".join([
            e + err, "yes" if s.get("ours") else "no", f(s.get("load_s")),
            f"{f(s.get('vram_after_load_mib'))} / {f(s.get('vram_peak_mib'))}",
            f"{f(s.get('rss_peak_mib'))} ({f(s.get('anon_peak_mib'))})",
            f(g("chat", "decode_tps")), f(g("chat", "ttft_s"), 3), f(g("decode", "decode_tps")),
            pf("p2k"), pf("p8k"), pf("p16k"), f(med(r["ttft_s"] for r in ag), 3), f(reuse),
            f"{f(s.get('temp_max_c'))} / {f(s.get('thermal_slowdown_pct'))}" + (" THROTTLED" if (s.get('thermal_slowdown_pct') or 0) > 0 else ""),
            "ref" if e == ref else f"{same}/{tot}", "ref" if e == ref else f(100 * statistics.mean(shares) if shares else None),
            f"{selfc}/{len(by_item)}"]) + " |")
    L += ["", "## Versions and commands", ""]
    for s in sess:
        if s.get("skipped"):
            continue
        L.append(f"- **{s['engine']}**: `{json.dumps(s.get('version'))[:600]}`")
        L.append(f"  - cmd: `{' '.join(s.get('cmd') or [])[:700]}`")
        L.append(f"  - knobs: `{json.dumps(s.get('env_knobs'))[:500]}`; load1 {s.get('load1_start')} -> {s.get('load1_end')}; "
                 f"card after stop {s.get('vram_left_after_stop_mib')} MiB; requests ok {s.get('requests_ok')} err {s.get('requests_err')}")
    L += ["", "## Per-item detail (median over reps)", "", "| engine | item | prompt tok | gen tok | TTFT s | prefill tok/s | decode tok/s | finish | sha (rep 0) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for e in engines:
        items = []
        for r in reqs:
            if r["engine"] == e and r["item"] not in items:
                items.append(r["item"])
        for it in items:
            rr = [r for r in reqs if r["engine"] == e and r["item"] == it and r["ok"]]
            if not rr:
                L.append(f"| {e} | {it} | failed | | | | | | |")
                continue
            L.append(f"| {e} | {it} | {f(med(r['prompt_tokens'] for r in rr))} | {f(med(r['completion_tokens'] for r in rr))} | "
                     f"{f(med(r['ttft_s'] for r in rr), 3)} | {f(med(r['prefill_tps'] for r in rr))} | "
                     f"{f(med(r['decode_tps'] for r in rr))} | {rr[0].get('finish')} | {rr[0]['sha']} |")
    (dest or rdir / "RESULTS.md").write_text("\n".join(L) + "\n")


def _stop_signal(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main():
    # a background job starts with SIGINT ignored; SIGTERM would kill us without stopping the engine: both now unwind
    # through run_engine's cleanup, which stops the engine and checks the card is empty
    signal.signal(signal.SIGINT, _stop_signal)
    signal.signal(signal.SIGTERM, _stop_signal)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--card")
    ap.add_argument("--engines")
    ap.add_argument("--suite", help="comma list from " + ",".join(SUITE_ALL))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--vram-budget-mib", type=int, default=0)
    ap.add_argument("--var", action="append", help="k=v placeholder override")
    ap.add_argument("--label")
    ap.add_argument("--out")
    ap.add_argument("--ready-timeout", default=1200)
    ap.add_argument("--table", help="rebuild RESULTS.md of this run dir")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--merge", help="with --table: comma list of more run ids to join into the table")
    ap.add_argument("--dest", help="with --table: write the table here instead of <run>/RESULTS.md")
    a = ap.parse_args()
    if a.table:
        d = Path(a.table)
        dest = Path(a.dest) if a.dest else None
        write_table(d.parent.parent, d.name, a.reference or "llama.cpp", a.merge.split(",") if a.merge else None, dest)
        print(dest or d / "RESULTS.md")
        return
    if not (a.config and a.model and a.card and a.engines):
        ap.error("--config, --model, --card and --engines are needed")
    cfg = json.loads(Path(a.config).read_text())
    Run(a, cfg).go()


if __name__ == "__main__":
    main()
