"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine strata --config strata.json --port 8080   (the real engine, resident)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Image generation (optional, when the config has an "images" section): POST /v1/images/generations (OpenAI's shape,
plus seed and steps) runs stable-diffusion.cpp's sd-cli for Qwen-Image-2.1-Turbo, one job at a time on the GPU the
text engine uses (serve/images.py).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true`; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `strata-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.
A request whose prompt alone does not fit the engine's context is REJECTED with 400, never truncated.  When the prompt
fits but prompt plus max tokens does not (Claude Code asks for 32000, the Harness for 16384), max tokens is shortened to
the room left (less CTX_SLACK) and the thinking budget follows it; `--no-fit-max-tokens` / `"fit_max_tokens": false`
brings back the strict 400 of llama.cpp.  The opt-in `truncate_middle` setting can trim an oversized text prompt
while keeping its beginning and ending.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import array
import contextlib
import collections
import base64
import hashlib
import hmac
import codecs
import json
import math
import os
import platform
import queue
import re
import select
import signal
import socket
import socketserver
import struct
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unicodedata
import urllib.request
import uuid
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit, unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve.server_parts.anthropic_api import (  # noqa: F401  (moved unchanged, file split)
    anthropic_collect,
)
from serve.server_parts.base import (  # noqa: F401  (moved unchanged, file split)
    ANSWER_RESERVE_MIN,
    ANSWER_ROOM_MIN_CAP,
    COALESCE_BURST_MS,
    COALESCE_MIN_REQS,
    COALESCE_PREFILL,
    COALESCE_TOKENS,
    COALESCE_WAIT_MS,
    CTX_SLACK,
    ContextOverflow,
    EFFORT_TEXT,
    EFFORT_TURN,
    ENGINE_SILENCE_S,
    FIT_MIN_ROOM,
    HIGH_EFFORT,
    HOLD_KEY,
    IMAGE_PAD,
    IM_END,
    KEEPALIVE_S,
    LEFTOVER_SETTLE_S,
    LOOPBACK_NAMES,
    LOOP_CHECK_EVERY,
    LOOP_COVERAGE,
    LOOP_HISTORY_WORDS,
    LOOP_TAIL_CHARS,
    LOOP_TAIL_PERIOD,
    LOW_EFFORT,
    PAR_COUNTERS,
    PICTURE_FORMATS,
    PP_CHUNK_MAX,
    PP_FLOOR_TOK_S,
    PP_SLACK,
    RATE_MIN_SPAN_S,
    RATE_WINDOW_S,
    REASONING_CLOSE,
    REASONING_WRAP_UP,
    REPEAT_STOP_TOKENS,
    SESSION_WAIT_MAX_S,
    STALL_CPU_EPS_S,
    STALL_IO_EPS_B,
    V1_V1_ALIASES,
    VISION_START,
    _timeout_env,
    engine_frozen,
    fit_floor,
    focused_recovery_prompt,
    listen_problem,
    reasoning_repeat_coverage,
    rttime_limit_note,
    write_temporary,
)
from serve.server_parts.core import (  # noqa: F401  (moved unchanged, file split)
    Detokenizer,
    NO_LINE,
    OPENAI_MAX_STOP,
    SPLIT_REFUSED_FEATURES,
    StopMatcher,
    TOOL_RETRY_MIN_ROOM,
    ToolMarkupHold,
    _MARKUP_OPENER,
    _WIN_DEVICES,
    _line_start,
    add_carry,
    allowed_ids,
    answer_speed,
    batch_slots_on,
    carry_leg,
    closest_declared,
    dead_markup_tail,
    markup_names,
    prefill_leg_stats,
    prompt_tokens_seen,
    request_stats,
    request_timings,
    slot_filename_problem,
    slot_save_dir,
    stop_strings,
    token_limit,
    tool_retry_note,
    top_logprobs,
)
from serve.server_parts.end_tokens import (  # noqa: F401  (moved unchanged, file split)
    end_token_ids,
)
from serve.server_parts.vision_shm import (
    VisionShmEntry,
    VisionShmIn,
    VisionShmRef,
    next_shm_name,
    shm_available,
    shm_enabled,
    write_mixed_temporary,
)
from serve.server_parts.engines import (  # noqa: F401  (moved unchanged, file split)
    ByteTokenizer,
    ClientGone,
    DRAFT_COSTS_DEFAULT_PLATFORMS,
    DRAFT_HEAD_FAIL,
    DRAFT_HEAD_HINT,
    ENGINE_REQUEST,
    Engine,
    EngineClosing,
    EngineDied,
    EngineNonFinite,
    EngineSilent,
    EngineStarting,
    EngineStuck,
    FATAL_PREFIXES,
    GpuBusy,
    HIP_IGPU_ARCHS,
    HOOK_REASON_MAX,
    ModelBusy,
    PAGE_CSP,
    PARALLEL_MAX,
    QueueCancelled,
    QueueWaitExpired,
    SPLIT_MAX_LANES,
    ServerStopping,
    SessionRefused,
    TRANSIENT_START_MARKS,
    VisionNoRoom,
    _BTRACE,
    _POOL_CORES_OK,
    _RequestOwned,
    _VISION_ARCH_SIGNS,
    _WIN_CRASH,
    _dir_writable,
    _echoing,
    _engine_texts,
    _gpu_numbers,
    btrace,
    card_note,
    card_roles_lines,
    conversation_cache_view,
    conversation_slots,
    cpu_isa_words,
    died_note,
    draft_costs_default,
    draft_costs_dir,
    engine_arch_note,
    engine_binary,
    engine_crashed,
    engine_exit_words,
    engine_has_text,
    engine_silence_s,
    experts_loading_words,
    gpu_all_off,
    gpu_list,
    gpu_roles_active,
    gpu_speed_scores,
    hip_no_card_message,
    hip_speed_scores,
    hook_echo,
    hook_reason,
    hook_text,
    igpu_cards,
    layer_split_of,
    layer_split_value,
    learned_profile_args,
    monitored_gpu,
    network_path,
    own_path_context_warning,
    parallel_args,
    parallel_flag_conflicts,
    parallel_slots,
    parse_batch_window_sample,
    parse_engine_stage_line,
    parse_hip_devices,
    parse_stage_in_flight_sample,
    pick_hip_devices,
    pool_cores_args,
    profile_shape,
    read_engine_stage_log,
    sh_stream_warning,
    start_exit_note,
    start_failure_hint,
    start_log_marks,
    start_log_tail,
    start_log_text,
    unload_wait,
    helper_gpus,
    visible_device_order,
    vision_log_size,
    vision_log_tail,
    vision_start_error,
)
from serve.server_parts.http_api import (  # noqa: F401  (moved unchanged, file split)
    BadBody,
    CARD_PENALTIES,
    DESKTOP_FREE_MIB,
    DESKTOP_RESERVE_MIB,
    FAMILY_MODEL_NAMES,
    FAULTHANDLER_OFF,
    MODEL_CARD_SAMPLING,
    READER_NEEDS_MIB,
    SAMPLING_ALIASES,
    SHARED_KEYS,
    SPLIT_KEYS,
    Server,
    VISION_ON_DEMAND_BY_DEFAULT,
    VISION_RESERVE_MIB,
    _ON_DEMAND_NOT_WITH,
    _component_exe,
    _history_call_names,
    _is_ip,
    _name_in,
    allowed_hosts_of,
    anthropic_error_type,
    api_key_of,
    apply_saved_tuning,
    arm_faulthandler,
    asks_greedy,
    check_request_sampling,
    clean_shared_defaults,
    default_model_name,
    desktop_vram_note,
    explicit_no_key,
    host_allowed,
    host_name,
    key_list,
    key_matches,
    lift_reasoning_effort_arg,
    linux_desktop,
    load_shared_settings,
    model_card_sampling,
    open_server_warning,
    origin_allowed,
    origins_of,
    parse_config_text,
    read_config,
    request_asks_sampling,
    sampling_defaults_from_config,
    split_joined_args,
    tool_call_recovery_setting,
    undeclared_tool_calls_setting,
    warn_budget_over_ram,
    warn_tight_ram,
    with_component_engine,
    with_current_reader,
    with_history_tools,
)
from serve.server_parts.openai_api import (  # noqa: F401  (moved unchanged, file split)
    LPLines,
    LogprobEntries,
    PP_DONE_TAIL,
    _is_json,
    _same_json,
    _structured_logprobs,
    _with_reasoning,
    logprob_span,
    openai_collect,
)
from serve.frontend import (CALL_END, CALL_START, FUNC_END, FUNC_START, THINK_END, ChatTemplate, Event, OutputParser,  # noqa: E402
                            InklingOutputParser, INK_END, INK_MSG, INK_TEXT_OPEN, inkling_forced_call,
                            parser_for_template, anthropic_to_messages, anthropic_tools, _filter_empty_turns, _text_of,
                            forced_call, gemma_model_turn, images_of, literal_tags, mark_think_literals, openai_to_messages, require_messages,
                            tool_choice_of, unmark_think_literals)
try:
    from serve import _fast_stream as _FAST_STREAM_MOD
except ImportError:
    _FAST_STREAM_MOD = None


def _fast_stream():
    if _FAST_STREAM_MOD is None or os.environ.get("STRATA_FAST_STREAM", "1") == "0":
        return None
    return _FAST_STREAM_MOD


def _freeze_val(v):
    if isinstance(v, dict):
        return (
            "dict",
            tuple(
                (_freeze_val(k), _freeze_val(val))
                for k, val in sorted(v.items(), key=lambda kv: (kv[0].__class__.__qualname__, repr(kv[0])))
            ),
        )
    if isinstance(v, list):
        return ("list", tuple(_freeze_val(x) for x in v))
    if isinstance(v, tuple):
        return ("tuple", tuple(_freeze_val(x) for x in v))
    if isinstance(v, (set, frozenset)):
        return (type(v), tuple(sorted((_freeze_val(x) for x in v), key=repr)))
    try:
        hash(v)
        return (type(v), v)
    except TypeError:
        return (type(v), repr(v))
from serve.mcp import McpCancelled, hub_from_config, resolve_image_results  # noqa: E402
from serve import appendlog  # noqa: E402
from serve import runconfig  # noqa: E402
from serve import models as registry  # noqa: E402
from serve.model_gate import Cancelled, ModelGate  # noqa: E402
from serve import expert_heat  # noqa: E402
from serve import commit_limit  # noqa: E402
from serve import oomd_pacer  # noqa: E402
from serve import lastrun  # noqa: E402
from serve import hy4_kind  # noqa: E402
from serve import hy4_dialect  # noqa: E402
from serve.webfiles import subtree_file as web_subtree_file  # noqa: E402
from strata_control import engine_component  # noqa: E402
from strata_control import tls  # noqa: E402
from strata_control.childenv import arena_env, limit_own_arenas, quiet_crash_env  # noqa: E402
from strata_control import reader_room  # noqa: E402

def _install_tls() -> None:
    """tls.install() (#3722: image URLs and tool servers over HTTPS are checked against the operating system's certificates),
    without the HTTP libraries it would load.  truststore.inject_into_ssl() imports urllib3 and requests to patch their own SSL
    contexts, about 110 modules and 11 MiB that stayed in every server: the server uses neither.  Names set to None in sys.modules
    make those imports fail, which truststore takes as "not installed"; they are taken out again after, so a later import works,
    with an SSL context made from the already replaced ssl.SSLContext.  A library loaded before this is patched as before."""
    held = [name for name in ("urllib3", "requests") if name not in sys.modules]
    for name in held:
        sys.modules[name] = None  # type: ignore[assignment]
    try:
        tls.install()
    finally:
        for name in held:
            if sys.modules.get(name, 0) is None:
                del sys.modules[name]


_install_tls()
from strata_control import hipblaslt_tuning  # noqa: E402
from strata_control import speed_switches  # noqa: E402
from strata_control import vision_reader  # noqa: E402
from strata_control import draft_layer  # noqa: E402
from strata_control import drafting  # noqa: E402
from strata_control import vram_fit  # noqa: E402
from strata_control import user_args  # noqa: E402
from strata_control import gpu_roles  # noqa: E402
from serve import ready as ready_file  # noqa: E402
from serve import owner_guard  # noqa: E402
from serve import launch_identity  # noqa: E402
from serve import logit_bias as bias_api  # noqa: E402
from serve import lifeline  # noqa: E402
from serve.structured import StructuredOutputError, prepare_format, validated_json, extract_json  # noqa: E402
from serve import responses as responses_api  # noqa: E402
from serve.responses import ResponsesError, error_body as responses_error_body  # noqa: E402
from serve import images as images_api  # noqa: E402


def popen(what: str, args: list, role: str = "engine", **kw):
    """#735: subprocess.Popen, but Windows' refusal to start a program (WinError 4551, or 1260 when a policy blocks it:
    Smart App Control on a clean Windows 11 blocks an exe that is not signed) is said in words instead of a bare
    OSError.  On Windows the program gets no console window of its own (as serve/mcp.py's servers): a server started
    without a console (pythonw, a service, a launcher that hides it) would otherwise open one for the engine and one
    for the image encoder; their output goes through pipes and the log either way."""
    if os.name == "nt":
        kw.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        return lifeline.popen(args, role, **kw)       # a child that cannot outlive this server (serve/lifeline.py)
    except OSError as e:
        if getattr(e, "winerror", None) in (4551, 1260):
            raise OSError(f"Windows blocked {what} ({args[0]}): Smart App Control, or an application-control policy, does "
                          "not let a program that is not signed run. Turn Smart App Control off (Windows Security > App "
                          "& browser control > Smart App Control settings), or - for the image encoder only - run setup "
                          "with --vision no (see docs/TROUBLESHOOTING.md)") from e
        raise


# How long close() gives the engine at each step of ending it (seconds). Module values so that a test can shorten them.
ENGINE_QUIT_WAIT_S, ENGINE_TERM_WAIT_S, ENGINE_KILL_WAIT_S = 20, 5, 20


def end_leftover_engines(exe: str) -> None:
    """Before an engine starts: end the ones a lost server left running (strata_control/procs.py). Only a process
    this install recorded whose starter is gone, or an orphan of exactly this executable running --serve, and only
    after its PID, start time and command line are checked again at the moment of the signal. Never raises.
    #4051: the new engine is not started while the old one still holds its memory (tens of GB take longer than the
    10 s this used to wait): a 40 GiB arena loaded beside 50 GiB the old engine had not returned put a 60 GiB PC into
    memory reclaim for good.  One still there after LEFTOVER_SETTLE_S is said in plain words, and the start goes on
    (the engine waits for the RAM itself and warns; nothing is refused)."""
    if os.environ.get("STRATA_KEEP_LEFTOVERS") == "1":
        return
    try:
        from strata_control import procs
        say = lambda text: print(text, flush=True)        # noqa: E731
        stuck = [r["pid"] for r in procs.end_leftovers(say=say, settle=LEFTOVER_SETTLE_S)["stuck"]]
        stuck += [r["pid"] for r in procs.end_orphans(exe, say=say, settle=LEFTOVER_SETTLE_S) if r["outcome"] == "stuck"]
        if stuck:
            print(f"[strata] WARNING: the engine from an earlier run (process {', '.join(map(str, stuck))}) was told to stop "
                  f"but still holds its memory after {LEFTOVER_SETTLE_S:.0f} s. Starting the next one now can leave this PC "
                  "short of RAM and very slow: wait until that process is gone (it is shown by `ps`/Task Manager), "
                  "or restart the PC if it does not go.", flush=True)
    except Exception as e:  # noqa: BLE001 - a failed check must not stop a start
        print(f"[strata] could not check for engines left by an earlier run: {type(e).__name__}", flush=True)


def combined_embeddings_path(vision_dir: Path, nbytes: int) -> Path:
    """#874: where one request's combined image-embeddings file goes.  Every request with images rewrites it (it is
    deleted after the request), which on a disk is steady heavy writing: on Linux it goes to /dev/shm when that has
    room (the engine reads it back at once), on Windows the file is opened short-lived (the cache is not forced out
    to the drive).  Anywhere else, or when /dev/shm is too small (Docker's default is 64 MB), it stays in the encoder's
    own directory, as before."""
    name = f"req-{uuid.uuid4().hex[:12]}.sve"
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free > 2 * nbytes + (16 << 20):
                return shm / f"strata-vision-{os.getpid()}-{name}"
        except OSError:
            pass
    return Path(vision_dir) / name


QUEUE_BEAT_S = 10.0         # a request waiting for the single turn sends a keep-alive this often (#1619)
# The tokens that open a chat turn in each call format's template.  The last one in a prompt begins the reply's
# turn: strata-poly keeps a checkpoint there (turn_at), which the chat's next request goes on from.  The second one
# ends the first turn: the system prompt with the tools, which "warm_start" keeps.
TURN_OPENERS = {"function": ("<|im_start|>",), "gemma": ("<|turn>",),
                "glm": ("<|system|>", "<|developer|>", "<|user|>", "<|assistant|>", "<|observation|>"),
                "dsml": ("<｜User｜>", "<｜Assistant｜>"), "lfm2": ("<|im_start|>",),
                "inkling": ("<|message_system|>", "<|message_user|>", "<|message_tool|>", "<|message_model|>")}
# A model whose turns are not its call format's: Laguna writes GLM's calls, and of its turn tags only <assistant> is
# one token (<system>, <user> and <tool_response> are text)
TURN_OPENERS_OF_PRE = {"laguna": ("<assistant>",)}
WARM_MIN_TOKENS = 2048           # a shorter prompt start is quick to read again: not kept
BEFORE_LOAD_TIMEOUT_S = 120.0  # #1997: how long the before_load command may run (the config's before_load_timeout_s)
PIN_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
INKLING_EFFORT_RE = re.compile(r"<\|message_system\|>(?:<\|content_text\|>)?Thinking effort level:")


def parse_strata_pin(req: dict) -> dict | None:
    """Validate optional OpenAI top-level `strata_pin` object (`{"name", "prefill_only", "resident", "anchor"}`)."""
    spec = req.get("strata_pin")
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError("strata_pin must be an object")
    allowed = {"name", "prefill_only", "resident", "anchor"}
    unknown = [k for k in spec if k not in allowed]
    if unknown:
        raise ValueError(f"strata_pin: unknown field {unknown[0]!r}")
    name = spec.get("name")
    if not isinstance(name, str) or name in (".", "..") or not PIN_NAME_RE.fullmatch(name):
        raise ValueError("strata_pin.name must be 1..64 characters of A-Z, a-z, 0-9, '.', '_', '-'")
    prefill_only = spec.get("prefill_only")
    if prefill_only is not None and not isinstance(prefill_only, bool):
        raise ValueError("strata_pin.prefill_only must be true or false")
    resident = spec.get("resident", "ram")
    if resident == "disk":
        resident = "spill"
    if resident not in ("ram", "spill"):
        raise ValueError('strata_pin.resident must be "ram" or "spill"')
    anchor = spec.get("anchor")
    if anchor is not None and not isinstance(anchor, str):
        raise ValueError("strata_pin.anchor must be a string or null")
    return {"name": name, "prefill_only": prefill_only, "resident": resident, "anchor": anchor or None}


def configured_pin_dir(cfg: dict) -> str | None:
    """Resolved pin directory from explicit config (`pin_dir` / `cache_dir`) or existing default `.pins/*.bin`."""
    raw = cfg.get("pin_dir")
    if isinstance(raw, str) and raw.strip():
        return os.path.abspath(raw.strip())
    cache = cfg.get("cache_dir")
    if isinstance(cache, str) and cache.strip():
        return os.path.join(os.path.abspath(cache.strip()), "pins")
    existing = cfg.get("_existing_pin_dir")
    if isinstance(existing, str) and existing.strip():
        return os.path.abspath(existing.strip())
    return None


_INKLING_Q2_RE = re.compile(r"(?:^|[^a-z0-9])q2(?:[_\-.]|$)", re.IGNORECASE)


def inkling_default_effort(model_name: str | None = None, model_path: str | None = None):
    """Default reasoning_effort for Inkling 2 Mini when neither client nor config sets one:
    "low" (0.2) for Q2 quantizations (e.g. UD-Q2_K_XL) and 0.4 for Q3/Q4 and other sizes."""
    for text in (model_name, Path(str(model_path)).name if model_path else ""):
        if text and _INKLING_Q2_RE.search(str(text)):
            return "low"
    return 0.4


def inkling_template_kwargs(kwargs: dict, default=0.4) -> dict:
    """Inkling 2's template has one switch, reasoning_effort (a name or a number from 0 to 0.99), written in a system
    message ahead of the conversation; an effort it does not know would stop the render.  Thinking off is "none".
    When omitted, defaults to `default` (0.4 for Q3/Q4 and others, "low" / 0.2 for Q2); "medium" maps to 0.4."""
    effort = kwargs.get("reasoning_effort")
    known = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    if kwargs.get("enable_thinking") is False:
        level = "none"
    elif effort == "medium":
        level = 0.4
    elif effort in known or (isinstance(effort, (int, float)) and not isinstance(effort, bool)):
        level = effort
    else:
        level = default
    rest = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
    return {**rest, "reasoning_effort": level}


def closed_with(text: str, think_end: str, compact: bool = False) -> str:
    """REASONING_CLOSE or REASONING_WRAP_UP for a model whose thinking ends with think_end (OutputParser).  Gemma 4
    ends it with <channel|>, its answer right after: a </think> there is text inside the thought, and the model
    thought on until max_tokens (Discussion 60).  Qwen4 uses compact `</think>` with no newline padding."""
    if think_end != THINK_END:
        return text.replace(THINK_END + "\n\n", think_end)
    if compact:
        return text.replace("\n" + THINK_END + "\n\n", THINK_END).replace(THINK_END + "\n\n", THINK_END)
    return text


# #4271: a streaming client that stops reading (a hung process, a network that dropped) leaves the thread that writes to
# it blocked once the socket buffers are full - and that thread holds the engine's turn.  A write that makes no progress
# for this long ends the request as a disconnect (the engine is stopped, the turn given back).  0: no limit, as before.
STREAM_WRITE_TIMEOUT_S = float(os.environ.get("STRATA_STREAM_WRITE_TIMEOUT_S", "60") or 0)
# Reads that had no timeout (#1317).  A blocking read of the image encoder's pipe or of the engine's READY line that
# never returned held the request turn for good: the engine then sat idle in its command loop, so no watchdog could
# fire and every later request queued behind it (the "lost step" class of #481).  Generous on purpose: a cold model
# load, a slow disk or a slow CPU encode is not a hang.  Only a process that says nothing at all for this long is
# ended; the next request starts it again.
# STRATA_ENGINE_READY_S / STRATA_VISION_READY_S / STRATA_VISION_ENCODE_S override them (0 = wait for ever, as before).


# #1317 part 2: the quick watchdog for a FROZEN engine.  engine_silence_s (above) is generous on purpose: a slow PC reads a
# prompt chunk for minutes without a line.  But an engine that prints nothing for ENGINE_STALL_S and also uses no CPU time and
# moves no bytes of I/O in that time is not slow, it is idle or frozen (a deadlock in a CUDA call, a driver stall, a lost
# step), and waiting longer cannot help: it is ended, and the next request starts it again.  An engine that is silent but
# still working is never ended by this, only reported once (the recommendation: engine_silence_s, or this variable).
# STRATA_ENGINE_STALL_S overrides it (0 = off).  Needs psutil (setup installs it); without it nothing is ended.
ENGINE_STALL_S = _timeout_env("STRATA_ENGINE_STALL_S", 90.0)
# --batch: new requests take the control lines (one prompt read at a time) short prompts first: a prompt of at most
# STRATA_ADMIT_SHORT_FIRST tokens goes before longer ones (opt-in; unset or 0: whoever gets the lock first), and a
# longer one that waited STRATA_ADMIT_MAX_WAIT_S (default 30) counts as short.  A chat question then waits for the one
# read in progress, not for every agent read that came before it.
try:
    ADMIT_SHORT_FIRST = max(0, int(os.environ.get("STRATA_ADMIT_SHORT_FIRST") or 0))
except ValueError:
    ADMIT_SHORT_FIRST = 0
ADMIT_MAX_WAIT_S = _timeout_env("STRATA_ADMIT_MAX_WAIT_S", 30.0) or 0.0


VISION_READY_S = _timeout_env("STRATA_VISION_READY_S", 300.0)
VISION_ENCODE_S = _timeout_env("STRATA_VISION_ENCODE_S", 300.0)
ENGINE_READY_S = _timeout_env("STRATA_ENGINE_READY_S", 900.0)

# A stalled peer must release the request turn; 0 preserves unbounded socket waits.
PEER_STALL_S = _timeout_env("STRATA_PEER_STALL_S", 120.0)


# ------------------------------------------------------------------------------------------------ engines


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 cycle: bool = False):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        # `cycle` picks the script by request position instead of advancing to the last one and staying
        # there. A harness adds requests the script author did not plan for -- a session title, a re-ask
        # after a tool result -- and with the default behaviour one extra request shifts every later
        # reply, so a run looks like a model that simply chose differently.
        self.cycle = bool(cycle)
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            if self.cycle:
                self.script = self.scripts[self.turns % len(self.scripts)]
            else:
                self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t




class SwitchFailed(RuntimeError):
    """The model asked for did not start.  The message says whether the earlier one runs again."""
START_RETRIES = max(0, int(os.environ.get("STRATA_START_RETRIES", "3") or 0))


def transient_start_failure(log: str | None, offset: int, elapsed_s: float, rc: int | None = None) -> bool:
    """True when the start that wrote the log from `offset` failed the transient way above: within 30 s, and its lines
    are only the launcher's own "engine started" line plus (optionally) a GPU runtime failure.  An exit with no line
    at all counts only when it was not the engine's own error exit (1: it said why on stdout)."""
    if not log or elapsed_s > 30.0:
        return False
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    engine_lines = [x for x in lines if not x.startswith("[strata]")]
    if any(m in text for m in TRANSIENT_START_MARKS):
        return all(x.startswith("terminate called") or x.startswith("what()") or
                   any(m in x for m in TRANSIENT_START_MARKS) for x in engine_lines)
    # it exited without writing a single line of its own - but not when the system ended it (an illegal instruction, a
    # bad memory access, the OOM killer, a missing DLL): that is a crash a second try repeats, and the retry notice
    # must not call it a GPU runtime start (#2324: an old CPU's illegal instruction was retried 3 times as "GPU
    # runtime" and the real reason never shown)
    return not engine_lines and rc != 1 and not engine_crashed(rc)


def echo_requests(log_path: str, offset: int) -> None:
    """STRATA_REQUEST_LINES=1: one stdout line per finished request, from the engine's own summary in its log.

    The engine's stderr goes to the log file (the start narrator reads it), so a supervisor that only sees this
    process's output - a tray, llama-swap - has no per-request numbers. This re-states the engine's line with the
    total the two times make: `request prompt P cached C output O prompt_read R ms total S ms prefill X tok/s decode Y
    tok/s` (prompt_read: the time the engine spent reading the prompt's new tokens, not a time to first token).
    """
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            m = ENGINE_REQUEST.search(line)
            if m:
                read_ms, gen_ms = float(m["read"]), float(m["gen_ms"])
                drafts = ""
                if m["drafts_accepted"]:                       # the engine had MTP drafts on this request
                    drafts = ", drafts accepted %s of %s" % (m["drafts_accepted"], m["drafts_offered"])
                print("[strata] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms prefill %s "
                      "tok/s decode %s tok/s%s" % (m["prompt"], m["reused"], m["gen"], read_ms, read_ms + gen_ms, m["pp"],
                                                 m["tg"], drafts), flush=True)


OPENS_BROWSER = False        # set in main() when the server was started with --open: only then may a message say a browser opens


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    loading = experts_loading_words(args, size)
    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[strata] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line or "experts via mmap" in line:   # #505: mapped
                    say("arena", f"[strata] {loading}\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window"
                                 + ("; the browser opens when it is ready." if OPENS_BROWSER else "; the server says when it is ready."))
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[strata] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[strata] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[strata] almost ready ...")
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[strata] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


class ConvCacheLog:
    """#596: the engine's conversation cache as its log tells it (the engine writes "strata serve: conversation
    cache: parked N tokens ...; parked=P bytes=B evictions=E" and "restored N tokens ...; parked=P bytes=B" to stderr,
    which is the log): read on from where it was last read, from the start of the engine's current run."""
    # #879: these two completed recovery messages follow ConversationCache::clear(), which removes every parked
    # entry and its retained K/V.  Keep history counters: the clear is not a cache park or restore event.
    CLEARED = re.compile(
        r"strata serve: after non-finite logits \(#879\): (?:the restored session replaces the live one; dropped \d+ parked "
        r"conversations?|dropped the live session, \d+ checkpoints?, \d+ parked conversations? and \d+ idle slots? "
        r"\(\d+ running slots? not kept after their reply\); reading this prompt from token 0)$")
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")
    # #6081: a park the cache refused, by reason (the engine's "skip parking (...)" / "allocation failed" lines; a
    # "skipped N tokens" line is put()'s refusal).  The first match names the reason; any other text is the size
    # estimate's own error ("estimate").
    SKIP = re.compile(r"conversation cache: (?:skip parking \((.*)\)|allocation failed; skip parking)")
    REASONS = (("gave no memory back", "ram_no_progress"), ("physical RAM admission", "ram_floor"),
               ("RAM floor after capture", "ram_after_capture"), ("exceeds available budget", "budget"),
               ("below the", "short"), ("stage CUDA", "estimate"))
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read

    def __init__(self):
        self.key, self.pos = None, 0
        self.lock = threading.Lock()                    # polls come from several request / monitor threads at once
        self.reset()

    def reset(self):
        self.state = {"parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
                      "last_tokens": None, "last_at": None, "refused": {}, "refused_total": 0, "last_refused": None}

    def poll(self, path, start) -> dict:
        """The state after the log's new lines; `start` is where the engine's current run began in it.  One poll at a
        time: a second one moved `pos` between the size check and the seek and raised ValueError (negative seek)."""
        with self.lock:
            st = self._poll(path, start)
            st["refused"] = dict(st["refused"])         # a copy: the caller's view does not move with later polls
            return st

    def _refused(self, reason: str) -> None:
        st = self.state
        st["refused"][reason] = st["refused"].get(reason, 0) + 1
        st["refused_total"] += 1
        st["last_refused"] = reason

    def _poll(self, path, start) -> dict:
        if not path or start is None:
            return dict(self.state)
        if self.key != (path, start):                   # another start of the engine: its cache starts empty
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:                         # the log was emptied or replaced
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return dict(self.state)
        end = data.rfind(b"\n") + 1                     # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if "conversation cache:" not in line:
                if self.CLEARED.fullmatch(line):
                    self.state["parked"] = self.state["bytes"] = 0
                continue
            m = self.EVENT.search(line)
            if m:
                st = self.state
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(1) != "skipped":
                    st["parks" if m.group(1) == "parked" else "restores"] += 1
                    st["last_event"], st["last_tokens"], st["last_at"] = m.group(1), int(m.group(2)), now
                else:
                    self._refused("put")
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
                continue
            m = self.SKIP.search(line)
            if m:
                text = m.group(1)
                if text is None:
                    self._refused("alloc")
                else:
                    self._refused(next((r for k, r in self.REASONS if k in text), "estimate" if text else "other"))
        return dict(self.state)


def poly_engine(cfg: dict) -> bool:
    """The run config starts strata-poly (the engine of the models PolyStrata adds), not the Strata project's."""
    return Path(str(cfg.get("exe") or "")).stem.lower() in ("strata-poly", "strata-glm")   # its name before 10-05


def poly_basinkv_args(cfg: dict, args: list[str]) -> list[str]:
    """Optional strata-poly BasinKV sparse KV-cache flags from run config (strictly opt-in; off by default)."""
    if cfg.get("basinkv") is not True:
        return []
    out: list[str] = []
    if "--basinkv" not in args and "--kv-sparse" not in args:
        out.append("--basinkv")
    specs = (
        ("basinkv_resident", "--basinkv-resident"),
        ("basinkv_cap", "--basinkv-cap"),
        ("basinkv_index", "--basinkv-index"),
        ("basinkv_kv_quant", "--basinkv-kv-quant"),
        ("basinkv_alpha", "--basinkv-alpha"),
        ("basinkv_beta", "--basinkv-beta"),
    )
    for key, flag in specs:
        val = cfg.get(key)
        if val is not None and flag not in args:
            out += [flag, str(val)]
    return out


EOS_IDS = {248044, 248046}   # <|endoftext|>, <|im_end|>: the engine's default --eos-ids


def configure_batch_telemetry_env(env: dict, cfg: dict, override: bool | None) -> None:
    """Only an explicit setting changes the inherited opt-in engine environment."""
    choice = override if override is not None else cfg.get("batch_telemetry")
    if choice is True:
        env["STRATA_BATCH_TELEMETRY"] = "1"
    elif choice is False:
        env.pop("STRATA_BATCH_TELEMETRY", None)


class StrataEngine:
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """
    silence_s = ENGINE_SILENCE_S         # #481: main() sets the config's engine_silence_s (survives restart())
    silent_note = None                   # #481: why the server ended a silent engine (death_note says it)
    gpu_busy = None                      # #1317: () -> bool, "the GPU is working" (the telemetry's reading); a GPU at work is not frozen
    last_err = None                      # #997: an ERR that was its last stdout line (death_note says it)
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    turn_ids = frozenset()               # Service: the tokens that open a chat turn (turn_key()); survives restart()
    # Service: the tokens the engine itself ends a reply on (its default --eos-ids); survives restart().  A slot request
    # whose last token is one of them has its BDONE right behind it.  EOS_IDS is ChatML's: a Gemma reply ending at
    # <turn|> was taken for a consumer that left early, and the slot went down the BSTOP path (#1994, #1603).
    eos_ids = frozenset(EOS_IDS)
    _ctl_mode = _RequestOwned()          # the request that has the control lines: solo / batch (see _RequestOwned)
    _ctl_result = _RequestOwned()
    _yielded = _RequestOwned()
    _last_done = _RequestOwned()
    _ctl_erred = _RequestOwned(False)
    _ctl_held = _RequestOwned(False)     # this thread already holds the control lines (Service.vram takes them itself)
    CONTROL_WAIT_S = 300.0               # how long vram() / session_file() wait for the control lines of a batch engine
    DRAIN_TIMEOUT_S = 300.0              # how long an interrupted request waits, with no line from its engine, for DONE / BADM
    QUARANTINE_S = 600.0                 # ... and how long a slot or the control lines stay held after that with no line

    # `last`: the figures of the engine's last DONE line.  With batch slots several requests run at once, each on its
    # own thread, so each one reads its own request's figures (Service.run records them); one at a time, the one dict.
    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    @property
    def disk_sessions(self) -> bool:
        """SAVE / RESTORE: the Strata project's engine has them.  strata-poly says so in its INFO line (sessions=1);
        one from before that, and strata-glm, answer them with a refusal (issue 114)."""
        if Path(str(self.spawn[0])).stem.lower() not in ("strata-poly", "strata-glm"):
            return True
        return bool((self.info or {}).get("sessions"))

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False, cpus: list[int] | None = None, _attempt: int = 0,
                 retry_args: list[str] | None = None, retry_vram_args: list[str] | None = None):
        # retry_args: the arguments to start again with, once, when this start ends before the engine is ready (an Auto start that picked DFlash2: mtp_retry_args)
        # retry_vram_args: the same start with no drafter (nodraft_retry_args), used instead when the engine ended because a card ran out of memory: swapping DFlash2 for
        # the MTP takes MORE memory from a card that is already short, so that direction is never taken then
        self.spawn = (exe, list(args), cwd, log, env, False, cpus)   # to start it again after it died (issue #27)
        # the all-cards split engine (sFNX, strata-split-N[-arch]): its GEN parser accepts fewer keys than PolyStrata's engine (tests/split/test_split_gen_keys.py pins them)
        self.split_engine = os.path.basename(str(exe)).startswith("strata-split")
        self.hy4_engine = hy4_kind.is_hy4_exe(exe)     # the Hy4-Flash engine (serve/hy4_kind.py): one request at a time, no logprobs, no logit bias
        self.session_save_reclaim = '--session-save-reclaim' in args
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack", "--model")}
        self.model_path = paths.get("--native") or paths.get("--model") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.proc, self.pump, self.log = None, None, None
        self.ended, self.unloaded = True, True
        self.max_context = int(args[args.index("--max-context") + 1]) if "--max-context" in args else 4096
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.can_hold = False            # the engine takes GEN hold=N:ID (READY <ctx> ... hold)
        self.can_hold_batch = False      # ... and its --batch slots end at the hold too, BDONE hold (READY ... holdb)
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.terminal_stages: list[dict] = []  # final layer ranges from this engine start's bounded stderr log
        self.terminal_batch_sample: dict | None = None
        self.terminal_stage_sample: dict | None = None
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        self.progress_ms = 0             # PP's own milliseconds since the prompt started (its third field)
        self.reused = 0                  # RESUME: prompt tokens not read again (a client takes them out of the work)
        self.silent_note = None
        self.last_err = None
        self._last_exit_code = None
        try:                            # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        self.unloaded = False            # `ended` stays True until READY (below): not alive while starting (#344)
        self.log = appendlog.open_append(log) if log else subprocess.DEVNULL      # #5175: the engine writes through this handle
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0  # where this start's lines begin (start_failure_hint)
        self.log_start = log_start                      # #596: the Monitor's conversation cache reads from here
        if log:
            threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), args, loading),
                             daemon=True).start()
            # once per log: the follower keeps reading the same (appended) log across restarts and reloads
            if os.environ.get("STRATA_REQUEST_LINES") and os.path.abspath(log) not in _echoing:
                _echoing.add(os.path.abspath(log))
                threading.Thread(target=echo_requests, args=(log, os.path.getsize(log)), daemon=True).start()
        if log:                                          # #779: when an engine started (a crash report has the time)
            try:
                self.log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {exe} --serve "
                               f"{' '.join(args)}\n")
                self.log.flush()
            except OSError:
                pass
        self.max_context = 0                             # before the new process is visible: never its predecessor's
        pin = {}
        if cpus and hasattr(os, "sched_setaffinity"):    # replicas: this engine's own physical cores (serve/replicas.py)
            pin["preexec_fn"] = lambda: os.sched_setaffinity(0, cpus)
        nice = engine_nice(env)                          # Linux with built-in Radeon graphics: the desktop keeps its share of the CPU
        if nice:
            say_nice = pin.get("preexec_fn")
            pin["preexec_fn"] = lambda: (say_nice() if say_nice else None, os.nice(nice))[0]
            print(f"[strata] engine priority: nice +{nice} (this PC has built-in Radeon graphics that usually draw the desktop; "
                  "STRATA_ENGINE_NICE=0 turns it off)", flush=True)
        end_leftover_engines(exe)                        # one an earlier run lost still holds the GPU and the memory
        oomd_pacer.make_room(args)                       # Linux desktop: the file cache an earlier start left is dropped first, so the engine's RAM is free (serve/oomd_pacer.py)
        spawned_at = time.monotonic()
        try:
            self.proc = popen("the PolyStrata engine", [exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", errors="replace",
                              bufsize=1, env=env, **pin)    # (#5044: a byte that is not UTF-8 killed the reader thread)
        except OSError:                                  # nothing started: the narrator stops, the log handle goes back
            loading.set()
            if log:
                self.log.close()
            raise
        proc = self.proc                                 # THIS start's process: a close() from another thread may set self.proc to None meanwhile (#4792)
        oomd_pacer.start(proc, loading, args=args)                # Linux desktop: keeps systemd-oomd from ending the load (serve/oomd_pacer.py); not on other systems
        # the READY read has a timeout (#1317): the lines come from a thread, up to READY, so the rest of the stream
        # stays for _pump (one reader at a time)
        ready_q: queue.Queue = queue.Queue()
        threading.Thread(target=self._ready_pump, args=(self.proc, ready_q), daemon=True).start()
        ready_deadline = None if ENGINE_READY_S is None else time.monotonic() + ENGINE_READY_S
        timed_out = False
        while True:
            left = None if ready_deadline is None else ready_deadline - time.monotonic()
            if left is not None and left <= 0:
                timed_out = True
                break
            try:
                line = ready_q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                self.can_hold = "hold" in f[2:]
                self.can_hold_batch = "holdb" in f[2:]
                break
        loading.set()
        if self.max_context <= 0:
            if timed_out:                               # still loading, or hung: end it, so the turn is not held for good
                try:
                    proc.kill()
                except OSError:
                    pass
            try:                                        # its pipes and our handle on its log (the log stays)
                proc.wait(timeout=5)
                proc.stdin.close()
                proc.stdout.close()
                if log:
                    self.log.close()
            except (OSError, subprocess.TimeoutExpired):
                pass
            if not timed_out and _attempt < START_RETRIES and \
                    transient_start_failure(log, log_start, time.monotonic() - spawned_at, proc.returncode):
                wait_s = 2.0 * (2 ** _attempt)              # 2, 4, 8 s: the previous process's GPU queues go away
                exit_words = engine_exit_words(proc.returncode)
                if start_log_marks(log, log_start):         # the runtime said so itself (hsa_exception ...)
                    print(f"[strata] the engine stopped while the GPU runtime was starting (most often right after "
                          f"another engine exited, whose GPU queues were still being released"
                          f"{'; ' + exit_words if exit_words else ''}): starting it again in {wait_s:.0f} s "
                          f"(try {_attempt + 2} of {START_RETRIES + 1})", flush=True)
                else:                                       # an exit with nothing in the log: say only what is known
                    print(f"[strata] the engine exited before it wrote anything to its log"
                          f"{' (' + exit_words + ')' if exit_words else ''}; it may be a GPU runtime that was not "
                          f"ready yet: starting it again in {wait_s:.0f} s (try {_attempt + 2} of {START_RETRIES + 1})",
                          flush=True)
                time.sleep(wait_s)
                StrataEngine.__init__(self, exe, args, cwd, log, env, lazy, cpus, _attempt + 1, retry_args, retry_vram_args)
                return
            short_reason = None if timed_out else vram_fit.engine_stop_reason(start_log_text(log, log_start).splitlines())
            if short_reason and retry_vram_args and retry_vram_args != list(args):
                # a card ran out of memory (the engine's own reason is in its log): one more start with no drafter, in one quiet line
                print(f"[strata] {drafting.line('off', drafting.SHORT_OF_VRAM)}: starting again without a drafter ({short_reason})", flush=True)
                try:
                    with open(log, "a", encoding="utf-8") as handle:
                        handle.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} the engine ended before it was ready because a card was short of memory "
                                     f"(exit code {proc.returncode}); starting it again without a drafter\n")
                except (OSError, TypeError):
                    pass
                drafting.remember_note(drafting.SHORT_OF_VRAM)
                StrataEngine.__init__(self, exe, retry_vram_args, cwd, log, env, lazy, cpus, 0, None, None)
                return
            if not timed_out and not short_reason and retry_args and retry_args != list(args):
                # Auto picked DFlash2 and the engine ended before it was ready (an engine that does not take one of its flags, a drafter file it cannot read...):
                # one more start with the MTP, said in one quiet line. The person named DFlash2 themselves: no retry, the start fails with its reason below.
                print(f"[strata] {drafting.line('mtp', drafting.DIDNT_START)}: starting again with the MTP", flush=True)
                try:
                    with open(log, "a", encoding="utf-8") as handle:
                        handle.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} the engine ended before it was ready with the DFlash2 drafter "
                                     f"(exit code {proc.returncode}); starting it again with the MTP\n")
                except (OSError, TypeError):
                    pass
                drafting.remember_note(drafting.DIDNT_START)
                StrataEngine.__init__(self, exe, retry_args, cwd, log, env, lazy, cpus, 0, None, None)
                return
            why = (f"the engine did not report READY within {ENGINE_READY_S:.0f} s" if timed_out else
                   "the engine exited before it was ready")
            # EngineDied, not bare RuntimeError: a request waiting on this load must end with a 503
            # through the request path's handler - a RuntimeError there left the turn with no answer (#1527)
            note = "" if timed_out else start_exit_note(proc.returncode, exe)
            tail = start_log_tail(log, log_start)
            lines = [x for x in tail.split("\n")[2:] if x.strip()]
            if tail and lines and all(x.strip().startswith("[strata]") for x in lines):
                tail += "\n  (those are the launcher's own lines: the engine itself wrote nothing)"
            raise EngineDied(why + (f" (see {log})" if log else "") + note +
                             start_failure_hint(log, log_start) + tail)
        self.known_ctx = self.max_context   # survives a failed restart: requests keep their limit and restart it
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.terminal_stages = read_engine_stage_log(log, log_start) if log else []
        self.info.pop("commit_warning", None)           # this start only: a restart that no longer warns clears it
        try:                                            # #1607: the engine's Windows commit-limit warning, for the Monitor and the app
            warned = commit_limit.commit_warning(start_log_text(log, log_start)) if log else None
            if warned:
                self.info["commit_warning"] = warned
        except Exception:                               # noqa: BLE001 - a note must never stop a start
            pass
        try:                                            # which drafter runs, and in plain words why not the one that was asked for
            self.info.update(drafting.engine_info(args, start_log_text(log, log_start), drafting.take_note()))
        except Exception:                               # noqa: BLE001 - a note must never stop a start
            pass
        self.ended = False                              # READY: alive from here (restart() set it True, #344)
        self.closing = False                            # #6055: close() is ending this engine (set before its STOP)
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.gen = self.__dict__.get("gen", 0) + 1      # which engine process this is (a request notes its own); first, so
        #                                                 a request that sees the new number sees the new queues (#4451)
        self.lines: queue.Queue = queue.Queue()
        # --batch: concurrent requests in the engine's batch slots (see generate_batched).  The engine says how many
        # it runs (INFO batch_slots=N: it may have fewer than asked, or none, when they do not fit)
        asked = next((int(args[args.index(k) + 1]) for k in ("--batch", "--slots", "--parallel") if k in args), 0)
        self.batch = int(self.info.get("batch_slots") or 0)
        if asked and self.batch != asked:
            print(f"[strata] parallel requests: {asked} asked, the engine runs {self.batch or 'one at a time'} "
                  "(its log says why)", flush=True)
        _bg = args[args.index("--batch-groups") + 1] if "--batch-groups" in args else "default"
        # no `--batch-groups` (the default on a layer split) or `auto`: the engine picks the groups and says so
        # (INFO batch_groups=G); a number is the group count asked for (1 = off)
        groups = int(self.info.get("batch_groups") or 1) if _bg in ("auto", "default") else int(_bg)
        groups = groups if self.batch and groups > 0 and self.batch % groups == 0 else 1
        gs = self.batch // groups if self.batch else 0
        # slots in the order that spreads requests over the pipeline's groups first: 0, gs, 2gs, .., 1, gs+1, ..
        self.slot_order = [g * gs + t for t in range(gs) for g in range(groups)]
        self.slot_group = [b // gs if gs else 0 for b in range(self.batch)]   # each slot's pipeline group
        self.slot_groups = groups
        # pipelined groups (the engine says how many it runs: INFO batch_groups; older engines: the args).  A pipelined
        # group's window spans its slots up to its last busy one, and the engine keeps no pipelined slot as a
        # conversation cache - see pick_slot.  Not an engine that reads a conversation's next turn in its slot (INFO
        # slot_read=1): its windows leave an idle slot alone, so every slot keeps its conversation as elsewhere.
        groups_run = int(self.info.get("batch_groups") or groups)
        self.slot_gs = gs if groups > 1 and groups_run > 1 and not self.info.get("slot_read") else 0
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # #1603: who owns a busy flag.  slot_claims: slots a request of this server picked or reserved and has not
        # given back; slot_releasing: slots handed to the background BDONE wait.  A busy slot in neither has no owner
        # (its flag leaked) and would keep every later request waiting for a slot that nothing will free.
        self.slot_claims: set[int] = set()
        self.slot_releasing: set[int] = set()
        self.slot_parked: set[int] = set()
        self._orphan_seen: dict[int, float] = {}
        self._last_output_at = time.monotonic()
        # what each slot's sessions hold (prompt + every token a window fed), so a conversation's next turn goes to
        # the slot that has its start (the engine checks it again); when the slot was last used
        self.slot_held: list[list[int]] = [[] for _ in range(self.batch)]
        self.slot_used = [0.0] * self.batch
        self.slot_live: list[dict | None] = [None] * self.batch   # /metrics: the request in each slot
        # #1012: the admission state belongs to the server, not to one engine process.  restart() runs this again
        # while requests still wait on it (they hold these very objects), so it is made once and kept: new ones
        # would leave the waiters on a lock and a condition nobody notifies, with their counts missing from the
        # new lists.
        if "slot_cv" not in self.__dict__:
            self.slot_cv = threading.Condition()
            self.waiting = 0                            # requests waiting for the control lines (ctl)
            self.admitting = 0                          # #1603: ... and those that gave the lines back to wait for a slot
            self.par_counters = {"queued": 0, "queue_wait_s": 0.0}
            self.wait_lens: list[list[int]] = []        # ... their prompt lengths (a long read gives way to short ones)
            self.arrivals = collections.deque(maxlen=64)   # monotonic times of the last requests that came for the control lines (STRATA_COALESCE_*)
            self.ctl_epoch = 0                          # how often the control lines were taken
            self.ctl = threading.Lock()                 # one admission or solo request on the control lines at a time
        self._ctl_erred = False                         # #1059: the control lines ended on an ERR
        self._yielded = None                            # (slot, tokens read): the last request on them gave way
        self.wlock = threading.Lock()                   # stdin writes from several request threads
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _pump(self):
        proc, lines = self.proc, self.lines             # this process's: a restart replaces both (#344)
        slot_q = self.slot_q
        slot_busy = self.slot_busy                      # this process's (a restart makes new ones)
        log = getattr(self, "log", None)                # retain this process's log across a restart
        line = None
        for line in proc.stdout:
            if self.proc is proc:
                self._last_output_at = time.monotonic()
            # stderr already reaches the log; native ERR diagnostics use the protocol pipe.
            if line.startswith("ERR ") and log not in (None, subprocess.DEVNULL):
                try:
                    log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} native {line.rstrip()}\n")
                    log.flush()
                except (OSError, ValueError):          # a closed/full log must not prevent EOF publication
                    pass
            # checked before batch routing: a fatal line is never a slot's own
            if line.startswith(FATAL_PREFIXES):
                # release_gpu_waits invalidates the verifier, even if the native
                # process stays alive and prints DONE afterwards.
                if self.proc is proc:
                    self.silent_note = "Unrecoverable native verification failure: " + line[4:].strip()
                    self.ended = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                break                           # publish EOF, never the trailing DONE
            if line.startswith("BSTAT"):
                sample = parse_batch_window_sample(line)
                if sample is not None and self.proc is proc:
                    self.terminal_batch_sample = {**sample, "observed_monotonic": time.monotonic()}
                continue                        # control telemetry never enters a request's token stream
            if line.startswith("PSTAT"):
                sample = parse_stage_in_flight_sample(line)
                if sample is not None and self.proc is proc:
                    self.terminal_stage_sample = {**sample, "observed_monotonic": time.monotonic()}
                continue
            if line.startswith(("BT ", "BDONE ")) and slot_q:   # --batch: a batch slot's own lines
                try:
                    b = int(line.split()[1])
                    if 0 <= b < len(slot_q) and not slot_busy[b]:
                        # #4451: a frame for a slot that no request has claimed belongs to a request that is over (its
                        # slot was given back too early, or never claimed): the next request on the slot must not read it
                        self.stale_frames = getattr(self, "stale_frames", 0) + 1
                        btrace("stale frame dropped", line.strip()[:60])
                        continue
                    slot_q[b].put(line)
                    continue
                except (IndexError, ValueError):
                    pass
            lines.put(line)
        unasked = False
        if self.proc is proc:                           # a killed engine's pump must not mark its successor dead
            # the server sets one of these before it ends the engine itself (close, restart, a lost step, FATAL)
            unasked = not getattr(self, "ended", False) and not getattr(self, "closing", False)
            self.ended = True                           # its output closed: it is gone, even before the OS says so
            rc = proc.poll() if hasattr(proc, "poll") else getattr(proc, "returncode", None)
            if rc is not None:
                self._last_exit_code = rc
            if line and line.startswith("ERR"):         # #997 #890: why it exited, though no request may read it
                self.last_err = line[4:].strip()        # (a failed batch window: every request reads its slot)
        lines.put(None)
        for q in slot_q:
            q.put(None)
        if unasked:
            self._note_unasked_exit(proc, log)

    @staticmethod
    def _note_unasked_exit(proc, log) -> None:
        """#195: an engine that ended while the server was not ending it, idle or not, is named with the time and its
        exit status in the server's output and in its own log.  An idle one left nothing behind before: /health said
        loaded until it did not, and the engine log just stopped."""
        try:
            words = engine_exit_words(proc.wait(timeout=5))
        except Exception:                               # noqa: BLE001 - a note must never stop the pump's end
            words = ""
        msg = (f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} the engine ended without the server asking it to "
               f"({words or 'its exit status could not be read'}); the next request starts it again")
        print(msg, flush=True)
        if log not in (None, subprocess.DEVNULL):
            try:
                log.write(msg + "\n")
                log.flush()
            except (OSError, ValueError):               # a closed log: the line above is what is left
                pass

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM."""
        if getattr(self, "silent_note", None):          # #481: the server ended it, not the OS or the engine itself
            return self.silent_note
        tail = wide = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 262144))
                wide = f.read().decode("utf-8", "replace")
            tail = wide[-4096:]
        except (OSError, TypeError):
            pass
        # #1705: STRATA_VERIFY_TRACE dumps are ~30 KB and push the watchdog's line out of a 4 KB tail
        for line in reversed(wide.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/simplexai-labs/PolyStrata/issues.")
        if (self.last_err or "").startswith("fatal GPU error"):    # #4350: the engine ended itself; the next request starts it again
            return ("The graphics card reported a fatal error (" + self.last_err[len("fatal GPU error:"):].strip()[:160] + "), so the engine "
                    "ended. The next request starts it again. If this repeats, please report it at github.com/simplexai-labs/PolyStrata/issues "
                    "with the log.")
        rc = self.exit_code()
        card = next((x.strip() for x in reversed(tail.splitlines())
                     if re.search(r"out of memory", x, re.I) and re.search(r"cuda|hip|vram|gpu|graphics", x, re.I)), "")
        if card and rc != -9:                             # #5078: the engine aborted on a card that was full: not a RAM story, and no dmesg to read
            return ("The engine stopped because the graphics card ran out of memory (its log says: " + card[:200] + "). Close other programs "
                    "that use the graphics card and try again. If it keeps happening, keep more graphics memory free: "
                    "strata launch --set vram-reserve-mib=2048.")
        # Linux ends a program short of RAM with SIGKILL, and the C++ runtime aborts on a failed allocation (std::bad_alloc);
        # any other signal is a crash or another program's doing
        ram_abort = rc == -6 and "bad_alloc" in tail      # (-6: SIGABRT where a signal ends a program, i.e. not on Windows)
        if rc is not None and rc < 0 and -rc != getattr(signal, "SIGKILL", 9) and not ram_abort:
            try:
                sig = signal.Signals(-rc).name
            except ValueError:
                sig = f"signal {-rc}"
            line = next((x.strip() for x in reversed(tail.splitlines()) if x.strip()), "(none)")
            return (f"The engine was ended by {sig}: a crash, or a signal from another program. Its last log line: "
                    f"{line} - please report it at github.com/simplexai-labs/PolyStrata/issues with the log.")
        if rc is not None and rc >= 0 and self.last_err:  # its own last words on stdout: they say why
            return (f"The engine exited (code {rc}) after it reported: {self.last_err} - please report it at "
                    "github.com/simplexai-labs/PolyStrata/issues with the log.")
        last = next((x.strip() for x in reversed(tail.splitlines()) if x.strip().startswith(("strata", "ERR"))), "")
        if rc is not None and rc >= 0 and last:          # it ended by itself: its own last words say why (#215)
            return (f"The engine exited (code {rc}). Its last log line: {last} - if that does not explain it, please "
                    "report it at github.com/simplexai-labs/PolyStrata/issues with the log.")
        rt_note = rttime_limit_note() if rc == -9 else ""
        if rt_note:                                       # #3238: the kernel killed it, but not for RAM
            return ("The engine was ended by signal 9. " + rt_note + " If dmesg (sudo dmesg | grep -i -E 'killed "
                    "process|out of memory') shows an out-of-memory kill instead, close other programs or use a smaller "
                    "model (Q2_0 / IQ2_XS).")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        proc = self.proc                                 # read once: restart() / close() may set it to None meanwhile
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self, proc=None, timeout: float = 0.25):
        """Return the engine's exit code/signal, waiting briefly when poll() is still None right as its pipes close."""
        p = self.proc if proc is None else proc
        if p is None:
            return getattr(self, "_last_exit_code", None)
        rc = p.poll() if hasattr(p, "poll") else getattr(p, "returncode", None)
        if rc is None and hasattr(p, "wait"):
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                rc = p.poll() if hasattr(p, "poll") else None
        if rc is not None:
            self._last_exit_code = rc
            return rc
        return getattr(self, "_last_exit_code", None)

    def _crash_tail(self, max_lines: int = 3) -> str:
        """Trailing diagnostic reason from stdout ERR or the engine's stderr log since this start."""
        if getattr(self, "last_err", None):
            return str(self.last_err).strip()[:280]
        log_path = getattr(self, "log_path", None)
        if not log_path:
            return ""
        try:
            with open(log_path, "rb") as f:
                f.seek(0, 2)
                start = max(getattr(self, "log_start", 0) or 0, f.tell() - 8192)
                f.seek(start)
                text = f.read().decode("utf-8", "replace")
        except (OSError, TypeError, ValueError):
            return ""
        raw = [x.strip() for x in text.splitlines() if x.strip()]
        if not raw:
            return ""
        non_launcher = [x for x in raw if not x.startswith("[strata]")]
        picked = (non_launcher or raw)[-max_lines:]
        return " | ".join(picked)[:280]

    def _engine_died(self, proc=None) -> EngineDied:
        """Build an actionable EngineDied error with the real reaped exit code/signal and trailing stderr crash reason."""
        try:
            rc = self.exit_code(proc=proc) if proc is not None else self.exit_code()
        except TypeError:
            rc = self.exit_code()
        status = engine_exit_words(rc) if rc is not None else "process exited; status unavailable"
        tail = self._crash_tail()
        return EngineDied(f"the engine stopped unexpectedly ({status})" + (f": {tail}" if tail else ""))

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        self.close()
        self.unloaded = True

    RESTART_RETRY_S = 15.0   # between the tries of restart(): a dying engine's VRAM may take a while to come back

    @staticmethod
    def _ready_pump(proc, out: queue.Queue) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed first."""
        done = False
        try:
            for line in proc.stdout:
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):                   # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def restart(self, tries: int = 3):
        """Start the engine again (the same command) after it died; the new process has its own line queue.
        close() ends and waits for the old process first (EngineStuck when it cannot be ended).  A start that still
        exits before READY - a dead engine's VRAM can take a while to come back, notably on ROCm - is retried
        (PR #637)."""
        info = dict(self.info)
        self.starting = True                     # prepare() answers 503 "starting" meanwhile (#344)
        try:
            self.close()
            for i in range(tries):
                # #344: not alive until READY - __init__ sets max_context to 0 and blocks until the engine says
                # READY, and a request that saw alive() in that window skipped load() and failed with "context
                # (0)".  __init__ clears `ended` itself once READY (before its pump thread can set it again).
                self.ended = True
                try:
                    self.__init__(*self.spawn)
                    break
                except RuntimeError:
                    try:
                        self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if i == tries - 1:
                        raise
                    print(f"[strata] the engine did not start (try {i + 1} of {tries}); again in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.starting = False
            # a lazy first start never reached the post-READY __init__ where slot_cv is made (#1527)
            if "slot_cv" in self.__dict__:
                with self.slot_cv:               # #1012: wake the requests that waited through it: they go on with the
                    self.slot_cv.notify_all()    # new engine, or (it did not start) end with a clean EngineDied
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 14:                                  # the expert tiers (engine 0.1.31+): RAM / file blobs, file MB
            self.last.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
        if len(f) >= 15:                                  # #471 (engine 0.1.36+): the prompt tokens actually read
            self.last.update(prompt_read=int(f[14]))
        if len(f) >= 16:                                  # #588 (engine 0.1.39+): routed experts read over PCIe
            self.last.update(offloaded=int(f[15]))
        for tok in f[16:]:                                # key=value fields after the positional ones (the prompt's
            key, eq, value = tok.partition("=")           # first chunk and its streamed expert blobs)
            if eq and key in ("chunk", "experts_streamed"):
                try:
                    self.last[key] = int(value)
                except ValueError:
                    pass

    @contextlib.contextmanager
    def _exclusive_control(self):
        """#4451 (same class): on a batch engine the control lines carry one exchange at a time, and every request takes
        them (`ctl`) before it sends or reads anything there.  VRAM and SAVE / RESTORE read the same lines for their
        answer; run beside an admission they took its PP / T / BADM lines, and the admission its answer.  They take the
        lines like a request does.  One request at a time: nothing to take."""
        ctl = self.__dict__.get("ctl")
        if not self.batch or ctl is None or self._ctl_held:
            yield
            return
        if not ctl.acquire(timeout=self.CONTROL_WAIT_S):
            raise ValueError("a request is still running; try again when it has finished")
        try:
            yield
        finally:
            ctl.release()

    def vram(self, reserve_mib: int | None, timeout: float = 120.0, device: int | None = None) -> dict:
        with self._exclusive_control():
            return self._vram(reserve_mib, timeout, device)

    def _vram(self, reserve_mib: int | None, timeout: float = 120.0, device: int | None = None) -> dict:
        """#533: `VRAM <reserve_mib>` between requests (the caller holds the service's FIFO): the engine shrinks its
        expert cache until that much VRAM is free, or grows it back when more is free; None: back to the reserve it
        started with.  -> the engine's figures (expert_slots, expert_cache_mib, vram_free_mib, ...); raises ValueError
        with the engine's reason (e.g. it was not started with --vram-elastic), EngineDied when it ended."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        if device is not None and reserve_mib is None:   # per-GPU (#533): a device only makes sense with an explicit reserve.
            raise ValueError("VRAM with a device needs an explicit reserve_mib")
        cmd = "VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}" + (f" {int(device)}" if device is not None else ""))
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the VRAM command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the VRAM command")
            if line.startswith("VRAM "):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                cards = out.get("cards")                     # #533 per-GPU free, keyed by CUDA device id (a card the command did not act on is reported too).
                if isinstance(cards, str):
                    per = {}
                    for part in cards.split("|"):
                        bits = part.split(":")
                        if len(bits) == 3 and all(b.isdigit() for b in bits):   # reject any sign: a malformed engine line cannot inject a negative device or figure.
                            dev, mapped_mib, free_mib = (int(b) for b in bits)
                            per[str(dev)] = {"mapped_mib": mapped_mib, "free_mib": free_mib}
                    if per:
                        out["per_device"] = per
                self.info["vram"] = out
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the VRAM command")

    def pen_from_key(self, orig_len: int, prompt_len: int) -> str:
        """` pen_from=N` for a leg that continues a request (prompt + what it generated): where the reply began, PolyStrata's penalty window start. The all-cards split engine
        (sFNX) counts its penalty window over the last penalty_last_n tokens of the whole context, so the continued prompt gives it the same window and the engine refuses the
        key (GEN: unknown key pen_from): it is not sent.  Hy4-Flash (`strata-hy4`) refuses it too."""
        if self.split_engine or getattr(self, "hy4_engine", False) or prompt_len <= orig_len:
            return ""
        return f" pen_from={orig_len - 1}"

    @staticmethod
    def sampling_keys(sampling: dict, *, hy4: bool = False) -> str:
        keys = ""
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        if hy4:
            # Hy4-Flash (serve/hy4_kind.py): its GEN parser strictly rejects Flash-Next-only keys
            # (cvec, ckpt, pin, hold, pipe, aux_cpus, img_keys, logprobs, allowed, bias).
            for p in sampling.get("strata_hy4_images") or []:
                keys += " image=" + hy4_kind.encode_path(p)
            return keys
        pad = sampling.get("image_pad")                 # an image request's (Service.run()); strata skips the key
        if isinstance(pad, int) and not isinstance(pad, bool):
            keys += f" image_pad={pad}"
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune = sampling.get("strata_tune")
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    keys += f" {k}={float(v)!r}"
            # a layer split's prompt chunks (--prefill-pipe): 0 off, 1 evened out, > 1 the rig's b/a in tokens
            v = tune.get("prefill_pipe")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 262144.0:
                keys += f" pipe={float(v)!r}"
            # --aux-cpus for this request: 1 puts the engine's threads that are neither pool workers nor the host on the
            # spare CPUs, 0 leaves them where they were created (true/false or 1/0; the engine started without a spare CPU
            # ignores a 1).  Anything else is not sent.
            ac = tune.get("aux_cpus")
            if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
                keys += f" aux_cpus={int(ac)}"
        # the thinking budget's hold (HOLD_KEY): set by the server for an engine that says "hold", never by a client
        hold = sampling.get(HOLD_KEY)
        if (isinstance(hold, tuple) and len(hold) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in hold)
                and hold[0] > 0 and hold[1] >= 0):
            keys += f" hold={hold[0]}:{hold[1]}"
        # "strata_checkpoint": false - a one-shot call (a classification, a probe) whose turn no later request
        # extends: no conversation checkpoint for it (#830).  It still reuses a cached prefix.  Absent = as before.
        if sampling.get("strata_checkpoint") is False:
            keys += " ckpt=0"
        # Hy4-Flash (serve/hy4_kind.py): its pictures are files the engine reads and encodes itself, one `image=<path>` key each, in prompt order (spaces and % in a path as %20 and %25)
        for p in sampling.get("strata_hy4_images") or []:
            keys += " image=" + hy4_kind.encode_path(p)
        # #2228: the pictures' keys (hex, in prompt order): the engine matches a picture by them, not by its embeddings
        ik = sampling.get("strata_img_keys")
        if isinstance(ik, list) and ik and all(isinstance(k, str) and k and all(c in "0123456789abcdef" for c in k)
                                               for k in ik):
            keys += " img_keys=" + ",".join(ik)
        # "strata_prefix" (resolved by Service.resolve_prefix to {"tokens": N}): the first N prompt tokens are a shared
        # prefix - the engine pins the checkpoint there.  Absent or unresolved = as before.
        prefix = sampling.get("strata_prefix")
        if isinstance(prefix, dict):
            pn = prefix.get("tokens")
            if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                keys += f" pin={pn}"
        # logprobs: the engine writes an `LP` line after each `T` line (an engine without them ignores
        # the key, so an older engine answers exactly as it did).  Absent = no LP lines at all.
        k = top_logprobs(sampling)
        if k is not None:
            keys += f" logprobs={k}"
            ids = allowed_ids(sampling)
            if ids:
                # only these ids are printed; the engine's comma-separated list, renormalised below
                keys += " allowed=" + ",".join(str(i) for i in ids)
        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def turn_key(self, ids) -> str:
        """`turn_at=POS`: where the prompt's last turn begins (its last token of turn_ids).  strata-poly keeps a
        checkpoint there, which the chat's next request goes on from; the Qwen3.8 engine skips the key and finds the
        place itself."""
        at = next((i for i in range(len(ids) - 1, 0, -1) if ids[i] in self.turn_ids), None)
        return f" turn_at={at}" if at is not None else ""

    def _send(self, text: str, proc0=None):
        btrace("send>", text[:60])
        wlock = getattr(self, "wlock", None)
        try:
            with (wlock if wlock is not None else contextlib.nullcontext()):
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
        except (OSError, AttributeError, ValueError):    # the pipe is gone (or a restart's close() took the process;
            # #6055: close() closed stdin - a write then raises ValueError, which reached the client as a 400 "malformed")
            if getattr(self, "closing", False):
                raise EngineClosing("this instance is draining; retry against the next instance") from None
            raise self._engine_died(proc0) from None

    @staticmethod
    def _encode_bin_tokens(prompt) -> bytes:
        arr = array.array("i", (int(t) for t in prompt))
        if sys.byteorder != "little":
            arr.byteswap()
        return arr.tobytes()

    def _can_bin_tok(self) -> bool:
        if os.environ.get("STRATA_BIN_TOK", "1") == "0":
            return False
        info = getattr(self, "info", None)
        if not isinstance(info, dict) or info.get("bin_tok") != 1:
            return False
        proc = getattr(self, "proc", None)
        stdin = getattr(proc, "stdin", None)
        return getattr(stdin, "buffer", None) is not None

    def _send_tokens(self, header: str, prompt, payload_bytes: bytes | None = None, proc0=None, via_send: bool = True) -> None:
        if not prompt or not self._can_bin_tok():
            line = f"{header} {','.join(str(int(t)) for t in prompt)}"
            if via_send:
                if proc0 is None:
                    self._send(line)
                else:
                    self._send(line, proc0=proc0)
            else:
                btrace("send>", line[:60])
                wlock = getattr(self, "wlock", None)
                try:
                    with (wlock if wlock is not None else contextlib.nullcontext()):
                        self.proc.stdin.write(line + "\n")
                        self.proc.stdin.flush()
                except (OSError, AttributeError, ValueError):
                    if getattr(self, "closing", False):
                        raise EngineClosing("this instance is draining; retry against the next instance") from None
                    raise self._engine_died(proc0) from None
            return
        raw = payload_bytes if payload_bytes is not None else self._encode_bin_tokens(prompt)
        head = f"{header} bin={len(prompt)}\n".encode("ascii")
        btrace("send>", f"{header} bin={len(prompt)}")
        wlock = getattr(self, "wlock", None)
        try:
            with (wlock if wlock is not None else contextlib.nullcontext()):
                stdin = self.proc.stdin
                stdin.flush()
                buf = stdin.buffer
                buf.write(head + raw)
                buf.flush()
        except (OSError, AttributeError, ValueError):
            if getattr(self, "closing", False):
                raise EngineClosing("this instance is draining; retry against the next instance") from None
            raise self._engine_died(proc0) from None

    def _send_for(self, born: int, text: str):
        """#4451: a line meant for the engine process `born`.  After a restart the same slot number belongs to another
        request of the new process: a BSTOP or BYIELD that followed the old request would end that one."""
        if self.gen != born:
            raise EngineDied("the engine restarted while this request was running; it was not completed")
        self._send(text)

    @staticmethod
    def _format_gen_header(cmd: str, max_new: int, keys: str, embeddings=None, slot: int | None = None) -> str:
        name = f"{cmd}I" if embeddings else cmd
        prefix = f"{name} {slot} {int(max_new)}{keys}" if slot is not None else f"{name} {int(max_new)}{keys}"
        if embeddings:
            prefix = f"{prefix} {embeddings}"
        return prefix

    @staticmethod
    def _format_gen_line(cmd: str, max_new: int, keys: str, prompt, embeddings=None, slot: int | None = None) -> str:
        prefix = StrataEngine._format_gen_header(cmd, max_new, keys, embeddings=embeddings, slot=slot)
        return f"{prefix} {','.join(str(int(t)) for t in prompt)}"

    def _send_gen(self, cmd: str, max_new: int, keys: str, prompt, embeddings=None, slot: int | None = None,
                  payload_bytes: bytes | None = None, proc0=None, via_send: bool = True) -> None:
        header = self._format_gen_header(cmd, max_new, keys, embeddings=embeddings, slot=slot)
        self._send_tokens(header, prompt, payload_bytes=payload_bytes, proc0=proc0, via_send=via_send)

    def _send_bco(self, slot: int, prompt, payload_bytes: bytes | None = None) -> None:
        self._send_tokens(f"BCO {slot}", prompt, payload_bytes=payload_bytes)

    def _quarantine_control(self, until: str, born: int, lines_q, slot, holding: bool) -> None:
        """#4451: a request left (cancel, disconnect, error) and the engine has not yet given the line that ends its
        exchange (`until`: DONE of a solo read, BADM of an admission) while it said nothing for DRAIN_TIMEOUT_S.  The control lines (and the
        admission's slot) stay with this exchange - nobody else is given them - until the engine confirms, so what it
        still prints can not reach a later request.  The engine silent for QUARANTINE_S more: it is ended.  (Only after a STOP or
        BSTOP, and only for silence: a generation that is still producing lines is never cut off.)"""
        busy = releasing = claims = None
        if slot is not None:
            busy, releasing, claims = self.slot_busy, self.slot_releasing, self.slot_claims
            if self.gen != born or slot >= len(busy):   # #5657: restart() moves gen before its objects
                slot = None
            else:
                with self.slot_cv:
                    releasing.add(slot)                 # busy stays: no request may take the slot
                    claims.discard(slot)

        def run():
            try:
                line = self._drain_control(until, timeout=self.QUARANTINE_S, born=born, lines_q=lines_q)
                if line is None:
                    self._end_out_of_step(born, "the engine did not end an interrupted request (STOP) in time")
                cont = bool(until == "BADM" and line and line.startswith("BADM ") and line.split()[2:3] == ["1"])
                if slot is not None and self.gen == born:
                    if cont and self.alive():
                        self._release_slot_when_done(slot, None, born)      # it went on in the slot: BSTOP, free at BDONE
                    else:
                        with self.slot_cv:
                            busy[slot] = False
                            releasing.discard(slot)
                            self.slot_cv.notify_all()
            finally:
                if holding:
                    self.ctl.release()
                with self.slot_cv:
                    self.slot_cv.notify_all()
        threading.Thread(target=run, daemon=True).start()

    def _control(self, cancel, on_token, stop_when=None, on_quiet=None, want_lp=False, lines_q=None, phase="prefill"):
        """Reads the control lines of the request on them (GEN / BGEN), yielding None heartbeats.  Calls on_token(id)
        for each `T`; returns ("done", None) at DONE, or ("badm", continues) at BADM (after DONE).  `stop_when()`
        true sends STOP once (the request is then read to its DONE).  `on_quiet()` runs whenever the engine has been
        quiet for half a second: between two PP lines of a read whose chunks take longer than that.

        `want_lp`: a batch admission's token is the only one this reader ever sees with an `LP` line after it (a
        slot's `BT` lines carry none), so a request asking for logprobs there is a `max_tokens` 1 one: read the
        line here, for the request itself (its own lines: the engine's is shared by the slots' readers)."""
        stopped = False
        beat = time.monotonic()
        heard = beat
        cur_phase = phase
        stall_state: dict = {}
        held = NO_LINE                               # a line read while looking for a token's LP line
        lines_q = self.lines if lines_q is None else lines_q   # #4451: the request's own engine's lines (a restart makes new ones)

        def send_stop():
            if lines_q is self.lines:               # (a STOP to the engine that replaced this one would stop another request)
                self._send("STOP")
        while True:
            if held is not NO_LINE:
                line, held = held, NO_LINE
            else:
                try:
                    # A client can leave before the first PP/token.  Poll its Event as often as _take_control does;
                    # the ten-second HTTP heartbeat is independent of how promptly STOP reaches the engine.
                    line = lines_q.get(timeout=0.5)
                except queue.Empty:
                    if cancel.is_set() and not stopped:
                        send_stop()
                        stopped = True
                    stall_s = ENGINE_STALL_S or 0.0
                    if stall_s > 0:
                        self._stall_check(heard, stall_state, stall_s, phase=cur_phase)
                    if on_quiet is not None:
                        on_quiet()
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None
                    continue
            beat = time.monotonic()
            heard = beat
            if stall_state:
                stall_state.clear()
            if line is None:
                raise self._engine_died()
            if not line.startswith(("PP ", "INFO")):
                btrace("ctl<", self._ctl_mode, line.strip()[:60])
            if line.startswith("T "):
                cur_phase = "decode"
                t = int(line[2:])
                if want_lp:
                    # the engine writes the token and its LP line in one flush: the next line is that one, or a
                    # line this reader must still see (held for the next turn, as generate() does)
                    try:
                        held = lines_q.get(timeout=0.5)
                    except queue.Empty:
                        held = NO_LINE
                    if isinstance(held, str) and held.startswith("LP "):
                        own = getattr(cancel, "_strata_lp_lines", None)
                        if own is not None:
                            own.append((t, held))
                        held = NO_LINE
                on_token(t)
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    send_stop()
                    stopped = True
                yield False                              # a token is pending (not a heartbeat)
            elif line.startswith("PP "):
                f = line.split()
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    self.progress = (int(f[1]), int(f[2]))
                    self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                    self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                if not stopped and cancel.is_set():
                    # #879: a Stop during the prompt read went out only after the first token (or after 10 s of
                    # silence, which a stream of PP lines never allows): the engine read the whole prompt first
                    send_stop()
                    stopped = True
                yield None
            elif line.startswith("RESUME "):          # #4636: the reused prefix (the Monitor's Context gauge); read only there
                try:
                    self.reused = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("DONE"):
                self._parse_done(line)
                self._last_done = line
            elif line.startswith("BADM "):
                f = line.split()
                self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1")
                return
            elif line.startswith("BCOK "):               # STRATA_COALESCE_PREFILL: <slot> <tokens>: the slot holds a waiting prompt
                pass
            elif line.startswith("YIELDED "):            # the read gave way (BYIELD): <slot> <tokens read>
                f = line.split()
                if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    self._yielded = (int(f[1]), int(f[2]))
            elif line.startswith("ERR"):
                self._ctl_erred = True                   # #1059: the engine refused it and is idle: no DONE follows
                self._raise_if_fatal_gpu(line)
                raise ValueError(line[4:].strip())
            if line.startswith("DONE") and self._ctl_mode == "solo":
                self._ctl_result = ("done", None)
                return

    def _raise_if_closed_under(self, finish: str | None, cancel: threading.Event) -> None:
        """#6055: a request the engine ended with "cancel" although the request itself was not cancelled, while close()
        is ending the engine: close()'s STOP cut it off.  It failed (EngineClosing, a 503 the client can retry), where
        it used to end as a successful reply with the tokens so far (none, while its prompt was read) and "length"."""
        if finish == "cancel" and getattr(self, "closing", False) and not cancel.is_set():
            raise EngineClosing("this instance is draining; retry against the next instance")

    def _done_finish(self) -> str | None:
        """The finish field of the DONE line the control lines read last (None: none since it was cleared)."""
        f = (getattr(self, "_last_done", None) or "").split()
        return f[5] if len(f) > 5 else None

    def _drain_control(self, until: str, timeout: float | None = None, born: int | None = None, lines_q=None):
        """After a consumer left early: read the control lines up to the next `until` line (DONE or BADM) so the next
        request does not read this one's leftovers.  Returns that line (None: the engine ended or never answered).
        `born`: the engine process (self.gen) the request started on; once that one is gone there is nothing to
        drain - its end line was read already (by the request's own EngineDied), and waiting for another one held
        a request that had failed for the whole 300 s (#1012), or read the lines of the engine that replaced it.
        `timeout` (DRAIN_TIMEOUT_S) is a NO-PROGRESS limit: it counts from the last line the engine wrote, so an engine that
        is still talking (PP / T lines of a read or a decode it was told to stop but has not yet) is never given up on;
        only one that says nothing for that long is."""
        wait_s = self.DRAIN_TIMEOUT_S if timeout is None else timeout
        end = time.monotonic() + wait_s
        lines_q = self.lines if lines_q is None else lines_q
        while time.monotonic() < end:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                line = lines_q.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
            except queue.Empty:
                continue
            if line is None:
                return None
            end = time.monotonic() + wait_s                  # any line is progress
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _apply_bdone(self, f: list[str]) -> None:
        """BDONE counts the admission token too, but its clock starts after the admission's DONE."""
        if len(f) >= 5 and isinstance(self.last, dict):
            admission_ms = self.last.get("decode_ms")
            self.last = {**self.last, "finish": f[3],
                         "decode_ms": admission_ms + float(f[4]) if admission_ms is not None else None,
                         "generated": int(f[2]) if f[2].isdigit() else None}
            for tok in f[5:]:                                # read=<ms>: the turn's read in the slot itself (slot_read)
                key, eq, value = tok.partition("=")
                if eq and key == "read":
                    try:
                        self.last["prompt_ms"] = (self.last.get("prompt_ms") or 0.0) + float(value)
                    except ValueError:
                        pass
                elif eq and key == "drafts":                 # drafts=<checked>:<kept>: the slot's own --batch-mtp counters (#5890)
                    offered, colon, accepted = value.partition(":")
                    if colon and offered.isdigit() and accepted.isdigit():
                        self.last["drafts_offered"] = (self.last.get("drafts_offered") or 0) + int(offered)
                        self.last["drafts_accepted"] = (self.last.get("drafts_accepted") or 0) + int(accepted)

    def _raise_if_fatal_gpu(self, line: str) -> None:
        """#4350: the engine's ERR line "fatal GPU error: ..." means it is ending (its GPU context is gone).  The request in flight fails
        as an engine death (a 503 the client can send again), not as a bad request (400), and the engine counts as ended, so the next
        request starts it again at once instead of finding a closed pipe."""
        text = line[4:].strip()
        if not text.startswith("fatal GPU error"):
            return
        self.last_err = text
        self.ended = True
        raise EngineDied("the GPU reported a fatal error and the engine ended: " + text[len("fatal GPU error:"):].strip()[:200])

    def _bdone_after_eos(self, slot: int, wait_s: float = 2.0, q=None):
        """#1869: a request in a slot whose consumer left at the stop token has its BDONE right behind it (the engine prints it
        in the same window).  Read it here, so the request's figures are the slot leg's (the background wait would eat it,
        and the request kept the admission's single token).  None when it does not come in `wait_s`: then the background
        wait takes over."""
        if q is None and slot >= len(self.slot_q):
            return None
        q = self.slot_q[slot] if q is None else q
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                line = q.get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            if line.startswith("BDONE "):
                return line
        return None

    def _end_out_of_step(self, born: int, what: str) -> None:
        """#4451: the engine did not give a line it owes (a BDONE after BSTOP, a DONE / BADM after STOP) within the
        quarantine: what it may still print can not be told from a later request's lines, so the engine is ended (the
        same end as a silent one, #481) and the next request starts it again.  Only the engine process it concerns."""
        if self.gen == born and self.alive():
            self._silent(what)

    def _release_slot_when_done(self, slot: int, stream: list[int] | None = None, born: int | None = None):
        """A slot whose consumer left (a stop token, a stop string, a disconnect): BSTOP it and free it once the engine
        says BDONE (in the background).  `stream`: the prompt and every token of it so far - with the tokens still to
        come before BDONE, all but the last are what the slot holds then (the next turn of its conversation)."""
        if slot >= len(self.slot_q):                    # the engine restarted with fewer slots: this one is gone
            with self.slot_cv:
                self.slot_claims.discard(slot)
            return
        if born is not None and self.gen != born:       # #4451: the engine this slot belonged to is gone; BSTOP now would stop
            return                                      # (and the wait below would read) a request of the NEW engine
        born = self.gen if born is None else born
        try:
            self._send(f"BSTOP {slot}")
        except EngineDied:
            pass
        q, busy, held = self.slot_q[slot], self.slot_busy, self.slot_held   # this process's: restart() replaces them
        releasing, claims = self.slot_releasing, self.slot_claims
        if self.gen != born:     # #5657: a restart came in since the check above (its number moves before its objects
            return               # do): these sets may be the NEW engine's, whose request holds this slot number now
        with self.slot_cv:
            # Transfer the claim before the waiter can free the slot. A queued BDONE may let the next request
            # claim it immediately; the previous request must not discard that new claim afterwards.
            releasing.add(slot)
            claims.discard(slot)

        def wait():
            end = time.monotonic() + self.QUARANTINE_S      # no-progress limit: every line of the slot starts it again
            tail = list(stream or [])
            confirmed = False
            while time.monotonic() < end:
                try:
                    line = q.get(timeout=5.0)
                except queue.Empty:
                    if self.gen != born or not self.alive():
                        break
                    continue
                if line is None:
                    tail = []
                    break
                end = time.monotonic() + self.QUARANTINE_S
                if line.startswith("BT "):
                    try:
                        tail.append(int(line.split()[2]))
                    except (IndexError, ValueError):
                        tail = []
                if line.startswith("BDONE "):
                    confirmed = True
                    if line.split()[3:4] == ["nonfinite"]:   # #879: the engine dropped the slot's state
                        tail = []
                    break
            if not confirmed:
                tail = []
                # #4451: no BDONE in the quarantine from an engine that still runs: the slot is NOT handed on with its
                # lines still to come - the engine is ended instead (a dead engine's slots are free by being gone)
                self._end_out_of_step(born, "the engine did not end a stopped batch slot (BSTOP) in time")
            held[slot] = tail[:-1] if stream and tail else []
            with self.slot_cv:
                busy[slot] = False
                releasing.discard(slot)
                self.slot_cv.notify_all()
        threading.Thread(target=wait, daemon=True).start()

    def _claim_slot(self, slot: int) -> None:
        """A request takes `slot` (the caller holds slot_cv).  Its earlier sighting as ownerless is dropped: kept, the
        next moment it looked ownerless (a hand-over) counted from that old sighting, and the reaper freed a slot in use
        at once instead of after ORPHAN_SLOT_S."""
        self.slot_busy[slot] = True
        self.slot_claims.add(slot)
        self._orphan_seen.pop(slot, None)

    BGEN_REFUSALS_MAX = 16   # #1994: how often one request tries another slot after the engine refused a BGEN
    SLOT_PARK_S = 2.0        # ... and default park duration when delay_s is not specified

    def _park_slot(self, slot: int, delay_s: float | None = None) -> None:
        """#1994: the engine refused a BGEN for `slot`.  Keep it parked (and immune to orphan reaping) with backoff,
        then give it back: the engine's view has caught up, or the next refusal parks it again."""
        parked = self.__dict__.setdefault("slot_parked", set())
        delay = float(self.SLOT_PARK_S if delay_s is None else delay_s)
        with self.slot_cv:
            self.slot_claims.discard(slot)
            self.slot_busy[slot] = True
            parked.add(slot)
            self._orphan_seen.pop(slot, None)
        busy = self.slot_busy

        def free():
            with self.slot_cv:
                parked.discard(slot)
                if slot not in self.slot_claims and slot not in self.slot_releasing:
                    busy[slot] = False
                self.slot_cv.notify_all()
        t = threading.Timer(delay, free)
        t.daemon = True
        t.start()

    ORPHAN_SLOT_S = 3.0   # #1603: a busy flag nobody owns this long is a leak and is given back

    def _reap_orphan_slots(self) -> list[int]:
        """#1603: free the slots whose busy flag has no owner (no request holds or reserves them, no BDONE wait is
        running for them, and not parked in backoff).  The caller holds slot_cv."""
        now = time.monotonic()
        parked = self.__dict__.get("slot_parked") or ()
        freed = []
        for b, busy in enumerate(self.slot_busy):
            if busy and b not in self.slot_claims and b not in self.slot_releasing and b not in parked:
                first = self._orphan_seen.setdefault(b, now)
                if now - first >= self.ORPHAN_SLOT_S:
                    self.slot_busy[b] = False
                    self._orphan_seen.pop(b, None)
                    freed.append(b)
            else:
                self._orphan_seen.pop(b, None)
        if freed:
            print(f"[strata] parallel: slot(s) {', '.join(map(str, freed))} were marked busy with no request using them "
                  "(issue #1603); freed, the waiting request goes on", flush=True)
            self.slot_cv.notify_all()
        return freed

    YIELDS_MAX = 2   # #656: how often one request's prompt read gives way to a shorter waiting one

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None, new: bool = False, prompt=None):
        """Waits for the control lines (one prompt read at a time), yielding None heartbeats; False when cancelled.
        `after_epoch`: a request whose read gave way lets the requests waiting then go first.
        `new`: the request's first admission (STRATA_ADMIT_SHORT_FIRST orders only these)."""
        entry = [plen, time.monotonic(), new, prompt, cancel]           # (length, arrival, ordered: STRATA_ADMIT_SHORT_FIRST; the prompt and request, for STRATA_COALESCE_PREFILL)
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
            self.arrivals.append(entry[1])
        beat = time.monotonic()
        try:
            while True:
                deadline = getattr(cancel, "_strata_queue_deadline", None)
                if deadline is not None and time.monotonic() >= deadline:
                    raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                if not self.alive() and not getattr(self, "starting", False):
                    # #1012: the engine is gone and nobody is starting it again: this request was not sent, so it
                    # ends now (a clean 503) instead of waiting for control lines nothing will answer on.  While a
                    # restart is under way it keeps waiting and goes on with the new engine.
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                    if turn and new and ADMIT_SHORT_FIRST > 0:
                        turn = self._admit_next() is entry
                left = deadline - time.monotonic() if deadline is not None else 0.5
                if turn and left > 0 and self.ctl.acquire(timeout=min(0.5, left)):
                    if new and ADMIT_SHORT_FIRST > 0:
                        with self.slot_cv:              # a shorter one came while this one waited in acquire()
                            first = self._admit_next() is entry
                        if not first:
                            self.ctl.release()
                            with self.slot_cv:
                                self.slot_cv.notify_all()
                            continue
                    if self.alive():
                        if deadline is not None and time.monotonic() >= deadline:
                            self.ctl.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        break
                    self.ctl.release()                  # it died (or is being restarted) while this one was getting
                    turn = False                        # the lines: not the engine this request was meant for
                if not turn:
                    with self.slot_cv:
                        # #4738 (PR #4738's approach): the turn was read, and the lock given up, before this wait: a
                        # notification sent in between is gone.  Read it again under the lock and only wait when this
                        # request still has to.
                        eligible = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                        if eligible and new and ADMIT_SHORT_FIRST > 0:
                            eligible = self._admit_next() is entry
                        if not eligible or not self.alive():
                            self.slot_cv.wait(timeout=min(0.5, max(0, left)))
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # a heartbeat every 10 s, as the engine's own wait
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                previous_waiting = self.waiting
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
                if (previous_waiting > 1 and self.waiting <= 1) or (new and ADMIT_SHORT_FIRST > 0):
                    # a waiter that leaves (cancelled, closed) can make another one the next in turn: tell it
                    self.slot_cv.notify_all()
        with self.slot_cv:
            self.ctl_epoch += 1
            self.slot_cv.notify_all()
        return True

    def _release_preslot(self, cancel):
        """STRATA_COALESCE_PREFILL: the request that was given a slot ahead of its turn left before using it."""
        slot = getattr(cancel, "_strata_preslot", None)
        if slot is None:
            return
        cancel._strata_preslot = None
        with self.slot_cv:
            self.slot_busy[slot] = False
            self.slot_claims.discard(slot)
            self.slot_cv.notify_all()

    def _co_n(self) -> int:
        """The prompts one read takes together (STRATA_COALESCE_PREFILL).  Unset: an engine that says co_read=1
        (strata-poly) takes as many as it has batch slots: 16 chat requests of Qwen3.6 at 12 GB, each prompt read on
        its own, waited 3.5-4.5 s for the last first token, and 1.1 s read together; others take one."""
        if os.environ.get("STRATA_COALESCE_PREFILL") is not None:
            return COALESCE_PREFILL
        info = self.info or {}
        return int(info.get("batch_slots") or 0) if info.get("co_read") == 1 else 0

    def _coalesce(self, cancel, lead_prompt):
        """STRATA_COALESCE_PREFILL (the caller holds the control lines and sends its BGEN right after): reserve free slots
        for requests still waiting for the control lines and send their prompts as BCO lines; the engine reads them in the
        same layer-major pass as the BGEN's prompt.  Each follower finds its slot in cancel._strata_preslot."""
        co_n = self._co_n()
        picked = []
        total = len(lead_prompt)
        def seen() -> int:
            now = time.monotonic()
            with self.slot_cv:
                return max(sum(1 for t in self.arrivals if now - t <= COALESCE_BURST_MS / 1000.0), 1 + len(self.wait_lens))
        recent = seen()
        if recent < COALESCE_MIN_REQS and COALESCE_WAIT_MS > 0:
            time.sleep(0.010)                        # (the first request of a burst holds the lines before its neighbours have arrived)
            recent = seen()
        if recent < COALESCE_MIN_REQS:
            return                                   # one or two requests on this engine: a plain read, at most 10 ms lost
        if COALESCE_WAIT_MS > 0:
            time.sleep(COALESCE_WAIT_MS / 1000.0)    # the requests of a burst reach the server a few ms apart
        with self.slot_cv:
            for e in list(self.wait_lens):
                if len(picked) >= co_n - 1:
                    break
                prompt = e[3] if len(e) > 4 else None
                rq = e[4] if len(e) > 4 else None
                if prompt is None or rq is None or rq is cancel or getattr(rq, "_strata_preslot", None) is not None:
                    continue
                if getattr(rq, "_strata_co", False) or len(prompt) < 32 or total + len(prompt) > COALESCE_TOKENS:
                    continue
                slot = self.pick_slot(prompt)
                if slot is None:
                    break
                self.slot_busy[slot] = True
                self.slot_claims.add(slot)
                self.slot_held[slot] = []
                rq._strata_preslot = slot
                rq._strata_co = True
                total += len(prompt)
                picked.append((slot, prompt, getattr(rq, "_strata_prompt_bytes", None)))
        for slot, prompt, payload_bytes in picked:
            self._send_bco(slot, prompt, payload_bytes=payload_bytes)
        if picked:
            print(f"[strata] coalesce: {len(picked)} waiting prompt(s) ({total - len(lead_prompt)} tokens) read with this "
                  f"request's {len(lead_prompt)}", flush=True)

    def _admit_next(self):
        """STRATA_ADMIT_SHORT_FIRST=<tokens> (the caller holds slot_cv): the new request that takes the control lines
        next - one whose prompt is at most that long (it reads little) before a longer one, in arrival order within
        each; a longer one that has waited STRATA_ADMIT_MAX_WAIT_S counts as short (it is never held back for good).
        Off (unset or 0): whoever gets the lock first, as before.  Only the order changes, never what is read."""
        now = time.monotonic()
        ordered = [e for e in self.wait_lens if len(e) > 2 and e[2]]
        if not ordered:
            return None
        return min(ordered, key=lambda e: (0 if e[0] <= ADMIT_SHORT_FIRST or now - e[1] >= ADMIT_MAX_WAIT_S else 1,
                                           e[1]))

    SOLO_AGAIN_MAX = 2      # how often a request left alone in a slot goes back to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... only with at least this many tokens still allowed (max_tokens)

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """A request decoding in a slot that is alone now (no other slot busy, nobody waiting) goes back to the solo
        path with its MTP drafts: the engine continues it from the slot's sessions (its slot cache; INFO
        slot_cache=1).  STRATA_PARALLEL_SOLO=0 keeps it in the slot."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or os.environ.get("STRATA_PARALLEL_SOLO") == "0"):
            return False
        if self.slot_read and self._several_chats():        # its next turn is read in this slot: it stays
            return False
        with self.slot_cv:
            return sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0

    # INFO slot_read=1: the engine reads the next turn of a conversation in the slot that holds it - no copy to its
    # main sessions and back, no other slot stopped (BGEN ... slot_read=1; it answers DONE and BADM without a token).
    # While several conversations are going on - requests in two or more slots within PARALLEL_STICKY_S seconds
    # (STRATA_PARALLEL_STICKY_S, default 20; 0: never) - a conversation stays in its slot: its next turn goes there
    # even when no other request runs at that moment, and a request left alone in its slot does not move to the solo
    # path.  Each move between the two is a copy of the whole conversation's K/V (0.3 s at 178K tokens on 2x RTX 3090,
    # with every slot stopped), and the request that arrives next stops the solo one to put it back in a slot.  A slot
    # that decodes alone is slower than the solo path, though (one group's windows, no overlap between the cards),
    # so the time is short: once the other conversations have been quiet that long, the next turn is the solo path's.
    PARALLEL_STICKY_S = float(os.environ.get("STRATA_PARALLEL_STICKY_S", "20") or 0)

    @property
    def slot_read(self) -> bool:
        return bool((self.info or {}).get("slot_read")) and os.environ.get("STRATA_SLOT_READ") != "0"

    def _several_chats(self) -> bool:
        """Requests ran in two or more slots within the last PARALLEL_STICKY_S seconds."""
        if self.PARALLEL_STICKY_S <= 0:
            return False
        now = time.time()
        with self.slot_cv:
            return sum(1 for b in range(self.batch)
                       if self.slot_busy[b] or now - self.slot_used[b] <= self.PARALLEL_STICKY_S) >= 2

    def _turn_in_slot(self, prompt: list[int]) -> bool:
        """This prompt is the next turn of a conversation a free slot holds, and several conversations are going on:
        it is read in that slot (slot_read) instead of on the solo path."""
        if not self.slot_read or not self._several_chats():
            return False
        with self.slot_cv:
            agreed = {}
            return any(not self.slot_busy[b] and self._slot_prefix(b, prompt, agreed) >= self.SLOT_PREFIX_MIN
                       for b in range(self.batch))

    def _shorter_waiting(self, plen: int) -> bool:
        """#656: someone waits for the control lines with a prompt under half this one's: worth giving way to."""
        with self.slot_cv:
            return any(e[0] * 2 <= plen for e in self.wait_lens)

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        """--batch.  Alone (no slot busy, nobody waiting): the solo path (GEN, with drafts: the fastest stream)
        - and when another request arrives meanwhile, this one is STOPped and continues in a batch slot (BGEN with
        its prompt + what it generated: the engine reuses that prefix).  Otherwise: BGEN into a free slot, then the
        slot's own BT lines until BDONE.  Several requests run at once; the control lines (prompt reading, admission)
        are taken one request at a time - and a long prompt read gives way at a chunk boundary to a waiting request
        with a much shorter prompt (#656: `BYIELD <slot>`; the part read waits in a slot and the read goes on after).
        A consumer that stops early leaves the engine in step: the solo request is STOPped and read to its DONE, an
        admission to its BADM, a slot is BSTOPped and freed at its BDONE."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress, self.progress_ms, self.reused = None, 0, 0
        born = self.gen                                 # the engine process this request is sent to
        hold = (sampling or {}).get(HOLD_KEY)           # the thinking budget's hold (P2b): the reasoning tokens left when this pass starts, and </think>'s id
        keys0 = self.sampling_keys({k: v for k, v in (sampling or {}).items() if k != HOLD_KEY}, hy4=getattr(self, "hy4_engine", False))   # (the hold's key goes on per leg: leg_keys below)
        # turn_at as the one-request path sends it: the engine reads a prompt in calls that stop at that checkpoint,
        # and Inkling 2's greedy answer depends on how a prompt's rows are grouped into calls
        keys0 += "" if getattr(self, "hy4_engine", False) else self.turn_key(ids)
        # logprobs: only an admission's token can have an LP line here (the slot's "BT" lines carry none), so the
        # server refuses these requests unless max_tokens is 1.  The lines go to the request itself, through its
        # cancel Event: several requests read control lines at once, and the engine's lp_lines is one attribute.
        want_lp = top_logprobs(sampling or {}) is not None
        if want_lp:
            cancel._strata_lp_lines = LPLines(cancel)
        out: list[int] = []
        pending: list[int] = []
        began, first_at = time.time(), None     # the request's own clocks: a slot's live view shows them in every leg
                                                # (a leg after another one starts with the reply so far)
        def arrived(t):
            nonlocal first_at
            if first_at is None:
                first_at = time.time()
            pending.append(t)
        prompt, left = list(ids), int(max_new)

        def leg_keys() -> str:
            """The budget's hold counts what this pass still has: a leg that starts after `out` tokens of it holds the rest (at least one);
            once </think> is in `out` the hold is over and no key goes."""
            if isinstance(hold, tuple) and len(hold) == 2 and hold[0] > 0 and hold[1] >= 0 and hold[1] not in out:
                return keys0 + f" hold={max(1, hold[0] - len(out))}:{hold[1]}"
            return keys0
        orig_len = len(prompt)  # a leg that continues (prompt + what it generated) names where the reply began: pen_from, the penalty window's start
        reused0 = None      # the first read's reused tokens: a continued leg's count includes this request's own output
        carry = {}          # #1869: the figures of the legs that ended in a hand-back to the solo path (the final DONE adds to them)
        yielded_legs = []    # prompt reads that gave way before producing output
        bin_ok = self._can_bin_tok()
        prompt_bytes = self._encode_bin_tokens(prompt) if bin_ok else None
        if prompt_bytes is not None:
            cancel._strata_prompt_bytes = prompt_bytes
        ok = yield from self._take_control(cancel, len(prompt), new=True,
                                           prompt=prompt if (self._co_n() > 1 and not embeddings) else None)
        if not ok:
            self._release_preslot(cancel)
            return
        holding, born = True, self.gen                  # (the engine it now has the control lines of)
        lines_q, sq = self.lines, self.slot_q           # #4451: ... and its queues; a restart makes new ones, and a request
        #                                                 of the old process must never read (or answer on) the new ones
        btrace("ctl acquired")
        slot, gen0, reserved = None, None, None
        pre = getattr(cancel, "_strata_preslot", None)
        if pre is not None:                             # STRATA_COALESCE_PREFILL: a request before this one read the prompt into this slot
            slot, cancel._strata_preslot = pre, None
        phase = "none"            # solo -> (admit -> slot) ; "done" once the engine has finished with this request
        stop_sent = False
        admission_pending, admission_before = False, None   # the admission's DONE is partial until BADM 0 or BDONE
        yields, solo_again, refused = 0, 0, 0
        admit_wait, admit_since, admit_said = False, 0.0, False   # #1603: waiting for a slot, since when, said
        try:
            while True:   # a request in a slot that is left alone goes back to the solo path
                if not holding:
                    ok = yield from self._take_control(cancel, len(prompt))
                    if not ok:
                        return
                    holding, born = True, self.gen                  # (the engine it now has the control lines of)
                    lines_q, sq = self.lines, self.slot_q           # (it holds no slot of the engine before: nothing to lose)
                with self.slot_cv:
                    alone = not any(self.slot_busy) and self.waiting == 0
                if alone and left > 1 and not (not embeddings and self._turn_in_slot(prompt)):
                    pf = self.pen_from_key(orig_len, len(prompt))
                    self._last_done = None                  # (#879: this request's DONE decides below)
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    self._send_gen("GEN", left, f"{leg_keys()}{pf}", prompt, embeddings=embeddings,
                                   payload_bytes=prompt_bytes)
                    if deadline is not None:
                        cancel._strata_queue_deadline = None
                    started = getattr(cancel, "_strata_queue_started", None)
                    if started is not None:
                        started()
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():
                        with self.slot_cv:
                            return self.waiting > 0

                    def give_way():   # at a PP line, and between two far apart (the engine takes it at its next boundary)
                        nonlocal reserved
                        if (reserved is None and not out and not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            with self.slot_cv:          # the slot the part read will wait in
                                reserved = self.pick_slot(prompt)
                                if reserved is not None:
                                    self._claim_slot(reserved)
                            if reserved is not None:
                                self._send_for(born, f"BYIELD {reserved}")
                    for x in self._control(cancel, arrived, stop_when=others, on_quiet=give_way,
                                           want_lp=want_lp, lines_q=lines_q, phase="prefill"):
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # a heartbeat (False: a token, flushed above)
                            give_way()
                            yield None
                    phase = "none"                          # its DONE is read
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._done_finish() == "nonfinite":    # #879 (never promoted to a slot)
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        yielded_legs.append(self.last)
                        slot, reserved = reserved, None     # gave way: the read goes on in that slot (below)
                    elif reserved is not None:              # it did not give way: the slot is free again
                        with self.slot_cv:
                            self.slot_busy[reserved] = False
                            self.slot_claims.discard(reserved)
                            self.slot_cv.notify_all()
                        reserved = None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = int(max_new) - len(out)
                        if cancel.is_set() or left <= 0 or finish in ("stop", "length", "hold") or (out and out[-1] in self.eos_ids):
                            return                          # ("hold": the budget's cut: the caller wraps up or asks for more)
                        if reused0 is None:
                            reused0 = (self.last or {}).get("reused")
                        carry_leg(carry, self.last)         # #1869: the solo leg's figures; the slot's admission (a copy of
                                                            # the held prefix: prompt_read 1) and BDONE replace them
                        prompt = list(ids) + out            # promoted: it continues in a batch slot from here
                        if bin_ok:
                            prompt_bytes = (prompt_bytes + self._encode_bin_tokens(out)) if (prompt_bytes is not None and out) else self._encode_bin_tokens(prompt)
                            cancel._strata_prompt_bytes = prompt_bytes
                while True:
                    if slot is None:
                        # a free slot (they free themselves at BDONE, which needs no control lines): the one that holds
                        # the start of this prompt (its conversation's last turn), else the one used longest ago.
                        # With none free the control lines are given back while waiting: a slot can be held by a read
                        # that gave way (BYIELD) and needs them to go on, so waiting with them is a deadlock - long,
                        # long, short at 0.25 s steps under parallel: 2 (ENGINE_REVIEW finding 1, reproduced in 0.1.41).
                        while True:
                            deadline = getattr(cancel, "_strata_queue_deadline", None)
                            if deadline is not None and time.monotonic() >= deadline:
                                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                            if holding:
                                with self.slot_cv:
                                    slot = self.pick_slot(prompt)
                                    if slot is not None:
                                        self._claim_slot(slot)
                                        if admit_wait:
                                            admit_wait = False
                                            self.admitting = max(0, self.admitting - 1)
                                            if PAR_COUNTERS:                # STRATA_PAR_COUNTERS=1: time spent waiting for a free slot
                                                self.par_counters["queued"] += 1
                                                self.par_counters["queue_wait_s"] += time.monotonic() - admit_since
                                        break
                                    if not admit_wait:          # #1603: counted while it waits for a slot (it holds no
                                        admit_wait, admit_since = True, time.monotonic()   # control lines then)
                                        self.admitting += 1
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                if self.pick_slot(prompt) is None:
                                    if not admit_wait:          # #1603: counted while it waits for a slot (it holds no
                                        admit_wait, admit_since = True, time.monotonic()   # control lines then)
                                        self.admitting += 1
                                    if (ENGINE_STALL_S or 0) > 0 and time.monotonic() - admit_since >= ENGINE_STALL_S:
                                        # the stall check of #1317 only watches a request on the control lines; one
                                        # waiting here is covered by looking for a slot nobody owns, and by saying so
                                        if not admit_said:
                                            admit_said = True
                                            busy = [b for b, v in enumerate(self.slot_busy) if v]
                                            print(f"[strata] parallel: a request has waited {time.monotonic() - admit_since:.0f} s "
                                                  f"for a free slot (busy: {busy}, in use: {sorted(self.slot_claims)}, "
                                                  f"ending: {sorted(self.slot_releasing)}) (issue #1603)", flush=True)
                                    self._reap_orphan_slots()
                                if self.pick_slot(prompt) is None:
                                    wait_remaining = deadline - time.monotonic() if deadline is not None else 1.0
                                    self.slot_cv.wait(timeout=min(1.0, max(0, wait_remaining)))
                            if cancel.is_set():
                                return
                            if not holding:
                                ok = yield from self._take_control(cancel, len(prompt))
                                if not ok:
                                    return
                                holding, born = True, self.gen
                                lines_q, sq = self.lines, self.slot_q   # (a slot is claimed below, on this engine)
                    if self._yielded is not None:           # it gave way: the others waiting then go first
                        self.slot_held[slot] = list(prompt[:self._yielded[1]])
                        self._yielded = None
                        yields += 1
                        self.ctl.release()
                        holding = False
                        with self.slot_cv:
                            epoch = self.ctl_epoch
                        ok = yield from self._take_control(cancel, len(prompt), after_epoch=epoch)
                        if not ok:
                            return
                        if self.gen != born:                    # #4451: the slot it holds was the old engine's
                            holding = True
                            raise EngineDied("the engine restarted while this request waited for it; it was not completed")
                        holding, born = True, self.gen                  # (the engine it now has the control lines of)
                    while not sq[slot].empty():
                        sq[slot].get_nowait()
                    pf = self.pen_from_key(orig_len, len(prompt))
                    sr = " slot_read=1" if self.slot_read else ""    # (the engine may answer without a token: adm_from)
                    live = {"slot": slot, "request_id": getattr(cancel, "_strata_request_id", None),
                            "state": "reading", "prompt_tokens": len(prompt), "prompt_read": 0, "generated": 0,
                            "started": began, "first_token": None}
                    deadline = getattr(cancel, "_strata_queue_deadline", None)
                    if deadline is not None and time.monotonic() >= deadline:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    self.slot_live[slot] = live
                    self._last_done = None                  # (#879: this admission's DONE decides below)
                    if self._co_n() > 1 and not embeddings:
                        self._coalesce(cancel, prompt)
                    self._send_gen("BGEN", left, f"{leg_keys()}{pf}" if embeddings else f"{leg_keys()}{pf}{sr}",
                                   prompt, embeddings=embeddings, slot=slot, payload_bytes=prompt_bytes)
                    if deadline is not None:
                        cancel._strata_queue_deadline = None
                    started = getattr(cancel, "_strata_queue_started", None)
                    if started is not None:
                        started()
                    self.slot_held[slot] = []               # the admission overwrites what the slot held
                    adm_from = len(out)                     # (the admission's own token comes after these)
                    admission_pending, admission_before = True, self.last
                    phase = "admit"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                    self._ctl_erred = False
                    asked = False

                    def ask():        # as give_way above, for the slot this admission reads into
                        nonlocal asked
                        if (not asked and not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            self._send_for(born, f"BYIELD {slot}")
                            asked = True

                    def note_progress():
                        # the terminal layer's live prompt counter (the batch admission path)
                        if self.progress and live["state"] == "reading":
                            live["prompt_read"] = self.progress[0]
                    try:
                        for x in self._control(cancel, arrived, on_quiet=lambda: (ask(), note_progress()),
                                               want_lp=want_lp, lines_q=lines_q, phase="admit"):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask()
                                note_progress()
                                yield None
                    except ValueError as e:
                        # #1994: the engine says this slot is not free (its view and ours differ for a moment, or a
                        # slot it still holds).  That is not the request's fault and nothing was read: park the slot
                        # with exponential backoff, release ctl if no other slot is immediately free, and retry.
                        if not (self._ctl_erred and str(e).startswith("BGEN:") and left >= 1 and not cancel.is_set()):
                            raise
                        refused += 1
                        print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        scale = float(self.SLOT_PARK_S) / 2.0
                        backoff_s = min(4.0 * scale, 0.5 * scale * (2 ** min(refused - 1, 3)))
                        self._park_slot(slot, delay_s=backoff_s)
                        slot = None
                        with self.slot_cv:
                            has_free = self.pick_slot(prompt) is not None
                        if not has_free and holding:
                            self.ctl.release()
                            holding = False
                        continue
                    cont = bool(self._ctl_result and self._ctl_result[1])
                    admission_pending = cont
                    phase = "slot" if cont else "none"
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if not cont and self._done_finish() == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if not cont:
                        self._raise_if_closed_under(self._done_finish(), cancel)   # #6055
                    if not cont and self._yielded is not None and self._yielded[0] == slot and not cancel.is_set():
                        yielded_legs.append(self.last)
                        continue                            # gave way: again once the shorter request is in
                    break
                self.ctl.release()
                holding = False
                if not cont:
                    return
                # slot_read: a turn read in the slot itself has no admission token - the slot's first BT is the reply's first
                adm_tok = len(out) > adm_from
                live.update(state="decoding" if adm_tok else "reading", first_token=(first_at or time.time()) if adm_tok else None,
                            generated=len(out))
                gen0 = len(out) - 1 if adm_tok else len(out)   # the admission's own token: the slot feeds it first
                going_solo = False
                slot_heard = time.monotonic()
                slot_stall_state: dict = {}
                while True:
                    try:
                        poll_s = 0.25 if getattr(cancel, "_fast_poll", False) else 10.0
                        line = sq[slot].get(timeout=poll_s)
                    except queue.Empty:
                        if self.gen != born:                # #4451: the engine it was admitted on is gone (and so is its slot)
                            phase = "none"
                            raise EngineDied("the engine restarted while this request was running; it was not completed")
                        if cancel.is_set() and not stop_sent:
                            self._send_for(born, f"BSTOP {slot}")
                            stop_sent = True
                        stall_s = ENGINE_STALL_S or 0.0
                        if stall_s > 0:
                            self._stall_check(slot_heard, slot_stall_state, stall_s, phase="decode")
                            slot_age = time.monotonic() - slot_heard
                            if getattr(self, "_last_output_at", 0.0) > slot_heard and slot_age >= stall_s * 2.0:
                                phase = "none"
                                raise self._silent(
                                    f"batch slot {slot} produced no output for {slot_age:.0f} s "
                                    "while other engine output continued (frozen slot; STRATA_ENGINE_STALL_S sets this)"
                                )
                        yield None
                        continue
                    slot_heard = time.monotonic()
                    if slot_stall_state:
                        slot_stall_state.clear()
                    if line is None:
                        phase = "none"
                        raise self._engine_died()
                    if line.startswith("BT "):
                        t = int(line.split()[2])
                        out.append(t)
                        live["generated"] = len(out)
                        if live["first_token"] is None:
                            live.update(state="decoding", first_token=first_at or time.time())
                        if cancel.is_set():
                            if not stop_sent:
                                self._send_for(born, f"BSTOP {slot}")
                                stop_sent = True
                            continue
                        yield t
                        if not going_solo and not stop_sent and self._may_go_solo(int(max_new) - len(out), solo_again,
                                                                                  embeddings):
                            self._send_for(born, f"BSTOP {slot}")   # alone now: on with the drafts (below)
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._apply_bdone(f)
                        admission_pending = False
                        # what the slot's sessions hold now: the prompt and every token fed (all but the last one)
                        self.slot_held[slot] = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                        if f[3:4] == ["nonfinite"]:              # #879: the engine dropped the slot's state
                            self.slot_held[slot] = []
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        self._raise_if_closed_under(f[3] if len(f) > 3 else None, cancel)   # #6055
                        if (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < int(max_new)
                                and not (out and out[-1] in self.eos_ids)):
                            # the solo path continues it: the engine copies the slot's sessions back (all but the
                            # last token are in them) and decodes with MTP drafts again
                            carry_leg(carry, self.last)         # #1869: the solo path's DONE replaces these figures
                            self.slot_live[slot] = None
                            self.slot_used[slot] = time.time()
                            with self.slot_cv:
                                self.slot_busy[slot] = False
                                self.slot_claims.discard(slot)
                                self.slot_cv.notify_all()
                            slot, gen0 = None, None
                            if reused0 is None:
                                reused0 = (self.last or {}).get("reused")
                            prompt, left = list(ids) + out, int(max_new) - len(out)
                            if bin_ok:
                                prompt_bytes = self._encode_bin_tokens(prompt)
                                cancel._strata_prompt_bytes = prompt_bytes
                            solo_again += 1
                            btrace("back to the solo path")
                            break
                        return
        finally:
            # a consumer that left early (or an error): keep the engine and this server in step
            btrace("finally phase", phase, "slot", slot, "holding", holding)
            undrained = None                            # the line this request's exchange still owes, from an engine that runs
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"                      # #1012: its engine is gone: nothing to stop or drain
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"                      # #1059: it ended on the engine's ERR: no DONE to wait 300 s for
                if phase == "solo":
                    self._send_for(born, "STOP")
                    if self._drain_control("DONE", born=born, lines_q=lines_q) is None and self.gen == born and self.alive():
                        undrained = "DONE"
                elif phase == "admit":
                    if len(out) == adm_from:            # still reading the prompt (no admission token yet): abort the read
                        self._send_for(born, "STOP")
                    line = self._drain_control("BADM", born=born, lines_q=lines_q)
                    if line and line.startswith("BADM "):
                        admission_pending = line.split()[2:3] == ["1"]
                    if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
                        phase = "slot"
                    elif line is None and self.gen == born and self.alive():
                        undrained = "BADM"
            except EngineDied:
                pass
            handed = False
            if undrained is not None:
                # #4451: the engine has not said it is done with this request; whatever it prints later must not be read
                # by the next one.  The control lines (and the admission's slot) stay quarantined until it does.
                self._quarantine_control(undrained, born, lines_q, slot if undrained == "BADM" else None, holding)
                holding, handed = False, True
            bdone_in = False
            if phase == "slot" and slot is not None and out and out[-1] in self.eos_ids and self.gen == born:
                bd = self._bdone_after_eos(slot, q=sq[slot])    # (#1869) the slot's figures, not the admission's
                if bd is not None:
                    self._apply_bdone(bd.split())
                    admission_pending = False
                    bdone_in = True
            ended_on_yield = bool(yielded_legs and self.last is yielded_legs[-1])
            if admission_pending and isinstance(self.last, dict) and (self.last is not admission_before or carry):
                # A background drain owns the rest. The admission's one token and time are not this request's totals.
                self.last = {**self.last, "generated": None, "decode_ms": None}
            if reused0 is not None and isinstance(self.last, dict):
                self.last = {**self.last, "reused": reused0}
            if carry and isinstance(self.last, dict):
                self.last = add_carry(carry, self.last)
            earlier_reads = yielded_legs[:-1] if ended_on_yield else yielded_legs
            if earlier_reads and isinstance(self.last, dict):
                self.last = prefill_leg_stats(earlier_reads, self.last, len(ids))
            if holding:
                self.ctl.release()
            if admit_wait:
                with self.slot_cv:
                    self.admitting = max(0, self.admitting - 1)
            # #4451 / #5657: capture this generation's slot tables before checking self.gen == born, after the drains and
            # waits above (a restart advances self.gen before replacing these objects for the new engine's requests)
            busy, claims, held, used, live_slots = (
                self.slot_busy, self.slot_claims, self.slot_held, self.slot_used, self.slot_live,
            )
            same = self.gen == born
            if reserved is not None and same and reserved < len(busy):
                with self.slot_cv:
                    busy[reserved] = False
                    claims.discard(reserved)
                    self.slot_cv.notify_all()
            if slot is not None and same and not handed and slot < len(busy):
                live_slots[slot] = None
                used[slot] = time.time()
                if phase == "slot" and bdone_in:
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    held[slot] = stream[:-1] if stream else []     # as the BDONE wait leaves it
                    with self.slot_cv:
                        busy[slot] = False
                        claims.discard(slot)
                        self.slot_cv.notify_all()
                elif phase == "slot":
                    held[slot] = []
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self._release_slot_when_done(slot, stream, born)    # freed at its BDONE
                else:
                    with self.slot_cv:
                        busy[slot] = False
                        claims.discard(slot)
                        self.slot_cv.notify_all()

    slot_groups = 1         # --batch-groups (set when the engine starts)
    SLOT_PREFIX_MIN = 512   # a held prefix shorter than this is not worth unbalancing the pipeline's groups
    SIDE_REQUEST_MIN = 2048  # #6463: protect large parked conversations (>= this many tokens) from tiny side-request eviction
    BRANCH_BOUNDARY_MIN = 8192   # the engine's message-boundary checkpoint (STRATA_CACHE_MESSAGE_BOUNDARY) starts at this many tokens
    TURN_ID = 248045        # <|im_start|>: the engine's default --turn-token (its turn checkpoint sits at the last one)

    def _slot_agree(self, b: int, prompt: list[int], agreed: dict) -> int:
        """How many leading tokens slot b's held stream and the prompt share (slice compares: streams reach 100k
        tokens); `agreed` keeps the answers of one decision."""
        if b not in agreed:
            h = self.slot_held[b]
            lo, hi = 0, min(len(h), len(prompt))
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if h[:mid] == prompt[:mid]:
                    lo = mid
                else:
                    hi = mid - 1
            agreed[b] = lo
        return agreed[b]

    def _slot_prefix(self, b: int, prompt: list[int], agreed: dict) -> int:
        """What of `prompt` slot b's cache serves (the caller holds slot_cv): the slot's whole held stream (the prompt
        and what it decoded) when this prompt continues it, else its turn checkpoint - the engine takes one at the
        last <|im_start|> of a prompt (the next request of the chat renders the history again, but not the reply it
        decoded or the assistant header), so a prompt that agrees with the held tokens up to there is that chat's
        next turn too (#2518: it was only found by the engine's own source search, after pick_slot had sent it to
        another slot and the request in that slot had overwritten the chat whose cache the next one needed)."""
        h = self.slot_held[b]
        if not h:
            return 0
        if len(h) < len(prompt) and prompt[:len(h)] == h:
            return len(h)
        turn_id = self.TURN_ID
        last = -1
        for idx in range(len(h) - 1, -1, -1):
            if h[idx] == turn_id:
                last = idx
                break
        if last < 0:
            return 0
        lo = self._slot_agree(b, prompt, agreed)
        if 0 < last < len(prompt) and last <= lo:
            return last
        # a branch: the same history with the last question replaced agrees with the held stream only up to an
        # EARLIER message boundary, where the engine may hold a checkpoint of this chat
        # (STRATA_CACHE_MESSAGE_BOUNDARY, prefixes of at least BRANCH_BOUNDARY_MIN tokens).  The engine finds that
        # source itself but copies it into the slot chosen here, so another chat's slot would be overwritten (#2518).
        i = min(lo, len(prompt) - 1, last - 1)
        if i < self.BRANCH_BOUNDARY_MIN:
            return 0
        found_branch = -1
        for idx in range(i, self.BRANCH_BOUNDARY_MIN - 1, -1):
            if h[idx] == turn_id:
                found_branch = idx
                break
        if found_branch < 0:
            return 0
        i = found_branch
        # a boundary every other held conversation shares as well (the system prompt and tools of one client) says
        # nothing about whose it is: the old order (an empty slot, then the least recent one) keeps all chats
        if not any(self._slot_agree(c, prompt, agreed) < i for c in range(self.batch) if c != b and self.slot_held[c]):
            return 0
        return i

    def pick_slot(self, prompt: list[int]) -> int | None:
        """A free slot for `prompt` (the caller holds slot_cv): the one whose held tokens are the longest start of the
        prompt (the engine then reads only the rest), else an empty one, else the one used longest ago - so the
        conversations other slots hold stay for their next turns.  None: every slot is busy."""
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None
        gs = getattr(self, "slot_gs", 0)
        if gs > 1:
            # pipelined groups of several slots: the engine keeps no idle slot below a busy one as a conversation cache
            # (its pad row writes the slot), so nothing is worth keeping free for a next turn.  A group's window spans
            # its slots up to its last busy one, so first fill a hole below a busy slot of the same group (it costs no
            # extra row), then follow the spreading order
            # (reported on #793: least-recently-used picks left leading holes, [_ B], that cost a whole row each)
            def fills_hole(b):
                g0 = b - b % gs
                return any(self.slot_busy[x] for x in range(b + 1, g0 + gs))
            return min(free, key=lambda b: (not fills_hole(b), self.slot_order.index(b)))
        agreed = {}
        held_prefix = lambda b: self._slot_prefix(b, prompt, agreed)
        best = max(free, key=held_prefix)
        # without --batch-groups a held prefix of any length is taken, as before
        if held_prefix(best) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1):
            return best
        # with --batch-groups: the group with the fewest busy slots first, so the requests spread over the
        # pipeline's stages (two requests in one group leave the other stage idle); then empty, then least recent
        busy_in = {}
        for b in range(self.batch):
            if self.slot_busy[b]:
                busy_in[self.slot_group[b]] = busy_in.get(self.slot_group[b], 0) + 1
        return min(free, key=lambda b: (busy_in.get(self.slot_group[b], 0) if self.slot_groups > 1 else 0,
                                        bool(self.slot_held[b]),
                                        len(self.slot_held[b]) >= self.SIDE_REQUEST_MIN,
                                        self.slot_used[b]))

    def slots_view(self) -> list[dict]:
        """/metrics: each batch slot - idle (with the tokens it holds for a next turn), reading or decoding."""
        now, view = time.time(), []
        for b in range(self.batch):
            r = self.slot_live[b]
            if r is None:
                view.append({"slot": b, "state": "idle", "held_tokens": len(self.slot_held[b])})
                continue
            ft = r.get("first_token")
            view.append({"slot": b, "state": r["state"], "prompt_tokens": r["prompt_tokens"],
                         "prompt_read": r.get("prompt_read") if r["state"] == "reading" else None,
                         "generated": r["generated"], "elapsed_s": round(now - r["started"], 1),
                         "tok_s": round(r["generated"] / max(1e-6, now - ft), 1) if ft else None})
        return view

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        bias_api.validate_request(sampling or {}, self, None)
        refuse_for_split(self, sampling or {})
        if getattr(self, "batch", 0) and not prefill_only:
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings)
            return
        if prefill_only and getattr(self, "batch", 0) and hasattr(self, "_exclusive_control"):
            with self._exclusive_control():
                yield from self._generate_solo(ids, max_new, sampling, cancel,
                                               embeddings=embeddings, prefill_only=prefill_only)
            return
        yield from self._generate_solo(ids, max_new, sampling, cancel,
                                       embeddings=embeddings, prefill_only=prefill_only)

    def _generate_solo(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        self.progress, self.progress_ms, self.reused = None, 0, 0
        self.prefill_tok_s_mean = None
        lines_q, wlock, stop_line = self.lines, getattr(self, "wlock", None), "STOP\n"
        proc0 = self.proc                # the engine this request runs on (#5573: its STOP goes to it, never to a successor)
        # logprobs: the engine writes "LP <logprob> [id:logprob ...]" right after each "T <id>" (the same
        # flush), read here before the token is yielded, so whoever takes the token finds its line in
        # lp_lines.  Not asked for = the deque stays empty and nothing on this path changes.
        want_lp = top_logprobs(sampling or {}) is not None
        self.lp_lines = LPLines(cancel)
        carry = NO_LINE                  # a line read for a token's LP line, held until it is used
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        hy4 = getattr(self, 'hy4_engine', False)
        keys = self.sampling_keys(sampling or {}, hy4=hy4) + ("" if hy4 else self.turn_key(ids))
        if prefill_only:                                 # split serving (serve/split.py): read the prompt, make no token
            if embeddings or int(max_new) != 0:
                raise ValueError("prefill_only is a text prompt and max_new 0")
            self._send_gen("GEN", 0, " prefill=1", ids, proc0=proc0, via_send=False)
        else:
            self._send_gen("GEN", int(max_new), keys, ids, embeddings=embeddings, proc0=proc0, via_send=False)   # (a bad id stays the request's own ValueError)
        done = False
        # #481: how long the engine may stay silent from here.  Until the first line: the request's first prompt
        # chunk at the slowest prompt reading on top of silence_s; a PP line resets it to its own chunk's time.
        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        beat = heard
        solo_phase = "prefill"
        stall_s = ENGINE_STALL_S or 0.0
        stall_state: dict = {}
        silence_grace_cap = max(allow, silence)
        silence_grace_used = 0.0
        last_silence_act = self._activity() if allow > 0 else None
        try:
            while True:
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        if silence_grace_used < silence_grace_cap:
                            cur_act = self._activity()
                            try:
                                gpu_working = bool(self.gpu_busy()) if self.gpu_busy is not None else False
                            except Exception:  # noqa: BLE001
                                gpu_working = False
                            if (last_silence_act is not None and cur_act is not None and
                                    not engine_frozen(last_silence_act, cur_act)) or gpu_working:
                                ext = min(max(silence, 10.0), silence_grace_cap - silence_grace_used)
                                if ext > 0:
                                    silence_grace_used += ext
                                    allow += ext
                                    last_silence_act = cur_act
                                    wait = min(10.0, allow - (time.monotonic() - heard))
                        if wait <= 0:
                            done = True                   # no STOP and no drain: nothing is listening
                            raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                               "the request")
                try:
                    if carry is not NO_LINE:              # the line read after a token for its LP line
                        line, carry = carry, NO_LINE
                    else:
                        poll_s = 0.05 if getattr(cancel, "_fast_poll", False) else 0.5
                        line = lines_q.get(timeout=min(wait, poll_s))
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if stall_s > 0:
                        try:
                            self._stall_check(heard, stall_state, stall_s, phase=solo_phase)
                        except EngineSilent:
                            done = True                   # as above: nothing is listening
                            raise
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue                          # enforce the expired deadline before another heartbeat
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None                        # polling cancellation does not add HTTP heartbeats
                    continue
                if line is None:
                    done = True
                    raise self._engine_died(proc0)
                heard = time.monotonic()                  # any line is output: T, PP, RESUME, INFO ...
                beat = heard
                silence_grace_used = 0.0
                if allow > 0:
                    last_silence_act = self._activity()
                if stall_state:
                    stall_state.clear()
                if line.startswith("T "):
                    solo_phase = "decode"
                    allow = silence
                    silence_grace_cap = silence
                    if cancel.is_set():
                        return
                    t = int(line[2:])
                    if want_lp:
                        # the engine writes the token and its `LP` line in one flush, so the line is
                        # here now; an engine without logprobs leaves the next line a normal one
                        try:
                            carry = lines_q.get(timeout=0.5)
                        except queue.Empty:
                            carry = NO_LINE
                        if isinstance(carry, str) and carry.startswith("LP "):
                            self.lp_lines.append((t, carry))
                            carry = NO_LINE
                    yield t
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))             # prompt progress, one per chunk: also a heartbeat (the
                        self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:   # #481: the next chunk, as long as this one
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("RESUME "):          # the reused tokens: the first chunk starts after them
                    try:
                        read_to = self.reused = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    if self.last.get("finish") == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    self._raise_if_closed_under(self.last.get("finish"), cancel)
                    return
                elif line.startswith("ERR"):
                    done = True
                    self._raise_if_fatal_gpu(line)
                    self._swallow_trailing_done(lines_q)  # an engine that ended the request on ERR may still print its DONE
                    raise ValueError(line[4:].strip())
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                # the engine can be ended or restarted on another thread meanwhile: Engine.close() closes stdin (a
                # write then raises ValueError) before it clears `proc` (None then) - the STOP has nobody to reach, and
                # the request's own outcome must not be replaced by that error
                proc = self.proc
                if proc is not proc0:        # #5573: a restart replaced the engine; a STOP would end its successor's request
                    proc = None
                if self.can_stop and proc is not None:
                    try:
                        with (wlock if wlock is not None else contextlib.nullcontext()):
                            proc.stdin.write(stop_line)
                            proc.stdin.flush()
                    except (OSError, ValueError):
                        pass
                # #481: never an untimed wait here - it holds the request FIFO, and an engine that lost step never
                # answers.  An engine that honours STOP gets the current allowance in all (a STOP during a prompt
                # chunk is seen after it); an older one runs on to max_new, so each line only has to come in time.
                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if carry is not NO_LINE:          # read already, after the last token
                            line, carry = carry, NO_LINE
                        elif left is not None and left <= 0:
                            raise queue.Empty
                        else:
                            line = lines_q.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if not self.can_stop:
                        heard = time.monotonic()

    @staticmethod
    def _swallow_trailing_done(lines_q, wait: float = 0.3) -> None:
        """A request that ends on `ERR ...` is over, but an engine that also prints the request's `DONE` after it (the DeepSeek
        engine did, after its NaN stop) would hand that DONE to the NEXT request as its own: 0 tokens at once, and every answer
        after it one request late.  So a short wait for a trailing DONE (or ERR) of the same request, taken off the queue and
        dropped, before the request is reported failed and the FIFO released.  An engine that prints only the ERR costs the wait."""
        end = time.monotonic() + wait
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return
            try:
                late = lines_q.get(timeout=left)
            except queue.Empty:
                return
            if late is None or late.startswith(("DONE", "ERR")):
                return

    @staticmethod
    def _hard_page_faults(pid: int, mi: Any) -> int | None:
        if sys.platform.startswith("linux"):
            try:
                with open(f"/proc/{pid}/stat", "r", encoding="ascii") as f:
                    raw = f.read()
                rparen = raw.rfind(")")
                if rparen >= 0:
                    fields = raw[rparen + 2:].split()
                    if len(fields) > 9:
                        return int(fields[9])   # field 12: majflt (hard page faults only)
            except OSError:
                return None
            return None
        if sys.platform == "darwin":
            pageins = getattr(mi, "pageins", None)
            return int(pageins) if pageins is not None else None
        # Windows: GetProcessMemoryInfo().PageFaultCount includes soft demand-zero faults, and
        # per-process hard faults require elevated ETW. Omit element 3 so Windows relies on
        # cpu_times() + io_counters() (which captures Engine::read_file() ReadFile I/O).
        return None

    def _activity(self) -> tuple[float, int, int] | tuple[float, int] | None:
        """#1317: (CPU seconds, I/O bytes[, hard page faults]) the engine process has used so far, or None."""
        try:
            import psutil
            pr = psutil.Process(self.proc.pid)
            t = pr.cpu_times()
            io = pr.io_counters()
            cpu_s = float(t.user + t.system)
            io_b = int(io.read_bytes + io.write_bytes)
            try:
                mi = pr.memory_info()
                hard = self._hard_page_faults(int(self.proc.pid), mi)
                if hard is not None:
                    return (cpu_s, io_b, hard)
            except Exception:  # noqa: BLE001
                pass
            return (cpu_s, io_b)
        except Exception:  # noqa: BLE001 - psutil missing, the process gone, no permission: no reading
            return None

    def _stall_check(self, heard: float, state: dict, stall_s: float, phase: str = "decode") -> None:
        """#1317: called while the engine is silent.  Takes a baseline soon after the last line, and at stall_s
        (2x in prefill/admit) compares: no CPU, I/O, or page-fault progress -> EngineSilent."""
        effective_stall = stall_s * 2.0 if phase in ("prefill", "admit") else stall_s
        age = time.monotonic() - heard
        if state.get("base") is None:
            act = self._activity()
            if act is not None:
                state["base"] = act
                state["next"] = age + effective_stall
                state["base_phase"] = phase
            return
        threshold = state.get("next")
        if threshold is None:
            threshold = effective_stall
        elif state.get("base_phase") != phase and phase in ("prefill", "admit"):
            threshold = max(threshold, effective_stall)
        state["base_phase"] = phase
        if age < threshold or state["base"] is None:
            return
        now = self._activity()
        try:
            gpu_working = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu_working = False
        if now is not None and not gpu_working and engine_frozen(state["base"], now):
            raise self._silent(f"the engine said nothing for {age:.0f} s and used no CPU, disk, or paging in that time "
                               "(frozen; STRATA_ENGINE_STALL_S sets this, 0 = off)")
        if now is not None:   # working: look again after another window from here, and say so once
            state["base"], state["next"] = now, age + effective_stall
            if not state.get("warned"):
                state["warned"] = True
                print(f"[strata] the engine has said nothing for {age:.0f} s ({phase}) but is still working; it is not "
                      "ended (the limit is engine_silence_s). If it is stuck, \"engine_silence_s\" can be set lower.",
                      flush=True)
        else:
            state["next"] = age + effective_stall

    def _silent(self, what: str) -> EngineSilent:
        """#481: end an engine that lost step with the server (its main thread waits for a command the server never
        sends), so the next request starts it again: killed now, its GPU and RAM go back with the process."""
        self.silent_note = ("The engine and the server lost step (the Strata project's issue #481; a very slow PC can raise "
                            "\"engine_silence_s\" in the config, 0 = wait forever). If it happens again, please report it with "
                            "the end of the engine log at github.com/simplexai-labs/PolyStrata/issues.")
        self.ended = True                               # not alive from now: the next request restarts it
        proc = self.proc
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart() -> close() handles one that is still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def end_for_restart(self) -> None:
        """End the engine now and mark it ended, so the next request starts it again (#3961: a run that stopped without its end event left the two sides
        out of step; the restart is what puts them back)."""
        self.ended = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass

    def session_file(self, action: str, path: str) -> dict:
        with self._exclusive_control():
            return self._session_file(action, path)

    def pin_cur(self, name: str, resident: str = "ram", path: str | None = None, save: bool | None = None) -> dict:
        if not isinstance(name, str) or name in (".", "..") or not PIN_NAME_RE.fullmatch(name):
            raise ValueError("invalid pin name")
        if resident not in ("ram", "spill"):
            raise ValueError('resident must be "ram" or "spill"')
        parts = [name, f"resident={resident}"]
        if save is not None:
            parts.append(f"save={int(save)}")
        if path:
            parts.append(f"path={path}")
        return self.session_file("pin_cur", " ".join(parts))

    def pin_load(self, name: str, path: str) -> dict:
        if not isinstance(name, str) or name in (".", "..") or not PIN_NAME_RE.fullmatch(name):
            raise ValueError("invalid pin name")
        return self.session_file("pin_load", f"{name} {path}")

    def unpin_slot(self, name: str | None = None, unlink: bool = False) -> dict:
        arg = "" if not name else (f"{name} unlink=1" if unlink else name)
        return self.session_file("unpin", arg)

    def _session_file(self, action: str, path: str) -> dict:
        """Disk sessions and named host-RAM pins (`SAVE`, `RESTORE`, `PIN`, `PIN_CUR`, `PIN_LOAD`, `UNPIN`)."""
        send, want = {"save": ("SAVE", "SAVED"), "restore": ("RESTORE", "RESTORED"),
                      "pin": ("PIN", "PINNED"), "pin_cur": ("PIN_CUR", "PINNED"),
                      "pin_load": ("PIN_LOAD", "PINNED"), "unpin": ("UNPIN", "UNPINNED")}.get(action, ("", ""))
        if not send or any(c in path for c in "\r\n\0") or (action != "unpin" and not path):
            raise ValueError("invalid session command")
        wlock = getattr(self, "wlock", None)
        try:
            with (wlock if wlock is not None else contextlib.nullcontext()):
                self.proc.stdin.write(f"{send} {path}\n" if path else f"{send}\n")
                self.proc.stdin.flush()
        except OSError:
            raise self._engine_died() from None
        silence = float(self.silence_s or 0)
        heard = time.monotonic()

        def out_of_step(line: str) -> EngineDied:
            self.ended = True                               # not alive from now: the next request restarts it
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, AttributeError, subprocess.TimeoutExpired):
                pass
            return EngineDied(f"the engine answered a session {action} with {line.strip()[:200]!r}; "
                              "the server ended the engine")

        def count(s: str) -> int:
            if not s.isdigit():                             # no sign, no blank, no fraction
                raise ValueError
            return int(s)

        last_done = -1
        allow = 0.0                                         # the announced blocking step's allowance, seconds
        while True:
            limit = max(silence, allow)
            left = limit - (time.monotonic() - heard) if silence > 0 else None
            try:
                if left is not None and left <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise self._silent(f"the engine said nothing for {limit:.0f} s during a session {action}"
                                   + (f" (in a blocking step allowed {allow:.0f} s)" if allow > silence else "")) from None
            if line is None:
                raise self._engine_died()
            f = line.split()
            head = f[0] if f else ""
            if head == "SESSION":                          # a large file moving: progress, and a heartbeat
                try:
                    if len(f) != 3:
                        raise ValueError
                    done, total = count(f[1]), count(f[2])
                    if done > total or done < last_done:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                last_done = done
                heard, allow = time.monotonic(), 0.0
                continue
            if head == "SWAIT":                            # a blocking step starts: its bounded allowance
                try:
                    if len(f) != 3 or not f[1].isalpha() or not f[1].isascii():
                        raise ValueError
                    seconds = count(f[2])
                    if not 0 < seconds <= SESSION_WAIT_MAX_S:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                heard, allow = time.monotonic(), float(seconds)
                continue
            if head == "FATAL":
                raise EngineDied(line[6:].strip() or "the engine ended during a session restore")
            if head == "SERR":
                parts = line.rstrip("\r\n").split(" ", 3)
                if len(parts) != 4 or parts[1] not in SessionRefused.STATUS or parts[2] not in ("0", "1"):
                    raise out_of_step(line)
                raise SessionRefused(parts[1], parts[3].strip(), parts[2] == "1")
            if head == want:
                try:
                    if want == "UNPINNED":
                        if len(f) != 3:
                            raise ValueError
                        tokens, size, ms = count(f[1]), count(f[2]), 0.0
                    else:
                        if len(f) != 4:
                            raise ValueError
                        tokens, size, ms = count(f[1]), count(f[2]), float(f[3])
                        if not math.isfinite(ms) or ms < 0:
                            raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                return {"tokens": tokens, "bytes": size, "ms": ms}
            if head == "INFO" or head == "WARN":          # engine log lines may interleave; they are not answers
                heard = time.monotonic()
                continue
            raise out_of_step(line)

    def close(self):
        """End the engine process: STOP + QUIT first (the engine frees its memory itself - unpinning tens of GB can take
        a while; ENGINE_QUIT_WAIT_S), then terminate (ENGINE_TERM_WAIT_S), then kill (ENGINE_KILL_WAIT_S).  Raises
        EngineStuck when it still runs after all three."""
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:
                    # STOP first: a request still running ends at its next step instead of being waited for (the
                    # engine reads stdin on its own thread; QUIT behind a long answer would sit in its queue).
                    # #6055: marked first, so that request fails (EngineClosing) instead of ending as a reply
                    self.closing = True
                    self.proc.stdin.write("STOP\nQUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()  # Windows' detached stdin reader must see EOF before shutdown
                    self.proc.wait(timeout=ENGINE_QUIT_WAIT_S)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self.proc.terminate()
                    self.proc.wait(timeout=ENGINE_TERM_WAIT_S)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                self.proc.wait(timeout=ENGINE_KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                raise EngineStuck("PolyStrata is still releasing GPU/RAM; retry unloading after it exits") from None
        except OSError:
            pass
        finally:
            if self.proc.poll() is not None:
                self._last_exit_code = self.proc.returncode
                if self.pump is not None and self.pump.ident is not None:   # a restart can stop before starting it
                    self.pump.join(timeout=2)
                try:
                    self.proc.stdin.close()             # buffered data may flush again after the engine has exited
                except OSError:
                    pass
                self.proc.stdout.close()
                if self.log not in (None, subprocess.DEVNULL):
                    self.log.close()
                self.proc = None
                self.ended = True
                self.progress, self.last = None, {}
                self.progress_ms, self.reused = 0, 0


IMAGE_URL_MAX = 32 << 20        # an image URL is read up to this (the web app attaches pictures of up to 20 MB)


def card_free_mib(index: int | None, amd: bool = False) -> int | None:
    """Free memory of one card in MiB, from the backend's reader (NVML, the amdgpu files; an integrated Intel GPU: what the system can still give
    it, #6448) through telemetry.free_vram_mib; None when it cannot be read (nothing is refused for that)."""
    try:
        from serve.telemetry import free_vram_mib
        return free_vram_mib(int(index or 0), amd=amd)
    except Exception:                                  # noqa: BLE001
        return None


class Vision:
    """The resident image encoder: `strata-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once."""

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root; the plain temp directory is the last
        resort (the encoder's own files are then named relative to it, see `_start`)."""
        for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
            try:
                d = Path(tempfile.mkdtemp(prefix="strata-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="strata-vision-"))

    @staticmethod
    def elastic_of(cfg: dict) -> bool:
        """Whether the encoder starts with the first picture and stops after elastic_idle_s without one.  On the GPU
        it is opt-in (the vision section's "elastic": true, with the config's "vram_elastic"), and while it runs the
        engine's expert cache keeps elastic_mib of VRAM free for it (Service._vision_up / _vision_idle_down).  On the
        CPU it is the default ("elastic": false keeps it running): Qwen3.6's encoder holds 1.08 GiB of RAM and starts
        in 1 to 2 s."""
        return cfg.get("elastic") is True or ("elastic" not in cfg and not cfg.get("gpu"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False):
        args = self.reader_args(cfg)
        self.max_size = self.max_size_of(cfg.get("max_size"))   # opt-in: pictures larger than this box are scaled down
        self.dir = self.work_dir()
        self.spawn = (args, log, env)                   # to start it again after an unload
        # AMD: the GPU reader (strata-vision-hip) has the CPU reader (strata-vision, same program, no GPU runtime) to
        # fall back on when it does not start; _start switches to it by itself
        # the NVIDIA reader (strata-vision) is the CPU reader too, without --gpu: a GPU reader that does not start, resident or on demand, reads on the
        # processor instead of ending the launch (owner, 2026-11-10); the person's image limit stays
        cpu = vision_reader.cpu_fallback(cfg, same_program=True)
        self.fallback = (self.reader_args(cpu), log, env) if cpu else None
        self.gpu_spawn, self.cpu_spawn = self.spawn, self.fallback   # an on-demand reader tries the GPU one again at every start
        self.on_cpu = False                             # the CPU reader is what runs (the GPU one did not start, or there was no room)
        self.cpu_only = not cfg.get("gpu")              # a CPU reader by choice: an on-demand start asks the expert cache for nothing
        self.cpu_note = None                            # why, in words for the person (strata_control/reader_room.py), when the card had no room
        self.reader = None                              # "own" (PolyStrata's) or "mtmd" (llama.cpp's) from the READY line; None for an older reader
        self.caps: set[str] = set()
        self.supports_shm = False
        self._in_shm: VisionShmIn | None = None
        self.proc = None
        self.stopped = True
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        # opt-in (the vision section's "elastic": true, with the config's "vram_elastic"): the encoder starts with the
        # first picture and stops after elastic_idle_s without one; while it runs, the engine's expert cache keeps
        # elastic_mib of VRAM free for it (Service._vision_up / _vision_idle_down)
        self.max_tokens = self.token_limit(cfg)
        self.on_cpu = not cfg.get("gpu")
        self.elastic = self.elastic_of(cfg)
        self.elastic_mib = self.elastic_ask_mib(cfg, self.max_tokens)
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 120)
        if not lazy and not self.elastic:
            self._start()

    # What a picture may become when the config does not say (setup writes the same numbers, setup.VISION): an old, hand-edited or migrated
    # config without vision.max_tokens left the reader unclamped, and #3690 saw one picture become 93,700 image tokens (I7).  A key that is
    # there is the person's: 0 means no limit, as before.
    DEFAULT_MAX_TOKENS = {"gpu": 1024, "cpu": 300}

    @staticmethod
    def elastic_ask_mib(cfg: dict, max_tokens: int) -> int:
        """The VRAM the expert cache keeps free for an elastic reader: the config's elastic_mib when the person set one, else the reader's
        need at its image limit (strata_control/reader_room.py; 0 = no limit counts as 16,384), never below 2,048.  At the default limit of
        1,024 tokens that is 2,048; at 16,384 it is 3,674 (a 2,048 ask left the encoder out of memory for one large picture on an RTX A6000)."""
        if cfg.get("elastic_mib"):
            return int(cfg["elastic_mib"])
        return max(2048, math.ceil(reader_room.reader_needs_mib(max_tokens)))

    @staticmethod
    def token_limit(cfg: dict) -> int:
        """The --max-tokens of a reader config: its max_tokens, else the default of its kind (GPU 1024, CPU 300)."""
        if cfg.get("max_tokens") is not None:
            try:
                return max(0, int(cfg["max_tokens"]))
            except (TypeError, ValueError):
                pass
        return Vision.DEFAULT_MAX_TOKENS["gpu" if cfg.get("gpu") else "cpu"]

    @staticmethod
    def reader_args(cfg: dict) -> list:
        absolute = lambda p: os.path.abspath(p) if os.path.dirname(str(p)) else p   # the encoder runs in its own dir (#480)  # noqa: E731
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        if cfg.get("gpu"):
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        limit = Vision.token_limit(cfg)
        if limit:
            args += ["--max-tokens", str(limit)]
        if cfg.get("min_tokens"):                       # #767: mtmd's image_min_tokens (a hand-edited key)
            args += ["--min-tokens", str(cfg["min_tokens"])]
        return args

    def _ensure_dir(self) -> bool:
        """#3370: a temp cleaner (Windows Storage Sense) removes the empty work folder while the encoder is unloaded; the next
        start then failed with WinError 267 for as long as the server lived.  Make it again; pictures cached in it are gone.
        True when it was made again: a reader that is running has its `cwd` in the removed folder (#5755), so it cannot see
        the files of the new one and has to be started again."""
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            for obj, _ in list(self.cache.values()):
                if isinstance(obj, VisionShmEntry):
                    obj.mark_evicted()
            self.cache.clear()
            return True
        return False

    def _start(self):
        """Start the reader.  When a GPU reader that has a CPU reader to fall back on does not start (the GPU runtime does not
        load, the card is not in its build, the card is busy), the CPU reader is started instead, for good, with one log line
        and no question."""
        try:
            self._start_gpu_reader()
        except (RuntimeError, OSError) as e:
            fallback = getattr(self, "fallback", None)
            if fallback is None:
                raise
            why = " ".join(str(e).split())[:240]
            again = " until it is idle" if getattr(self, "elastic", False) else ""
            self.cpu_note = self.no_room_note(e.room) if isinstance(e, VisionNoRoom) else self.not_started_note()
            print(f"[strata] the GPU picture reader did not start ({why}); pictures are read on the CPU{again}", flush=True)
            self.spawn, self.fallback, self.on_cpu = fallback, None, True
            self._start_reader()

    def _start_gpu_reader(self):
        """`_start_reader`, tried again when the start failed in the GPU context itself on a Linux Arm machine with shared memory (DGX Spark; see
        vision_reader.retry_gpu_start): a new spawn may start while less than CONTEXT_RETRY_BUDGET_S have passed since the first one started, at most CONTEXT_RETRIES
        times, CONTEXT_RETRY_WAIT_S apart.  Every other start, and the last failure, are `_start_reader`'s as before (the CPU reader follows in `_start`).
        STRATA_VIT_PROF=1 (the reader's diagnostic switch) prints the retry count and the time of a start that needed one."""
        args, log, _env = self.spawn
        retries = 0
        first = time.monotonic()                      # the first spawn's start: a new spawn may start only within vision_reader.CONTEXT_RETRY_BUDGET_S of it
        prof = bool(os.environ.get("STRATA_VIT_PROF"))
        while True:
            since = vision_log_size(log)
            try:
                res = self._start_reader()
                if prof and retries:
                    print(f"vit-prof: GPU reader started after {retries} retries, {time.monotonic() - first:.2f} s", flush=True)
                return res
            except (RuntimeError, OSError) as e:
                text = str(e) + chr(10) + vision_log_tail(log, since=since)
                if not vision_reader.retry_gpu_start(linux=sys.platform.startswith("linux"), arm=platform.machine().lower() in ("aarch64", "arm64"),
                                                     hip="hip" in Path(str(args[0])).name.lower(), text=text, retries_done=retries,
                                                     next_start_s=time.monotonic() - first + vision_reader.CONTEXT_RETRY_WAIT_S):
                    if prof and retries:
                        print(f"vit-prof: GPU reader did not start after {retries} retries, {time.monotonic() - first:.2f} s", flush=True)
                    raise
                retries += 1
                time.sleep(vision_reader.CONTEXT_RETRY_WAIT_S)

    def no_room_note(self, room) -> str:
        """The sentence for the person when the card had no room for the reader and the processor reads instead: which card (as nvidia-smi numbers it), what
        the reader needed, what is free now that it is gone."""
        amd, visible = self.visible_cards()
        card = reader_room.physical_card(room.device, visible)
        need = reader_room.whole_need_mib(room.need_mib, getattr(self, "max_tokens", None))       # the reader's whole need at its limit, not the one allocation that failed
        return reader_room.on_processor(card, need, card_free_mib(card, amd) if card is not None else None)

    def not_started_note(self) -> str:
        """The sentence for the person when the GPU reader did not start for any other reason and the processor reads instead: the card it would have used
        (the first one it is shown), and where the reason is (the engine log, which is the reader's stderr)."""
        _amd, visible = self.visible_cards()
        card = None if sys.platform == "darwin" else reader_room.physical_card(0, visible)       # a Mac has no numbered cards
        return reader_room.not_started_on_processor(card, getattr(self.spawn[1], "name", None))

    def visible_cards(self):
        """(is it the AMD reader, the cards its environment shows it: CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES or None)."""
        args, _log, env = self.spawn
        amd = "hip" in Path(str(args[0])).name.lower()
        return amd, (env if env is not None else os.environ).get("HIP_VISIBLE_DEVICES" if amd else "CUDA_VISIBLE_DEVICES")

    def use_cpu(self) -> bool:
        """The next start is the CPU reader's (the card has no room for the GPU one): False when there is no CPU reader to use."""
        if self.fallback is None:
            return False
        self.spawn, self.fallback, self.on_cpu = self.fallback, None, True
        return True

    def _start_reader(self):
        args, log, env = self.spawn
        self._ensure_dir()
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        since = vision_log_size(log)                      # this start's own lines of a log that earlier starts wrote to as well
        self.proc = popen("the image encoder", args, role="vision", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=log or subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
                          env=env, cwd=self.dir)
        strays: list[str] = []
        try:
            line = self._await_ready(VISION_READY_S, strays)
        except RuntimeError as e:                       # silent for VISION_READY_S: it was ended, and it is not left half-started
            self.proc, self.stopped = None, True
            if VISION_READY_S:
                raise RuntimeError(vision_start_error("", log, waited=VISION_READY_S, strays=strays, since=since)) from None
            raise RuntimeError(str(e)) from None
        if not line.startswith("READY"):
            proc, self.proc = self.proc, None
            self.stopped = True
            code = proc.poll() if hasattr(proc, "poll") else None   # an encoder that died by itself has its status already
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if code is None:
                code = getattr(proc, "returncode", None)
            message = vision_start_error(line, log, code, strays=strays, since=since)
            room = reader_room.find((line + chr(10) + chr(10).join(strays) + chr(10) + vision_log_tail(log, since=since)).splitlines())
            raise (VisionNoRoom(message, room) if room else RuntimeError(message))
        self.stopped = False
        # "READY <n_embd> <reader>": the reader that runs (own: PolyStrata's; an older strata-vision says only "READY <n_embd>", or "mtmd" for llama.cpp's).
        # Since 0.2.16 strata-vision has no other reader to fall back on: a GPU reader that does not start is replaced by the CPU reader (_start).
        words = line.split()
        self.reader = words[2] if len(words) > 2 else None
        self.caps = set(words[3:])
        self.supports_shm = ("shm=1" in self.caps) and shm_enabled() and shm_available()

    #: how long a reader that has already ended may still hold its output pipe open (a debugger attached to it, a child it started) before the start is
    #: judged: the pipe's end does not come, the process's end is what counts.
    READY_GRACE_S = 2.0
    #: lines kept from a reader's output before its answer (and written to the log): enough to see what it said, not a flood
    STRAY_KEEP = 20

    def _await_ready(self, timeout: float | None, strays: list) -> str:
        """The reader's answer to its start: "READY ..." or "ERR ..." (what strata-vision prints on stdout; everything else it says goes to stderr),
        or "" when it has ended.  Any other line on stdout is a stray line - a debugger a crashing reader started, a library's banner - and is not an
        answer: it is kept in `strays` (the last STRAY_KEEP), written to the log, and the wait goes on.  A reader that is only printing is never killed.
        The wait has ONE deadline of `timeout` s (None: for ever); on it the reader is killed and the read raises RuntimeError, as `_readline` does.  A
        reader whose process has ended while a debugger or a child still holds its pipe open counts as ended after READY_GRACE_S.  The thread that
        reads stops at the answer, so the encode answers that follow are never taken by it."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            while True:
                try:
                    line = proc.stdout.readline()
                except (OSError, ValueError):           # killed under the read
                    line = ""
                got.put(line)
                if not line or line.startswith(("READY", "ERR")):
                    return

        threading.Thread(target=read, daemon=True).start()
        deadline = None if timeout is None else time.monotonic() + timeout
        ended_at = None
        said = 0
        while True:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                try:
                    proc.kill()
                except OSError:
                    pass
                raise RuntimeError(f"the vision encoder did not start: it said nothing for {timeout:.0f} s")
            try:
                line = got.get(timeout=0.25 if deadline is None else max(0.01, min(0.25, deadline - now)))
            except queue.Empty:
                code = proc.poll() if hasattr(proc, "poll") else None
                if code is not None:
                    ended_at = now if ended_at is None else ended_at
                    if now - ended_at >= self.READY_GRACE_S:
                        return ""
                continue
            if not line or line.startswith(("READY", "ERR")):
                return line
            stray = line.strip()
            if stray:
                strays.append(stray[:300])
                del strays[:-self.STRAY_KEEP]
                said += 1
                if said <= self.STRAY_KEEP:
                    print(f"[strata] the image encoder printed on its output, not an answer: {stray[:200]}", flush=True)

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s (#1317).  On a timeout the encoder is killed, so the
        next request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        self.close()
        self.stopped = True
        if self.elastic and self.on_cpu:                # the next start tries the card again
            self.spawn, self.fallback, self.on_cpu = self.gpu_spawn, self.cpu_spawn, False
            self.cpu_note = None

    def all_cached(self, sources: list) -> bool:
        """Every picture of `sources` was encoded already (a conversation sends its pictures with each turn): no reader has to run."""
        try:
            with self.lock:
                self._ensure_dir()
                return all(hashlib.sha256(self.normalize(src if isinstance(src, bytes) else self.load(src))).hexdigest()[:32] in self.cache
                           for src in sources)
        except (ValueError, OSError):
            return False                                # encode() says what is wrong with it

    def restart(self):
        """Start the encoder again after an unload (or if it died); the cache of encoded images is kept."""
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None
        self.stopped = True
        self._start()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source
        # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
        # a drive, is a client's spelling of file:///C:/x.png)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if path and os.path.isfile(path):
            try:
                return Path(path).read_bytes()
            except OSError as e:
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def download(url: str) -> bytes:
        """An image URL's bytes, at most IMAGE_URL_MAX of them: the whole response was read, so a huge or endless one
        filled the memory.  One that cannot be read is a ValueError (a 400 that says so), not a dropped connection."""
        too_big = f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "strata"}), timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > IMAGE_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(IMAGE_URL_MAX + 1)
        except (OSError, HTTPException) as e:
            raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _jpeg_exif_rotated(data: bytes) -> bool | None:
        """Pure-Python JPEG APP1 Exif orientation check. Returns None on unknown/malformed headers (falls back to Pillow)."""
        n = len(data)
        if n < 4 or data[:2] != b"\xff\xd8":
            return None
        pos = 2
        while pos < n:
            while pos < n and data[pos] == 0xFF:
                pos += 1
            if pos >= n:
                return None
            marker = data[pos]
            pos += 1
            if marker == 0x00:
                return None
            if marker == 0xD9 or marker == 0xDA:  # EOI or SOS
                return False
            if 0xD0 <= marker <= 0xD7 or marker == 0x01:
                continue
            if pos + 2 > n:
                return None
            seg_len = (data[pos] << 8) | data[pos + 1]
            if seg_len < 2 or pos + seg_len > n:
                return None
            if marker == 0xE1 and seg_len >= 8 and data[pos + 2:pos + 8] == b"Exif\x00\x00":
                tiff = pos + 8
                tiff_end = pos + seg_len
                if tiff + 8 > tiff_end:
                    return None
                endian_bytes = data[tiff:tiff + 2]
                if endian_bytes == b"II":
                    end = "<"
                elif endian_bytes == b"MM":
                    end = ">"
                else:
                    return None
                magic, ifd0_off = struct.unpack_from(end + "HI", data, tiff + 2)
                if magic != 42:
                    return None
                ifd0 = tiff + ifd0_off
                if ifd0 + 2 > tiff_end:
                    return None
                n_entries = struct.unpack_from(end + "H", data, ifd0)[0]
                entry_pos = ifd0 + 2
                if entry_pos + n_entries * 12 > tiff_end:
                    return None
                for i in range(n_entries):
                    tag, typ, count, _ = struct.unpack_from(end + "HHII", data, entry_pos + i * 12)
                    if tag == 0x0112:
                        if typ != 3 or count < 1:
                            return None
                        orient = struct.unpack_from(end + "H", data, entry_pos + i * 12 + 8)[0]
                        return orient not in (0, 1)
                return False
            pos += seg_len
        return False

    @staticmethod
    def _image_size_fast(data: bytes) -> tuple[int, int] | None:
        """Pure-Python header dimension parser for PNG, GIF, BMP, and JPEG; returns None to fall back to Pillow."""
        n = len(data)
        if data[:8] == b"\x89PNG\r\n\x1a\n" and n >= 24 and data[12:16] == b"IHDR":
            w, h = struct.unpack_from(">II", data, 16)
            return (w, h) if w > 0 and h > 0 else None
        if data[:6] in (b"GIF87a", b"GIF89a") and n >= 10:
            w, h = struct.unpack_from("<HH", data, 6)
            return (w, h) if w > 0 and h > 0 else None
        if data[:2] == b"BM" and n >= 26:
            dib = struct.unpack_from("<I", data, 14)[0]
            if dib == 12:
                w, h = struct.unpack_from("<HH", data, 18)
                return (w, h) if w > 0 and h > 0 else None
            if dib >= 40:
                w, h = struct.unpack_from("<ii", data, 18)
                return (w, abs(h)) if w > 0 and h != 0 else None
            return None
        if n >= 4 and data[:2] == b"\xff\xd8":
            pos = 2
            while pos < n:
                while pos < n and data[pos] == 0xFF:
                    pos += 1
                if pos >= n:
                    return None
                marker = data[pos]
                pos += 1
                if marker == 0x00 or marker == 0xD9 or marker == 0xDA:
                    return None
                if 0xD0 <= marker <= 0xD7 or marker == 0x01:
                    continue
                if pos + 2 > n:
                    return None
                seg_len = (data[pos] << 8) | data[pos + 1]
                if seg_len < 2 or pos + seg_len > n:
                    return None
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    if seg_len < 7:
                        return None
                    h, w = struct.unpack_from(">HH", data, pos + 3)
                    return (w, h) if w > 0 and h > 0 else None
                pos += seg_len
        return None

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        fast = Vision._jpeg_exif_rotated(data)
        if fast is not None:
            return fast
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=PICTURE_FORMATS) as im:
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def max_size_of(value) -> tuple[int, int] | None:
        """The vision section's "max_size": [W, H] or "WxH" (e.g. [2560, 1440]), or None when it is not set."""
        if value in (None, "", 0, False):
            return None
        try:
            w, h = (value.lower().split("x") if isinstance(value, str) else value)
            w, h = int(w), int(h)
        except (TypeError, ValueError):
            raise ValueError(f'the vision section\'s "max_size" {value!r}: give [width, height], e.g. [2560, 1440]') \
                from None
        if w < 1 or h < 1:
            raise ValueError(f'the vision section\'s "max_size" {value!r}: both sides must be at least 1')
        return w, h

    @staticmethod
    def fit(size: tuple[int, int], box: tuple[int, int] | None) -> tuple[int, int] | None:
        """The size a `size` picture is scaled down to so it fits `box` either way round (its long side within the
        box's long side, its short side within the short one, the aspect ratio kept), or None when it fits as it
        is.  [2560, 1440] takes 3840x2160 to 2560x1440 and a 1440x3200 phone screenshot to 1152x2560."""
        w, h = size
        if not box or w < 1 or h < 1:
            return None
        s = min(max(box) / max(w, h), min(box) / min(w, h))
        return None if s >= 1 else (max(1, round(w * s)), max(1, round(h * s)))

    @staticmethod
    def _too_big(data: bytes, box: tuple[int, int] | None) -> bool:
        """Whether a picture is larger than `box` (read from its header).  False without Pillow or for a file
        Pillow cannot read: the image then goes through as it was, and the encoder's max_tokens still caps it."""
        if not box:
            return False
        sz = Vision._image_size_fast(data)
        if sz is not None:
            return Vision.fit(sz, box) is not None
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                return Vision.fit(im.size, box) is not None
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes, max_size: tuple[int, int] | None = None) -> bytes:
        """The formats strata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG.
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow).  `max_size` (the
        vision section's "max_size", opt-in): a picture larger than that box either way round is scaled down to
        fit it (Lanczos, aspect ratio kept) and passed on as a PNG; one that fits is untouched."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if ((jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or
                data[:6] in (b"GIF87a", b"GIF89a")) and not Vision._too_big(data, max_size):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        smaller = Vision.fit(im.size, max_size)
        if smaller is not None:
            im = im.resize(smaller, Image.LANCZOS)
        out = io.BytesIO()
        im.save(out, format="PNG", compress_level=1)
        return out.getvalue()

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures."""
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def encode(self, source: str | bytes, keep=()) -> tuple[Path | VisionShmEntry, int]:
        """-> (embeddings file or VisionShmEntry, number of image tokens).  `source`: what load() reads, or the
        image's bytes.  `keep`: objects/files the caller still needs (never evicted by this call)."""
        raw = source if isinstance(source, bytes) else self.load(source)
        box = getattr(self, "max_size", None)
        data = self.normalize(raw, box) if box else self.normalize(raw)
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if self._ensure_dir() and self.alive():
                self.restart()              # #5755: that reader's cwd is the removed folder, so the file written below is
                                            # invisible to it and every picture would fail until the server is restarted
            if key in self.cache:
                self.cache[key] = self.cache.pop(key)                  # most recently used last
                return self.cache[key]
            if self.proc is None or self.proc.stdin is None:           # an elastic encoder not started yet, or one that was unloaded
                raise ValueError("the picture reader is not running")
            if getattr(self, "supports_shm", False) and shm_enabled() and shm_available():
                in_shm = getattr(self, "_in_shm", None)
                if in_shm is None or in_shm.capacity < len(data):
                    if in_shm is not None:
                        in_shm.close()
                        self._in_shm = None
                    cap = max(len(data), 1 << 20)
                    cap = (cap + 65535) & ~65535
                    in_name = next_shm_name("sv_in")
                    self.proc.stdin.write(f"INSHM {in_name} {cap}\n")
                    self.proc.stdin.flush()
                    try:
                        in_line = self._readline(VISION_ENCODE_S, "the image could not be staged").strip()
                    except RuntimeError as e:
                        self.stopped = True
                        raise ValueError(str(e)) from None
                    if not in_line.startswith("OK"):
                        raise ValueError("the image could not be staged: " + (in_line[4:] if in_line.startswith("ERR") else
                                                                              "the vision encoder stopped"))
                    in_shm = VisionShmIn(in_name, cap)
                    self._in_shm = in_shm
                in_shm.write(data)
                out_name = next_shm_name("sv")
                self.proc.stdin.write(f"ENCS shm:{in_shm.name}:{len(data)} shm:{out_name}\n")
                self.proc.stdin.flush()
                try:
                    line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                except RuntimeError as e:
                    self.stopped = True
                    raise ValueError(str(e)) from None
                if not line.startswith("OK"):
                    raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                        "the vision encoder stopped"))
                parts = line.split()
                tokens = int(parts[1])
                nbytes = int(parts[5])
                entry = VisionShmEntry(out_name, nbytes, key[:16], tokens)
                try:
                    self.proc.stdin.write(f"REL {out_name}\n")
                    self.proc.stdin.flush()
                except (OSError, ValueError):
                    pass
                out_obj: Path | VisionShmEntry = entry
            else:
                img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
                img.write_bytes(data)
                try:
                    self.proc.stdin.write(f"ENC {img.name} {out.name}\n")      # relative to the encoder's cwd (#480)
                    self.proc.stdin.flush()
                    try:
                        line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                    except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                        self.stopped = True                   # alive() is False, so the next request starts it again
                        raise ValueError(str(e)) from None
                finally:                                                   # #352: also when the encoder's pipe is gone
                    img.unlink(missing_ok=True)
                if not line.startswith("OK"):
                    raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                        "the vision encoder stopped"))
                tokens = int(line.split()[1])
                out_obj = out
            self.cache[key] = (out_obj, tokens)
            self.warn_if_over_limit(tokens)
            held_ids = {id(p) for p in keep} | {id(out_obj)}
            held_strs = {str(p) for p in keep} | {str(out_obj)}
            for old in list(self.cache):                               # oldest first, but never one still in use
                if len(self.cache) <= 64:
                    break
                cand = self.cache[old][0]
                if id(cand) not in held_ids and str(cand) not in held_strs:
                    evicted_obj = self.cache.pop(old)[0]
                    if isinstance(evicted_obj, VisionShmEntry):
                        evicted_obj.mark_evicted()
                    else:
                        evicted_obj.unlink(missing_ok=True)
            return self.cache[key]

    def warn_if_over_limit(self, tokens: int) -> None:
        """I7: one picture that became more than 4 times the limit is logged with the numbers, so the next report has them (the reader's own
        stderr has the warm-up line).  A reader built before the limit was enforced inside it (strata-vision refuses these now) still lets them by."""
        limit = getattr(self, "max_tokens", 0)
        if limit and tokens > 4 * limit:
            print(f"[strata] images: one picture became {tokens} image tokens, more than 4 times the limit of {limit} (vision.max_tokens); "
                  "the picture reader is not applying its limit. Update the engine, and send the line 'strata-vision: warmed up at N image "
                  "tokens' from the reader's log with the report", flush=True)

    def close(self):
        in_shm = getattr(self, "_in_shm", None)
        self._in_shm = None
        if in_shm is not None:
            in_shm.close()
        proc, self.proc = self.proc, None
        if proc is None:
            self.stopped = True
            return
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.stopped = True

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (one ~10 MB .sve per image, on a tmpfs
        /tmp that is RAM) goes with it instead of piling up with every start.  unload() keeps it for the restart."""
        self.close()
        for obj, _ in list(getattr(self, "cache", {}).values()):
            if isinstance(obj, VisionShmEntry):
                obj.mark_evicted()
        if hasattr(self, "cache"):
            self.cache.clear()
        shutil.rmtree(self.dir, ignore_errors=True)

    def __del__(self):
        try:
            in_shm = getattr(self, "_in_shm", None)
            self._in_shm = None
            if in_shm is not None:
                in_shm.close()
            for obj, _ in list(getattr(self, "cache", {}).values()):
                if isinstance(obj, VisionShmEntry):
                    obj.mark_evicted()
        except Exception:  # noqa: BLE001
            pass


def effort_end_args(cfg: dict, exe: str, tok) -> list[str] | None:
    """#458 (opt-in): the engine arguments for "effort_position": "end" - the id of "system" as --tail-role-token, so
    the engine checkpoints in front of the trailing effort turn - or None when the config leaves it at the top (the
    default) or the engine is too old for it (said once; the prompt stays the default one).  ValueError for a value
    other than "start" / "end"."""
    pos = cfg.get("effort_position", "start")
    if pos not in ("start", "end"):
        raise ValueError(f'"effort_position" must be "start" (the default) or "end", not {pos!r}')
    if pos == "start":
        return None
    try:
        with open(engine_binary(exe, cfg), "rb") as f:
            known = b"--tail-role-token" in f.read()
    except OSError:
        known = False
    role = tok.encode("system", parse_special=True)
    if not known or len(role) != 1:
        print("[strata] effort_position \"end\" needs engine 0.1.39 or newer (--tail-role-token): the reasoning "
              "effort stays at the top of the prompt", flush=True)
        return None
    print("[strata] effort_position end: a request's non-default reasoning effort goes right before the answer, so "
          "changing it keeps the cached conversation", flush=True)
    return ["--tail-role-token", str(role[0])]


def apply_ready_timeout(cfg: dict) -> None:
    """The config's "engine_ready_s": how long a start may take before READY (default ENGINE_READY_S, 900).  A model of 300+ GB read
    from a slow disk needs more.  ValueError for anything but a number > 0."""
    global ENGINE_READY_S
    v = cfg.get("engine_ready_s")
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
        raise ValueError(f'"engine_ready_s" must be a number of seconds above 0, not {v!r}')
    ENGINE_READY_S = float(v)


_CARD_CLASS: list = []


def drafting_card_class() -> str:
    """The class of this computer's graphics card for the drafter table (strata_control/drafting.py), looked up once."""
    if not _CARD_CLASS:
        archs: list[str] = []
        try:
            from strata_control import engine_component
            archs = list(engine_component.cuda_archs_present()) + list(engine_component.hip_archs_present())
        except Exception:                                    # noqa: BLE001 - an unknown card is the "other" class, never an error
            pass
        _CARD_CLASS.append(drafting.card_class(archs))
    return _CARD_CLASS[0]


def drafting_vram_mib(cfg: dict, backend: str | None, archs) -> float | None:
    """MiB of graphics memory of the ONE card DFlash2 would run on, for the drafter's confidence (drafting.expected_slots); None for several cards, a
    chip that shares the computer's memory (Strix Halo, the Spark: their experts are all "resident") or a card the driver does not answer for."""
    try:
        gl = gpu_list(cfg)
        arch = str((list(archs or [""]) or [""])[0]).lower()
        if len(gl) > 1 or arch in HIP_IGPU_ARCHS or arch == "sm_121":
            return None
        got = gpu_vram_mib(gl or [0], hip=(backend == "hip"))
        return float(next(iter(got.values()))) if got else None
    except Exception:                                        # noqa: BLE001 - an unreadable card keeps the plain 0.35, never stops a start
        return None


def mtp_retry_args(cfg: dict, exe: str | None, extra: list[str] | None = None) -> list[str] | None:
    """The arguments to start again with when an Auto start that picked DFlash2 ends before the engine is ready: the same start with the MTP (or no drafter, when
    the MTP layer is not on this computer). None when there is nothing to retry: the person named DFlash2 themselves (that start fails with its reason, as it
    should), the choice was not DFlash2, or the MTP arguments are the same. Builds the arguments without any line or note (engine_args announce=False)."""
    if hy4_kind.is_hy4(cfg):
        return None
    if drafting.normalize(cfg.get("drafting")) != "auto" or "args" not in cfg:
        return None
    try:
        first = engine_args(cfg, exe, announce=False)
        if "--draft" not in first or first[first.index("--draft") + 1:first.index("--draft") + 2] != ["dflash2"]:
            return None
        alt = engine_args({**cfg, "drafting": "mtp"}, exe, announce=False) + list(extra or [])
    except Exception:                                  # noqa: BLE001 - a retry that cannot be worked out is no retry
        return None
    return alt if alt != first + list(extra or []) else None


def nodraft_retry_args(cfg: dict, exe: str | None, extra: list[str] | None = None) -> list[str] | None:
    """The arguments to start again with when an Auto start ends before the engine is ready because a card ran out of memory: the same start with no drafter
    (the draft layer and DFlash2's buffers are the biggest optional part on a card that is short), never the MTP in place of DFlash2.  None when the drafting
    was not Auto (the person named a drafter: that start fails with the engine's reason), when the first start has no drafter anyway, or when nothing differs."""
    if hy4_kind.is_hy4(cfg):
        return None
    if drafting.normalize(cfg.get("drafting")) != "auto" or "args" not in cfg:
        return None
    try:
        first = engine_args(cfg, exe, announce=False)
        if "--draft" not in first and "--mtp" not in first:
            return None
        alt = engine_args({**cfg, "drafting": "off"}, exe, announce=False) + list(extra or [])
    except Exception:                                  # noqa: BLE001 - a retry that cannot be worked out is no retry
        return None
    return alt if alt != first + list(extra or []) else None


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32"; see
    layer_split_value). `exe` is the engine program that will start: the drafter's flags follow what that program takes
    (strata_control/drafting.py engine_form). `announce=False` builds the arguments without the "[strata] drafting" lines
    and without leaving a note for the next engine start (the retry arguments of mtp_retry_args)."""
    if hy4_kind.is_hy4(cfg):                     # the Hy4-Flash engine takes none of the Flash-Next flags below (serve/hy4_kind.py)
        return hy4_kind.engine_args(cfg, exe, announce=announce)
    args = list(cfg["args"])
    # "user_args" (strata_control/user_args.py): the options the person set by hand, over the generated ones at every start,
    # so a setup run or the app rewriting "args" cannot undo them (#3216 #3215 #3270)
    # #6203: the options of "args" that differ from "args_written" were put there by hand and count the same (docs/TERMINAL_LAUNCH.md): drafting.apply below
    # reads "user_args" to know which of --spec / --draft-conf the person chose, so it gets the captured list, not only the stored one.
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    # "drafting": auto | mtp | dflash2 | off (strata_control/drafting.py; the Models screen and `strata launch --drafting` write it): which drafter
    # guesses ahead. ONE drafter per run: DFlash2 alone (no --mtp, --draft-fallback none) or the MTP alone (no DFlash2 option). Auto is DFlash2 where the engine
    # has it, on one card and on a layer split over several cards. A choice that cannot be applied (no drafter file yet, several requests at once) starts the other one if it is on this computer,
    # else none, and says why in the engine's /metrics ("drafting_note"). The start never downloads.
    poly = poly_engine(cfg)
    backend, archs = drafting.hardware_for(cfg.get("backend"))   # #5109: the config's engine family, not an idle card of another vendor
    parallel_n = cfg.get("parallel")
    if poly:
        # strata-poly manages its own embedded MTP (--no-draft) and external drafter (--draft-model, e.g. Inkling
        # DSpark / Qwen4 DFlash2 safetensors); Flash-Next's drafting.apply() would strip --draft-model as unsupported.
        asked = drafting.normalize(cfg.get("drafting"))
        if asked == "off" or cfg.get("mtp") is False:
            args = drafting.strip_draft_flags(args)
            if "--no-draft" not in args:
                args.append("--no-draft")
            decision = drafting.Decision(asked, "off")
        elif asked == "mtp":
            # Explicit override to embedded MTP: strip a DFlash2 --draft-model (safetensors or Qwen4 non-GGUF)
            # and drop any stale --no-draft so strata-poly falls back to its native embedded MTP layer.
            dm = None
            if "--draft-model" in args and args.index("--draft-model") + 1 < len(args):
                dm = str(args[args.index("--draft-model") + 1])
            if dm and (dm.lower().endswith(".safetensors")
                       or (cfg.get("arch") == "qwen4exp" and not dm.lower().endswith(".gguf"))):
                args = drafting.strip_draft_flags(args)
            args = [x for x in args if x != "--no-draft"]
            decision = drafting.Decision(asked, "mtp")
        else:
            decision = drafting.Decision(asked, "dflash2" if asked == "dflash2" and "--draft-model" in args else "mtp")
    else:
        shaped = {**cfg, "args": args, **({"user_args": mine} if mine else {})}
        decision = drafting.apply(shaped, klass=drafting.card_class(archs) if archs else drafting_card_class(), data_dir=drafting.data_dir_of(args), backend=backend, archs=archs,
                                  vram_mib=drafting_vram_mib(cfg, backend, archs),
                                  slots=parallel_n if isinstance(parallel_n, int) and not isinstance(parallel_n, bool) else 0,
                                  engine=engine_binary(exe, cfg) if exe else exe,
                                  stages=len(gpu_list(cfg)) if layer_split_of(cfg) else 1)
        args = shaped["args"]
        if announce:
            drafting.remember_note(decision.note)
            if decision.note:
                print(f"[strata] {drafting.line(decision.drafter, decision.note)}", flush=True)
                hint = drafting.fetch_hint(decision, model_name=cfg.get("model_name"), backend=backend, archs=archs, data_dir=drafting.data_dir_of(args), args=args,
                                           vram_mib=drafting_vram_mib(cfg, backend, archs))
                if hint:
                    print(f"[strata] {hint}", flush=True)
            elif decision.flags and drafting.slot_drafts_run(args, parallel_n, layer_split_of(cfg)):
                print(f"[strata] {drafting.SLOT_DRAFTS_LINE}", flush=True)
            elif decision.flags:
                print(f"[strata] drafting: DFlash2 alone ({' '.join(decision.flags[:2])}, --draft-conf {args[args.index('--draft-conf') + 1] if '--draft-conf' in args else '-'})", flush=True)
            if decision.vocab:                                   # log only (a support log shows which draft vocabulary was used and why)
                print(f"[strata] drafting: {decision.vocab}", flush=True)
    # A card that is short of VRAM for this start (a single request on a small card, or "parallel" 2 or more, every request slot a session of its own) gets work moved off
    # the GPU, never a smaller context and never fewer requests (owner, 2026-11-02): a smaller KV window on CUDA, a smaller prompt chunk and reserve on Arc, and the
    # engine sizes the rest; one plain note says it is slower (strata_control/vram_fit.py fit_start).  The person's own values are kept.  Nothing changes without one
    # card's memory, or on a layer split.
    try:
        args, fit_parallel, fit_note = vram_fit.fit_start(cfg, args, drafting_vram_mib(cfg, backend, archs), backend)
    except Exception:                                        # noqa: BLE001 - an estimate that fails decides nothing; the engine still refuses what does not fit
        fit_parallel, fit_note = None, ""
    if fit_note and announce:                                # (announce=False builds the arguments without any line)
        print(f"[strata] {fit_note}", flush=True)
    if announce:                                             # #5715: Qwen3.6 with a context its card cannot hold: said before the start, nothing changed
        too_big = own_path_context_warning(cfg, args, drafting_vram_mib(cfg, backend, archs))
        if too_big:
            print(f"[strata] {too_big}", flush=True)
    if fit_parallel is not None:
        cfg = {**cfg, "parallel": fit_parallel}
    # "mtp": false (the Models settings, `strata launch --mtp off`, or by hand): no draft layer, whatever the args say.  A setup run
    # that writes --mtp back into the args cannot undo it, because this is applied at every start. (A DFlash2 start keeps its own --mtp DIR, which only names
    # the vocabulary for an engine that takes it that way.)
    if draft_layer.is_off(cfg) and not decision.flags:
        args, removed = draft_layer.strip(args)
        if removed:
            print(f'[strata] "mtp": false - starting without the draft layer ({" ".join(removed)} left out)', flush=True)
    # #1322: a config with a "vision" section but without --vision in its args (written by an older setup run, or edited by
    # hand) advertised images and then refused every picture ("this engine was started without --vision").  The section
    # says images are wanted: start the engine with them, and keep the encoder's VRAM free as setup does for a GPU encoder
    # (only when the config has no reserve of its own).  strata-poly has no such option: it reads a prompt's pictures
    # whenever a request has them.
    poly = poly_engine(cfg)
    if isinstance(cfg.get("vision"), dict) and "--vision" not in args and not poly:
        args.append("--vision")
        note = "added --vision"
        if cfg["vision"].get("gpu") and "--vram-reserve-mib" not in args:
            args += ["--vram-reserve-mib", "700"]
            note += " and --vram-reserve-mib 700"
        print(f'[strata] the config has a "vision" section but no --vision in its args: {note} (run setup again with '
              "--vision to write them)", flush=True)
    if layer_split_of(cfg) and "--layer-split" not in args:
        args += ["--layer-split", layer_split_value(cfg)]
    # opt-in: an auto split runs on the first card alone when it holds every profiled expert and the KV
    if layer_split_of(cfg) and cfg.get("split_skip_if_fits") and "--split-skip-if-fits" not in args:
        args.append("--split-skip-if-fits")
    # #533 (opt-in): "vram_elastic": true - the expert cache in segments, so POST /v1/vram can give VRAM back to other
    # programs and take it back; "vram_segment_mib" sets the segment size (the engine's default: 512).  strata-poly
    # has neither option and ends at one it does not know: its cache is resized by VRAM as it is (vram_elastic=1 in
    # its INFO line)
    if cfg.get("vram_elastic") is True and "--vram-elastic" not in args and not poly:
        args.append("--vram-elastic")
        seg = cfg.get("vram_segment_mib")
        if isinstance(seg, int) and not isinstance(seg, bool) and seg > 0 and "--vram-segment-mib" not in args:
            args += ["--vram-segment-mib", str(seg)]
    args += parallel_args(cfg, args)
    args += pool_cores_args(cfg, args)
    if poly:
        pin_dir = configured_pin_dir(cfg)
        if pin_dir and "--pin-dir" not in args:
            args += ["--pin-dir", pin_dir]
        pin_mib = cfg.get("pin_cache_mib")
        if isinstance(pin_mib, int) and not isinstance(pin_mib, bool) and pin_mib > 0 and "--pin-cache-mib" not in args:
            args += ["--pin-cache-mib", str(pin_mib)]
        args += poly_basinkv_args(cfg, args)
    args = conversation_cache_min_tokens_args(args, exe or cfg.get("exe"))
    return draft_costs_args(cfg, learned_profile_args(cfg, args), exe or cfg.get("exe"))


CONVERSATION_CACHE_MIN_TOKENS_DEFAULT = 1024


def conversation_cache_min_tokens_args(args: list[str], exe: str | None = None) -> list[str]:
    """#6463: when the RAM conversation cache is enabled (`--conversation-cache-mib N`, N > 0) and the user did not set
    `--conversation-cache-min-tokens` (including explicit `0` to park everything), default to 1024 tokens so tiny
    80-190 token side requests (Claude Code titles/summaries/classifications) do not evict a main agent's large parked
    conversation. Only passed when the engine binary supports the flag."""
    if "--conversation-cache-min-tokens" in args or "--conversation-cache-mib" not in args:
        return args
    try:
        idx = args.index("--conversation-cache-mib")
        if idx + 1 >= len(args) or int(args[idx + 1]) <= 0:
            return args
    except (ValueError, IndexError):
        return args
    if not exe or engine_has_text(exe, b"--conversation-cache-min-tokens") is not True:
        return args
    return [*args, "--conversation-cache-min-tokens", str(CONVERSATION_CACHE_MIN_TOKENS_DEFAULT)]


DRAFT_COSTS_DEFAULT = draft_costs_default()    # "draft_costs": true / false in a config overrides it


def draft_costs_args(cfg: dict, args: list[str], exe: str | None = None) -> list[str]:
    """Repeatable output: the engine (0.1.60+ with --draft-costs) fixes its draft window costs to a table it learned once on this computer, so
    the same request gives the same answer on every start; until the table exists it learns it in the background with today's policy.
    "draft_costs": true / false in the config overrides DRAFT_COSTS_DEFAULT.  The file name follows the model and every engine argument, so
    another model or setting gets its own table; the engine itself checks the card, the driver and its own version inside the file and
    learns again when they changed.  An engine that does not know the flag is not given it."""
    explicit = "draft_costs" in cfg
    want = cfg.get("draft_costs", DRAFT_COSTS_DEFAULT)
    if want is not True or "--draft-costs" in args:
        return args
    knows = engine_has_text(exe, b"--draft-costs") if exe else None
    # by default only an engine that is seen to have the option gets it; a config that asks for it by name gets it unless the engine is seen without it
    if knows is False or (not explicit and knows is not True):
        return args
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(cfg.get("model_name") or "model"))[:64]
    digest = hashlib.sha256("\0".join(map(str, args)).encode("utf-8", "replace")).hexdigest()[:12]
    out = args + ["--draft-costs", str(draft_costs_dir() / f"{name}-{digest}.costs")]
    try:
        size = os.path.getsize(exe) if exe else None
    except OSError:
        size = None
    if size:
        out += ["--draft-costs-key", f"engine file {size} bytes"]
    return out


def _configured_pool_workers(cfg: dict) -> int | None:
    """#6497: explicit positive CPU thread/worker limit from `cfg["args"]` / `user_args` (`--pool-workers N` or `--threads N`) or `cfg["threads"]`."""
    try:
        args = list(cfg.get("args") or [])
        mine = user_args.capture(cfg)
        if mine:
            args = user_args.merge(args, mine)
    except Exception:                                  # noqa: BLE001
        args = list(cfg.get("args") or [])
    for flag in ("--pool-workers", "--threads"):
        for i in range(len(args) - 2, -1, -1):
            if args[i] == flag:
                try:
                    n = int(args[i + 1])
                    if n > 0:
                        return n
                except (TypeError, ValueError):
                    pass
                break
    t = cfg.get("threads")
    if isinstance(t, int) and not isinstance(t, bool) and t > 0:
        return t
    return None


def hip_visible(cfg: dict) -> list[int]:
    """AMD: the devices the engine should see, as the HIP runtime numbers them (HIP_VISIBLE_DEVICES).

    On Linux setup's KFD order is HIP's order, so the config's "gpu" is it.  On Windows setup finds the cards in the
    display-adapter order, and an integrated Radeon that HIP also enumerates takes ordinal 0 and pushes the discrete
    card to 1 (#325): setup records the ordinal `strata-device --list-devices` gave the card as "hip_ordinal", which
    wins for a one-card config.  Without it (a config from before), the config's "gpu"."""
    ordinal = cfg.get("hip_ordinal")
    if ordinal is not None and str(ordinal).strip() != "" and len(gpu_list(cfg)) <= 1:
        try:
            return [int(str(ordinal).strip())]
        except ValueError:
            pass
    return ordered_gpus(cfg)


def engine_nice(env: dict | None = None, archs: dict[int, str] | None = None, platform: str | None = None) -> int:
    """Linux only: the nice value the engine starts with.  The engine's CPU pool spins at 100% on every physical core but one and its host
    thread on another; with the desktop drawn by a built-in Radeon (HIP_IGPU_ARCHS: Strix Halo and the other APUs) the compositor then
    competes with them for the CPU, which reads as a frozen screen.  +5 gives the desktop its share and costs nothing when nothing else
    runs.  STRATA_ENGINE_NICE=N sets it (0 = off, also for any PC without such a chip).  Not on Windows / macOS."""
    if not (platform or sys.platform).startswith("linux"):
        return 0
    asked = (env or os.environ).get("STRATA_ENGINE_NICE")
    if asked is not None and str(asked).strip() != "":
        try:
            return max(0, min(19, int(str(asked).strip())))
        except ValueError:
            return 0
    ar = archs if archs is not None else hip_gpu_archs()
    return 5 if ar and any(a in HIP_IGPU_ARCHS for a in ar.values()) else 0


def hip_gpu_archs(root: str = "/sys/class/kfd/kfd/topology/nodes") -> dict[int, str] | None:
    """AMD on Linux: {HIP ordinal: "gfx1151"} from the KFD topology (GPU nodes in node order, as hip_speed_scores and setup number them).
    None when the files are not there (Windows, no ROCm driver)."""
    try:
        nodes = sorted(int(n) for n in os.listdir(root) if n.isdigit())
    except OSError:
        return None
    out: dict[int, str] = {}
    for n in nodes:
        try:
            with open(os.path.join(root, str(n), "properties")) as fh:
                props = dict(line.split() for line in fh if len(line.split()) == 2)
            ver, simd = int(props.get("gfx_target_version", 0)), int(props.get("simd_count", 0))
        except (OSError, ValueError):
            continue
        if simd > 0 and ver > 0:
            out[len(out)] = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
    return out or None


def gpu_vram_mib(indices: list[int], hip: bool = False) -> dict[int, int] | None:
    """Total VRAM of each card in MiB (NVML / amdgpu sysfs); None when any of them cannot be read."""
    try:
        from serve.telemetry import gpu_reader
    except ImportError:
        return None
    out = {}
    for i in indices:
        g = gpu_reader(i, amd=hip)
        if not g.ok():
            return None
        total = g.read().get("mem_total")
        if total is None:
            return None
        out[i] = int(total) >> 20
    return out


def ordered_gpus(cfg: dict, scores=None, vrams=None, archs=None) -> list[int]:
    """#1352: the cards of a layer split in the order the engine stages them.  With "layer_split": "auto" (the
    default) the faster card goes LAST - the last stage runs the head, the draft layer and the verify, and a prompt
    chunk waits on it (the reporter's 4070 Ti SUPER + 5060 Ti: a 6K prompt took 50 s one way round and 15 s the
    other); "faster" is multiprocessors x max clock.  Equal cards - scores within 5% - keep the config's order, and
    so does anything we cannot measure.  "gpu_order": "as_given" keeps the config's order whatever the cards.  A
    manual "layer_split" ("24") also keeps it: the user placed the layers.  #1576: the reorder is skipped when it
    would land the last stage on a card with less total VRAM than the one the config put there - that stage's head,
    draft and verify have a floor the smaller card cannot afford.  scores/vrams: {index: value} (tests); None asks
    the driver - injected scores without injected vrams means no VRAM check (a test seam is a test seam)."""
    gl = gpu_list(cfg)
    if len(gl) < 2 or cfg.get("gpu_order") == "as_given" or gpu_roles_active(cfg):
        return gl
    args = cfg.get("args") or []
    if "--peer-device" in args or "--layer-split" in args or layer_split_value(cfg) != "auto":
        return gl
    hip = cfg.get("backend") == "hip"
    if cfg.get("backend") == "sycl" and scores is None:
        return gl
    if hip:
        # An integrated Radeon (Strix Halo beside an R9700) is never the LAST stage: that stage runs the head, the draft layer and the
        # check of the guesses, and the iGPU usually draws the desktop.  Its "VRAM" is the BIOS carve-out (up to 96 GB), which made the
        # #1576 memory guard below keep it last.  It goes first, the cards with memory of their own follow in speed order.
        # archs: {index: "gfx1151"} (tests); None asks the KFD topology, unless scores were injected (a test seam).
        ar = archs if archs is not None else (hip_gpu_archs() if scores is None else None)
        ig = igpu_cards(gl, ar)
        if ig and len(ig) < len(gl):
            sc0 = scores if scores is not None else hip_speed_scores(gl)
            rest = [i for i in gl if i not in ig]
            if sc0 and all(i in sc0 for i in rest):
                rest = sorted(rest, key=lambda i: sc0[i]) if max(sc0[i] for i in rest) >= 1.05 * min(sc0[i] for i in rest) else rest
            out = [i for i in gl if i in ig] + rest
            if out != gl:
                print(f"[strata] layer split: card order {','.join(map(str, out))} (GPU {','.join(str(i) for i in sorted(ig))} is built-in "
                      f"graphics: it takes the first layers, never the last stage; \"gpu_order\": \"as_given\" keeps {','.join(map(str, gl))})",
                      flush=True)
            return out
    sc = scores if scores is not None else (hip_speed_scores(gl) if hip else gpu_speed_scores(gl))
    if not sc or any(i not in sc for i in gl):
        return gl
    # the decision itself (5% rule #1760, faster card last #1352, VRAM guard #1576) is strata_control/gpu_roles.speed_stage_order, which `strata launch --plan`
    # calls too (gpu_roles.from_legacy), so the plan names the same Main card as this start
    out, why, seen = gpu_roles.speed_stage_order(
        gl, sc, vrams if vrams is not None else (None if scores is not None else (lambda: gpu_vram_mib(gl, hip))))
    if why == "kept-vram":
        print(f"[strata] layer split: keeping card order {','.join(map(str, gl))} - the faster card has "
              f"less VRAM than the one the split ends on ({seen[0]} vs {seen[1]} MiB, #1576)",
              flush=True)
    elif why == "faster-last":
        print(f"[strata] layer split: card order {','.join(map(str, out))} (the faster card last; "
              f'"gpu_order": "as_given" keeps {",".join(map(str, gl))}, #1352)', flush=True)
    return out


def hip_auto_devices(cfg: dict, env: dict) -> list[int] | None:
    """HIP_VISIBLE_DEVICES for a start that names no card (see pick_hip_devices), asked of the engine package's own `strata-device`.
    None leaves everything as it was: a card the config or the environment names, no probe next to the engine, or a probe that fails.
    SystemExit with the plain line when no card of this computer can run."""
    if cfg.get("backend") != "hip" or gpu_list(cfg) or gpu_all_off(cfg) or str(cfg.get("hip_ordinal") if cfg.get("hip_ordinal") is not None else "").strip() \
            or env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES"):
        return None
    exe = cfg.get("exe")
    if not isinstance(exe, str) or not exe or engine_component.is_reference(exe):
        return None
    probe = Path(exe).with_name("strata-device.exe" if os.name == "nt" else "strata-device")
    if not probe.is_file():
        return None
    try:
        done = subprocess.run([str(probe), "--list-devices"], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=60, cwd=str(probe.parent), env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    devices = parse_hip_devices(done.stdout)
    visible, problem = pick_hip_devices(devices)
    if problem:
        raise SystemExit(problem)
    if visible:
        d = next(x for x in devices if x["index"] == visible[0])
        print(f"[strata] automatic GPU choice: GPU {d['index']} ({d['name']}, {d['arch']}); the engine skips cards it has no code for and "
              f"integrated chips while a card of its own can run", flush=True)
    return visible


# 0.2.10: the two parts that need the card's free VRAM are the ENGINE's own, never an environment variable of ours: the FP16 weight
# cache (bit-exact; takes only VRAM beyond 3 GiB kept free) and no loan of cache slots (only when every expert is resident and the
# prompt path's own buffers fit beside 3 GiB; KL 0.006, QUAL-PAR2).  STRATA_PF_W16_CACHE_MIB=0 and STRATA_AUTO_NOBORROW=0 turn them off.
# (The parallel-request stack, the GDN prompt speedups, the Q8_0 hyper-connection read and the fp16 decode windows are the engine's own defaults now:
# src/core/arch_defaults.cpp, generate.cpp, metal window.cpp.  Nothing here sets them.)


def child_env(cfg: dict, *, offline: bool = False) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = arena_env(quiet_crash_env(dict(os.environ)))   # no debugger on a user's machine (ggml's abort path forks gdb); glibc arenas capped (strata_control/childenv.py)
    if gpu_all_off(cfg):                             # every card Off: the engine sees none (a CPU engine runs; the others say so at start)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        if cfg.get("backend") == "sycl":
            env["ZE_AFFINITY_MASK"] = ""
            env["ONEAPI_DEVICE_SELECTOR"] = ""
    elif cfg.get("backend") == "sycl":               # Intel Arc (Level Zero / SYCL): expose only selected cards in Helper..Main order
        sycl_cards = ordered_gpus(cfg)
        if sycl_cards:
            env["ZE_AFFINITY_MASK"] = ",".join(str(i) for i in sycl_cards)
            env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")
    elif hip_visible(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (hip_visible)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in hip_visible(cfg))
    elif gpu_list(cfg):                              # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in ordered_gpus(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        env[str(k)] = str(v)
    # #6497: honor an explicit CPU thread cap (`--pool-workers N` or `threads`) in OpenMP/BLAS runtimes too unless
    # the user already set OMP_NUM_THREADS explicitly.
    pw = _configured_pool_workers(cfg)
    if pw is not None and "OMP_NUM_THREADS" not in env:
        env["OMP_NUM_THREADS"] = str(pw)
    # 0.2.17 (owner 11-19): the route tail skip is Off unless the person turned it on (STRATA_ROUTE_TAIL_SKIP=7 in the config or in their own environment).
    # The engine's own rule for an unset value is rank 7, so an unset one is set to 0 here, for a config made before 0.2.17 too.
    # Not for strata-poly: it reads the variable over its --tail-skip, so a 0 here would undo the family's default in the config (Qwen3.6's
    # --tail-skip 6, as in poly.10).  Unset, the config's --tail-skip decides; --tail-skip 0 or the variable still turn it off.
    if not poly_engine(cfg):
        speed_switches.engine_env_defaults(env)
    # Strict offline reaches children through the environment, because a tool subprocess or a model
    # loader is code this server does not own. Applied last so a profile's own `env` cannot remove
    # the policy by naming the same variable.
    if offline:
        try:
            from strata_control import offline as offline_policy
            env.update(offline_policy.OFFLINE_ENV)
        except ImportError:
            # The policy module is part of the application; without it, refuse rather than silently
            # running a child with network access under a flag that promised otherwise.
            env["STRATA_OFFLINE"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    if cfg.get("backend") == "hip":
        hip_env_guard(env, cfg)
        note = sh_stream_warning(env, cfg)
        if note:
            print(note, flush=True)
        auto = hip_auto_devices(cfg, env)
        if auto:
            env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in auto)
    return env


def hip_env_guard(env: dict, cfg: dict) -> list[str]:
    """#654: two things in an AMD user's environment that crash the HIP runtime before it prints a line.  (1) HIP_PATH,
    HIP_DEVICE_LIB_PATH or LLVM_PATH naming a folder that is gone (a ROCm build that was deleted): the bundled runtime
    follows them.  They are dropped, and only when the folder does not exist.  (2) A TEMP / TMP / TMPDIR the engine cannot
    create a file in: the runtime's comgr JIT builds its blit kernels through temporary files and the first call
    crashes in amdhip64 (0xC0000005).  A writable folder next to the engine's log takes its place.  Returns what it
    changed (said once, on stderr); a healthy environment is left exactly as it was."""
    said: list[str] = []
    for k in ("HIP_PATH", "HIP_DEVICE_LIB_PATH", "LLVM_PATH"):
        v = env.get(k)
        if v and not Path(v).exists():
            del env[k]
            said.append(f"{k}={v} does not exist: not passed to the engine")
    bad = [k for k in ("TEMP", "TMP", "TMPDIR") if env.get(k) and not _dir_writable(env[k])]
    if bad:
        base = Path(cfg.get("log") or cfg.get("cwd") or ROOT).resolve()
        for d in (base.parent / "tmp", ROOT / "tmp"):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            if _dir_writable(str(d)):
                for k in bad:
                    said.append(f"{k}={env[k]} is not writable: using {d}")
                    env[k] = str(d)
                break
        else:
            said.append(f"{', '.join(bad)} not writable (AMD's runtime needs a writable temporary folder)")
    for line in said:
        print(f"strata serve: AMD: {line}", file=sys.stderr, flush=True)
    return said


def igpu_split_warning(cfg: dict, archs: dict[int, str] | None = None) -> str | None:
    """A plain line when the layers are split over built-in Radeon graphics AND a card with memory of its own.  A recommendation, not a
    refusal: the split runs as asked.  The iGPU's memory is the RAM, it usually draws the desktop, and compute on it can freeze the screen."""
    if cfg.get("backend") != "hip":
        return None
    gl = gpu_list(cfg)
    if len(gl) < 2:
        return None
    ar = archs if archs is not None else hip_gpu_archs()
    ig = igpu_cards(gl, ar)
    if not ig or len(ig) == len(gl):
        return None
    return ("[strata] note: GPU " + ", ".join(str(i) for i in sorted(ig)) + " is built-in graphics (its memory is the system RAM, and it "
            "usually draws the desktop). Running part of the model on it can freeze the screen and uses RAM twice; the cards with memory of "
            "their own are faster alone (docs/STRIX_HALO.md). Turn it Off in the card roles, or name only the other card, to leave it out")


def vision_card_off_igpu(env: dict, archs: dict[int, str] | None = None) -> int | None:
    """AMD: the picture reader is a separate program that sees the engine's HIP_VISIBLE_DEVICES and runs on the FIRST visible card.  With a
    layer split that starts on a built-in Radeon (Strix Halo beside an R9700) that is the iGPU: the card that draws the desktop and whose
    memory is the RAM the experts live in.  Returns the HIP ordinal of the last visible card with memory of its own (the Main stage), or
    None when nothing needs changing (one card, no integrated chip among them, or the topology is unknown)."""
    vis = [x.strip() for x in str(env.get("HIP_VISIBLE_DEVICES") or "").split(",") if x.strip().isdigit()]
    if len(vis) < 2:
        return None
    idx = [int(x) for x in vis]
    ar = archs if archs is not None else hip_gpu_archs()
    ig = igpu_cards(idx, ar)
    own = [i for i in idx if i not in ig and ar and i in ar]
    if not ig or not own:
        return None
    print(f"[strata] the picture reader runs on GPU {own[-1]}, not on the built-in graphics (GPU {','.join(str(i) for i in sorted(ig))}) "
          "that draws the desktop; \"vision\": {\"cuda_device\": N} chooses another card", flush=True)
    return own[-1]


def vision_env(cfg: dict, env: dict, archs: dict[int, str] | None = None) -> dict:
    """The image encoder's environment: the engine's, unless the config's vision section names its own "cuda_device"
    (numbered like nvidia-smi) - then the encoder runs on that card alone, so a spare GPU can hold it while the engine
    keeps all of its own cards' VRAM (#408, Efs-O).  Without it, nothing changes."""
    dev = (cfg.get("vision") or {}).get("cuda_device")
    if dev is None and cfg.get("backend") == "hip":
        dev = vision_card_off_igpu(env, archs)
    if dev is None:
        return env
    env = dict(env)
    if cfg.get("backend") == "hip":
        env["HIP_VISIBLE_DEVICES"] = str(dev)
    else:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(dev)
    return env


# ------------------------------------------------------------------------------------------------ end tokens


# ------------------------------------------------------------------------------------------------ core


def refuse_for_split(engine, req: dict) -> None:
    hy4_kind.refuse(engine, req)
    if not getattr(engine, "split_engine", False):
        return
    if top_logprobs(req) is not None:
        raise ValueError("logprobs: not supported by the all-cards split engine; start with --split-engine off")



def config_key(path) -> str:
    """#38: a run config's file as the gate (serve/model_gate.py) knows a model: one name for each file."""
    return str(Path(path).resolve())


def alias_list(aliases) -> list[str]:
    """#297: the config's `aliases` - a list of names (or one comma-separated string), like llama-server's --alias -
    as a list of names.  ValueError for anything else."""
    if aliases is None:
        aliases = []
    if isinstance(aliases, str):
        aliases = aliases.split(",")
    if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
        raise ValueError(f"aliases={aliases!r}: expected a list of model names")
    return [x.strip() for x in aliases if x.strip()]


def budget_tokens(value) -> int | None:
    """#123: a reasoning_budget_tokens value as the most tokens to think, or None for no budget (0 or less).
    ValueError (a 400) for anything that is not a whole number."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
    return value if value > 0 else None


class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = True):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.literals = literal_tags(getattr(tokenizer, "control_tokens", ()))   # texts that stay text inside a message
        self.fit_max_tokens = fit_max_tokens          # default: clamp the output cap to the room left; False (--no-fit-max-tokens) = 400
        self.drop_oldest = False                      # #17 (opt-in): a conversation too long loses its oldest turns
        self.truncate_middle = False                  # opt-in: keep a prompt's beginning and ending when it will not fit
        self.preserve_thinking = False                # #25 (opt-in): earlier turns keep their thinking in the prompt
        self.reasoning_memory: collections.OrderedDict[str, str] = collections.OrderedDict()   # remember_reasoning()
        self.aliases: list[str] = []                  # #297: other names of the model (the config's `aliases`)
        self.strict_model: bool = os.environ.get("STRATA_STRICT_MODEL", "").strip().lower() in ("1", "true", "yes", "on")
        self.answer_room = True                       # 0.1.45: see ANSWER_ROOM_MIN_CAP (the config's "answer_room": false turns it off)
        self.reasoning_close_retry = False            # #1053 (opt-in): close the thinking once when a reply ends inside it
        self.codex_compaction_cache = False           # #924 (opt-in): a Codex compaction is rendered with its conversation's tools
        self.codex_thread_titles = False              # #923 (opt-in): answer Codex's thread-title turns without the engine
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.model_arch = None                        # the config's family ("qwen4exp", "qwen35moe"): None = no model-card defaults
        self.shared = {}                              # sampling defaults for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.config_effort = None                     # #1641: the config's "reasoning_effort": the level for requests with none
        self.keep_awake = None                        # #1727 (opt-in): serve.keepawake.KeepAwake, the config's "prevent_sleep"
        self.fifo = threading.Lock()
        self.slot_save_path = None                    # --slot-save-path: /slots/0?action=save|restore (off when None)
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        # #458 (opt-in, the config's "effort_position": "end"): a non-default reasoning effort goes in a short system
        # turn before the answer instead of the top of the prompt, so switching it keeps the cached conversation
        self.effort_end = False
        self.conv_log = ConvCacheLog()                  # #596: the parked conversations, from the engine's log
        self.config_path = None                         # #564: the run config the web page's Settings view edits
        self.config_lock = threading.Lock()
        # #321: browser pages of these origins may call /v1/* (CORS; "*" = any page - only with an api_key that
        # matters); empty = no CORS headers at all, as before
        self.cors_origins: list[str] = []
        # #321: origins that count as PolyStrata's own page for /settings and MCP tools, e.g. the web app reached through a
        # reverse proxy or tunnel whose Host differs ("https://strata.example.com"); never a wildcard
        self.trusted_origins: list[str] = []
        # DNS rebinding: extra Host names this server answers to (the config's allowed_hosts, $STRATA_ALLOWED_HOSTS;
        # "*" = any), and every name it answers to, which serve() works out from the address it listens on
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        # the PC's real network IP (what another device types in), shown in About > This PC; worked out once at serve()
        self.server_ip: str | None = None
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.rate = collections.deque(maxlen=32)        # (time, generated) samples for the live tok/s window
        # "parallel" (the engine's batch slots): every running request's own status and rate window; self.status
        # then says busy while any runs and shows the newest one
        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}
        # Privacy-safe correlation for terminal telemetry. No prompts, client identity or tool text is stored.
        self.terminal_requests: dict[str, dict] = {}
        self.terminal_events = collections.deque(maxlen=128)  # fixed-shape request transitions only
        self.terminal_event_seq = 0
        # HTTP admission is reserved before generation or SSE headers. This bounds pending inference calls even
        # while a model is loading or a request is between MCP rounds; the engine's own slots remain unchanged.
        self.max_queue: int | None = None
        self.queue_timeout_s: float | None = None
        self.admission_reserved = 0
        self.admission_rejected = 0
        self.queue_timeouts = 0
        self.client_disconnect_cancels = 0
        self.draining = False
        self.active_cancels: set[threading.Event] = set()
        # #332: the API request monitor (/api-monitor) keeps the last 100 requests' prompts and answers in memory,
        # so it is off unless the config's "api_monitor" (or --api-monitor) turns it on
        self.api_monitor = False
        self.api_requests = collections.deque(maxlen=100)  # bounded I/O in memory; no headers or API keys
        self.request_trace = threading.local()
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "drafts_offered": 0, "drafts_accepted": 0}   # #457: the MTP drafts, summed where reported
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        # /metrics/prometheus' two throughput gauges need the totals as they stood at the last scrape, because
        # llama.cpp averages them over the window between two scrapes (#2341).
        self.scrape_bucket = (0, 0.0, 0, 0.0)
        from serve.prometheus import Latencies
        self.latencies = Latencies()                     # GET /metrics in Prometheus text: the latency histograms
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.instance_id = uuid.uuid4().hex
        self.status_lock = threading.Lock()
        self.admission_changed = threading.Condition(self.status_lock)
        self.pin_idle_cond = threading.Condition(self.status_lock)
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        self.offline = False                             # no image URL fetch or MCP subprocess in strict local mode
        self.telemetry_key = ""                         # optional read-only key, valid only on /v1/telemetry
        # sharing the GPU with other programs (all off by default): unload the engine after this many idle seconds,
        # only start it again when this much VRAM is free, and run this command first (e.g. to unload another
        # server's model); the next request after an unload starts the engine again
        self.idle_unload_s = 0
        self.min_free_vram_mib = 0
        self.before_load = None
        self.before_load_timeout_s = BEFORE_LOAD_TIMEOUT_S   # #1997: how long the before_load command may run
        self.before_load_ignore_failure = False          # #1997: load even when it fails, without a VRAM check
        self.vram_free_wait_s = 15.0                     # how long a full card is waited on (memory given back)
        self.before_load_strict = False                  # #1997: refuse (503) whenever it fails
        self.vram_reserve = None                         # #533: the last POST /v1/vram reserve (None: the start's)
        self.vram_reserve_asked = False                  # a POST /v1/vram was made (vram_reserve None is then asked)
        self.vision_held = False                         # an elastic encoder holds VRAM the expert cache gave it
        self.vision_no_shrink = False                    # the engine said its cache never shrinks (no --vram-elastic)
        self.vision_no_shrink_said = False
        self.last_image_at = 0.0                         # when an image turn last ended (the elastic encoder's idle)
        self.reasoning_loop_recovery = False
        self.reasoning_budget_configured = False         # the config named reasoning_budget_tokens (0 included): no family default
        self.reasoning_budget_tokens = 0                 # #123: the config's default thinking budget (0: none)
        self.repeat_stop_tokens = REPEAT_STOP_TOKENS     # #606: one token this many times in a row ends a reply (0: off)
        self.anthropic_think_unasked = True               # #278: "anthropic_thinking": "on_request" -> False
        self.undeclared_tool_calls = "text"               # #4622: config "undeclared_tool_calls": "call" hands a call of an undeclared name to the client
        self.tool_call_recovery = True                    # default on (0.2.8): tool calls in forms next to the template's; config "tool_call_recovery": false turns it off
        # (a): a reply to a request with tools that ends in tool-call markup that is no call is written again once (default
        # on; STRATA_TOOL_MARKUP_RETRY=0 is the way back to sending it as text)
        self.tool_markup_retry = os.environ.get("STRATA_TOOL_MARKUP_RETRY", "1").strip().lower() not in ("0", "off", "false", "no")
        # opt-in "warm_start": the first turn of the last long prompt with tools (an agent's system prompt), kept
        # next to the config and read when the server starts; a request stops that read and goes first
        self.warm_start = False
        self.warm_ids = None                              # the start kept last (keep_start())
        self.warm_stop = threading.Event()                # set: no warm read runs, or the one running is to stop
        self.pin_dir: str | None = None                   # opt-in named pin dir (--pin-dir / --cache-dir)
        self.cache_dir: str | None = None
        self.pin_cache_mib: int = 0
        self.pin_preempt = threading.Event()              # set while interactive request is pending or running
        self._pin_lock = threading.Lock()
        self.real_requests_pending = 0
        self.models_root = ROOT                          # where the installation's run configs are (serve/models.py)
        # "memory_debug": true in the config (or $STRATA_MEMORY_DEBUG): a switch prints the free VRAM around it
        self.memory_debug = bool(os.environ.get("STRATA_MEMORY_DEBUG"))
        self.images = None                                # serve/images.py's ImageGen when the config has "images"
        self.restore_after_load = None                    # a session file an image job saved before it unloaded
        # #37: the command line's options for every model: model_settings()'s overrides, and the keys main() writes
        # into each run config before its engine starts (gpu, replicas)
        self.overrides: dict = {}
        self.cfg_overrides: dict = {}
        self.idle_thread = None                           # start_idle_unload()'s, once one is running
        self.idle_stop = threading.Event()                # ... and what ends it (shutdown())
        # #38: every request holds the model it runs on (use_model()); a switch waits until none does.  With
        # "switch_on_request" (opt-in) a request that names another installed model loads that one first.
        self.gate = ModelGate(lambda: config_key(self.config_path) if self.config_path else None)
        self.switch_on_request = False
        self.counter = None                               # counter_for(): ((config, mtime), its counting Service)
        self.family = None                              # the model family: set_family() below (None: the Qwen form)
        self._prompt_cache_lock = threading.Lock()
        self._exact_prompt_cache: collections.OrderedDict = collections.OrderedDict()
        self._render_inc_cache: collections.OrderedDict = collections.OrderedDict()
        self._tpl_const_cache: dict = {}
        self._read_tokenizer(tokenizer)

    def _read_tokenizer(self, tokenizer) -> None:
        """What the model's tokenizer says of the model: the texts that stay text inside a message, the tokens that
        end a reply, and how it writes a tool call."""
        with self._prompt_cache_lock:
            self._exact_prompt_cache.clear()
            self._render_inc_cache.clear()
            self._tpl_const_cache.clear()
        self.parser_cls = parser_for_template(getattr(self.template, "source", None))   # reads the model's output (reasoning, content, tool calls): by the template's tool-call form
        self.literals = literal_tags(getattr(tokenizer, "control_tokens", ()))
        im_end = tokenizer.encode(IM_END, parse_special=True)
        if len(im_end) == 1:
            self.stop_ids = set(im_end + tokenizer.encode("<|endoftext|>", parse_special=True))
        else:   # not a ChatML model (GLM): the ids its GGUF names for the end of the text, the turn and the message
            special = getattr(tokenizer, "special_ids", None) or {}
            self.stop_ids = {special[k] for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                                  "tokenizer.ggml.eom_token_id") if k in special}
            if not self.stop_ids and special.get("eos") is not None:   # a tokenizer folder that names its end token "eos"
                self.stop_ids = {int(special["eos"])}                  # (the Strata project's packs; server_parts/end_tokens.py)
        # these are exactly the engine's default --eos-ids (a ChatML model's <|im_end|> and <|endoftext|>, else the
        # GGUF's eos, eot and eom): what it ends a slot's reply on.  The model-specific stops added below are not.
        if self.stop_ids:
            self.engine.eos_ids = frozenset(self.stop_ids)
        # the Hy4-Flash engine (strata-hy4): its end tokens, its tagged texts that stay text in a message
        self.hy4 = getattr(self.engine, "hy4_engine", False) is True
        if self.hy4:
            self.stop_ids |= hy4_kind.end_ids(tokenizer)
            self.literals = literal_tags(list(getattr(tokenizer, "control_tokens", ())) + hy4_kind.literal_tags(tokenizer))
        # the tokenizer's own tokens under the names a template knows them by (Gemma's starts with bos_token)
        special = getattr(tokenizer, "special_ids", None) or {}
        self.template_tokens = {name: tokenizer.decode([special[key]]) for name, key in (
            ("bos_token", "tokenizer.ggml.bos_token_id"), ("eos_token", "tokenizer.ggml.eos_token_id"))
            if key in special}
        # how the model writes a tool call (serve/frontend.py's OutputParser)
        pre = getattr(tokenizer, "pre", "")
        self.compact_think = bool(getattr(self.template, "compact_think", False))
        self.qwen4 = (pre == "qwen4") or bool(getattr(self.template, "_is_qwen4", False))
        self.call_format = "glm" if pre in ("glm4", "glm5", "flint", "laguna") else "gemma" if pre == "gemma4" else \
            "dsml" if pre in ("joyai-llm", "deepseek-v3") else "lfm2" if pre == "lfm2" else \
            "inkling" if pre == "inkling2" else "function"
        self.text_open_ids = []
        if self.call_format == "inkling":       # its replies are typed blocks, whatever its template says of tools
            self.parser_cls = InklingOutputParser
            self.text_open_ids = tokenizer.encode(INK_TEXT_OPEN, parse_special=True)
            self._force_text = inkling_forced_call
        self.set_family("hy4" if self.hy4 else "inkling" if self.call_format == "inkling"
                        else "qwen4" if self.qwen4 else None)
        openers = TURN_OPENERS_OF_PRE.get(pre) or TURN_OPENERS[self.call_format]
        # templates that read a tool as OpenAI sends it, {"type": "function", "function": {...}}: Gemma's and DeepSeek's
        # look inside it, and Laguna's prints it whole (vLLM and llama.cpp give it the request's tools as they are)
        self.openai_tools = self.call_format in ("gemma", "dsml") or pre == "laguna"
        self.turn_ids = frozenset(t[0] for t in (tokenizer.encode(s, parse_special=True)
                                                 for s in openers) if len(t) == 1)
        self.engine.turn_ids = self.turn_ids            # the GEN line's turn_at (StrataEngine.turn_key)
        self.think_open_ids = []
        if self.call_format == "gemma":
            # after its calls Gemma opens the tools' answer, which is the client's to give: the reply ends there.
            # Its template opens the reasoning for it after a tool's answer; run() looks for that at the prompt's end
            answer = tokenizer.encode("<|tool_response>", parse_special=True)
            self.stop_ids |= set(answer if len(answer) == 1 else [])
            # the end of its turn: a finetune's GGUF can name only <eos> (HauhauCS 1M: eos 1, no eot), and the reply
            # then runs on past <turn|> until max_tokens (llama.cpp ends it by the token's text, like this)
            turn_end = tokenizer.encode("<turn|>", parse_special=True)
            self.stop_ids |= set(turn_end if len(turn_end) == 1 else [])
            self.think_open_ids = tokenizer.encode("<|channel>thought\n", parse_special=True)
        elif self.call_format == "glm":
            # GLM's prompt opens it, and Laguna's when thinking is on; Flint opens it itself
            self.think_open_ids = tokenizer.encode("<think>", parse_special=True)
            # #70: GLM ends its turn with <|user|> and a tool call with <|observation|>, which llama.cpp's converter
            # names eot and eom.  A GGUF can name neither (REAP50-Q3_K_M: eos only), and the reply then runs on.
            # Flint, which writes GLM's tool calls, also opens a developer turn; llama.cpp ends a reply at all three.
            for end in ("<|user|>", "<|observation|>", "<|developer|>"):
                ids = tokenizer.encode(end, parse_special=True)
                self.stop_ids |= set(ids if len(ids) == 1 else [])
        # an image in a prompt (prepare()): the token the template writes for it, which stands for each of its rows;
        # the token the template writes before that one, if it writes one; the tokens to put around the rows, if
        # the template leaves that to the program
        # A template that writes the marker alone (MiniCPM-V 4.7's, like Gemma 4's) has no token before it to tell
        # an image's marker from the same text in a message: the first ones are the images (prepare()).
        # Inkling 2's template writes <|content_image|><|unused_200054|> in a block of its own: the rows take the second's place
        self.image_marks = ("<|image|>", None, ("<|image>", "<image|>")) if self.call_format == "gemma" else \
            ("<|unused_200054|>", "<|content_image|>", None) if self.call_format == "inkling" else \
            (IMAGE_PAD, VISION_START if VISION_START in getattr(self.template, "source", VISION_START) else None, None)
        # #567: a prompt re-encodes only what follows the last special token it shares with a recent prompt (the
        # same ids as a full encode: tools/strata_tokenizer.py PromptEncoder).  Tokenizers without resume points
        # encode in full.
        self.prompts = None
        if hasattr(tokenizer, "encode_marked") and hasattr(tokenizer, "max_special_len"):
            from strata_tokenizer import PromptEncoder
            # one kept prompt per conversation the engine's cache can hold (--conversation-cache-slots); the
            # encoder's own default without that setting
            slots = conversation_slots(self.engine)
            self.prompts = PromptEncoder(tokenizer, keep=slots) if slots is not None and slots > 0 \
                else PromptEncoder(tokenizer)

    def set_family(self, family: str | None) -> None:
        """The model family (None: the Qwen form this server was written for)."""
        self.family = family
        import serve.frontend as _frontend
        _frontend.use_family(family)

    _force_text = None

    def force_text(self, force):
        """forced_call's opening of the call the reply must make, in this model's spelling."""
        return self._force_text(force) if self._force_text is not None else force

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    def warm_path(self) -> Path:
        """"warm_start"'s file: next to the run config, one per model."""
        config = Path(self.config_path)
        return config.with_name(config.stem + ".warm-start")

    def _system_turn_end(self, ids) -> int | None:
        """Index in `ids` where leading system/tools turns end (before `Thinking effort level:` on Inkling 2 and
        before the first non-system turn)."""
        opens = [i for i, t in enumerate(ids) if t in self.turn_ids]
        if not opens:
            return None
        if self.call_format != "inkling":
            return opens[1] if len(opens) > 1 else None
        sys_id = self.tok.encode("<|message_system|>", parse_special=True)
        sys_tok = sys_id[0] if len(sys_id) == 1 else None
        for idx, p in enumerate(opens):
            if sys_tok is not None and ids[p] != sys_tok:
                return p
            nxt = opens[idx + 1] if idx + 1 < len(opens) else len(ids)
            head = self.tok.decode(ids[p:min(nxt, p + 64)])
            if "Thinking effort level:" in head:
                return p
        return None

    def keep_start(self, ids, seed: bool = False) -> None:
        """"warm_start": keep the prompt's static system/tools prefix for start_warm(), when it is long and not the one
        kept already.  A first turn that leaves the kept one after a long common start (a date or a folder written near
        its end) keeps that common start: it is what the next chat begins with as well, and the session file made of it
        (pin_start()) ends where a chat can go on from.  `seed`: the first turn is the config's own ("warm_start":
        "FILE"); it replaces a kept start that is not a part of it."""
        end = self._system_turn_end(ids)
        if end is None:
            return
        first, kept = ids[:end], self.warm_ids or []
        same = len(os.path.commonprefix([kept, first]))
        if seed and WARM_MIN_TOKENS <= same == len(kept):
            return
        if not seed and WARM_MIN_TOKENS <= same < end:
            first = first[:same]
        if len(first) < WARM_MIN_TOKENS or first == kept:
            return
        self.warm_ids = first
        path = self.warm_path()
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(self.warm_ids), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as e:
            print(f"[strata] warm start: {path} could not be written ({e})", flush=True)

    def pin_path(self) -> Path:
        """The kept start as the engine saved it (a session file), next to warm_path().  The name says which start it
        is: another start gets another file."""
        path = self.warm_path()
        return path.with_name(f"{path.name}-{hashlib.sha256(json.dumps(self.warm_ids).encode()).hexdigest()[:16]}.bin")

    def pin_start(self, make: bool = False) -> bool:
        """"warm_start" with an engine that pins (strata-poly's INFO pinned_tokens, one conversation at a time): the
        kept start is pinned from its session file, and a chat that begins with it goes on from there whatever the
        engine read in between.  `make`: the engine has just read the kept start (start_warm(): there was no file, or
        the engine refused it - another engine version's, another model file's), and the file is written from that
        first.  The caller holds self.fifo.  False: nothing is pinned, and requests read the start as before."""
        info = getattr(self.engine, "info", None) or {}
        if not self.warm_ids or "pinned_tokens" not in info or getattr(self.engine, "batch", False):
            return False
        path = self.pin_path()
        try:
            if make:
                self.engine.session_file("save", str(path))
                for old in path.parent.glob(f"{self.warm_path().name}-*.bin"):
                    if old != path:                     # an earlier start's
                        with contextlib.suppress(OSError):
                            old.unlink()
            elif not path.is_file():
                return False
            r = self.engine.session_file("pin", str(path))
        except (SessionRefused, EngineDied, ValueError, OSError) as e:
            print(f"[strata] warm start: the kept prompt start is not pinned from {path.name} ({e})", flush=True)
            return False
        print(f"[strata] warm start: the {r['tokens']}-token prompt start is pinned from {path.name} "
              f"({r['bytes'] >> 20} MiB, {r['ms'] / 1000:.1f} s)", flush=True)
        return True

    def default_pin_dir(self) -> Path | None:
        if self.pin_dir:
            return Path(self.pin_dir)
        if self.cache_dir:
            return Path(self.cache_dir) / "pins"
        if self.config_path:
            cfg = Path(self.config_path)
            return cfg.with_name(cfg.stem + ".pins")
        return None

    def load_saved_pins(self) -> None:
        """Reload persisted `<name>.bin` named pins when engine starts without `--pin-dir` CLI or after mock setup."""
        info = getattr(self.engine, "info", None) or {}
        if "pinned_tokens" not in info:
            return
        if int(info.get("pinned_slots") or 0) > 0:
            return
        d = self.default_pin_dir()
        if d is None or not d.is_dir():
            return
        loader = getattr(self.engine, "pin_load", None)
        if loader is None and hasattr(self.engine, "session_file"):
            loader = lambda name, p: self.engine.session_file("pin_load", f"{name} {p}")
        if loader is None:
            return
        for path in sorted(d.glob("*.bin")):
            name = path.stem
            if name in (".", "..") or not PIN_NAME_RE.fullmatch(name):
                continue
            try:
                with self.fifo:
                    r = loader(name, str(path))
                print(f"[strata] pinned prefix '{name}' reloaded: {r['tokens']} tokens ({r['bytes'] >> 20} MiB)",
                      flush=True)
            except (SessionRefused, EngineDied, ValueError, OSError) as e:
                print(f"[strata] skipped saved pin {path.name}: {e}", flush=True)

    def start_warm(self) -> None:
        """"warm_start": read the prompt start keep_start() kept when the server ran last, so that the first request
        that starts with it again reads only what follows.  A request stops the read (run() sets warm_stop); the part
        read stays cached.  An engine that pins takes the start from its session file instead (pin_start()), and
        reads it only to write that file.  "warm_start": "FILE" names a chat request (messages and tools, as
        /v1/chat/completions takes them) whose first turn is the start, for an installation that knows its agent's
        system prompt before the first request."""
        self.load_saved_pins()
        if not self.warm_start or not self.loaded():
            return
        path = self.warm_path()
        try:
            ids = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            ids = None
        except (OSError, ValueError) as e:
            print(f"[strata] warm start: {path} cannot be read ({e})", flush=True)
            ids = None
        if ids is not None and not (
                isinstance(ids, list) and WARM_MIN_TOKENS <= len(ids) < self.engine.max_context and
                all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids)):
            print(f"[strata] warm start: {path} is not a kept prompt start; ignored", flush=True)
            ids = None
        self.warm_ids = ids
        if isinstance(self.warm_start, str):
            seed = Path(self.config_path).parent / self.warm_start
            try:
                messages, tools, kwargs = openai_to_messages(json.loads(seed.read_text(encoding="utf-8-sig")))
                self.keep_start(self.encode_prompt(messages, tools, kwargs, store=False), seed=True)
            except FileNotFoundError:                   # the agent writes it later: a start without it, as before
                print(f"[strata] warm start: {seed} is not there yet", flush=True)
            except Exception as e:                      # whatever is wrong with the file, the server starts
                print(f"[strata] warm start: {seed} is not a chat request this server can read ({e}); ignored",
                      flush=True)
        ids = self.warm_ids
        if ids is None or len(ids) >= self.engine.max_context:
            return
        stop = self.warm_stop = threading.Event()

        def warm():
            t0, read = time.perf_counter(), 0
            try:
                with self.fifo:
                    if self.pin_start():                # no read: also after a request that came first
                        return
                    if not stop.is_set():
                        print(f"[strata] warm start: reading the {len(ids)}-token prompt start kept last time",
                              flush=True)
                        # read to the end: the one token comes after the prompt
                        read = sum(t is not None for t in self.engine.generate(ids, 1, {}, stop))
                    took = time.perf_counter() - t0
                    print(f"[strata] warm start: read {len(ids)} tokens in {took:.1f} s" if read else
                          f"[strata] warm start: stopped for a request after {took:.1f} s", flush=True)
                    if read:
                        self.pin_start(make=True)
            except Exception as e:                      # the next request starts a dead engine again (run())
                print(f"[strata] warm start failed: {e}", flush=True)

        threading.Thread(target=warm, name="warm-start", daemon=True).start()

    def models(self) -> list[dict]:
        """GET /api/models: the installation's models (serve/models.py), the one this server answers with marked
        "current" and its status "loaded" or "unloaded"."""
        out = registry.discover(self.models_root)
        mine = Path(self.config_path).resolve() if self.config_path else None
        for e in out:
            e["current"] = mine is not None and Path(e["config"]).resolve() == mine
            if e["current"]:
                e["status"] = "loaded" if self.loaded() else "unloaded"
            elif self.gate.switching == config_key(e["config"]):
                e["status"] = "loading"                   # #38: a switch to it runs now
        return out

    switch_wait_s = 120.0                                # how long a switch waits for a request that is running

    def switch_model(self, name: str) -> dict:
        """POST /api/models/load (and #38's POST /v1/load): answer with the model `name` from now on, once the requests
        that run have finished (up to switch_wait_s; see _switch_to).  KeyError: no such model; ValueError: it cannot
        be used; ModelBusy: requests still ran after switch_wait_s."""
        models = self.models()
        target = registry.find(models, name)
        if target is None:
            raise KeyError(name)
        if target["current"]:
            self.load()
            return {**target, "status": "loaded"}
        if target["status"] == "unavailable":
            raise ValueError(f"{target['id']} cannot be loaded: {target['problem']}")
        try:
            with self.gate.use(config_key(target["config"]), lambda: self._switch_to(target),
                               timeout=self.switch_wait_s):
                pass
        except TimeoutError:
            raise ModelBusy("a request is still running; switch when it has finished") from None
        return next((e for e in self.models() if e["current"]), {**target, "status": "loaded", "current": True})

    def model_config(self, target: dict) -> tuple[dict, dict, object, ChatTemplate]:
        """A registry model's run config as main() reads it (with the command line's --gpu / --replicas / --parallel and
        its saved tuning), its settings (model_settings()), tokenizer and chat template.  ValueError: it cannot be used."""
        try:
            cfg = apply_saved_tuning(run_config(target["config"], self.cfg_overrides))
        except SystemExit as e:                           # read_config()'s word for a JSON mistake, with its place
            raise ValueError(f"{target['id']} cannot be loaded: {str(e).removeprefix('[strata] ')}") from None
        try:
            settings = model_settings(cfg, self.overrides)
        except ValueError as e:
            raise ValueError(f"{target['id']} cannot be loaded: its config: {e}") from None
        tpath = Path(cfg.get("tokenizer") or "")
        tok = load_tokenizer(tpath)
        if tok is None:
            raise ValueError(f"{target['id']} cannot be loaded: its tokenizer is missing ({tpath})")
        tpl = tpath / "chat_template.jinja"
        return cfg, settings, tok, ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja")

    def _switch_to(self, target: dict) -> None:
        """The switch, run by the gate (serve/model_gate.py) while no request runs.  One model is in memory at a time:
        the one that is loaded is stopped first (its process ends, which gives back its VRAM, its pinned memory and its
        file mappings), then the new one is started.  A model that does not start leaves the earlier one loaded
        again (SwitchFailed says so).  #37: the new model runs with its own run config's settings (model_settings());
        a config with a bad value is refused (ValueError) before anything is stopped."""
        cfg, settings, tok, template = self.model_config(target)
        if not self.fifo.acquire(timeout=self.switch_wait_s):
            raise ModelBusy("a request is still running; switch when it has finished")
        try:
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued") or self.live_reqs:
                    raise ModelBusy("a request is still running; switch when it has finished")
            old_engine, old_vision, old_name = self.engine, self.vision, self.model
            debug = self.memory_debug or settings["memory_debug"]
            before = self.free_vram_mib() if debug else None
            print(f"[strata] switching the model: {old_name} -> {target['id']}", flush=True)
            for old in (old_engine, old_vision):          # first: the two models do not fit in memory together
                if old is not None and hasattr(old, "unload"):
                    old.unload()
            freed = self.free_vram_mib() if debug else None
            try:
                cfg = apply_vision_defaults(with_component_engine(cfg))   # as _main() does before the first start
                engine, vision, sampling_defaults, effort_end, groups = start_model(cfg, tok)
            except (Exception, SystemExit) as e:
                print(f"[strata] {target['id']} did not start ({e}); starting {old_name} again ...", flush=True)
                try:
                    for old in (old_vision, old_engine):
                        if old is not None and hasattr(old, "restart"):
                            old.restart()
                except Exception as again:
                    raise SwitchFailed(f"{target['id']} did not start ({e}), and {old_name} did not start again "
                                       f"({again}): no model is loaded") from None
                raise SwitchFailed(f"{target['id']} did not start ({e}); {old_name} is loaded again") from None
            for old in (old_engine, old_vision):          # the processes have ended; this closes their logs
                if old is not None and hasattr(old, "close"):
                    try:
                        old.close()
                    except (OSError, RuntimeError):
                        pass
            self.engine, self.tok, self.template, self.vision = engine, tok, template, vision
            self.model = cfg.get("model_name", target["id"])
            self.sampling_defaults = dict(sampling_defaults or {})
            self.effort_end = bool(effort_end)
            self._read_tokenizer(tok)
            self.apply_settings(settings)                 # #37: the new model's own settings, not the earlier one's
            self.read_shared(target["config"])
            self.config_path = target["config"]
            # every card of every replica group, as main() counts them (issue #51, #112)
            self.gpu_indices = [c for g in groups for c in g] if groups else gpu_list(cfg)
            self.gpu_index = (self.gpu_indices or [0])[0]
            self.backend = cfg.get("backend")
            # what belonged to the earlier model: its encoder's VRAM, its kept prompt start, and the conversation an
            # image job saved to restore into it at its next load
            self.vision_held, self.last_image_at, self.warm_ids = False, 0.0, None
            if self.restore_after_load:
                with contextlib.suppress(OSError):
                    os.unlink(self.restore_after_load)
                self.restore_after_load = None
            self.conv_log.reset()
            with self.status_lock:
                self.rate.clear()
                self.last_timings = None
            self.last_request_at = time.time()
            if debug:
                print(f"[strata] memory: {before} MiB of VRAM free with {old_name}, {freed} MiB after it stopped, "
                      f"{self.free_vram_mib()} MiB with {self.model}", flush=True)
            print(f"[strata] the model is now {self.model} (context {engine.max_context} tokens)", flush=True)
        finally:
            self.fifo.release()
        self.counter = None                               # counter_for()'s other model may be this one now
        self.start_warm()                                 # the new model's own warm start and idle unload (both take
        self.start_idle_unload()                          # the fifo themselves)

    def requested_model(self, name) -> dict | None:
        """#38 (opt-in, "switch_on_request": true): the installed model a request's `model` names (serve/models.py's
        resolve(): a name, an alias or a config file's name, exactly; the loaded model also by the name it answers
        with), else None.  ValueError for a model that cannot run.  A strict mode (404 model_not_found for a name no
        installed model has) could be a later value of the key; today any other name is answered by the loaded
        model, as before."""
        if not self.switch_on_request or not isinstance(name, str):
            return None
        models = self.models()
        if name in self.model_names():
            return next((e for e in models if e["current"]), None)
        target = registry.resolve(models, name)
        if target is not None and target["status"] == "unavailable" and not target["current"]:
            raise ValueError(f"{target['id']} cannot be loaded: {target['problem']}")
        return target

    @contextlib.contextmanager
    def use_model(self, name, cancel: threading.Event | None = None):
        """#38: hold the model a request runs on for the whole request (the handler's `with`): from before its prompt
        is read with the model's tokenizer to the end of its answer, so no switch comes in between.  With
        switch_on_request, a request naming another installed model (requested_model()) first waits until no request
        runs and loads it.  ClientGone when the client leaves while waiting; the switch's own errors (SwitchFailed,
        GpuBusy, ValueError for a bad config, ...)."""
        target = self.requested_model(name)
        # a named model, the loaded one too: a switch away from it that comes first is followed by one back; any other
        # name, or none: the model loaded at the request's turn
        key = config_key(target["config"]) if target is not None else ModelGate.ANY
        try:
            with self.gate.use(key, lambda: self._switch_to(target), cancel):
                yield
        except Cancelled:
            raise ClientGone() from None

    def counter_for(self, name) -> "Service":
        """#38: the Service that counts a request's tokens (/v1/messages/count_tokens): this one, or - with
        switch_on_request, for a request naming another installed model - one with that model's tokenizer, chat
        template and settings, whose engine is not started.  The last one is kept (a tokenizer holds 70-240 MB) until
        the next switch."""
        target = self.requested_model(name)
        if target is None or target["current"]:
            return self
        key = (target["config"], Path(target["config"]).stat().st_mtime_ns)
        counter = self.counter
        if counter is not None and counter[0] == key:
            return counter[1]
        cfg, settings, tok, template = self.model_config(target)
        other = Service(types.SimpleNamespace(max_context=0), tok, template,
                        model_name=cfg.get("model_name", target["id"]))
        other.apply_settings(settings)
        other.read_shared(target["config"])
        try:
            other.effort_end = bool(effort_end_args(cfg, engine_exe(cfg), tok))
        except ValueError as e:
            raise ValueError(f"{target['id']} cannot be loaded: its config: {e}") from None
        self.counter = (key, other)
        return other

    def v1_models(self) -> list[dict]:
        """GET /v1/models: the loaded model under its name and each alias (#297), listed while unloaded when it loads on
        use (like llama-server's router), and the image model.  #38: with switch_on_request every installed model that
        can run, the loaded one first."""
        loaded = self.loaded()
        ctx = self.reported_ctx()
        # the context size under the names other APIs use too (vLLM's max_model_len, OpenRouter's context_length), so
        # a client that sizes its window from /v1/models reads it
        model = {"id": self.model, "object": "model", "owned_by": "polystrata", "status": {"value": "loaded"},
                 "max_model_len": ctx, "context_length": ctx, "max_context_length": ctx, "meta": {"n_ctx": ctx},
                 "architecture": {"input_modalities": ["text", "image"] if self.vision is not None or self.has_vision() else ["text"],
                                  "output_modalities": ["text"]}}
        if not loaded and (self.switch_on_request or self.idle_unload_s or getattr(self.engine, "unloaded", False)):
            model["status"] = {"value": "unloaded"}       # like llama-server's router: listed, loads on use
            loaded = True
        if self.aliases:                                  # #297: the aliases, and each one listed under its own id
            model["aliases"] = list(self.aliases)
        data = [model, *({**model, "id": x, "alias_of": self.model} for x in self.aliases)] if loaded else []
        if self.switch_on_request:
            for e in self.models():
                if e["current"] or e["status"] == "unavailable":
                    continue
                other = {"id": e["id"], "object": "model", "source": "preset",   # llama-server's router: loads on use
                         "status": {"value": "loading" if e["status"] == "loading" else "unloaded"},
                         **({"max_model_len": e["context"], "context_length": e["context"],
                             "max_context_length": e["context"], "meta": {"n_ctx": e["context"]}} if e["context"] else {}),
                         "architecture": {"input_modalities": ["text", "image"] if e["multimodal"] else ["text"],
                                          "output_modalities": ["text"]}}
                names = [a for a in e["aliases"] if a != e["id"]]
                if names:
                    other["aliases"] = names
                data += [other, *({**other, "id": x, "alias_of": e["id"]} for x in names)]
        if self.images is not None:                       # the image model: POST /v1/images/generations
            data.append({"id": self.images.model, "object": "model", "status": {"value": "loaded"},
                         "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}})
        return data

    @property
    def has_mtp(self) -> bool:
        """True when the underlying engine has MTP (Multi-Token Prediction) drafting enabled."""
        if getattr(self, "_has_mtp", None) is not None:
            return bool(self._has_mtp)
        spawn = getattr(self.engine, "spawn", None)
        if spawn and len(spawn) > 1 and isinstance(spawn[1], (list, tuple)):
            args = spawn[1]
            if "--mtp" in args:
                idx = args.index("--mtp")
                if idx + 1 < len(args):
                    val = str(args[idx + 1]).lower()
                    if val not in ("off", "0", "false"):
                        return True
                else:
                    return True
        info = getattr(self.engine, "info", None)
        if isinstance(info, dict) and info.get("has_mtp"):
            return True
        return False

    @has_mtp.setter
    def has_mtp(self, val: bool | None) -> None:
        self._has_mtp = val

    def admission_limit(self) -> int | None:
        if self.max_queue is None:
            return None
        return max(1, int(getattr(self.engine, "batch", 0) or 0)) + self.max_queue

    def _terminal_event_locked(self, request_id: str, event: str, outcome: str | None = None) -> None:
        """Append one redacted transition while holding status_lock; never include request content."""
        if event not in ("queued", "admitted", "reading", "first_token", "finished", "cancelled",
                         "disconnected", "timeout", "error"):
            return
        if outcome is not None and outcome not in ("stop", "length", "cancel", "disconnect", "timeout", "error"):
            outcome = "error"
        self.terminal_event_seq += 1
        row = {"seq": self.terminal_event_seq, "at": time.time(),
               "request_id": request_id, "event": event}
        if outcome is not None:
            row["outcome"] = outcome
        self.terminal_events.append(row)

    def reserve_inference(self) -> bool | None:
        """Reserve one bounded HTTP inference call before response headers are written."""
        with self.status_lock:
            if self.draining:
                return None
            limit = self.admission_limit()
            if limit is not None and self.admission_reserved >= limit:
                self.admission_rejected += 1
                return False
            self.admission_reserved += 1
            return True

    def release_inference(self) -> None:
        with self.admission_changed:
            self.admission_reserved -= 1
            self.admission_changed.notify_all()

    def note_client_disconnect(self, cancel: threading.Event) -> None:
        """Cancel once; count only work that was still queued or active when the client left."""
        with self.status_lock:
            if not cancel.is_set():
                request_id = getattr(cancel, "_strata_request_id", None)
                active = request_id in self.terminal_requests
                cancel.set()
                if active:
                    self.client_disconnect_cancels += 1

    @contextlib.contextmanager
    def _inference_fifo(self, deadline: float | None, cancel: threading.Event | None = None):
        if deadline is None:
            with self.fifo:
                yield
            return
        while True:
            if cancel is not None and cancel.is_set():
                raise QueueCancelled("the client disconnected while waiting for the engine")
            left = deadline - time.monotonic()
            if left <= 0:
                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
            if self.fifo.acquire(timeout=min(0.1, left)):
                break
        try:
            if cancel is not None and cancel.is_set():
                raise QueueCancelled("the client disconnected while waiting for the engine")
            if time.monotonic() >= deadline:
                raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
            yield
        finally:
            self.fifo.release()

    def begin_drain(self) -> int:
        """Stop new inference admission and return the number of owned calls to drain."""
        with self.admission_changed:
            self.draining = True
            self.admission_changed.notify_all()
            return self.admission_reserved

    def wait_for_drain(self, timeout: float) -> int:
        """Wait for reserved inference calls; return the number still in flight."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self.admission_changed:
            while self.admission_reserved:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.admission_changed.wait(left)
            return self.admission_reserved

    def cancel_owned_requests(self) -> int:
        """Cancel only requests admitted by this Service, never unrelated GPU work."""
        with self.status_lock:
            active = list(self.active_cancels)
        for cancel in active:
            cancel.set()
        return len(active)

    def slot_action(self, slot: str, action: str, filename) -> tuple[int, dict]:
        """llama-server's POST /slots/{id}?action=save|restore {"filename": ...}: the conversation the engine holds,
        to or from a file in slot_save_path.  -> (HTTP status, body)."""
        def error(code, message):
            return code, {"error": {"code": code, "message": message,
                                    "type": "invalid_request_error" if code < 500 else "server_error"}}
        if not self.slot_save_path or not hasattr(self.engine, "session_file"):
            return error(501, "slot save/restore is disabled (start the server with --slot-save-path DIR)")
        if getattr(self.engine, "batch", 0):
            # #465 parallel requests do not hold the FIFO and share the engine's control lines: a session file
            # could interleave with a request being admitted, so the two are not combined (the engine refuses too)
            return error(501, "slot save/restore is not available with parallel requests (\"parallel\" / --batch)")
        if slot != "0":
            return error(400, "this server has one slot: 0")
        if action not in ("save", "restore"):
            return error(400, "action must be save or restore")
        why = slot_filename_problem(filename)
        if why:
            return error(400, f"filename {why}")
        path = os.path.join(self.slot_save_path, filename)
        if action == "restore":
            try:
                os.lstat(path)                              # the engine opens it without following a link
            except OSError:
                return error(404, f"no saved session named {filename}")
        self.last_request_at = time.time()                  # the idle unload counts this as activity
        with self.status_lock:
            self.status["queued"] += 1
        waiting = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                waiting = False
                if not self.loaded():
                    return error(503, "the model is not loaded")
                # under the FIFO: a model switch replaces the engine there (issue 114: strata-poly got the command and
                # its reply made the server end it)
                if not getattr(self.engine, "disk_sessions", True):
                    return error(501, "slot save/restore is not available with this model's engine "
                                      f"({Path(str(self.engine.spawn[0])).stem}); strata-poly has it after "
                                      "0.1.45-poly.9")
                with self.status_lock:
                    self.status.update(busy=True, phase="saving the session" if action == "save"
                                       else "restoring a session", started=time.time(), first_token=None,
                                       prompt_tokens=None, generated=None, max_tokens=None)
                try:
                    if action == 'save' and getattr(self.engine, 'session_save_reclaim', False):
                        from serve.session_save_retry import session_file
                        r = session_file(self, action, path, SessionRefused)
                    else:
                        r = self.engine.session_file(action, path)
                except SessionRefused as e:
                    body = error(e.status, str(e))
                    body[1]["error"]["kind"] = e.kind
                    if e.published:
                        body[1]["error"]["published"] = True
                    return body
                except ValueError as e:                     # the request itself (an invalid command)
                    return error(400, str(e))
                finally:
                    with self.status_lock:
                        self.status["busy"] = False
                    self.last_request_at = time.time()
        finally:
            if waiting:                                     # never reached the FIFO (an exception while waiting)
                with self.status_lock:
                    self.status["queued"] -= 1
        if action == "save":
            return 200, {"id_slot": 0, "filename": filename, "n_saved": r["tokens"], "n_written": r["bytes"],
                         "timings": {"save_ms": r["ms"]}}
        return 200, {"id_slot": 0, "filename": filename, "n_restored": r["tokens"], "n_read": r["bytes"],
                     "timings": {"restore_ms": r["ms"]}}

    def apply_settings(self, settings: dict) -> None:
        """#37: a model's own settings (model_settings()), at the start and at every switch to it."""
        for key, value in settings.items():
            if key == "aliases":
                self.set_aliases(value)
            else:
                setattr(self, key, value)

    def read_shared(self, config_path) -> None:
        """The settings shared with other apps (POST /settings), kept next to the model's run config as
        strata-<model>.shared-settings.json: from the last time this model ran."""
        self.shared_path = str(Path(config_path).with_suffix("")) + ".shared-settings.json"
        try:
            self.shared = clean_shared_defaults(
                json.loads(Path(self.shared_path).read_text(encoding="utf-8")),
                hy4=self.hy4, inkling=self.call_format == "inkling", qwen4=self.qwen4)
            if self.shared:
                print("[strata] other apps use the settings: " +
                      ", ".join(f"{k}={v}" for k, v in self.shared.items()), flush=True)
        except (OSError, ValueError):
            self.shared = {}

    def set_aliases(self, aliases) -> None:
        """#297: the config's `aliases` - a list of names (or one comma-separated string), like llama-server's --alias.
        ValueError for anything else."""
        names = []
        for x in alias_list(aliases):
            if x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        return [self.model, *self.aliases]

    def model_for(self, req) -> str:
        """The name to answer with: the request's own when it is the model's name or an alias (#297), else the model's.
        Other names are still served, as before."""
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model

    _STRATA_MODEL_PREFIXES = (
        "inkling-2-mini", "hy4-flash", "qwen3.8-flash-next", "qwen3.6-", "qwen3.5-",
    )

    def check_model(self, req) -> dict | None:
        """#6621: reject mismatched PolyStrata catalog model IDs (e.g. requesting `inkling-2-mini-sq-10` while Qwen is
        loaded) and, when strict_model is enabled (--strict-model / strict_model: true / STRATA_STRICT_MODEL=1), any
        unrecognized model ID.  Generic client placeholders ('gpt-4', 'x', etc.) stay accepted by default (#297)."""
        asked = req.get("model") if isinstance(req, dict) else None
        if not isinstance(asked, str) or not asked.strip():
            return None
        asked_s = asked.strip()
        names = self.model_names()
        if asked_s in names:
            return None
        asked_l = asked_s.lower()
        if asked_l in {n.strip().lower() for n in names if n}:
            return None
        if any(n.strip().lower().startswith(asked_l + "-") for n in names if n):   # a family name ("hy4-flash") of the loaded size
            return None
        is_strata_id = any(asked_l.startswith(p) for p in self._STRATA_MODEL_PREFIXES)
        if not self.strict_model and not is_strata_id:
            return None
        try:                                            # #38: with switch_on_request, another installed model is loaded for it
            if self.requested_model(asked_s) is not None:
                return None
        except ValueError:                              # it cannot run: use_model() says why
            return None
        aliases_note = f" (aliases: {', '.join(self.aliases)})" if self.aliases else ""
        return {
            "message": f"The model '{asked_s}' is not loaded; currently serving '{self.model}'{aliases_note}",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_found",
        }

    def reported_ctx(self) -> int:
        """The context the endpoints report (/v1/status, /v1/models, /props, /health, /slots, /metrics): the engine's,
        or the last one it reported while it restarts (max_context is 0 until READY, and a client that sizes its
        prompt from it would send nothing, #351).  Reporting only: requests are checked in prepare()."""
        return int(getattr(self.engine, "max_context", 0) or getattr(self.engine, "known_ctx", 0) or 0)

    def has_vision(self) -> bool:
        """Whether this server can read images: either a separate vision encoder (Flash-Next)
        or an in-process Hy4-Flash engine that reported `images=1`."""
        if self.vision is not None:
            return True
        return bool(self.hy4 and (getattr(self.engine, "info", None) or {}).get("images") == 1)

    def reasoning_budget(self, req) -> int | None:
        """#123: the most tokens this request may think, or None: the request's `reasoning_budget_tokens` (or, as
        llama.cpp reads it, `thinking_budget_tokens`; or vLLM's `thinking_token_budget`, or Qwen's `thinking_budget`: the
        three names pi's thinkingTokenBudgetField can send), else the config's.  The request's own `reasoning_budget_tokens`
        wins; of the other names the first in that order does.  0 (or less) means no budget, so a request can
        turn a configured one off.  ValueError (a 400) for anything that is not a whole number."""
        req = req if isinstance(req, dict) else {}
        value = req.get("reasoning_budget_tokens")
        for alias in ("thinking_token_budget", "thinking_budget", "thinking_budget_tokens"):
            if value is None:                            # a null does not hide the other names
                value = req.get(alias)
        return budget_tokens(self.reasoning_budget_tokens if value is None else value)

    def _release_orphan_encoder(self) -> bool:
        """The engine is not running but its picture encoder still is (the engine died under a request; the encoder is a process of its own): stop it,
        and its VRAM goes back, so the free-VRAM check does not count this server's own encoder as "another program" and refuse every load after
        it, and the load that follows starts it again together with the engine (#4352). True when an encoder was stopped."""
        vision = self.vision
        if vision is None or not hasattr(vision, "alive") or not hasattr(vision, "unload") or self.loaded():
            return False
        try:
            if not vision.alive():
                return False
            print("[strata] the engine is not running but its picture encoder is: stopping the encoder to give its memory back", flush=True)
            vision.unload()
            self.vision_held = False
            return True
        except Exception as e:                              # noqa: BLE001 - freeing memory never turns a request into a crash
            print(f"[strata] the picture encoder could not be stopped: {e}", flush=True)
            return False

    def _vision_down(self) -> bool:
        """The encoder should run and does not (the engine's load starts it again).  An elastic encoder is down
        between pictures by design: it starts in the image turn (_vision_up), not with the engine."""
        return (self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()
                and not getattr(self.vision, "elastic", False))

    def _is_poly_engine(self) -> bool:
        if poly_engine({"exe": getattr(self.engine, "exe", "")}):
            return True
        info = getattr(self.engine, "info", None) or {}
        return "co_read" in info or "sessions" in info

    def _poly_startup_reserve(self) -> int:
        info = getattr(self.engine, "info", None) or {}
        if info.get("reserve_mib") is not None:
            return max(0, int(info["reserve_mib"]))
        args = list(getattr(self.engine, "args", None) or ())
        for i, tok in enumerate(args):
            if tok == "--vram-reserve-mib" and i + 1 < len(args):
                try:
                    return max(0, int(args[i + 1]))
                except ValueError:
                    break
            if isinstance(tok, str) and tok.startswith("--vram-reserve-mib="):
                try:
                    return max(0, int(tok.split("=", 1)[1]))
                except ValueError:
                    break
        return 0

    def _engine_reserve(self) -> int | None:
        """The VRAM the engine keeps free for other programs outside an elastic encoder's turn: the last POST /v1/vram
        reserve, None for strata-poly (restores its startup reserve), or 0 for strata (grows back to full)."""
        if self.vram_reserve_asked:
            return self.vram_reserve
        return None if self._is_poly_engine() else 0

    def _engine_has_vram_command(self) -> bool:
        """Does the running engine know the VRAM command?  The PolyStrata engine says so in its INFO line (vram_elastic=0 or 1, every engine
        since 0.1.39; 0 refuses the command with its reason).  The Qwen3.6 engine path (src/qwen35/q36_engine.cu) reports no such key and
        has no such command: it answered "VRAM n" with its usage text ("expected: GEN <max_new> ..."), 0.2.15 release test."""
        return "vram_elastic" in (getattr(self.engine, "info", None) or {})

    def _vision_up(self, cancel=None):
        """The image turn's start for an elastic encoder that is not running (the caller holds self.fifo): the expert
        cache first keeps the encoder's elastic_mib of VRAM free on top of the reserve, then the encoder starts (load and
        warm-up, a few seconds).  If the cache cannot shrink (an engine without --vram-elastic, the resident low-RAM mode)
        the encoder starts anyway, as a non-elastic one would.  A CPU reader (no "gpu" in the vision section) uses no VRAM:
        it just starts, and the cache is not asked."""
        v = self.vision
        if not getattr(v, "elastic", False) or v.alive():
            return
        if getattr(v, "cpu_only", False):               # a CPU reader needs no VRAM, so the cache is not asked
            t0 = time.time()
            try:
                v.restart()
            except Exception as e:
                raise EngineDied(f"the image encoder failed to start: {e}") from e
            print(f"[strata] images: the image encoder started in {time.time() - t0:.1f} s, on the CPU", flush=True)
            return
        if self.loaded() and not self._engine_has_vram_command():
            self.vision_no_shrink = self.vision_no_shrink_said = True      # the Qwen3.6 engine: no VRAM command (it would answer with its usage text)
        if not getattr(v, "on_cpu", False) and hasattr(self.engine, "vram") and self.loaded() and not self.vision_no_shrink:
            if getattr(self.engine, "batch", 0):
                deadline = time.time() + 30.0
                while self.live_reqs and time.time() < deadline:
                    if cancel is not None and cancel.is_set():
                        raise ClientGone()
                    time.sleep(0.05)
            try:
                base_res = self._engine_reserve()
                if base_res is None:
                    base_res = self._poly_startup_reserve()
                out = self.engine.vram(base_res + v.elastic_mib)
                self.vision_held = True
                print(f"[strata] images: the expert cache keeps {v.elastic_mib} MiB free for the image encoder "
                      f"({out.get('expert_cache_mib')} of {out.get('expert_cache_full_mib')} MiB left)", flush=True)
            except ValueError as e:
                self.vision_no_shrink = "--vram-elastic" in str(e)     # an engine that never shrinks: not asked again
                note = "" if self.vision_no_shrink and self.vision_no_shrink_said else f" ({e})"
                self.vision_no_shrink_said = True
                self._vision_room_check(v, note)
        elif self.vision_no_shrink:
            self._vision_room_check(v, "")
        if self.vision_held:
            time.sleep(0.2)          # the driver's free-VRAM counter shows the cache's release a moment later
        free0, t0 = self.free_vram_mib(), time.time()
        try:
            v.restart()
        except Exception as e:      # a 503 as for a non-elastic encoder at a load, not a dropped connection
            raise EngineDied(f"the image encoder failed to start: {e}") from e
        free1 = self.free_vram_mib()
        took = f", {free0 - free1} MiB of VRAM" if free0 is not None and free1 is not None else ""
        on_cpu = getattr(v, "on_cpu", False)
        print(f"[strata] images: the image encoder started in {time.time() - t0:.1f} s{', on the CPU' if on_cpu else took}", flush=True)
        if on_cpu and self.vision_held and hasattr(self.engine, "vram") and self.loaded():
            # the CPU reader needs no VRAM: the cache takes back what it made room for
            try:
                self.engine.vram(self._engine_reserve())
            except ValueError as e:
                print(f"[strata] images: the expert cache did not grow back ({e})", flush=True)
            self.vision_held = False

    def _vision_room_check(self, v, note: str):
        """The expert cache cannot make room: the GPU reader goes into the VRAM that is free, if that is READER_NEEDS_MIB, else the
        CPU reader reads (a picture is read right either way)."""
        free = self.free_vram_mib()
        need = min(v.elastic_mib, READER_NEEDS_MIB)
        if free is not None and free < need and getattr(v, "use_cpu", lambda: False)():
            print(f"[strata] images: only {free} MiB of VRAM is free and the GPU reader needs about {need}{note}: this picture is "
                  "read on the CPU", flush=True)
        elif note:
            print(f"[strata] images: the expert cache did not make room for the image encoder{note}; starting it anyway", flush=True)

    def _vision_idle_down(self, force: bool = False) -> str:
        """An elastic encoder idle for elastic_idle_s (or force) stops, and the expert cache takes its VRAM back:
        "down", "busy" (a request holds the turn, or a picture came more recently) or "nothing" (not elastic or not
        holding anything)."""
        v = self.vision
        if not getattr(v, "elastic", False) or not (self.vision_held or v.alive()):
            return "nothing"
        if not force and time.time() - self.last_image_at < v.elastic_idle_s:
            return "busy"
        if getattr(self.engine, "batch", 0) and self.live_reqs:
            return "busy"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            v.unload()
            back = ""
            if self.vision_held and hasattr(self.engine, "vram") and self.loaded():
                out = self.engine.vram(self._engine_reserve())
                back = (f"; the expert cache took its VRAM back ({out.get('expert_cache_mib')} of "
                        f"{out.get('expert_cache_full_mib')} MiB)")
            # also when the cache never made room (a layer split, an engine without --vram-elastic): the stop happened
            print(f"[strata] images: the image encoder stopped after {v.elastic_idle_s:g} s without a picture{back}",
                  flush=True)
            self.vision_held = False
            return "down"
        finally:
            self.fifo.release()

    def start_vision_idle(self):
        v = self.vision
        if not getattr(v, "elastic", False):
            return
        print(f"[strata] images: the image encoder starts with the first picture and stops after {v.elastic_idle_s:g} s "
              "without one" + ("; it runs on the CPU, and its RAM is free in between ('\"elastic\": false' in the vision "
                               "section keeps it running)" if getattr(v, "on_cpu", False) else ""), flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, v.elastic_idle_s / 4)))
                try:
                    self._vision_idle_down()
                except Exception as e:                 # tried again at the next turn; the thread keeps running
                    print(f"[strata] images: stopping the idle image encoder: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def free_vram_mib(self) -> int | None:
        """Free VRAM on the engine's (first) GPU, from the backend's reader - NVML, the amdgpu sysfs files (#301) or
        IOKit on macOS (Metal backend); on an integrated Intel GPU what the system can still give it (#6448) - through
        telemetry.free_vram_mib; None when it can't be read (then nothing is refused)."""
        try:
            from serve.telemetry import free_vram_mib
            return free_vram_mib(int(getattr(self, "gpu_index", 0) or 0), amd=getattr(self, "backend", None) == "hip")
        except Exception:
            return None

    FATAL_GPU_MAX = 3            # fatal GPU errors of one engine within FATAL_GPU_WINDOW_S: after that it is not started again
    FATAL_GPU_WINDOW_S = 600.0

    def _note_fatal_gpu_exit(self, code) -> None:
        """#4350: the engine ends itself after a fatal GPU error (the device context cannot be used again) and says so in its last
        ERR line.  The next request starts it again, like any engine death, with one plain line here; the request that was in
        flight already failed with a 503.  Three such deaths within ten minutes mean a restart will not help (a bad card, driver or
        model state): then the server stops starting it and says so (503), until the ten minutes have passed."""
        why = getattr(self.engine, "last_err", None) or ""
        if "fatal GPU error" not in why:
            return
        pid = getattr(getattr(self.engine, "proc", None), "pid", None)
        seen = self.__dict__.setdefault("_fatal_gpu_pids", set())
        times = self.__dict__.setdefault("_fatal_gpu_times", [])
        now = time.time()
        if pid not in seen:                              # one death counts once, however many requests find it dead
            seen.add(pid)
            times.append(now)
        times[:] = [t for t in times if now - t < self.FATAL_GPU_WINDOW_S]
        print(f"[strata] the GPU reported a fatal error ({why[len('fatal GPU error:'):].strip()[:160]}); the engine ended "
              f"(exit code {code}) and is started again; the request that was running failed and can be sent again "
              f"({len(times)} of {self.FATAL_GPU_MAX} allowed in {self.FATAL_GPU_WINDOW_S / 60:g} minutes)", flush=True)
        if len(times) >= self.FATAL_GPU_MAX:
            raise EngineDied(f"the GPU reported a fatal error {len(times)} times in {self.FATAL_GPU_WINDOW_S / 60:g} minutes, so "
                             "the engine is not started again (the last: " + why[:160] + "). Check the graphics driver, the "
                             "card's temperature and power, and the log; a request after "
                             f"{self.FATAL_GPU_WINDOW_S / 60:g} minutes tries again")

    def ensure_loaded(self):
        """Start the engine if it is not running (unloaded, or it died - issue #27), after the before_load hook and
        the free-VRAM check.  The caller holds self.fifo."""
        if self.loaded() and not self._vision_down():
            return
        hook_failed = None
        if self.before_load:
            cmd = self.before_load
            print(f"[strata] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            why, reason = None, ""
            try:
                # #5987: its output is read (and passed on to this server's own output, as before) so that a refusal can
                # carry the command's own reason
                r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=self.before_load_timeout_s,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                hook_echo(r.stdout)
                hook_echo(r.stderr, sys.stderr)
                if r.returncode != 0:
                    why = f"it exited with code {r.returncode}"
                    reason = hook_reason(r.stdout, stderr=r.stderr)
            except subprocess.TimeoutExpired as e:
                hook_echo(e.output)
                hook_echo(e.stderr, sys.stderr)
                why = f"it did not finish in {self.before_load_timeout_s:g} s (before_load_timeout_s)"
            except (OSError, subprocess.SubprocessError) as e:
                why = f"it could not run ({e})"
            if why is not None:
                # #1997: a failing hook (e.g. the other server's /unload that is still busy) may mean the GPU was not
                # given back.  A peer that is simply not running also makes `curl` fail (exit 7), so the exit code alone
                # does not refuse: the card's free VRAM decides (min_free_vram_mib, checked just below); "strict" always
                # refuses, "ignore" always loads.
                if self.before_load_strict and not self.before_load_ignore_failure:
                    print(f"[strata] the before_load command failed ({why}); the model stays unloaded and this "
                          "request is answered 503 - try again (before_load_strict)", flush=True)
                    # #5987: a command that refused with a line of its own (a scheduler's "no room ... for 76G of RAM")
                    # is answered with that line, made safe for the API; without one, the generic sentence
                    raise GpuBusy(reason or f"the before_load command failed ({why}): the GPU was not given back, so the "
                                            "model was not loaded; try again in a moment", retry_after=15)
                hook_failed = why
                if self.before_load_ignore_failure or not self.min_free_vram_mib:
                    print(f"[strata] the before_load command failed ({why}); loading anyway"
                          + ("" if self.before_load_ignore_failure else
                             " (set min_free_vram_mib to have the free VRAM checked, or before_load_strict to refuse)"),
                          flush=True)
                else:
                    print(f"[strata] the before_load command failed ({why}); checking the free VRAM", flush=True)
        if self.min_free_vram_mib and not (hook_failed and self.before_load_ignore_failure):
            free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib and self._release_orphan_encoder():
                free = self.free_vram_mib()                      # the encoder's share is back: the card is judged without our own process (#4352)
            deadline = time.time() + self.vram_free_wait_s   # memory another process just gave back can take a moment
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                if hook_failed and not self.before_load_ignore_failure:
                    print(f"[strata] the before_load command failed ({hook_failed}) and only {free} MiB of VRAM is "
                          f"free (the model needs {self.min_free_vram_mib}): not loading; 503", flush=True)
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free"
                              + (f"; the before_load command failed ({hook_failed})" if hook_failed else ""),
                              retry_after=15)
            if hook_failed and not self.before_load_ignore_failure:
                print(f"[strata] the before_load command failed ({hook_failed}), but {free} MiB of VRAM is free: "
                      "loading", flush=True)
        vision_started = False
        if self._vision_down():                         # first, as at a start: a GPU encoder takes its VRAM before
            print("[strata] starting the vision encoder ...", flush=True)   # the engine sizes its cache
            try:
                self.vision.restart()
            except Exception as e:
                raise EngineDied(f"the vision encoder failed to start: {e}") from e
            vision_started = True
        if self.loaded():
            return
        if getattr(self.engine, "unloaded", False):
            print("[strata] loading the model again (it was unloaded) ...", flush=True)
        else:
            code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
            self._note_fatal_gpu_exit(code)
            print(f"[strata] the engine had stopped (exit code {code}); starting it again "
                  "(a minute or two) ...", flush=True)
        try:
            self.engine.restart()
        except Exception as e:
            if vision_started:
                self.vision.unload()
            # the program could not be started at all (missing, not executable, or blocked by Windows - #735): the
            # request path answers EngineDied with a 503, but takes a bare OSError for a client that went away (#2496)
            if isinstance(e, OSError):
                raise EngineDied(f"the engine could not be started: {e}") from e
            raise
        print("[strata] the engine is running again", flush=True)
        if self.warm_start:                              # the kept prompt start, when its session file is there
            self.pin_start()
        if self.restore_after_load:                      # an image job unloaded it: its conversation comes back
            images_api.restore_session(self)
        if self.vram_reserve is not None and hasattr(self.engine, "vram"):   # #533: the reserve asked for last
            try:
                self.engine.vram(self.vram_reserve)
            except (ValueError, EngineDied) as e:
                print(f"[strata] the VRAM reserve ({self.vram_reserve} MiB) was not applied: {e}", flush=True)

    vram_wait_s = 300.0                                  # #533: how long POST /v1/vram waits for a running request

    def vram(self, reserve_mib: int | None, device: int | None = None) -> dict:
        """#533, POST /v1/vram: keep `reserve_mib` of VRAM free for other programs (None: the reserve the engine
        started with), applied between requests - a request that is running finishes first (up to wait_s).  Only an
        engine started with --vram-elastic (the config's "vram_elastic": true) can do it; it never resizes on its own.
        An unloaded engine applies it when it loads.  -> {"status": ..., and the engine's figures}."""
        if not hasattr(self.engine, "vram") or (self.loaded() and not self._engine_has_vram_command()):
            raise ValueError("this engine cannot resize its VRAM use")
        if not self.fifo.acquire(timeout=self.vram_wait_s):
            raise ModelBusy("a request is still running; try again when it has finished")
        # parallel requests do not hold the fifo: the engine's control lines (a prompt being admitted) are taken too,
        # and the engine refuses a resize while a slot decodes
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(timeout=self.vram_wait_s):
            self.fifo.release()
            raise ModelBusy("a request is still running; try again when it has finished")
        if ctl is not None:
            self.engine._ctl_held = True                 # engine.vram() below must not wait for the lines this call holds
        try:
            if not self.loaded():
                self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
                return {"status": "not loaded", "reserve_mib": reserve_mib,
                        "note": "applied when the model loads"}
            # an elastic encoder that runs keeps its VRAM on top of the asked reserve
            out = self.engine.vram(((reserve_mib or 0) + self.vision.elastic_mib) if self.vision_held else reserve_mib, device=device)
            self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
            print(f"[strata] VRAM: {out.get('vram_free_mib')} MiB free, expert cache {out.get('expert_cache_mib')} of "
                  f"{out.get('expert_cache_full_mib')} MiB ({out.get('expert_slots')} experts)", flush=True)
            return {"status": "ok", **out}
        finally:
            if ctl is not None:
                self.engine._ctl_held = False
                ctl.release()
            self.fifo.release()

    def _say_died(self, e: Exception) -> None:
        """The server window's line for an engine that died (or was ended, #481) in the middle of a request."""
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        print(f"[strata] {e}. {note} The next request starts the engine again."
              f"{' Its log: ' + log if log else ''}", flush=True)

    def load(self):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy)."""
        # a request is on its way: the idle thread must not unload between this and the request's own start
        self.last_request_at = time.time()
        if self.loaded() and not self._vision_down():
            return
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        with self.status_lock:                          # #1603: waiting for the fifo to start the engine is queued, not nothing
            self.status["queued"] += 1
        counted = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                counted = False
                loading = time.perf_counter()
                if trace is not None:
                    with self.status_lock:
                        trace["queue_s"] += round(loading - waiting, 3)
                        trace["state"] = "loading"
                try:
                    self.ensure_loaded()
                finally:
                    if trace is not None:
                        with self.status_lock:
                            trace["load_s"] += round(time.perf_counter() - loading, 3)
                            trace["state"] = "queued"
        finally:
            if counted:
                with self.status_lock:
                    self.status["queued"] -= 1

    UNLOAD_WAIT_S = 300.0       # #1997: POST /unload?wait=1 waits this long for the running turn (wait=<s> to choose)

    def end_engine_if_unchanged(self, born) -> bool:
        """End the engine after a request that ended without its end event (#3961), but only if it is still the engine process that request ran on
        (`born`, the engine's gen) and nobody is on it: the turn is taken without waiting, and held while the engine is ended, so a request admitted
        right after the lost one is never killed by it. A server with batch slots shares the engine between requests, so it is left alone. True when
        the engine was ended (the next request then starts it again)."""
        end = getattr(self.engine, "end_for_restart", None)
        if end is None or born is None or batch_slots_on(self.engine):
            return False
        if not self.fifo.acquire(blocking=False):              # the next request is already generating on it
            return False
        try:
            if getattr(self.engine, "gen", None) != born:      # it was ended or restarted since: that is another process
                return False
            end()
            return True
        finally:
            self.fifo.release()

    def unload_waiting(self, wait_s: float) -> str:
        """#1997: unload(), but a running or queued request is waited for (up to wait_s) instead of answering "busy":
        a peer server that needs this GPU can then free the card on the server's terms.  "busy" after wait_s."""
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            r = self.unload()
            if r != "busy" or time.monotonic() >= deadline:
                return r
            time.sleep(0.25)

    def unload(self, idle_for: float | None = None) -> str:
        """Stop the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, or
        with idle_for: one ran more recently than that) or "unsupported"."""
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            if not self.engine.alive():
                self._release_orphan_encoder()                  # POST /unload gives the card back even when the engine already died (#4352)
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()
            self.vision_held = False
            print(f"[strata] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
                  "the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def start_idle_unload(self):
        """At the start, and after a switch (#37): one thread, started the first time a model has idle_unload_s, that
        unloads whichever model is loaded by its own idle_unload_s (0: that one stays)."""
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[strata] the model unloads after {self.idle_unload_s} s without requests", flush=True)
        if self.idle_thread is not None:
            return

        def loop():
            while True:
                idle = self.idle_unload_s
                if self.idle_stop.wait(max(1.0, min(30.0, idle / 4)) if idle else 30.0):
                    return
                if not self.idle_unload_s:
                    continue
                try:
                    self.unload(idle_for=self.idle_unload_s)
                except EngineStuck as e:                # tried again at the next turn; the thread keeps running
                    print(f"[strata] idle unload: {e}", flush=True)
        self.idle_thread = threading.Thread(target=loop, daemon=True)
        self.idle_thread.start()

    def set_shared(self, defaults) -> dict:
        """The settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults, hy4=self.hy4, inkling=self.call_format == "inkling",
                                            qwen4=self.qwen4)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[strata] could not save the shared settings: {e}", flush=True)
        return self.shared

    def effort_default(self):
        """The thinking level of a request that names none: the settings shared with apps first, then the config's
        "reasoning_effort" (#1641).  Every API reads it here (the Responses API did not: 0.1.44.1)."""
        effort = self.shared.get("reasoning_effort")
        return effort if effort is not None else self.config_effort

    def inkling_default_effort(self):
        """Default Inkling 2 Mini reasoning_effort when neither request nor config sets one."""
        return inkling_default_effort(self.model, getattr(self.engine, "model_path", None))

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        effort = self.effort_default()
        if not s and effort is None:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        if effort is not None:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if req.get("reasoning_effort") in (None, "") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort in ("none", "off") or effort == 0:
                    req["thinking"] = {"type": "disabled"}
                else:                       # "thinking" too: under "on_request" an effort alone does not think
                    req["thinking"], req["output_config"] = {"type": "adaptive"}, {"effort": effort}
        return req

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip")
            if getattr(self, "engine", None) is not None and hasattr(self.engine, "gpu_busy"):
                # #1317 / #6473: the quick frozen-engine check does not end an engine whose GPU is busy (a long prompt
                # chunk on a slow card, or one active stage of a multi-GPU split, keeps a GPU at work while the host sleeps)
                def _any_gpu_busy():
                    now = self.telemetry.snapshot()["now"]
                    if (now.get("gpu_util") or 0) >= 10:
                        return True
                    return any((g.get("util") or 0) >= 10 for g in (now.get("gpus") or ()))
                self.engine.gpu_busy = _any_gpu_busy

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating.  With parallel requests:
        the sum of theirs."""
        with self.status_lock:
            many = [(dict(st), list(rt)) for st, rt in self.live_reqs.values()]
        if many:
            return sum(self._rate_of(st, rt) for st, rt in many)
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        return self._rate_of(s, rate)

    @staticmethod
    def _rate_of(s, rate):
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            many = [dict(st) for st, _ in self.live_reqs.values()] or [dict(self.status)]
        return sum(s["generated"] / max(1e-6, time.time() - s["first_token"]) for s in many
                   if s.get("busy") and s.get("first_token"))

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def begin_request(self, path, req):
        """#332: a monitor record for this request, or None when the monitor is off (nothing is kept then)."""
        if not self.api_monitor:
            return None
        raw = json.dumps(req, ensure_ascii=False, indent=2)
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") or self.model,
                  "started_at": time.time(), "state": "queued", "stream": bool(req.get("stream")),
                  "response_format": (req.get("response_format") or {}).get("type")
                  if isinstance(req.get("response_format"), dict) else None,
                  "input": raw[:262144], "input_truncated": len(raw) > 262144,
                  "output": "", "reasoning": "", "output_truncated": False, "reasoning_truncated": False,
                  "queue_s": 0.0, "load_s": 0.0, "first_token_s": None,
                  "_clock": time.perf_counter()}
        with self.status_lock:
            self.api_requests.append(record)
        self.request_trace.record = record
        return record

    def request_records(self, request_id=None):
        with self.status_lock:
            records = list(self.api_requests)
            if request_id:
                record = next((r for r in records if r["id"] == request_id), None)
                if record is None:
                    return None
                return {k: v for k, v in record.items() if not k.startswith("_")}
            return [{k: v for k, v in r.items()
                     if k not in ("input", "output", "reasoning", "response") and not k.startswith("_")}
                    | {"wallclock_s": r.get("wallclock_s", round(time.perf_counter() - r["_clock"], 3))}
                    for r in reversed(records)]

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        with self.status_lock:
            s = dict(self.status)
            if self.live_reqs:                          # parallel requests: the newest one's status
                s = {**s, **dict(list(self.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
            hist = list(self.history)
            totals = dict(self.totals)
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                # #4636: prompt tokens the prefix cache already held for the running request (RESUME): the Context gauge's Cached share
                "reused": int(getattr(self.engine, "reused", 0) or 0) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        par = int(getattr(self.engine, "batch", 0) or 0)
        if par:                                         # #465: the requests running together, slot by slot
            with self.status_lock:
                running = len(self.live_reqs)
            slots = self.engine.slots_view() if hasattr(self.engine, "slots_view") else []
            # the requests in flight that are not in a slot: the one alone on the solo path, or waiting their turn
            in_slots = sum(1 for x in slots if x["state"] != "idle")
            if PAR_COUNTERS:
                live["par_counters"] = dict(self.par_counters)
            live.update(parallel=par, running=running, slots=slots, outside_slots=max(0, running - in_slots),
                        waiting=int(getattr(self.engine, "waiting", 0) or 0),
                        admitting=int(getattr(self.engine, "admitting", 0) or 0))
            if running and state == "idle":
                live["state"] = "generating"
        if hasattr(self.engine, "replica_view"):        # opt-in replicas: each one's state and requests routed to it
            live["replicas"] = self.engine.replica_view()
        if hasattr(self.engine, "split_view"):          # opt-in split serving: the hand-overs so far (serve/split.py)
            live["split_serve"] = self.engine.split_view()
        engine = {"model": self.model, "max_context": self.reported_ctx(), "images": self.has_vision(),
                  # #4636: the engine process generation; a history record from an earlier one is from before a restart, so its
                  # KV cache is gone and the Context gauge must not show it as cached
                  "gen": getattr(self.engine, "gen", None),
                  **dict(getattr(self.engine, "info", {}) or {})}
        if getattr(self.vision, "cpu_note", None):         # the card had no room for the picture reader: the Terminal says so in its summary
            engine["vision_note"] = self.vision.cpu_note
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        parked = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        static = dict(tel["static"])
        if self.server_ip:                                # About > This PC: the PC's real network IP (no port)
            static["server_ip"] = self.server_ip
        return {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
                "conversation_cache": conversation_cache_view(engine, hist, totals, parked),
                "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
                "hardware_static": static, "history": tel["history"], "time": now}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the drafts and requests as strata:*."""
        with self.status_lock:
            s, t = dict(self.status), dict(self.totals)
            running = len(self.live_reqs) or int(bool(s.get("busy")))
            prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
            prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
            # llama.cpp reads these two gauges from a bucket it resets on every scrape (server_metrics::bucket,
            # "the gauges are averaged over the window between two scrapes"), so an idle server reports 0 rather
            # than its lifetime average. Keep the same window here, or the names lie to llama.cpp dashboards.
            was_prompt_n, was_prompt_s, was_predicted_n, was_decode_s = self.scrape_bucket
            self.scrape_bucket = (prompt_n, prompt_s, t["output_tokens"], decode_s)
        d_prompt_n, d_prompt_s = prompt_n - was_prompt_n, prompt_s - was_prompt_s
        d_predicted_n, d_decode_s = t["output_tokens"] - was_predicted_n, decode_s - was_decode_s
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s, since the last scrape",
             d_prompt_n / d_prompt_s if d_prompt_s > 0 else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s, since the last scrape",
             d_predicted_n / d_decode_s if d_decode_s > 0 else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", running),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("strata:requests_total", "counter", "Requests finished", t["requests"]),
            ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", t["drafts_offered"]),
            ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t["drafts_accepted"]),
            ("strata:tool_calls_unread_total", "counter", "<tool_call> blocks returned as text (an undeclared name or a form the template does not use)",
             t.get("tool_calls_unread", 0)),
            ("strata:tool_markup_retries_total", "counter", "Replies that ended in tool-call markup that is no call and were written again once (STRATA_TOOL_MARKUP_RETRY)",
             t.get("tool_markup_retries", 0)),
            ("strata:tool_args_repaired_total", "counter", "Tool call arguments (a JSON array or object) that were damaged and read as written",
             t.get("tool_args_repaired", 0)),
            ("strata:model_loaded", "gauge", "1 while the model is loaded", int(self.loaded())),
        ]
        # #6081: the conversation cache from the engine's log: parks, restores, evictions and the refused parks by reason
        cc = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        rows += [
            ("strata:conversation_cache_parked", "gauge", "Conversations parked now", cc["parked"]),
            ("strata:conversation_cache_parks_total", "counter", "Conversations parked", cc["parks"]),
            ("strata:conversation_cache_restores_total", "counter", "Parked conversations restored", cc["restores"]),
            ("strata:conversation_cache_evictions_total", "counter", "Parked conversations evicted", cc["evictions"]),
        ]
        refused = "strata:conversation_cache_refused_total"
        return ("".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n" for name, kind, help_, value in rows) +
                f"# HELP {refused} Conversations the cache did not park, by reason\n# TYPE {refused} counter\n" +
                "".join(f'{refused}{{reason="{r}"}} {n}\n' for r, n in sorted(cc["refused"].items())))

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
            running = len(self.live_reqs) if self.live_reqs else int(bool(s.get("busy")))
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.reported_ctx()
        images = self.has_vision()
        return {
            "service": "strata", "model": self.model,
            "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": False, "stream_buffered": True},
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            # one request at a time (more wait their turn), or "parallel": N batch slots (#465)
            "concurrency": {"serving": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                            "requested": getattr(self, "requested_slots", max(1, int(getattr(self.engine, "batch", 0) or 0)))},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": images, "available": images, "error": None},
            "image_generation": self.images.status() if self.images is not None else {"enabled": False},
            "activity": {"requests": totals["requests"] + running,
                         "in_flight": running + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "vram": dict((getattr(self.engine, "info", {}) or {}).get("vram") or {},
                         elastic=bool((getattr(self.engine, "info", {}) or {}).get("vram_elastic"))),
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def _tpl_cache_put(self, cache: collections.OrderedDict, key, value, limit: int = 8) -> None:
        with self._prompt_cache_lock:
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > limit:
                cache.popitem(last=False)

    def _prompt_cache_scope(self) -> tuple:
        """Model + template + tokenizer identity so prompt/template caches never cross-pollinate on switch (#415)."""
        return (self.model, id(self.template), id(self.tok))

    def _inkling_effort_banner(self, ink_kw: dict) -> str:
        ckey = ("inkling_banner", self.model, id(self.template), tuple(sorted(ink_kw.items())))
        banner = self._tpl_const_cache.get(ckey)
        if banner is None:
            probe = self.template.render([{"role": "user", "content": ""}], tools=None, **ink_kw)
            tail = "<|message_user|><|content_text|><|end_message|>"
            banner = probe[:-len(tail)] if probe.endswith(tail) else ""
            self._tpl_const_cache[ckey] = banner
        return banner

    def _qwen_const_parts(self, kw_no_agp: dict) -> tuple[str, str]:
        ckey = ("qwen_const", self.model, id(self.template), _freeze_val(sorted(kw_no_agp.items())))
        got = self._tpl_const_cache.get(ckey)
        if got is None:
            sentinel = [{"role": "user", "content": "__STRATA_SENTINEL__"}]
            s_no = self.template.render(sentinel, tools=None, add_generation_prompt=False, **kw_no_agp)
            s_yes = self.template.render(sentinel, tools=None, add_generation_prompt=True, **kw_no_agp)
            gen_suffix = s_yes[len(s_no):] if s_yes.startswith(s_no) else ""
            got = (s_no, gen_suffix)
            self._tpl_const_cache[ckey] = got
        return got

    def _render_inkling_cached(self, messages, tools, kwargs, off: bool) -> str:
        filtered = _filter_empty_turns(messages)
        ink_kw = inkling_template_kwargs(kwargs, default=self.inkling_default_effort())
        tools_key = _freeze_val(tools) if tools else ()
        eff_key = (self.model, id(self.template), tools_key, _freeze_val(sorted(ink_kw.items())))
        n_msg = len(filtered)
        hit = None
        if self._render_inc_cache is not None:
            with self._prompt_cache_lock:
                for (k_len, c_key), (frozen_prefix, prefix_raw) in reversed(list(self._render_inc_cache.items())):
                    if c_key == eff_key and 1 <= k_len < n_msg:
                        if _freeze_val(filtered[:k_len]) == frozen_prefix:
                            hit = (k_len, prefix_raw)
                            break
        raw = None
        if hit is not None:
            k_len, prefix_raw = hit
            if any(m.get("role") != "system" for m in filtered[:k_len]) and filtered[k_len].get("role") != "system":
                suffix = list(filtered[k_len:])
                can_inc = True
                for idx, m in enumerate(suffix):
                    if isinstance(m, dict) and m.get("role") == "tool" and not m.get("name") and m.get("tool_call_id"):
                        tcid = m["tool_call_id"]
                        p_hits = [
                            tc["function"]["name"]
                            for prev in filtered[:k_len]
                            if isinstance(prev, dict) and prev.get("role") == "assistant" and prev.get("tool_calls")
                            for tc in prev["tool_calls"]
                            if isinstance(tc, dict) and tc.get("id") == tcid and isinstance(tc.get("function"), dict)
                            and tc["function"].get("name")
                        ]
                        s_hits = [
                            tc["function"]["name"]
                            for prev in suffix
                            if isinstance(prev, dict) and prev.get("role") == "assistant" and prev.get("tool_calls")
                            for tc in prev["tool_calls"]
                            if isinstance(tc, dict) and tc.get("id") == tcid and isinstance(tc.get("function"), dict)
                            and tc["function"].get("name")
                        ]
                        if len(p_hits) == 1 and not s_hits:
                            suffix[idx] = {**m, "name": p_hits[0]}
                        elif p_hits:
                            can_inc = False
                            break
                if can_inc:
                    banner = self._inkling_effort_banner(ink_kw)
                    if banner:
                        s_raw = self.template.render(suffix, tools=None, **ink_kw)
                        if s_raw.startswith(banner):
                            raw = prefix_raw + s_raw[len(banner):]
        if raw is None:
            raw = self.template.render(filtered, tools=tools, **ink_kw)
        if self._render_inc_cache is not None and any(m.get("role") != "system" for m in filtered):
            self._tpl_cache_put(self._render_inc_cache, (n_msg, eff_key), (_freeze_val(filtered), raw))
        return raw + INK_TEXT_OPEN if off else raw

    def _render_qwen_cached(self, messages, tools, kw: dict, agp: bool) -> str:
        filtered = _filter_empty_turns(messages)
        kw_no_agp = {k: v for k, v in kw.items() if k != "add_generation_prompt"}
        tools_key = _freeze_val(tools) if tools else ()
        preserve = (kw_no_agp.get("preserve_thinking") is not False) if self.qwen4 else bool(kw_no_agp.get("preserve_thinking"))
        # Only cache immutable prefix when preserve_thinking is explicitly present or not using template default True
        # (both qwen36 and serve/chat_template.jinja keep preserve=True when preserve_thinking=True; Qwen4 defaults
        # preserve_thinking=True and also reorders tool-result runs against the preceding assistant's tool_calls, so
        # we never split an incremental suffix starting on a tool message).
        cache_key = ("qwen", self.model, id(self.template), tools_key, _freeze_val(sorted(kw_no_agp.items())))
        n_msg = len(filtered)
        num_sys = 0
        while num_sys < n_msg and isinstance(filtered[num_sys], dict) and filtered[num_sys].get("role") in ("system", "developer"):
            num_sys += 1
        sentinel_prefix, gen_suffix = self._qwen_const_parts(kw_no_agp)
        hit = None
        if self._render_inc_cache is not None and sentinel_prefix and not any(
            isinstance(m, dict) and m.get("role") in ("system", "developer") for m in filtered[num_sys:]
        ):
            with self._prompt_cache_lock:
                for (k_len, c_key), (frozen_prefix, prefix_no_agp) in reversed(list(self._render_inc_cache.items())):
                    if c_key == cache_key and num_sys < k_len < n_msg:
                        if _freeze_val(filtered[:k_len]) == frozen_prefix:
                            hit = (k_len, prefix_no_agp)
                            break
        prompt = None
        if hit is not None:
            k_len, prefix_no_agp = hit
            last_m = filtered[k_len - 1]
            if isinstance(last_m, dict) and last_m.get("role") != "tool" \
                    and not (isinstance(filtered[k_len], dict) and filtered[k_len].get("role") == "tool") \
                    and not any(
                isinstance(m, dict) and m.get("role") in ("system", "developer") for m in filtered[k_len:]
            ):
                if preserve or (last_m.get("role") == "user" and not (
                    (t := _text_of(last_m.get("content")).strip()).startswith("<tool_response>") and t.endswith("</tool_response>")
                )):
                    sentinel_user = {"role": "user", "content": "__STRATA_SENTINEL__"}
                    s_full = self.template.render([sentinel_user] + filtered[k_len:], tools=None, add_generation_prompt=agp, **kw_no_agp)
                    if s_full.startswith(sentinel_prefix):
                        prompt = prefix_no_agp + s_full[len(sentinel_prefix):]
        if prompt is None:
            prompt = self.template.render(filtered, tools=tools, add_generation_prompt=agp, **kw_no_agp)
        # Store immutable prefix boundary
        if self._render_inc_cache is not None and n_msg > num_sys and not any(
            isinstance(m, dict) and m.get("role") in ("system", "developer") for m in filtered[num_sys:]
        ):
            last_m = filtered[-1]
            is_imm = (
                isinstance(last_m, dict)
                and last_m.get("role") != "tool"
                and (preserve or (last_m.get("role") == "user" and not (
                    (t := _text_of(last_m.get("content")).strip()).startswith("<tool_response>") and t.endswith("</tool_response>")
                )))
            )
            if is_imm:
                if not agp:
                    self._tpl_cache_put(self._render_inc_cache, (n_msg, cache_key), (_freeze_val(filtered), prompt))
                elif gen_suffix and prompt.endswith(gen_suffix):
                    self._tpl_cache_put(self._render_inc_cache, (n_msg, cache_key), (_freeze_val(filtered), prompt[:-len(gen_suffix)]))
        return prompt

    def render_prompt(self, messages, tools, kwargs) -> str:
        """The template rendered.  #458: with `effort_end`, a request with a non-default effort (low, medium or no
        thinking) is rendered as a default one up to the answer - the same prompt start, so the conversation cache
        keeps it - and its effort follows in a short system turn right before the answer (thinking off: the template's
        empty thinking block).  The engine (--tail-role-token) checkpoints in front of that turn."""
        if not messages:                               # Qwen's template says so; Gemma 4's and GLM's render a prompt
            raise ValueError("No messages provided.")
        if self.hy4:                                   # Hy4's template reads reasoning_effort no_think | high | max (serve/hy4_dialect.py)
            return self.template.render(messages, tools=tools, **hy4_dialect.template_kwargs(kwargs))
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False or str(effort or "").strip().lower() in ("off", "none")
        # said either way: Gemma's template thinks only when told to, the others unless told not to.  The config's
        # preserve_thinking is the default; a request's chat_template_kwargs can still turn it off.
        kwargs = {**self.template_tokens, **({"preserve_thinking": True} if self.preserve_thinking else {}), **kwargs,
                  "enable_thinking": not off}
        if off:
            kwargs.pop("reasoning_effort", None)
        elif self.qwen4 and kwargs.get("reasoning_effort") == "medium":
            kwargs["reasoning_effort"] = "high"
        if self.openai_tools and tools:   # their templates read a tool as OpenAI sends it (_read_tokenizer())
            tools = [{"type": "function", "function": t} for t in tools]
        if self.call_format == "inkling":
            if getattr(self.template, "_has_emit_effort", False):
                return self._render_inkling_cached(messages, tools, kwargs, off)
            prompt = self.template.render(messages, tools=tools,
                                          **inkling_template_kwargs(kwargs, default=self.inkling_default_effort()))
            # at effort 0 the model still opens a thinking block now and then: a reply that must not think starts
            # in its text block (the parser is told: _read_tokenizer()'s text_open_ids)
            return prompt + INK_TEXT_OPEN if off else prompt
        qwen_inc_ok = (
            self.call_format == "function"
            and getattr(self.template, "_has_last_query", False)
            and (not getattr(self.template, "_has_add_vision_id", False) or not kwargs.get("add_vision_id"))
        )
        if not self.effort_end or (not off and effort in (None, "", "xhigh", "high")):
            if qwen_inc_ok:
                return self._render_qwen_cached(messages, tools, kwargs, bool(kwargs.get("add_generation_prompt", True)))
            prompt = self.template.render(messages, tools=tools, **kwargs)
            if self.call_format == "gemma":
                return gemma_model_turn(prompt, not off)
            # GLM's template has no switch for thinking and always ends on an open <think>: closing it at once is
            # the empty thinking block the template itself writes into the history
            return prompt + "</think>" if off and prompt.endswith("<think>") else prompt
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        if getattr(self.template, "_effort_only_at_agp", False):
            history = self._render_qwen_cached(messages, tools, base, False) if qwen_inc_ok else \
                self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
            _, gen_suffix = self._qwen_const_parts({k: v for k, v in kwargs.items() if k != "add_generation_prompt"})
            tail = "" if off else EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
            return history + tail + gen_suffix
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template this cannot take apart: rendered as asked
            return full
        tail = "" if off else EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def encode_prompt(self, messages, tools, kwargs, store: bool = True) -> list[int]:
        """The request's prompt: the template rendered and tokenized.  #537: a <think> / </think> written inside a
        message's text is encoded as the text it is, not as the model's reasoning markers (the template's own are).
        A control token's text (<|im_start|>, <|im_end|>, <|endoftext|>, ...) inside a message is text as well: only
        the control tokens the template writes are control tokens.  `store=False` (a token count) reuses the kept
        prompts without adding or replacing one."""
        exact_key = (self._prompt_cache_scope(), _freeze_val(messages), _freeze_val(tools), _freeze_val(kwargs),
                     bool(self.effort_end), bool(self.preserve_thinking))
        with self._prompt_cache_lock:
            hit = self._exact_prompt_cache.get(exact_key)
            if hit is not None:
                self._exact_prompt_cache.move_to_end(exact_key)
                if self.prompts is not None:
                    self.prompts.last_reused = hit[1]
                return list(hit[0])
        marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals,
                                                            keep_tool_wrap=not self.qwen4)
        prompt = self.render_prompt(marked, marked_tools, kwargs)
        plain = ()
        if changed:
            prompt, plain = unmark_think_literals(prompt, self.literals)
        if self.prompts is not None:            # #567: only what follows the last special shared with a recent prompt
            ids = self.prompts.encode(prompt, plain, store)
        else:
            ids = self.tok.encode(prompt, parse_special=True, plain=plain) if plain else \
                self.tok.encode(prompt, parse_special=True)
        if store:
            self._tpl_cache_put(self._exact_prompt_cache, exact_key, (list(ids), len(prompt)))
        return ids

    @contextlib.contextmanager
    def _turn(self, cancel=None):
        """The engine's single turn (self.fifo) for an image encode.  #1999: a client that leaves while this request
        waits for it gives its place up (ClientGone), as a queued generation does (#1619)."""
        if cancel is None:
            self.fifo.acquire()
        else:
            while not self.fifo.acquire(timeout=0.25):
                if cancel.is_set():
                    raise ClientGone()
        try:
            yield
        finally:
            self.fifo.release()

    def _note_unreadable_tool_images(self, messages, cancel=None):
        """A picture a tool returned (Claude Code's Read of an image file) that this server cannot read - it has no
        image encoder, or the encoder refuses that picture - becomes a short note in its place instead of a 400.
        Clients resend the whole history every turn, so one unreadable tool picture would fail every later request of
        the conversation; a picture the user sends keeps the 400.  A picture that encodes stays in the cache, so the
        prompt's own encode below finds it."""
        fetched = {}                     # a URL's bytes, so prepare() does not download the same picture again
        for m in messages:
            content = m.get("content")
            if m.get("role") != "tool" or not isinstance(content, list):
                continue
            for n, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                why = None if self.has_vision() else "this server has no image encoder"
                if why is None:
                    src = item["source"]
                    try:
                        if cancel is not None and cancel.is_set():
                            raise ClientGone()
                        if self.offline and src.startswith(("http://", "https://")):
                            raise ValueError("offline mode cannot download an image URL")
                        if src.startswith(("http://", "https://")):
                            src = fetched[item["source"]] = Vision.download(src)   # outside the FIFO, as in prepare()
                        if self.vision is not None:
                            with self._turn(cancel):  # the encoder takes its turn with the requests (see below)
                                self._vision_up()         # an elastic encoder is not running until a picture needs it
                                self.vision.encode(src)
                        else:
                            # Hy4-Flash in-process vision: validate readability without invoking a sidecar encoder
                            Vision.normalize(src if isinstance(src, bytes) else Vision.load(src))
                    except (ValueError, OSError, RuntimeError) as e:    # RuntimeError: the encoder did not start
                        why = str(e)
                if why is not None:
                    print(f"[strata] a picture a tool returned was left out of the prompt: {why}", flush=True)
                    content[n] = {"type": "text", "text": f"[image omitted: {why}]"}
        return fetched

    def drop_oldest_turns(self, messages, tools, kwargs, ids, max_new):
        """#17 (opt-in, "drop_oldest": true in the config): a conversation the context no longer holds loses its
        oldest turns, a user message with the replies and tool results after it, until the prompt leaves room for
        the answer: what max_tokens asks, at most an eighth of the context, 4,096 tokens when it asks none.  The
        system messages and the last turn stay; a last turn that does not fit is refused as before."""
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        if ctx <= 0:
            return messages, ids
        want = min(max_new if max_new and max_new > 0 else 4096, ctx // 8)
        dropped = 0
        while len(ids) + want + CTX_SLACK > ctx:
            first = next((i for i, m in enumerate(messages) if m.get("role") not in ("system", "developer")), None)
            nxt = None if first is None else next(
                (i for i in range(first + 1, len(messages)) if messages[i].get("role") == "user"), None)
            if nxt is None:
                break
            dropped += nxt - first
            messages = messages[:first] + messages[nxt:]
            ids = self.encode_prompt(messages, tools, kwargs)
        if dropped:
            print(f"[strata] the conversation did not fit the context ({ctx} tokens): its {dropped} oldest messages "
                  f"were left out (drop_oldest)", flush=True)
        return messages, ids

    def truncate_prompt_middle(self, ids, max_new):
        """With "truncate_middle": true, keep the prompt's beginning and ending when text alone exceeds context.

        Leave room for an explicitly requested answer, or one eighth of the context when no answer limit was given.
        Image prompts are excluded by the caller because cutting encoded image embeddings would corrupt their layout.
        """
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        if ctx <= 0:
            return ids
        answer_room = max_new if max_new is not None and max_new > 0 else ctx // 8
        prompt_room = ctx - CTX_SLACK - answer_room
        if prompt_room < 1 or len(ids) <= prompt_room:
            return ids
        keep_start = (prompt_room + 1) // 2
        keep_end = prompt_room - keep_start
        removed = len(ids) - prompt_room
        print(f"[strata] the prompt did not fit the context ({ctx} tokens): its {removed} middle tokens were "
              f"left out (truncate_middle)", flush=True)
        return ids[:keep_start] + (ids[-keep_end:] if keep_end else [])

    def forget_prompt(self, ids):
        with self._prompt_cache_lock:
            stale = [k for k, v in self._exact_prompt_cache.items() if v[0] == ids]
            for k in stale:
                del self._exact_prompt_cache[k]
        if self.prompts is not None:
            self.prompts.forget(ids)


    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  `force` (forced_call): without thinking the reply starts with it, so it ends the
        prompt; with thinking, Service.run writes it once the thinking is over."""
        # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop
        # between pictures and raise ClientGone
        # Cached tool images are references in browser history, never arbitrary file paths or huge base64 strings.
        for message in messages:
            for part in message.get("content", []) if isinstance(message.get("content"), list) else []:
                source = part.get("source", "") if isinstance(part, dict) else ""
                if isinstance(part, dict) and part.get("type") == "image" and isinstance(source, str) and source.startswith("strata-tool-media:"):
                    name = source[len("strata-tool-media:"):]
                    if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name):
                        raise ValueError("invalid tool image reference")
                    # Clients resend old tool results. A removed cache or disabled feature must not poison
                    # every later turn; keep the other text and replace only the unavailable picture.
                    media_dir = self.mcp.media_dir if self.mcp is not None else None
                    image = Path(media_dir) / name if media_dir is not None else None
                    if image is None or not image.is_file():
                        why = "tool image cache is disabled" if image is None else "cached tool image is no longer available"
                        part.clear()
                        part.update(type="text", text=f"[image omitted: {why}]")
                    else:
                        part["source"] = str(image)
        fetched = self._note_unreadable_tool_images(messages, cancel)
        if self.preserve_thinking and kwargs.get("preserve_thinking") is not False:
            messages = self.restore_reasoning(messages)
        ids = encoded_ids = self.encode_prompt(messages, tools, kwargs)
        if self.drop_oldest:
            messages, ids = self.drop_oldest_turns(messages, tools, kwargs, ids, max_new)
            encoded_ids = ids
        thinking_on = (kwargs.get("enable_thinking", True) is not False
                       and str(kwargs.get("reasoning_effort") or "").strip().lower() not in ("off", "none"))
        if force and not thinking_on:
            # (Inkling 2: the forced call is the reply's block, in place of the text block render_prompt() opened)
            if self.text_open_ids and ids[-len(self.text_open_ids):] == self.text_open_ids:
                ids = ids[:-len(self.text_open_ids)]
            ids = ids + self.tok.encode(force, parse_special=True)
        images = images_of(messages)
        if self.truncate_middle and not images:
            ids = self.truncate_prompt_middle(ids, max_new)
        self.embeddings.path = None
        self.embeddings.keys = None
        self.embeddings.hy4 = self._drop_hy4_images(getattr(self.embeddings, "hy4", None))      # an earlier pass of this request left its files: gone first
        if images and self.hy4:                                       # Hy4-Flash: the engine reads the pictures itself (INFO images=1); never the separate picture reader
            if (getattr(self.engine, "info", None) or {}).get("images") != 1:
                raise ValueError(hy4_kind.NO_IMAGES_REPLY)
            if self.offline and any(src.startswith(("http://", "https://")) for src in images):
                raise ValueError("offline mode cannot download an image URL; send a data: image instead")
            self.embeddings.hy4 = hy4_kind.write_images(
                images, lambda s: fetched[s] if s in fetched else Vision.load(s), Vision.normalize, cancel)
            images = []
        if images:
            if self.offline and any(src.startswith(("http://", "https://")) for src in images):
                raise ValueError("offline mode cannot download an image URL; send a data: image instead")
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images")
            mark, before, around = self.image_marks

            def one(text):
                return self.tok.encode(text, parse_special=True)[0]

            pad, start = one(mark), one(before) if before else None
            # An image URL is downloaded first, outside the FIFO: under it, a slow server held every other request
            # for as long as urlopen waited.
            def fetch(src):
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                return fetched[src] if src in fetched else Vision.download(src) \
                    if src.startswith(("http://", "https://")) else src
            images = [fetch(src) for src in images]
        if images:                                      # (pad and start are the model's own marks, from image_marks above)
            # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
            # run on the GPU at the same time - an encode during a running request left that request stuck at
            # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
            # same FIFO as the requests.
            self.warm_stop.set()
            with self._turn(cancel):
                if not (hasattr(self.vision, "all_cached") and self.vision.all_cached(images)):
                    self._vision_up(cancel)
                try:
                    encoded = (self.vision.encode_all(images, cancel) if hasattr(self.vision, "encode_all")
                               else [self.vision.encode(src) for src in images])
                finally:
                    self.last_image_at = time.time()
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.  A template
            # that writes the marker alone (Gemma 4's) leaves nothing to tell the two by: the first ones are the
            # images, and the model's own tokens go around each image's rows here, as llama.cpp puts them.
            literal = self.tok.encode(mark, parse_special=False)
            begin, end = ([one(around[0])], [one(around[1])]) if around else ([], [])
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == pad and (k < len(encoded) if start is None else j > 0 and ids[j - 1] == start):
                    # more pairs than images: text parts that cut both markers apart (the literal marks keep whole ones text)
                    if k == len(encoded):
                        raise ValueError("the prompt and its images do not match")
                    out += begin + [pad] * encoded[k][1] + end
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                raise ValueError("the prompt and its images do not match")
            ids = out
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # #344: (re)starting, not a prompt that is too long
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            # a failed restart leaves max_context 0: check against the last known context, so the request reaches
            # run() - which starts the engine again - instead of failing with "exceeds the context (0)" forever
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        pin_spec = parse_strata_pin(req) if isinstance(req, dict) else None
        pin_prefill_only = False
        if pin_spec is not None and isinstance(req, dict):
            limit_new = token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
            limit_old = token_limit(req.get("max_tokens"), "max_tokens")
            explicit_zero = (limit_new == 0) or (limit_new is None and limit_old == 0)
            pin_prefill_only = (pin_spec["prefill_only"] is True) or (pin_spec["prefill_only"] is None and explicit_zero)
            prefix_ids = self.resolve_pin_prefix(messages, tools, kwargs, ids, anchor=pin_spec["anchor"],
                                                 has_images=bool(images))
            req["_strata_pin_resolved"] = {**pin_spec, "prefill_only": pin_prefill_only, "prefix_ids": prefix_ids}
            if pin_prefill_only:
                if len(prefix_ids) > ctx:
                    self.forget_prompt(encoded_ids)
                    raise ContextOverflow("request exceeds the context window: "
                                          f"pinned prefix ({len(prefix_ids)} tokens) exceeds context ({ctx})",
                                          prompt=len(prefix_ids), context=ctx)
                return ids, thinking_on, 0
        room = ctx - CTX_SLACK - len(ids)
        fit = self.fit_max_tokens or self.drop_oldest
        if max_new is None or max_new <= 0 or (fit and room < 1):
            if room < 1:
                # A prompt refused for the context is not kept (#567): the client cannot resend it unchanged.  The
                # other refusals (engine starting, images) keep it: the same prompt comes back and its encode is reused.
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                      f"({ctx}); requests are never truncated", prompt=len(ids), context=ctx)
            max_new = room
        elif max_new > room:
            floor = fit_floor(ctx)
            if fit and room < floor:
                # #5924: a clamp to a few hundred tokens left a thinking model no room to answer (or to write a tool
                # call); agents resent the turn and wrote the same truncated sentence again and again.  The context is
                # all but full: a 400 that says so makes the client compact (Claude Code reads "prompt is too long").
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"the prompt ({len(ids)} tokens) leaves {max(0, room)} of the {ctx}-token "
                                      f"context, fewer than the {floor} an answer needs; PolyStrata never truncates "
                                      f"requests. Shorten the conversation, or send max_tokens {max(0, room)} or less",
                                      prompt=len(ids), context=ctx, max_new=max_new, min_room=floor)
            if not fit:
                self.forget_prompt(encoded_ids)
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                      f"({ctx}); requests are never truncated. Send a smaller "
                                      f"max_tokens (at most {max(0, room)} here), or add \"fit_max_tokens\": true to the "
                                      "model's strata-<model>.json to shorten it to the room left (#545)",
                                      prompt=len(ids), context=ctx, max_new=max_new)
            print(f"[strata] max_tokens {max_new} shortened to {max(1, room)}: the prompt ({len(ids)} tokens) leaves that much "
                  f"of the context ({ctx}); \"fit_max_tokens\": false answers 400 instead", flush=True)
            max_new = max(1, room)          # a shorter completion beats a 400 (the default)
        if images:
            engine_shm = bool((getattr(self.engine, "info", None) or {}).get("vision_shm")) and shm_enabled()
            all_shm = all(isinstance(p, VisionShmEntry) for p, _ in encoded)
            if engine_shm and all_shm:
                shm_ref = VisionShmRef([p for p, _ in encoded])
                self.embeddings.path = shm_ref
                self.embeddings.pad = pad
                self.embeddings.keys = [p.key16 for p, _ in encoded]
            else:
                # The request's images in one file for GENI (~10 MB a picture), written once nothing above refuses the
                # request: one refused after it (the engine starting, no room) left it in the vision directory for good,
                # one more for every retry of a 503.  run() deletes it; drop_embeddings() if run() never starts.
                total_bytes = sum(p.nbytes if isinstance(p, VisionShmEntry) else Path(p).stat().st_size for p, _ in encoded)
                combined = combined_embeddings_path(self.vision.dir, total_bytes)
                self.embeddings.path = combined             # first, so a half-written one is found as well
                self.embeddings.pad = pad                   # strata-poly finds the images' rows by their token
                # #2228: each picture's key is its normalized bytes' hash (the encoder's file name), so the engine's
                # conversation cache matches a picture by what it is, not by its embedding floats: a picture encoded again
                # (an encoder restart, the cache's eviction) with other bits still matches its checkpoints
                self.embeddings.keys = [p.key16 if isinstance(p, VisionShmEntry) else Path(p).stem[:16] for p, _ in encoded]
                if any(isinstance(p, VisionShmEntry) for p, _ in encoded):
                    write_mixed_temporary(combined, [p for p, _ in encoded])
                else:
                    write_temporary(combined, [p for p, _ in encoded])
        if req is not None and req.get("strata_prefix") is not None:
            req["strata_prefix"] = self.resolve_prefix(req["strata_prefix"], messages, tools, kwargs, ids, bool(images))
        return ids, thinking_on, max_new

    PREFIX_END = "\u0001strata-prefix-end\u0001"          # marks where a message's shared part ends in the rendered prompt

    def _head_prefix_ids(self, head_msgs, tools, kwargs, strip_inkling_effort: bool = False) -> list[int]:
        """Token ids for rendered `head_msgs` + `tools`, trimmed at `PREFIX_END` (and Inkling 2's effort turn)."""
        marked, marked_tools, changed = mark_think_literals(head_msgs, tools, self.literals,
                                                            keep_tool_wrap=not self.qwen4)
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False or str(effort or "").strip().lower() in ("off", "none")
        kw = ({k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
              if self.effort_end and (off or effort not in (None, "", "xhigh", "high")) else dict(kwargs))
        if self.call_format == "inkling":
            kw = inkling_template_kwargs(kwargs, default=self.inkling_default_effort())
        elif self.hy4:
            kw = hy4_dialect.template_kwargs(kwargs)
        else:
            kw = {**self.template_tokens, **({"preserve_thinking": True} if self.preserve_thinking else {}), **kw,
                  "enable_thinking": not off}
            if off:
                kw.pop("reasoning_effort", None)
            elif self.qwen4 and kw.get("reasoning_effort") == "medium":
                kw["reasoning_effort"] = "high"
        if self.openai_tools and marked_tools:
            marked_tools = [{"type": "function", "function": t} for t in marked_tools]
        kw["add_generation_prompt"] = False
        text = self.template.render(marked, tools=marked_tools, **kw)
        cut = text.find(self.PREFIX_END)
        if cut >= 0:
            text = text[:cut]
        if strip_inkling_effort and self.call_format == "inkling":
            m = INKLING_EFFORT_RE.search(text)
            if m:
                text = text[:m.start()]
        if changed:
            text, plain = unmark_think_literals(text, self.literals)
            return self.tok.encode(text, parse_special=True, plain=plain)
        return self.tok.encode(text, parse_special=True)

    @staticmethod
    def _lcp_len(a, b) -> int:
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n

    def resolve_prefix(self, spec, messages, tools, kwargs, ids, has_images=False) -> dict:
        """R1: `"strata_prefix"` marks the start of the prompt as a shared read-only prefix: a long document that many
        short questions follow.  Three ways to say where it ends: `{"messages": K}` (the first K messages), `{"message":
        I, "chars": N}` (the first N characters of message I's text: a document and its question in one message) or
        `{"tokens": N}`.  The engine reads the prompt in two parts there, keeps the checkpoint at the boundary pinned
        (never evicted) and does not park the branch it leaves, so N questions cost one prefix.  Returns
        {"tokens": N} (what the engine's `pin=N` takes: always a prefix of the prompt's ids, the tokenizer's merge across
        the boundary included), or {} when the prefix cannot be marked (said in the log: the request is never refused for
        it).  A malformed field is a 400."""
        keys = ("messages", "message", "chars", "tokens")
        if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
                set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
            raise ValueError('strata_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} (the first '
                             'N characters of message I) or {"tokens": N}')
        for k, v in spec.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
                raise ValueError(f"strata_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")
        if has_images:
            print("[strata] strata_prefix ignored: the request has images", flush=True)
            return {}
        what = ",".join(f"{k}={v}" for k, v in spec.items())
        if "tokens" in spec:
            n = spec["tokens"]
        elif "messages" in spec:
            k = spec["messages"]
            if k >= len(messages):
                print(f"[strata] strata_prefix.messages={k} ignored: the request has {len(messages)} message(s) and the "
                      "prefix must leave at least the last one", flush=True)
                return {}
            n = self._lcp_len(self._head_prefix_ids(messages[:k], tools, kwargs), ids)
        else:
            i, chars = spec["message"], spec["chars"]
            text = messages[i].get("content") if 0 <= i < len(messages) else None
            if not isinstance(text, str) or chars > len(text):
                print(f"[strata] strata_prefix ignored: message {i} has no text of {chars} characters", flush=True)
                return {}
            cut = messages[:i] + [{**messages[i], "content": text[:chars] + self.PREFIX_END}]
            n = self._lcp_len(self._head_prefix_ids(cut, tools, kwargs), ids)
        if n < 1 or n >= len(ids) - 1:
            print(f"[strata] strata_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
                  f"(common start {n})", flush=True)
            return {}
        return {"tokens": n}

    def resolve_pin_prefix(self, messages, tools, kwargs, ids, anchor: str | None = None,
                           has_images: bool = False) -> list[int]:
        """Compute static prefix token IDs for `strata_pin`.

        - If `anchor` is provided and matches inside the leading system/developer prompt, truncates right before `anchor`
          (excluding `anchor` itself).
        - When `anchor` is omitted/null (or absent), renders tools + leading system prompt turns, stopping before
          Inkling 2's `Thinking effort level:` turn and before any `<|message_user|>` turn.
        """
        if has_images:
            raise ValueError("strata_pin does not support requests containing images")
        sys_end = next((i for i, m in enumerate(messages) if m.get("role") not in ("system", "developer")), len(messages))
        head = None
        if anchor:
            for idx in range(sys_end):
                content = messages[idx].get("content")
                if isinstance(content, str):
                    pos = content.find(anchor)
                    if pos >= 0:
                        cut_msgs = list(messages[:idx]) + [{**messages[idx], "content": content[:pos] + self.PREFIX_END}]
                        head = self._head_prefix_ids(cut_msgs, tools, kwargs, strip_inkling_effort=True)
                        break
                elif isinstance(content, list):
                    found = False
                    new_parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") in (None, "text", "input_text") and isinstance(part.get("text"), str):
                            pos = part["text"].find(anchor)
                            if pos >= 0:
                                new_parts.append({**part, "text": part["text"][:pos] + self.PREFIX_END})
                                found = True
                                break
                        new_parts.append(part)
                    if found:
                        cut_msgs = list(messages[:idx]) + [{**messages[idx], "content": new_parts}]
                        head = self._head_prefix_ids(cut_msgs, tools, kwargs, strip_inkling_effort=True)
                        break
            if head is None:
                print("[strata] strata_pin.anchor not found in system prompt; using full system prefix", flush=True)
        if head is None:
            if sys_end == 0 and not tools:
                raise ValueError("strata_pin requires a system prompt or tools prefix")
            head = self._head_prefix_ids(messages[:sys_end], tools, kwargs, strip_inkling_effort=True)
        n = self._lcp_len(head, ids)
        if n < 1:
            raise ValueError("strata_pin produced an empty static prefix")
        return list(ids[:n])

    def _pin_file_path(self, name: str) -> str | None:
        if self.pin_dir or self.cache_dir:
            return None   # --pin-dir already configured on the engine
        d = self.default_pin_dir()
        if d is None:
            return None
        d.mkdir(parents=True, exist_ok=True)
        return str(d / f"{name}.bin")

    def _send_pin_cur(self, name: str, resident: str = "ram", path: str | None = None) -> dict:
        if hasattr(self.engine, "pin_cur"):
            return self.engine.pin_cur(name, resident=resident, path=path)
        if hasattr(self.engine, "session_file"):
            parts = [name, f"resident={resident}"]
            if path:
                parts.append(f"path={path}")
            return self.engine.session_file("pin_cur", " ".join(parts))
        raise ValueError("this engine does not support named prefix pinning (PIN_CUR)")

    def pin_prefix(self, name: str, prefix_ids: list[int], resident: str = "ram", cancel=None) -> dict:
        """Prefill `prefix_ids` and capture into named Host-RAM slot `name` (preemptible by interactive requests)."""

        class _CombinedCancel:
            _fast_poll = True

            def __init__(self, primary, preempt):
                self._primary, self._preempt = primary, preempt

            def is_set(self) -> bool:
                return (self._primary is not None and self._primary.is_set()) or self._preempt.is_set()

        with self._pin_lock:
            preempted = 0
            pin_path = self._pin_file_path(name)
            while True:
                if cancel is not None and cancel.is_set():
                    raise QueueCancelled("the client disconnected while waiting to pin prefix")
                with self.status_lock:
                    while self.real_requests_pending > 0:
                        if cancel is not None and cancel.is_set():
                            raise QueueCancelled("the client disconnected while waiting to pin prefix")
                        self.pin_idle_cond.wait(timeout=0.1)
                slot_wait = False
                with self.fifo:
                    if self.pin_preempt.is_set():
                        preempted += 1
                        continue
                    self.ensure_loaded()
                    if self.pin_preempt.is_set():
                        preempted += 1
                        continue
                    is_batch = bool(getattr(self.engine, "batch", 0))
                    ctl = getattr(self.engine, "ctl", None) if is_batch else None
                    with contextlib.ExitStack() as ctl_stack:
                        if ctl is not None:
                            got_ctl = False
                            while not got_ctl:
                                if cancel is not None and cancel.is_set():
                                    raise QueueCancelled("the client disconnected while waiting to pin prefix")
                                if self.pin_preempt.is_set():
                                    preempted += 1
                                    slot_wait = True
                                    break
                                got_ctl = ctl.acquire(timeout=0.1)
                            if not got_ctl:
                                continue
                            ctl_stack.callback(ctl.release)
                            self.engine._ctl_held = True
                            def _release_ctl_held(eng=self.engine):
                                eng._ctl_held = False
                            ctl_stack.callback(_release_ctl_held)
                            if self.pin_preempt.is_set():
                                preempted += 1
                                continue
                            slot_cv = getattr(self.engine, "slot_cv", None)
                            if slot_cv is not None:
                                with slot_cv:
                                    slot_wait = any(getattr(self.engine, "slot_busy", ()))
                            else:
                                slot_wait = any(getattr(self.engine, "slot_busy", ()))
                        if not slot_wait:
                            t0 = time.perf_counter()
                            warm_cancel = _CombinedCancel(cancel, self.pin_preempt)
                            gen = self.engine.generate(prefix_ids, 0, {}, warm_cancel, prefill_only=True)
                            try:
                                for _ in gen:
                                    if self.pin_preempt.is_set() or (cancel is not None and cancel.is_set()):
                                        break
                            finally:
                                gen.close()
                            if self.pin_preempt.is_set() and not (cancel is not None and cancel.is_set()):
                                preempted += 1
                                print(f"[strata] strata_pin '{name}': preempted by interactive request; retrying when idle",
                                      flush=True)
                                continue
                            if cancel is not None and cancel.is_set():
                                raise QueueCancelled("the client disconnected during prefix prefill")
                            last = dict(getattr(self.engine, "last", None) or {})
                            reused = int(last.get("reused") or 0)
                            prompt_ms = float(last.get("prompt_ms") or ((time.perf_counter() - t0) * 1000.0))
                            t_pin = time.perf_counter()
                            pin_res = self._send_pin_cur(name, resident=resident, path=pin_path)
                            pin_ms = float(pin_res.get("ms") or ((time.perf_counter() - t_pin) * 1000.0))
                            return {
                                "name": name,
                                "tokens": int(pin_res.get("tokens") or len(prefix_ids)),
                                "bytes": int(pin_res.get("bytes") or 0),
                                "resident": resident,
                                "cached_tokens": reused,
                                "prompt_tokens": len(prefix_ids),
                                "prompt_ms": round(prompt_ms, 1),
                                "pin_ms": round(pin_ms, 1),
                                "preempted": preempted,
                                "status": "pinned",
                            }
                if slot_wait:
                    time.sleep(0.02)

    def drop_embeddings(self) -> None:
        """Delete the combined image file prepare() wrote when no run() took it over (a run deletes its own as it
        ends): a request can end before its answer starts - its client gone, anything raised after prepare() - and
        then nothing else would.  The handler calls this when a request is done."""
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path is not None:
            if hasattr(path, "release"):
                path.release()
            else:
                Path(path).unlink(missing_ok=True)
        self.embeddings.hy4 = self._drop_hy4_images(getattr(self.embeddings, "hy4", None))

    @staticmethod
    def _drop_hy4_images(paths):
        """Delete the picture files of a Hy4-Flash request (the engine has read them by the end of the request)."""
        for p in paths or []:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass
        return None

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            (self.rate if rate is None else rate).append((time.time(), n))   # the live rate's window (RATE_WINDOW_S)
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0, st=None):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status if st is None else st)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
            print(f"[strata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])
            # #984: while a thinking budget applies, the thinking line shows it, not the request's max_tokens
            limit = (f"budget {s['thinking_budget']} (max {s.get('max_tokens')})"
                     if s["phase"] == "thinking" and s.get("thinking_budget") else f"max {s.get('max_tokens')}")
            print(f"[strata] {s['phase']}: {s['generated']} of {limit} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
            declared_only=False, deferred=False) -> Iterator[tuple[str, object]]:
        """The request's events (see _run); with "prevent_sleep" in the config, the PC stays awake while it runs or waits."""
        ka = self.keep_awake
        if ka is not None:
            ka.acquire()
        try:
            if not self.preserve_thinking:
                yield from self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred)
                return
            reasoning, text = [], []
            for kind, payload in self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, deferred):
                if kind == "event" and payload.kind in ("reasoning", "content"):
                    (reasoning if payload.kind == "reasoning" else text).append(payload.text or "")
                yield kind, payload
            self.remember_reasoning("".join(text), "".join(reasoning))
        finally:
            if ka is not None:
                ka.release()

    def remember_reasoning(self, text: str, reasoning: str):
        """#25: an answer's thinking, by its text, for a client that sends the answer back without it (the chat page,
        Open WebUI and VS Code's Copilot do): restore_reasoning() puts it back.  The last 512 answers with text."""
        key, reasoning = text.strip(), reasoning.strip()
        if not key or not reasoning:
            return
        self.reasoning_memory[key] = reasoning
        self.reasoning_memory.move_to_end(key)
        while len(self.reasoning_memory) > 512:
            self.reasoning_memory.popitem(last=False)

    def restore_reasoning(self, messages):
        """The earlier answers of `messages` with their thinking where the client left it out and this server wrote
        them (remember_reasoning())."""
        out = []
        for m in messages:
            text = m.get("content") if m.get("role") == "assistant" else None
            if (isinstance(text, str) and not m.get("reasoning_content") and "</think>" not in text
                    and text.strip() in self.reasoning_memory):
                m = {**m, "reasoning_content": self.reasoning_memory[text.strip()]}
            out.append(m)
        return out

    def _run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
             declared_only=False, deferred=False) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).
        `force` (forced_call): the opening of the call the reply must make - see prepare()."""
        # the model card's sampling for this thinking state, then the config's block, then the settings shared with
        # apps; the request's own fields win over all of them
        # #3354: when MTP drafting is active (has_mtp) and the request does not explicitly ask for sampling,
        # omitted sampling parameters remain greedy so MTP drafts are not silently disabled by model card defaults.
        mtp_greedy = self.has_mtp and not request_asks_sampling(sampling, self.shared, self.sampling_defaults)
        card = {} if mtp_greedy else model_card_sampling(
            self.model_arch, thinking,
            greedy=asks_greedy(sampling, self.shared, self.sampling_defaults),
        )
        defaults = {**card, **self.sampling_defaults, **self.shared}
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        # #123: read after the merge, so a budget shared through POST /settings is seen like the other keys
        budget = self.reasoning_budget(sampling) if thinking else None
        # Issue 16: a reply as long as the context has left (no max_tokens, or fit_max_tokens) was cut by the context,
        # not by a small cap the client chose, so it gets the answer room however short it is.  Flint in an agent
        # had 416 tokens left in a full 32K context, thought through all of them and gave no answer.
        ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)
        by_context = bool(max_new) and ctx > 0 and max_new >= ctx - CTX_SLACK - len(ids)
        if (thinking and not budget and self.answer_room and max_new
                and (max_new >= ANSWER_ROOM_MIN_CAP or by_context)):
            # 0.1.45: max_tokens counts the thinking too.  A client that caps the reply at 8192 (the desktop agent's
            # harness sends max_completion_tokens: 8192 on every request) and a task the model thinks long about got
            # the cut-off in the middle of the thinking and NO answer.  So thinking is closed early enough to leave
            # the answer its quarter of the cap (the budget's wrap-up: a short closing sentence, </think>, the answer).
            # A request with a budget of its own, or one that asked for fewer than ANSWER_ROOM_MIN_CAP tokens, is left
            # as it was.
            budget = max_new - min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if max_new <= 32768: print(f"[strata] thinking limited to {budget} of max_tokens {max_new} so the answer has room "
                  "(\"answer_room\": false in the config turns this off)", flush=True)
        if budget and max_new and max_new > 0:
            # #984: a budget at or near max_tokens never fires before the reply is cut off while still thinking, so
            # it has no answer.  Close the thinking early enough to leave room for one.
            reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if budget > max_new - reserve:
                print(f"[strata] thinking capped at {max_new - reserve} of max_tokens {max_new} to leave room for "
                      f"the answer (budget {budget})", flush=True)
                budget = max(1, max_new - reserve)
        opened = bool(self.think_open_ids) and ids[-len(self.think_open_ids):] == self.think_open_ids
        if self.text_open_ids:                          # Inkling 2: the prompt opened the reply's text block
            opened = ids[-len(self.text_open_ids):] == self.text_open_ids
        parser = self.parser_cls(thinking=thinking, tools=with_history_tools(tools, sampling), stream_tools=True,
                                 recover=self.tool_call_recovery, declared_only=declared_only,
                                 deferred=deferred or self.undeclared_tool_calls == "call",   # #4622: opt-in, as for a deferred tool
                                 call_format=self.call_format, opened=opened, compact_think=self.compact_think)
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        run_tok, run_len, repeated = None, 0, False     # #606: the current run of one repeated token
        thinking_n = 0                                  # tokens written while thinking (Responses' reasoning_tokens)
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        # the names the parser takes as declared: the request's tools and those its history called (#4663)
        declared = [t.get("name") for t in with_history_tools(tools, sampling) or []
                    if isinstance(t, dict) and isinstance(t.get("name"), str)]
        # (a): armed for a request with tools, on the template's own call form (the Qwen form; a JSON-form parser or another
        # family keeps sending the text as it is)
        hold = ToolMarkupHold(bool(self.tool_markup_retry and declared and self.family in (None, "qwen4")
                                   and self.parser_cls is OutputParser))
        parser_done, markup_retried = False, None

        def cut(evs):
            """The events with the answer's text cut at a stop string (OpenAI stop, Anthropic stop_sequences), then
            through the tool-markup hold (a)."""
            return hold.push(_cut(evs))

        def _cut(evs):
            if stops is None:
                return evs
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break                               # nothing after the stop string is sent
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event("content", text))
                    continue
                held = stops.flush()                    # a stop string does not run across a tool call or thinking
                if held:
                    out.append(Event("content", held))
                out.append(ev)
            return out
        forced_text = force                             # (a): the retry opens a forced call again (tool_choice)
        opening = []                                    # without thinking the prompt ends with the forced opening:
        if force and not thinking:                      # the parser reads it as if the model had written it
            opening, force = parser.feed(force), None
        tail = ""                                       # the last characters written (the newlines before a call)
        answered, close_retried = False, False          # #1053: content or a call came out; the thinking was closed
        nf_retried = False                              # #879: the request was sent again after non-finite logits
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        recovery_count, reasoning_text, repeat_coverage = 0, "", 0.0
        looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning that repeats whole passages
        raw_ids = []                                    # every generated id (STRATA_DEBUG: dump raw model text)
        admission_rejected = False                      # #3040: the engine's batch slots refused it before it read anything
        emb, self.embeddings.path = getattr(self.embeddings, "path", None), None   # this run's to delete now
        # strata-poly finds the images' rows by their token; the split engine knows its own (its parser refuses the key: tests/split/test_split_gen_keys.py)
        if emb and getattr(self.engine, "split_engine", False) is not True:
            sampling = {**(sampling or {}), "image_pad": self.embeddings.pad}
        self.warm_stop.set()                            # a warm read (start_warm()) gives way
        real_counted = False
        if self.warm_start and tools and not emb:
            self.keep_start(ids)
        img_keys, self.embeddings.keys = getattr(self.embeddings, "keys", None), None
        if emb and img_keys:
            sampling = {**(sampling or {}), "strata_img_keys": img_keys}   # #2228: sent beside the embeddings file
        hy4_images = getattr(self.embeddings, "hy4", None)                 # Hy4-Flash: the picture files of this request (kept until drop_embeddings)
        if hy4_images:
            sampling = {**(sampling or {}), "strata_hy4_images": list(hy4_images)}
        # Only a DONE line replaces engine.last, so a request that died, errored or was disconnected must not have
        # the PREVIOUS request's decode figures recorded as its own: each pass keeps its own DONE (a segment) if
        # one arrived.  A reasoning-budget continuation is another native generation, not another API request,
        # so the generated reasoning must not become this request's cached input (#615).
        segments = []
        timed_out = False
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        first_engine_token_s = None  # this request, from entering the engine queue; includes queue/prefill
        # #465: with "parallel" (the engine's batch slots) requests run at once: each keeps its own status and rate
        # window (self.status says busy while any runs); one at a time they are self.status / self.rate, as before
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=32) if par else self.rate
        request_id = uuid.uuid4().hex[:12]
        setattr(cancel, "_strata_request_id", request_id)
        deadline = time.monotonic() + self.queue_timeout_s if self.queue_timeout_s is not None else None
        if deadline is not None:
            setattr(cancel, "_strata_queue_deadline", deadline)
        def queue_started():
            with self.status_lock:
                row = self.terminal_requests.get(request_id)
                if row is not None and row["state"] != "reading":
                    row["state"] = "reading"
                    self._terminal_event_locked(request_id, "reading")
        setattr(cancel, "_strata_queue_started", queue_started)
        def replica_selected(index: int) -> None:
            with self.status_lock:
                row = self.terminal_requests.get(request_id)
                if row is not None:
                    row["replica"] = index
        setattr(cancel, "_strata_replica_selected", replica_selected)
        with self.status_lock:
            self.status["queued"] += 1
            self.terminal_requests[request_id] = {"id": request_id, "state": "queued",
                                                    "queued_at": time.time(), "admitted_at": None,
                                                    "prompt_tokens": len(ids)}
            self._terminal_event_locked(request_id, "queued")
        queued_counted = True
        try:
            with self.status_lock:
                self.real_requests_pending += 1
                self.pin_preempt.set()
            real_counted = True
            # --batch: the engine runs several requests at once (StrataEngine.generate_batched orders them)
            turn = contextlib.ExitStack()
            if not par:
                # #1619: a request waiting for the single turn sends a keep-alive every QUEUE_BEAT_S, so a client with
                # a stream idle timeout does not abort a healthy queued request (and its retry read the prompt again);
                # a client that left while queued gives its place up instead of taking the turn only to cancel there
                got = False
                while not got:
                    if cancel.is_set():
                        raise QueueCancelled("the client disconnected while waiting for the engine")
                    left = deadline - time.monotonic() if deadline is not None else QUEUE_BEAT_S
                    if left <= 0:
                        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                    got = self.fifo.acquire(timeout=min(QUEUE_BEAT_S, left))
                    if got:
                        if cancel.is_set():
                            self.fifo.release()
                            raise QueueCancelled("the client disconnected while waiting for the engine")
                        if deadline is not None and time.monotonic() >= deadline:
                            self.fifo.release()
                            raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
                        turn.callback(self.fifo.release)
                    else:
                        yield "ping", None
            with turn:
                try:
                    with self.status_lock:
                        if trace is not None:
                            trace["queue_s"] += round(time.perf_counter() - waiting, 3)
                            trace["state"] = "generating"
                        if not par:
                            self.status["queued"] -= 1
                            queued_counted = False
                            self.terminal_requests[request_id].update(state="admitted", admitted_at=time.time())
                            self._terminal_event_locked(request_id, "admitted")
                    # issue #27: it died in an earlier request (or was unloaded) - start it again instead of failing
                    # (parallel requests do not hold the fifo: one of them starts it, the others wait for that).
                    # #1603: a parallel request stays counted as queued until it is registered as running below -
                    # waiting here for the fifo (an image encode, a /v1/vram resize) left it neither - and one on a
                    # loaded engine has nothing to start, so it does not wait for the fifo at all
                    if not par:
                        self.ensure_loaded()
                    elif not (self.loaded() and not self._vision_down()):
                        with self._inference_fifo(deadline, cancel):
                            self.ensure_loaded()
                    with self.status_lock:
                        if par:
                            self.status["queued"] -= 1
                            queued_counted = False
                            self.terminal_requests[request_id].update(state="waiting", admitted_at=time.time())
                            self._terminal_event_locked(request_id, "admitted")
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                                  generated=0, started=time.time(), first_token=None, tool=None, tail="",
                                  max_tokens=max_new, reasoning_recoveries=0, thinking_budget=budget)
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()                    # the previous request's samples must not leak into this one
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    prompt, thought = ids, 0            # thought: the reasoning tokens so far (the budget's count)
                    # the engine stops at the budget itself (HOLD_KEY), when it can and </think> is one token: a --batch engine
                    # only when its slots say they hold too (READY holdb)
                    hold_end = None
                    if (budget and getattr(self.engine, "can_hold", False) is True
                            and (not getattr(self.engine, "batch", 0) or getattr(self.engine, "can_hold_batch", False) is True)
                            and getattr(self.engine, "split_engine", False) is not True
                            and getattr(self.engine, "hy4_engine", False) is not True     # (the split & Hy4 parsers refuse hold=)
                            and self.call_format != "inkling"):     # Inkling 2's thinking ends with no </think> to hold on
                        te = self.tok.encode(THINK_END, parse_special=True)
                        hold_end = te[0] if len(te) == 1 else None
                    for ev in opening:
                        yield "event", ev
                    while True:
                        segment_before = getattr(self.engine, "last", None)
                        segments_before = len(segments)     # (#879: a pass sent again leaves no segment)
                        held = hold_end is not None and budget is not None
                        if held:   # the reasoning tokens left before the budget (at least one: a cut not yet clean)
                            pass_sampling = {k: v for k, v in (sampling or {}).items() if k != HOLD_KEY}   # (a copy: the hold is this pass's own)
                            pass_sampling[HOLD_KEY] = (max(1, int(budget) - thought), int(hold_end))
                        elif sampling and HOLD_KEY in sampling:   # (never a client's: strip it from a copy)
                            pass_sampling = {k: v for k, v in sampling.items() if k != HOLD_KEY}
                        else:
                            pass_sampling = sampling   # no hold: the engine gets the caller's own sampler object, as before P2
                        gen = self.engine.generate(prompt, max_new - n, pass_sampling, cancel, embeddings=emb) if emb \
                            else self.engine.generate(prompt, max_new - n, pass_sampling, cancel)
                        recover_prompt = None
                        seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed
                        nonfinite = False               # #879: the engine ended this pass on non-finite logits
                        opens = False                   # the thinking is over: write the forced call's opening
                        try:
                            # A value the frontend holds back (a tool call's array or object argument is sent
                            # whole, once complete) can keep the stream silent for minutes while tokens are
                            # generated; a client's idle timeout then ends the request.  Send the same keep-alive
                            # the engine's heartbeat sends when nothing has gone out for KEEPALIVE_S.
                            last_out = time.perf_counter()
                            last_note_mono = last_out
                            last_print_pc = last_out
                            pending_note_evs = []
                            for t in gen:
                                if t is None:               # heartbeat while the engine is quiet
                                    if pending_note_evs or n > 0:
                                        self._note(n, pending_note_evs, st, rate)
                                        pending_note_evs.clear()
                                        last_note_mono = time.perf_counter()
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                    continue
                                n += 1
                                if first_engine_token_s is None:
                                    first_engine_token_s = round(time.perf_counter() - waiting, 3)
                                    with self.status_lock:
                                        row = self.terminal_requests.get(request_id)
                                        if row is not None:
                                            row["first_engine_token_s"] = first_engine_token_s
                                            self._terminal_event_locked(request_id, "first_token")
                                if trace is not None and trace["first_token_s"] is None:
                                    with self.status_lock:
                                        trace["first_token_s"] = round(time.perf_counter() - trace["_clock"], 3)
                                if t in self.stop_ids:
                                    if force and parser.state == "reasoning" and parser.buf == parser.think_end:
                                        opens = True    # #537: the held </think> was the end: the call opens there
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                thinking_n += parser.state in ("reasoning", "rcall")
                                run_len = run_len + 1 if t == run_tok else 1
                                run_tok = t
                                if self.repeat_stop_tokens and run_len >= self.repeat_stop_tokens:
                                    repeated = True     # #606: a degenerate output, not an answer: end it here
                                    break
                                piece = detok.push(t)
                                tail = (tail + piece)[-2:]
                                evs = cut(parser.feed(piece))
                                if evs:
                                    pending_note_evs.extend(evs)
                                now_pc = time.perf_counter()
                                if n <= 4 or (n & 15) == 0 or (evs and any(ev.kind in ("tool_start", "tool_call") for ev in evs)) or now_pc - last_note_mono >= 0.02:
                                    self._note(n, pending_note_evs, st, rate)
                                    pending_note_evs.clear()
                                    last_note_mono = now_pc
                                if now_pc - last_print_pc >= 1.0:
                                    last_print = self._progress(last_print, st=st)
                                    last_print_pc = now_pc
                                for ev in evs:
                                    if self.reasoning_loop_recovery and ev.kind == "reasoning":
                                        reasoning_text += ev.text or ""
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield "event", ev
                                if evs:
                                    last_out = now_pc
                                elif now_pc - last_out >= KEEPALIVE_S:
                                    last_out = now_pc
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                    break
                                if (self.reasoning_loop_recovery and not recovery_count and parser.state == "reasoning"
                                        and n >= next_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                    if repeat_coverage >= LOOP_COVERAGE:
                                        if self.reasoning_loop_recovery == "stop":
                                            looped = True        # #728: end the reply here, as for a repeated token
                                            break
                                        if not emb:              # "recover": not for a request with pictures
                                            recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                            if recover_prompt is not None:
                                                break
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    # at a clean point: no tag held back, no character split across tokens
                                    if thought >= budget and parser.clean and not detok.pending():
                                        wrap = True
                                        break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif parser.state == "content" and parser.clean and not detok.pending():
                                        opens = True
                                        break
                        except EngineNonFinite:
                            nonfinite = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except QueueWaitExpired:
                            finish = "error"
                            timed_out = True
                            raise
                        except ValueError as e:             # the engine's ERR line (it may have ended after it)
                            finish = "error"
                            print(f"[strata] the engine reported an error: {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away: an engine that never acknowledges
                            leaving = True                  # the STOP below is ended, but no error replaces this
                            raise
                        finally:
                            if pending_note_evs or n > 0:
                                self._note(n, pending_note_evs, st, rate)
                                pending_note_evs.clear()
                            try:
                                gen.close()             # STOP+drain to THIS request's DONE while still holding the
                                #                         fifo, so a stop-token break can't leave the shared engine
                                #                         queue mid-drain for the next request to read as its own DONE
                            except EngineSilent as e:   # #481: the STOP was never acknowledged: the engine is ended
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                            segment_done = getattr(self.engine, "last", None)
                            if segment_done is not None and segment_done is not segment_before:
                                segments.append(dict(segment_done))
                        if nonfinite and not cancel.is_set():
                            # #879: the engine emitted none of the poisoned window's tokens and reads its next prompt
                            # from token 0.  Nothing sent yet: the same request once more, unseen by the client
                            if n == 0 and not nf_retried:
                                nf_retried = True
                                # the retry reads from token 0: its DONE, not this one's, says what was reused
                                del segments[segments_before:]
                                print("[strata] the engine's logits became non-finite before the first token (#879); it "
                                      "dropped its cached state: sending the request again once", flush=True)
                                continue
                            if n == 0:
                                finish = "error"
                                print("[strata] the engine's logits became non-finite again on the retry (#879): the "
                                      "request ends with an error", flush=True)
                                raise EngineNonFinite("the model's output became non-finite (NaN) twice in a row "
                                                      "(#879); the engine has dropped its cached state - send the "
                                                      "request again")
                            print(f"[strata] the engine's logits became non-finite after {n} tokens (#879): the reply "
                                  "ends here as \"length\"; the engine dropped its cached state, so the next request "
                                  "reads its prompt from the start", flush=True)
                            finish = "length"
                            break
                        if recover_prompt is not None and not cancel.is_set() and n < max_new:
                            recovery_count += 1
                            # Only the two settings that keep the same words coming are raised (temperature to at
                            # least 1.0, presence penalty to at least 1.5): a client's top_p and top_k are never
                            # touched, and its own request dict is copied, not changed.
                            want = (max(1.0, float((sampling or {}).get("temperature") or 0)),
                                    max(1.5, float((sampling or {}).get("presence_penalty") or 0)))
                            if want != tuple(float((sampling or {}).get(k) or 0)
                                             for k in ("temperature", "presence_penalty")):
                                sampling = {**(sampling or {}), "temperature": want[0], "presence_penalty": want[1]}
                            prompt = recover_prompt
                            with self.status_lock:
                                st["reasoning_recoveries"] = recovery_count
                            if trace is not None:
                                trace["reasoning_recoveries"] = recovery_count
                                trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                            print(f"[strata] repeated reasoning detected at {n} tokens "
                                  f"(coverage={repeat_coverage:.3f}); resuming the same output with the low-effort "
                                  "instruction (reasoning_loop_recovery)", flush=True)
                            continue
                        if (self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                                and not answered and not wrap and not opens and parser.state == "reasoning"
                                and parser.buf != parser.think_end  # #537: not after a held </think>, the end
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # #1053: the model wrote its reasoning and stopped before </think>: the client would get
                            # an empty answer.  Close the thinking once and let it answer.
                            close_retried = True
                            extra = self.tok.encode(closed_with(REASONING_CLOSE, parser.think_end,
                                                                compact=self.compact_think), parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[strata] the reply ended inside its thinking with no answer: closing the "
                                      "thinking once and continuing (reasoning_close_retry)", flush=True)
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    thinking_n += parser.state in ("reasoning", "rcall")
                                    evs = cut(parser.feed(detok.push(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                                prompt = prompt + seg + extra
                                finish = "length"
                                continue
                        if (held and not (wrap or opens) and not cancel.is_set() and finish != "stop" and not repeated
                                and not looped and n < max_new and segments and segments[-1].get("finish") == "hold"
                                and len(segments) > segments_before):
                            # the engine stopped at the hold but the cut is not clean yet (a character split across
                            # tokens, a tag held back) or the reasoning count is short: on from the live session
                            prompt = prompt + seg
                            continue
                        if (hold.armed and not hold.calls and finish == "stop" and not (wrap or opens)
                                and not cancel.is_set() and not repeated and not looped and parser.state != "reasoning"
                                and (stops is None or (stops.hit is None and not stops.held))):
                            # (a): the model stopped (a request with tools).  Read the rest of its output here, as the
                            # end would: a call that is whole there goes out as one; when the reply ends in tool-call
                            # markup that is no call (held back, not sent), it is written again once
                            for ev in cut(parser.finish("stop")):
                                yield "event", ev
                            parser_done = True
                            dead = dead_markup_tail(hold.text) if hold.held and not hold.calls else None
                            if dead is not None:
                                names = [x for x in markup_names(hold.text) if x not in declared]
                                kind = "rejected" if names else dead[1]
                                near = closest_declared(names[0], declared) if names else None
                                note = tool_retry_note(kind, names[:3], declared, near)
                                think_off = "<think></think>" if self.compact_think else "<think>\n\n</think>\n\n"
                                extra = self.tok.encode(IM_END + "\n<|im_start|>user\n" + note + IM_END
                                                        + "\n<|im_start|>assistant\n" + think_off
                                                        + (forced_text or ""), parse_special=True)
                                if max_new - n - len(extra) >= TOOL_RETRY_MIN_ROOM:
                                    dropped = hold.drop()
                                    hold.armed = False          # one retry: its own reply goes out as it is written
                                    markup_retried = {"reason": kind, "chars": len(dropped), "names": names[:3]}
                                    with self.status_lock:
                                        t = self.totals
                                        t["tool_markup_retries"] = t.get("tool_markup_retries", 0) + 1
                                        t["tool_calls_unread"] = t.get("tool_calls_unread", 0) + parser.unread
                                    print(f"[strata] the reply ended in tool-call markup that is no call ({kind}"
                                          + (f": {', '.join(names[:3])}" if names else "") + (f", closest declared "
                                          f"{near}" if near else "") + f"; {len(dropped)} characters held back): writing "
                                          "the reply's end again once (STRATA_TOOL_MARKUP_RETRY=0 turns this off)",
                                          flush=True)
                                    max_new -= len(extra)       # the note is prompt: the reply keeps inside the context
                                    prompt = prompt + seg + extra
                                    parser = self.parser_cls(thinking=False, tools=with_history_tools(tools, sampling),
                                                             stream_tools=True, recover=self.tool_call_recovery,
                                                             declared_only=declared_only,
                                                             deferred=deferred or self.undeclared_tool_calls == "call",
                                                             call_format=self.call_format,
                                                             compact_think=self.compact_think)
                                    detok, tail, parser_done, force, budget = Detokenizer(self.tok), "", False, None, None
                                    if forced_text:     # a forced call (tool_choice): its opening again, read as
                                        for ev in cut(parser.feed(forced_text)):     # if the model had written it
                                            yield "event", ev
                                    finish = "length"
                                    continue
                            break
                        if not (wrap or opens) or cancel.is_set():
                            break
                        # #123: the thinking reached reasoning_budget_tokens.  Close it the way the model would (a
                        # short wrap-up and </think>) and let it answer: the next pass's prompt is this one plus what
                        # was generated plus the wrap-up, so the engine continues from the prefix it already holds.
                        # A forced call (tool_choice) is opened the same way: after the wrap-up, or where the
                        # thinking ended, after the blank line the template puts before a call.
                        if wrap:
                            budget = st["thinking_budget"] = None
                            if self.call_format == "inkling":
                                # #273: Inkling 2's thinking is a block of its own.  End it as the model does and open
                                # the next one, whose kind (text, or a call's tool name) the model writes; a forced
                                # call's opening starts with that INK_MSG itself.
                                text = (REASONING_WRAP_UP.partition("\n" + THINK_END)[0] + INK_END
                                        + (force or INK_MSG))
                            else:
                                text = closed_with(REASONING_WRAP_UP, parser.think_end,
                                                   compact=self.compact_think) + (force or "")
                        elif self.call_format == "inkling":     # a block of its own: no blank line before it
                            text = force
                        else:
                            text = "\n" * (2 - (len(tail) - len(tail.rstrip("\n")))) + force
                        force = None
                        extra = self.tok.encode(text, parse_special=True)
                        if max_new - n - len(extra) < 1:
                            break                       # no room left to answer: "length", as without a budget
                        if wrap:
                            print(f"[strata] thinking budget reached ({thought} tokens): wrapping up the thinking",
                                  flush=True)
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state in ("reasoning", "rcall")
                            evs = cut(parser.feed(detok.push(t)))
                            self._note(n, evs, st, rate)
                            for ev in evs:
                                yield "event", ev
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        prompt = prompt + seg + extra
                    if cancel.is_set():
                        finish = "cancel"
                    elif looped:
                        print(f"[strata] the thinking repeated the same passages (coverage={repeat_coverage:.3f}) at "
                              f"{n} tokens: ended as \"length\" (reasoning_loop_recovery: \"stop\" in "
                              "strata-<model>.json; remove it to turn this off)", flush=True)
                    elif repeated:
                        print(f"[strata] the reply repeated one token ({self.tok.decode([run_tok])!r}) "
                              f"{run_len} times in a row: ended as \"length\" (repeat_stop_tokens in "
                              "strata-<model>.json; 0 turns this off). If a new request with a short prompt does the "
                              "same, restart the server and report it (#606)", flush=True)
                except GpuBusy:
                    # #3040 (PR #5044's approach): a batch engine can use up its BGEN retries before it has admitted this
                    # request.  The monitor keeps an error row, but it is not a completed generation: no prompt tokens
                    # and no part in the totals or latencies.  A continuation after native work keeps the old accounting.
                    if not segments and n == 0:
                        admission_rejected = True
                        finish = "error"
                    raise
                except GeneratorExit:                   # the client disconnected mid-stream
                    finish = "disconnect"
                    raise
                finally:
                    # #266: settle this request's status, history and totals while still holding the fifo: once
                    # it is released the next request sets its own status, which this must not record or clear
                    with self.status_lock:
                        if st.get("busy") and not timed_out:
                            last = request_stats(segments)          # only this request's own DONEs count
                            started = st.get("started", time.time())
                            cvec = (getattr(self.engine, "info", {}) or {}).get("cvec", 0)
                            loaded = str(cvec) not in ("0", "", "None")
                            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                            # #588: the share the GPU read over PCIe (--pcie-frac) or another GPU computed - not in
                            # the hit rate's lookups, which is the VRAM share of the rest (None: an older engine)
                            routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
                            pcie_share = round(last["offloaded"] / routed, 3) \
                                if last.get("offloaded") is not None and routed else None
                            seen = 0 if admission_rejected else prompt_tokens_seen(len(ids), last)   # #471: < len(ids) when cancelled mid-read; #3040
                            self.history.append({
                                "id": request_id,
                                "projection": (sampling or {}).get("experimental_speed_projection") is not False
                                if loaded else None,
                                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                                "gen": getattr(self.engine, "gen", None),       # #4636: the engine process this record is from
                                "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                                "first_engine_token_s": first_engine_token_s,
                                # the request's whole prompt, and the tokens read of it (None: an older engine)
                                "prompt_total": len(ids), "prompt_read": last.get("prompt_read"),
                                "reasoning_recoveries": recovery_count,
                                "reasoning_repeat_coverage": round(repeat_coverage, 3),
                                "engine_generated": last.get("generated"),
                                "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                                if n and (last.get("generated") or 0) >= 2 and last.get("decode_ms") else None,
                                "hit_rate": hit_rate, "pcie_share": pcie_share, "ram_blobs": last.get("ram_blobs"),
                                "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),
                                # #457: the speculative drafts from the DONE line (None: the engine did not say)
                                "drafts_offered": last.get("drafts_offered"),
                                "drafts_accepted": last.get("drafts_accepted")})
                            if not admission_rejected:                  # #3040: a refused admission did no work
                                t = self.totals
                                t["requests"] += 1
                                t["prompt_tokens"] += seen
                                t["reused"] += last.get("reused") or 0
                                t["output_tokens"] += n
                                t["prompt_ms"] += last.get("prompt_ms") or 0.0
                                t["decode_ms"] += last.get("decode_ms") or 0.0
                                t["drafts_offered"] += last.get("drafts_offered") or 0
                                t["drafts_accepted"] += last.get("drafts_accepted") or 0
                                ft0 = st.get("first_token")             # this request's own (#465: one per request)
                                self.latencies.observe(ft0 - started if ft0 else None, n,
                                                       (last.get("decode_ms") or 0.0) / 1000, time.time() - started)
                                fresh = getattr(self.engine, "last", None)
                                if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                                    timings = request_timings(seen, n, last)
                                    self.last_timings = dict(timings, at=int(time.time())) if timings else None
                            self.last_request_at = time.time()
                            now = time.time()
                            el = now - st.get("started", now)
                            ft = st.get("first_token")
                            rate = answer_speed(last, n, now - ft if ft else None)
                            hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                            if hit_msg and pcie_share:
                                hit_msg += f" (+{pcie_share*100:.1f}% of the routed experts over PCIe)"
                            rate_txt = f"{rate:.1f} tok/s" if rate is not None else "no speed"
                            print(f"[strata] done: {n} tokens in {el:.0f} s ({rate_txt}) "
                                  f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                            if finish == "length" and parser.state in ("reasoning", "rcall") and by_context:
                                print(f"[strata] the reply reached the end of the context while still thinking, so it "
                                      f"has no answer: only {max_new} tokens were left of the {ctx}. A larger "
                                      "--max-context in strata-<model>.json, or \"drop_oldest\": true there, leaves "
                                      "room for the conversation to go on", flush=True)
                            elif finish == "length" and parser.state in ("reasoning", "rcall"):   # #530
                                print("[strata] the reply reached max tokens while still thinking, so it has no "
                                      "answer: a thinking budget (reasoning_budget_tokens, in the request or in "
                                      "strata-<model>.json for every request) leaves room to answer", flush=True)
                            if os.environ.get("STRATA_DEBUG") and raw_ids:
                                print(f"[strata] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                                print(f"[strata] raw ids: {list(raw_ids)}", flush=True)
                        st["busy"] = False
                        st.pop("tail", None)                     # #212: the answer's end is not kept once it is done
                        st.pop("tool", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:              # the newest request still running
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
                                self.status.pop("tool", None)
        except QueueCancelled:
            finish = "cancel"
            yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                           "reasoning_tokens": 0, "reasoning_recoveries": 0}
            return
        except QueueWaitExpired:
            finish = "timeout"
            with self.status_lock:
                self.queue_timeouts += 1
            raise
        except Exception:
            finish = "error"
            raise
        finally:
            with self.status_lock:
                if real_counted:
                    self.real_requests_pending = max(0, self.real_requests_pending - 1)
                    if self.real_requests_pending == 0:
                        self.pin_preempt.clear()
                        self.pin_idle_cond.notify_all()
                if queued_counted:
                    self.status["queued"] -= 1
                self.terminal_requests.pop(request_id, None)
                event = {"stop": "finished", "length": "finished", "cancel": "cancelled",
                         "disconnect": "disconnected", "timeout": "timeout", "error": "error"}.get(finish, "error")
                self._terminal_event_locked(request_id, event, finish)
            if emb:
                if hasattr(emb, "release"):
                    emb.release()
                else:
                    Path(emb).unlink(missing_ok=True)
        if not parser_done:
            for ev in cut(parser.finish(finish)):
                yield "event", ev
        for ev in hold.release():                   # no retry (or its reply): the held text goes out as it is
            yield "event", ev
        hold.armed = False
        if parser.rescued or parser.refused:
            self.totals["tool_calls_from_reasoning"] = self.totals.get("tool_calls_from_reasoning", 0) + parser.rescued
            print(f"[strata] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept as "
                  f"reasoning (quoted, or the turn did not end on a stop)", flush=True)
        if getattr(parser, "stray_think", 0):
            # #4077: the model wrote a closing think tag while thinking; the reasoning after it was sent as the answer
            self.totals["stray_think_closers"] = self.totals.get("stray_think_closers", 0) + parser.stray_think
            print(f"[strata] {parser.stray_think} extra closing think tag(s) in the answer were dropped (the model wrote one "
                  "while thinking, so the rest of its reasoning went out as the answer; a call after it still counts)", flush=True)
        if getattr(parser, "notes", None):
            self.totals["tool_args_repaired"] = self.totals.get("tool_args_repaired", 0) + len(parser.notes)
            print(f"[strata] {len(parser.notes)} tool call argument(s) repaired: {'; '.join(sorted(set(parser.notes)))}", flush=True)
        rejected = []
        if parser.unread:
            named = getattr(parser, "unread_names", None)
            print(f"[strata] {parser.unread} <tool_call> block(s) in the answer did not read as a call of a declared "
                  "tool and went back as text (a name the request did not declare, or a form the template does "
                  "not use)" + (f"; the names the model wrote: {', '.join(named)}" if named else "")
                  + "; the response carries them as strata_rejected_tool_calls, /metrics counts them", flush=True)
            with self.status_lock:
                self.totals["tool_calls_unread"] = self.totals.get("tool_calls_unread", 0) + parser.unread
            # #3796: the same names for the client (a machine-readable marker next to the text, which stays as the model wrote it)
            # #5904 / #5933 / #4622: plus the declared tool the name comes closest to, as a hint for the client or the
            # model's next turn.  Only a hint: the call is not run under that name (a guessed tool is a safety risk;
            # "undeclared_tool_calls": "call" stays the only way to run an undeclared call)
            rejected = []
            for nm in named or []:
                entry = {"name": nm, "reason": "undeclared"}
                near = closest_declared(nm, declared)
                if near:
                    entry["closest_declared"] = near
                rejected.append(entry)
        if stops is not None and stops.hit is None and stops.held:
            # the held tail was not a stop string after all
            for ev in hold.push([Event("content", stops.flush())]):
                yield "event", ev
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n,
                "reasoning_recoveries": recovery_count}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
            if finish == "length":
                # #4035: the stop string was found and cut from the answer, so the answer ended at it: "stop", not the token cap that fell on the
                # same token (the Anthropic route already says stop_sequence)
                done["finish"] = "stop"
        if rejected:
            done["rejected_tool_calls"] = rejected
        if markup_retried is not None:
            done["tool_markup_retry"] = markup_retried
        if declared:
            # strata_unread_tool_markup (GUI-C-1116 reads it): the reply the client got ends in tool-call markup that is
            # no call and is not one of strata_rejected_tool_calls' (a declared name's block that does not read, a cut one)
            text = hold.reply_text()
            tail_markup = dead_markup_tail(text)
            if tail_markup is not None:
                said = {e["name"] for e in rejected}
                if not said.intersection(markup_names(text[tail_markup[0]:])):
                    done["unread_tool_markup"] = {"reason": tail_markup[1], "chars": len(text) - tail_markup[0]}
            if "unread_tool_markup" not in done and hold.started - hold.finished and finish != "cancel" and not cancel.is_set():
                # a call the model had started (tool_start and argument pieces were sent) and the output ended inside - max tokens, or a
                # stop in the middle of it: no tool_call follows and no markup is in the answer's text to find above.  The client still
                # hears that the call was cut (chars 0: it is not in the text); the server's own retry (finish "stop", no call started)
                # never ran for it, and a cut by max tokens would only meet the same cap again.
                done["unread_tool_markup"] = {"reason": "cut_off", "chars": 0}
        yield "done", done


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set STRATA_DEBUG=1 to enable."""
    if not os.environ.get("STRATA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[strata] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round. After the last tool round, one final
    reply uses the results already obtained, with no tools offered or executed.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    finalizing = False
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel, declared_only=True):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and not finalizing and done["finish"] == "stop" and not cancel.is_set()
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[strata] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r.get("model_content", r["text"]) if svc.has_vision() else r["text"])
            yield "mcp", {"event": "result", "id": c.id,
                          **({"images": r["images"], "vision": svc.has_vision()} if r.get("images") else {}),
                          **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        if rounds >= max_rounds:
            finalizing = True
            tools = None
            system_end = next((index for index, message in enumerate(messages)
                               if message.get("role") not in ("system", "developer")), len(messages))
            messages.insert(system_end, {"role": "system", "content":
                f"The tool-use limit of {max_rounds} rounds has been reached. No tools are available for this final "
                "reply. Answer the user's original request in their language using the results already obtained. "
                "Explain any gaps in the available evidence. Do not request or emit further tool calls."})
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
        try:
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel)
        except ClientGone:                                      # #1999: the client left while a picture was prepared
            done = {**done, "finish": "cancel"}
            break
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI


def prompt_progress(svc: Service):
    """The last PP line as llama.cpp's `prompt_progress`, so a client written for llama.cpp reads both servers: the
    same four fields, `time_ms` elapsed since prompt reading started, and `processed` counting from token 0 so that a
    client takes the reused prefix out with `cache` (llama.cpp's rule: the timed progress is
    `(processed-cache)/(total-cache)`).  None when there is nothing to say: no PP yet, or the line that says the prompt
    is read.  An engine too old to print RESUME gives `cache` 0, which only makes a reused prefix count as work."""
    engine = svc.engine
    if getattr(engine, "batch", 0):      # --batch: the engine's progress is one global line, not this request's
        return None
    progress = getattr(engine, "progress", None)
    if not progress:
        return None
    read, total = progress
    if total <= 0 or total - read <= PP_DONE_TAIL:
        return None
    return {"total": int(total), "cache": int(getattr(engine, "reused", 0) or 0), "processed": int(read),
            "time_ms": int(getattr(engine, "progress_ms", 0) or 0)}


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which a client that asked for the tools reads.  `force`: see Service.run."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model_for(req)
    # llama.cpp's flag, and its default: a client that wants prompt progress asks for it, and nothing changes for one
    # that does not.  PolyStrata already sends a keep-alive comment on every PP line, so this only fills that line in.
    want_progress = bool(req.get("return_progress"))

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    # #2391: the role-only chunk goes out right before the first data chunk, not before the prompt is read: a client
    # that times the first data chunk (llama-benchy's TTFR / est_ppt) would otherwise see a prefill of ~0 ms.  vLLM
    # and llama.cpp send it with the engine's first output too.  The keep-alive comments are not data and go first.
    opened = False

    def first():
        nonlocal opened
        if opened:
            return ()
        opened = True
        return (chunk({"role": "assistant", "content": ""}),)

    lp = LogprobEntries(svc, allowed_ids(req), cancel) if top_logprobs(req) is not None else None

    def with_lp(c, key):
        got = lp.spell(svc.engine, c["choices"][0]["delta"][key]) if lp is not None else None
        if got:
            c["choices"][0]["logprobs"] = {key: got}
        return c
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came (#211)
    answered_done = False                          # the run's own end (its "done" event) arrived
    born = getattr(svc.engine, "gen", None)        # the engine process this request is on (read again with every event: a start inside the run is its own)
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True):
        born = getattr(svc.engine, "gen", born)
        if kind == "ping":
            # a PP line: the prompt is being read and there is nothing to say yet.  It used to be only the SSE comment;
            # now it carries the progress when the client asked, and stays the comment when there is nothing to report.
            pp = prompt_progress(svc) if want_progress else None
            if pp is not None:
                yield from first()
            yield None if pp is None else {**chunk({}), "prompt_progress": pp}
        elif kind == "mcp":
            yield from first()
            c = chunk({})
            c["strata_mcp"] = x
            yield c
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield from first()
                yield with_lp(chunk({"reasoning_content": ev.text}), "reasoning_content")
            elif ev.kind == "content" and ev.text:
                yield from first()
                yield with_lp(chunk({"content": ev.text}), "content")
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name, "arguments": ""}}]})
            elif ev.kind == "tool_args":
                yield from first()
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                yield from first()
                yield chunk({"tool_calls": [{"index": calls, "id": ev.call.id, "type": "function",
                                             "function": {"name": ev.call.name,
                                                          "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}}]})
                calls += 1
        else:
            answered_done = True
            # a streamed call without its final tool_call is one the output ended inside: not "tool_calls" (#211)
            yield from first()                     # an empty answer still opens with the role
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            if x.get("rejected_tool_calls"):
                last["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796: only when a call was refused as undeclared
            if x.get("unread_tool_markup"):
                last["strata_unread_tool_markup"] = x["unread_tool_markup"]
            yield last
    if not answered_done and not cancel.is_set():
        # Every admitted request ends with a "done" event that carries its finish reason. A run that simply stopped (a 200 with one chunk and no
        # finish_reason, in 0.2 s, while the engine never logged the request: #3961) used to read to the client as an empty answer that worked, and
        # /health stayed ok. It is an error now, counted in the log, so a client's retry can tell it from an answer.
        print("[strata] a request ended without an answer and without a finish reason; it is answered as an error", flush=True)
        # the engine is ended so "the next request restarts it" is true - but only that engine process, and only while nobody is on it (the turn is taken
        # without waiting): this runs after the run released its turn, and a request admitted since must not be killed by it
        ended = svc.end_engine_if_unchanged(born)
        lost = EngineDied("the engine ended the request without an answer")
        lost.restarts = bool(ended)                 # "the next request restarts it" only where the engine really was ended (not with batch slots, replicas, another request on it)
        raise lost


def structured_chunks(chunks, validator):
    """Buffer structured streams so a client never receives unvalidated content.  A turn that calls a tool is not the
    final answer: from its first call on, what was held goes out as it is and the rest streams unchecked, as
    /v1/responses does."""
    buffered = []
    heartbeat = time.monotonic()
    try:
        for chunk in chunks:
            if buffered is None:
                yield chunk
                continue
            progress = chunk is not None and "prompt_progress" in chunk
            if chunk is not None and not progress and (chunk.get("choices") or [{}])[0].get("delta", {}).get("tool_calls"):
                yield from buffered
                yield chunk
                buffered = None
                continue
            if chunk is not None and not progress:
                buffered.append(chunk)      # a progress chunk carries no content: there is nothing in it to validate
            if chunk is None or progress or time.monotonic() - heartbeat >= 1:
                heartbeat = time.monotonic()
                yield chunk if progress else None
        if buffered is None:
            return
        result = openai_collect(buffered)
        choice = result["choices"][0]
        content = validated_json(choice["message"]["content"], validator, choice["finish_reason"])
        # logprobs: the entries spell what the model wrote, which this function replaces with the
        # canonical JSON.  `_structured_logprobs` gives back the form the tokens spell, or None.
        content, logprobs = _structured_logprobs(choice, content)
        yield buffered[0]
        delta = {"content": content}
        if choice["message"].get("reasoning_content"):
            delta["reasoning_content"] = choice["message"]["reasoning_content"]
        piece = {"index": 0, "delta": delta, "finish_reason": None}
        if logprobs:
            piece["logprobs"] = logprobs
        yield {**buffered[0], "choices": [piece]}
        end = buffered[-1]
        if end["choices"][0].get("logprobs"):
            # those entries went out in the piece above (or were dropped with it): the closing
            # chunk must not carry a second copy
            end = {**end, "choices": [{k: v for k, v in end["choices"][0].items() if k != "logprobs"}]}
        yield end
    finally:
        chunks.close()


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, deferred=False, note=None):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model_for(req), "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came (#211)
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, declared_only=True,
                           deferred=deferred):
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if note is not None and x.get("timings"):
                note(timings=x["timings"])          # the monitor's speed: Anthropic's events have no field for it
            if open_kind is not None:
                yield close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts (message_start could only say the whole prompt): what was read now stays for the next
            # request, a cache write; input_tokens keeps the last token, as 0 makes Claude Code count the prompt twice (#1013)
            reused = max(0, min(x.get("reused") or 0, len(ids) - 1))
            read_now = len(ids) - reused
            delta_event = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                           "usage": {"input_tokens": 1, "cache_creation_input_tokens": read_now - 1,
                                     "cache_read_input_tokens": reused, "output_tokens": x["completion_tokens"]}}
            if x.get("rejected_tool_calls"):
                delta_event["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796
            if x.get("unread_tool_markup"):
                delta_event["strata_unread_tool_markup"] = x["unread_tool_markup"]
            yield "message_delta", delta_event
            yield "message_stop", {"type": "message_stop"}


# ------------------------------------------------------------------------------------------------ HTTP
CHUNKED_BODY_MAX = 256 << 20                # #893: the most a Transfer-Encoding: chunked body may hold (read into memory)


def body_limit() -> int:
    """The most a request body may hold, in bytes (read into memory): 256 MiB, which is a million-token conversation
    with room to spare; STRATA_MAX_BODY_MIB changes it (0 or an unreadable value: the default).  A larger one is
    answered 413 before it is read (a Content-Length of 10 TB used to be read until the client gave up)."""
    try:
        mib = int(os.environ.get("STRATA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        timeout = PEER_STALL_S
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        record = None                                       # #332: this request's monitor record, if kept
        watch_done = None                                   # #430 #431: stops this request's disconnect watcher
        cancel = None                                       # set when this request's client hangs up (_watch_client)
        held = None                                         # #38: what the request holds until it ends (its model)
        cancel_event = None                                 # active generation owned by this handler
        body_read = False                                   # whether a handler took this request's body
        _sse_chunked = False
        _conn_header_sent = False
        _is_chunked = False
        _content_length = 0
        DRAIN_SECONDS = 5                                   # the longest an unread body is read and dropped

        def log_message(self, fmt, *args):
            pass

        def handle_one_request(self):
            self.answer_started = False
            self.body_read = False
            self.record = None
            self.watch_done = None
            self.cancel = None
            self.cancel_event = None
            self.held = contextlib.ExitStack()
            self._sse_chunked = False
            self._conn_header_sent = False
            self._is_chunked = False
            self._content_length = 0
            try:
                self.connection.settimeout(self.timeout)
            except OSError:
                pass
            try:
                super().handle_one_request()
            finally:
                self._drain_body()
                try:
                    self.connection.settimeout(self.timeout)
                except OSError:
                    pass

        def send_response_only(self, code, message=None):
            if getattr(self, "request_version", "") == "HTTP/1.0":
                orig = self.protocol_version
                self.protocol_version = "HTTP/1.0"
                try:
                    super().send_response_only(code, message)
                finally:
                    self.protocol_version = orig
                return
            super().send_response_only(code, message)

        def send_header(self, keyword, value):
            if keyword.lower() == "connection":
                self._conn_header_sent = True
            super().send_header(keyword, value)

        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)

        def send_error(self, code, message=None, explain=None):
            self.close_connection = True
            super().send_error(code, message, explain)

        def _chunked(self) -> bool:
            """#893: a body sent as Transfer-Encoding: chunked (a relay or proxy that does not buffer it).  By RFC 9112
            it wins over a Content-Length."""
            return bool(getattr(self, "_is_chunked", False))

        def _validate_framing(self) -> bool:
            """RFC 9112 §6.1 / §6.3 framing validation via get_all() to prevent HTTP/1.1 keep-alive smuggling."""
            te_raw = self.headers.get_all("Transfer-Encoding") or []
            cl_raw = self.headers.get_all("Content-Length") or []
            if te_raw:
                tokens = [t.strip().lower() for h in te_raw for t in h.split(",")]
                if len(te_raw) > 1 or not tokens or any(not p for p in tokens):
                    self.close_connection = True
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "malformed or duplicate Transfer-Encoding"}})
                    return False
                if tokens != ["chunked"]:
                    code = 501 if any(p != "chunked" for p in tokens) else 400
                    self.close_connection = True
                    self._json(code, {"error": {"type": "invalid_request_error", "message": "unsupported Transfer-Encoding"}})
                    return False
            cl_val = 0
            if cl_raw:
                cl_tokens = [t.strip() for h in cl_raw for t in h.split(",")]
                if not cl_tokens or any((not t or not t.isascii() or not t.isdigit()) for t in cl_tokens):
                    self.close_connection = True
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "invalid Content-Length"}})
                    return False
                cl_vals = [int(t) for t in cl_tokens]
                if len(set(cl_vals)) != 1:
                    self.close_connection = True
                    self._json(400, {"error": {"type": "invalid_request_error", "message": "conflicting Content-Length headers"}})
                    return False
                cl_val = cl_vals[0]
            if te_raw and cl_raw and not self.close_connection:
                self.close_connection = True
                self._json(400, {"error": {"type": "invalid_request_error", "message": "conflicting Transfer-Encoding and Content-Length"}})
                return False
            self._is_chunked = bool(te_raw)
            self._content_length = 0 if te_raw else cl_val
            return True

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None) -> bytes:
            """Decode a chunked body: at most `limit` bytes (BadBody 413 beyond it - the size is checked before a chunk
            is read, so a huge announced chunk is never allocated), BadBody 400 for a malformed one.  keep=False reads
            and drops it (the drain); `deadline` (monotonic) ends the read early."""
            parts, total = [], 0
            try:
                while True:
                    if deadline is not None:
                        wait = deadline - time.monotonic()
                        if wait <= 0:
                            self.close_connection = True
                            return b"".join(parts)
                        self.connection.settimeout(wait)
                    line = self.rfile.readline(1025)
                    if not line.endswith(b"\n"):
                        raise BadBody(400, "malformed chunked request body")
                    try:
                        size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise BadBody(400, "malformed chunk size in the request body") from None
                    if size < 0:
                        raise BadBody(400, "malformed chunk size in the request body")
                    if size == 0:
                        for _ in range(64):                       # the trailers, including the final blank line
                            trailer = self.rfile.readline(8193)
                            if trailer == b"\r\n":
                                return b"".join(parts)
                            if not trailer.endswith(b"\r\n"):
                                raise BadBody(400, "malformed or incomplete chunked request trailers")
                        raise BadBody(400, "too many chunked request trailers")
                    total += size
                    if total > limit:
                        self.close_connection = True
                        raise BadBody(413, f"the request body is larger than {limit >> 20} MiB")
                    left = size
                    while left > 0:
                        piece = self.rfile.read(min(left, 1 << 20))
                        if not piece:
                            raise BadBody(400, "the chunked request body ended early")
                        left -= len(piece)
                        if keep:
                            parts.append(piece)
                    if self.rfile.read(2) != b"\r\n":
                        raise BadBody(400, "malformed chunked request body")
            except (BadBody, OSError):
                self.close_connection = True
                raise

        def _body(self) -> bytes:
            self.body_read = True
            limit = body_limit()
            if self._chunked():
                try:
                    return self._read_chunked(limit)
                except (BadBody, OSError):
                    self.close_connection = True
                    raise
            length = int(getattr(self, "_content_length", 0))
            if length < 0:
                self.close_connection = True
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True               # the body is not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
            raw = self.rfile.read(length)
            if len(raw) != length:
                self.close_connection = True
                raise BadBody(400, "the request body ended early")
            return raw

        def _drain_body(self):
            """An answer sent before the body was read (a 401, a 403, /load, a method with no handler) must not close
            the connection on unread bytes: the close then sends a reset, and a client that sends its body after the
            headers (http.client, urllib, requests) gets a connection error instead of the answer.  So the body is
            read and dropped here, once, after an answer, in pieces so that its size is never held in memory.  What
            has not arrived DRAIN_SECONDS later is left unread: the limit is time, so that a conversation of many
            megabytes, at any speed the client has, still gets its answer."""
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            limit = body_limit()
            if self._chunked():
                try:
                    self._read_chunked(limit, keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                except (BadBody, OSError):
                    self.close_connection = True
                return
            left = int(getattr(self, "_content_length", 0))
            if left <= 0:
                return
            if left > limit:
                self.close_connection = True
                return
            deadline = time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(wait)         # a client that never sends what it announced
                    piece = self.rfile.read1(min(left, 1 << 20))   # one socket read: read() would wait for it all
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                self.close_connection = True
            if left > 0:
                self.close_connection = True

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            conn_tokens = {
                t.strip().lower()
                for h in self.headers.get_all("Connection", ())
                for t in h.split(",")
                if t.strip()
            }
            if "close" in conn_tokens:
                self.close_connection = True
            elif getattr(self, "request_version", "") == "HTTP/1.0" and "keep-alive" in conn_tokens:
                self.close_connection = False
            if not self._validate_framing():
                return False
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            self.close_connection = True
            print(f"[strata] refused a request for Host {host!r} from {self.client_address[0]}: not a name this server "
                  f"answers to (add it to \"allowed_hosts\" in the config or STRATA_ALLOWED_HOSTS, or set an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching PolyStrata under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (strata-<model>.json) or to "
                             f"the STRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which "
                             f"turns this check off"}})
            return False

        def _foreign_page(self, body: bool = True) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON.  No Origin (curl, the SDKs, other servers): any content type, as before.
            The /v1 foreign-Origin rule (owner 11-16, the same contract as the app host's /v1): an Origin header
            that is present but empty is another site too, and GET /v1 goes through the same check (body=False:
            no content type to check)."""
            origin = self.headers.get("Origin")
            if svc.api_key or origin is None:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[strata] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                                 f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") "
                                 f"in the config"}})
                return True
            if body and not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):
            if not getattr(self, "_conn_header_sent", False):
                self.send_header("Connection", "close" if self.close_connection else "keep-alive")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.5 s: the socket readable with nothing to read (EOF) means the client closed it.  A
            request is HTTP/1.0 and fully read here, so no later bytes are expected - data is not a hang-up."""
            done = self.watch_done = threading.Event()
            self.cancel_event = cancel
            with svc.status_lock:
                svc.active_cancels.add(cancel)
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # the socket was closed here: the request has ended
                        return
                    if gone and not done.is_set():
                        self._note(outcome="disconnected")
                        svc.note_client_disconnect(cancel)
                        return

            threading.Thread(target=watch, daemon=True, name="strata-client-watch").start()

        def _note(self, **values):
            """#332: what the monitor shows about this request (nothing when the monitor is off)."""
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _cors(self):
            """#321: CORS headers for an API path (/v1/*) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None, retry_after=None):
            path = self.path.split("?")[0].rstrip("/")
            if code >= 400 and isinstance(obj.get("error"), dict) and \
                    V1_V1_ALIASES.get(path, path) in ("/v1/messages", "/v1/messages/count_tokens"):
                # Anthropic's error shape: @ai-sdk/anthropic drops the message of a body without the top-level type
                request_id = "req_" + (self.record["id"] if self.record is not None else uuid.uuid4().hex[:12])
                error = {**obj["error"], "type": anthropic_error_type(code, obj["error"].get("type"))}
                obj = {"type": "error", **obj, "error": error, "request_id": request_id}
                headers = {**(headers or {}), "request-id": request_id}
            if self.record is not None:
                with svc.status_lock:
                    self.record["http_status"] = code
                    raw = json.dumps(obj, ensure_ascii=False, indent=2)
                    self.record.update(response=raw[:262144], response_truncated=len(raw) > 262144)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            if code >= 400 and not getattr(self, "body_read", False):
                if (
                    code in (400, 401, 403, 413, 415, 501)
                    or getattr(self, "_is_chunked", False)
                    or int(getattr(self, "_content_length", 0) or 0) > body_limit()
                ):
                    self.close_connection = True
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            if retry_after is not None:
                self.send_header("Retry-After", str(retry_after))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if key_matches(given, svc.api_key):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _authorized_telemetry(self) -> bool:
            if not svc.api_key and not svc.telemetry_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if (svc.api_key and key_matches(given, svc.api_key)) or \
                    (svc.telemetry_key and key_matches(given, svc.telemetry_key)):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong telemetry key"}})
            return False

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/") and self._foreign_page(body=False):
                return
            if path.startswith("/tool-media/"):
                if not self._authorized():
                    return
                name = path[len("/tool-media/"):]
                hub = svc.mcp
                if not re.fullmatch(r"[0-9a-f]{64}\.(png|jpg|webp)", name) or not hub or not hub.media_dir:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                file = Path(hub.media_dir) / name
                if not file.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", {".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[file.suffix])
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            sub = web_subtree_file(path)
            if path.startswith("/web/locales/"):
                # the page's translations (serve/web/locales/<lang>.json): only whitelisted names, never a path out of
                # that folder
                if sub is None:
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = sub[0].read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", sub[1])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", prometheus.CONTENT_TYPE)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    return
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/v1/telemetry":
                if self._authorized_telemetry():
                    from strata_cli.client import normalize_legacy
                    snapshot = normalize_legacy(svc.metrics(), svc.v1_status())
                    snapshot["source"] = "server-v1"
                    snapshot["work"]["slots_requested"] = getattr(svc, "requested_slots", None)
                    # Keep /metrics' established slot shape intact; enrich only this versioned contract.
                    replica_engines = (getattr(svc.engine, "engines", None)
                                       if hasattr(svc.engine, "replica_view") else None)
                    if replica_engines:
                        groups, live_slots, replica_by_slot = [], [], []
                        group_base = 0
                        all_batched = True
                        for replica, child in enumerate(replica_engines):
                            count = int(getattr(child, "batch", 0) or 0)
                            all_batched = all_batched and count > 0
                            count = max(1, count)
                            child_groups = getattr(child, "slot_group", [])
                            child_live = getattr(child, "slot_live", [])
                            for local in range(count):
                                group = child_groups[local] if local < len(child_groups) else None
                                groups.append(group_base + group if type(group) is int and group >= 0 else None)
                                live_slots.append(child_live[local] if local < len(child_live) else None)
                                replica_by_slot.append(replica)
                            group_base += int(getattr(child, "slot_groups", 0) or 0)
                        snapshot["work"]["groups"] = group_base if all_batched and group_base > 0 else None
                    else:
                        groups = getattr(svc.engine, "slot_group", [])
                        live_slots = getattr(svc.engine, "slot_live", [])
                        replica_by_slot = []
                    for slot in snapshot["work"]["slots"]:
                        i = slot.get("slot")
                        if type(i) is int and 0 <= i < len(groups):
                            slot["group"] = groups[i]
                        if type(i) is int and 0 <= i < len(replica_by_slot):
                            slot["replica"] = replica_by_slot[i]
                        if type(i) is int and 0 <= i < len(live_slots) and live_slots[i]:
                            slot["request_id"] = live_slots[i].get("request_id")
                    slot_by_id = {slot.get("request_id"): slot for slot in snapshot["work"]["slots"]
                                  if slot.get("request_id")}
                    with svc.status_lock:
                        active = list(svc.terminal_requests.values())
                        snapshot["activity"] = {"last_seq": svc.terminal_event_seq,
                                                "events": list(svc.terminal_events)[-32:]}
                        draining = svc.draining
                        admission_reserved = svc.admission_reserved
                        admission_rejected = svc.admission_rejected
                        queue_timeouts = svc.queue_timeouts
                        client_disconnect_cancels = svc.client_disconnect_cancels
                        in_flight_tokens = (sum(max(0, int(st.get("generated") or 0))
                                                for st, _ in svc.live_reqs.values())
                                            if svc.live_reqs else
                                            max(0, int(svc.status.get("generated") or 0))
                                            if svc.status.get("busy") else 0)
                        output_counter = int(svc.totals.get("output_tokens") or 0) + in_flight_tokens
                    snapshot["instance"]["id"] = svc.instance_id
                    snapshot["instance"]["state"] = "draining" if draining else "ready"
                    if getattr(svc, "launch_attestation", None) is not None:
                        snapshot["instance"]["launch_attestation"] = svc.launch_attestation
                    snapshot["rates"]["output_tokens_server_counter"] = output_counter
                    snapshot["work"]["requests_omitted"] = max(0, len(active) - 50)
                    snapshot["work"].update(max_queue=svc.max_queue, queue_timeout_s=svc.queue_timeout_s,
                                            queue_timeouts=queue_timeouts,
                                            client_disconnect_cancels=client_disconnect_cancels,
                                            admission_limit=svc.admission_limit(),
                                            admission_reserved=admission_reserved,
                                            admission_rejected=admission_rejected,
                                            oldest_queue_s=max((max(0, time.time() - row["queued_at"])
                                                                for row in active if row["state"] in ("queued", "waiting")),
                                                               default=0))
                    snapshot["work"]["requests"] = [
                        {**row, "state": slot_by_id[row["id"]]["state"] if row["id"] in slot_by_id else row["state"],
                         "slot": slot_by_id[row["id"]]["slot"] if row["id"] in slot_by_id else None,
                         "group": slot_by_id[row["id"]]["group"] if row["id"] in slot_by_id else None,
                         "replica": slot_by_id[row["id"]]["replica"] if row["id"] in slot_by_id else row.get("replica"),
                         "generated": slot_by_id[row["id"]].get("generated") if row["id"] in slot_by_id else None,
                         "prompt_read": slot_by_id[row["id"]].get("prompt_read") if row["id"] in slot_by_id else None}
                        for row in active[:50]]
                    snapshot["quality"]["request_correlation"] = "reported"
                    batch_sample = (getattr(svc.engine, "terminal_batch_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_batches = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_batch_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(batch_sample_windows=sample["windows"],
                                           batch_sample_rows=sample["processed_rows"],
                                           batch_sample_active_rows=sample["active_rows"],
                                           batch_sample_span_s=sample["elapsed_ms"] / 1000.0,
                                           batch_sample_age_s=max(0.0, time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_batches.append(row)
                        snapshot["work"]["replica_batches"] = replica_batches
                    if batch_sample:
                        windows = batch_sample["windows"]
                        snapshot["work"].update(effective_rows_window=batch_sample["processed_rows"] / windows,
                                                batch_active_rows_window=batch_sample["active_rows"] / windows,
                                                batch_sample_windows=windows,
                                                batch_sample_rows=batch_sample["processed_rows"],
                                                batch_sample_active_rows=batch_sample["active_rows"],
                                                batch_sample_span_s=batch_sample["elapsed_ms"] / 1000.0,
                                                batch_sample_age_s=max(0.0, time.monotonic() -
                                                                       batch_sample["observed_monotonic"]))
                        snapshot["quality"]["batch_window_rows"] = "measured"
                        snapshot["quality"]["batch_window_source"] = "engine_bstat"
                    stage_sample = (getattr(svc.engine, "terminal_stage_sample", None)
                                    if svc.loaded() and not replica_engines else None)
                    if replica_engines:
                        replica_stage_samples = []
                        for replica, child in enumerate(replica_engines[:16]):
                            row = {"replica": replica}
                            sample = (getattr(child, "terminal_stage_sample", None)
                                      if child.alive() else None)
                            if sample:
                                row.update(stage_sample_elapsed_us=sample["elapsed_us"],
                                           stage_in_flight_us=sample["in_flight_us"],
                                           stage_sample_age_s=max(0.0, time.monotonic() -
                                                                  sample["observed_monotonic"]))
                            replica_stage_samples.append(row)
                        snapshot["work"]["replica_stage_samples"] = replica_stage_samples
                    if stage_sample:
                        snapshot["work"].update(stage_sample_elapsed_us=stage_sample["elapsed_us"],
                                                stage_in_flight_us=stage_sample["in_flight_us"],
                                                stage_sample_age_s=max(0.0, time.monotonic() -
                                                                       stage_sample["observed_monotonic"]))
                        snapshot["quality"]["stage_in_flight_source"] = "engine_pstat_host_span"
                    indices = list(getattr(svc, "gpu_indices", []) or [])
                    visibility = list(getattr(svc, "terminal_visibility_order", []) or [])
                    reported = (list(getattr(svc.engine, "terminal_stages", []) or [])
                                if svc.loaded() and not replica_engines else [])
                    stages = [{**stage, "device_index":
                               visibility[stage["engine_ordinal"]]
                               if stage["engine_ordinal"] < len(visibility) else None}
                              for stage in reported]
                    snapshot["topology"]["selected_devices"] = indices if replica_engines else visibility or indices
                    replica_devices = getattr(svc, "replica_gpu_groups", []) if replica_engines else []
                    snapshot["topology"]["replica_devices"] = [
                        {"replica": i, "devices": list(devices)}
                        for i, devices in enumerate(replica_devices[:16])]
                    replica_stages = []
                    for replica, child in enumerate((replica_engines or [])[:16]):
                        child_reported = (list(getattr(child, "terminal_stages", []) or [])
                                          if child.alive() else [])
                        spawn = getattr(child, "spawn", None)
                        child_env = spawn[4] if isinstance(spawn, tuple) and len(spawn) > 4 else None
                        child_visibility = visible_device_order(child_env, getattr(svc, "backend", None))
                        configured_cards = (set(replica_devices[replica])
                                            if replica < len(replica_devices) else set())
                        child_stages = []
                        for stage in child_reported:
                            ordinal = stage["engine_ordinal"]
                            card = (child_visibility[ordinal]
                                    if type(ordinal) is int and 0 <= ordinal < len(child_visibility) else None)
                            child_stages.append({**stage, "device_index": card if card in configured_cards else None})
                        replica_stages.append({"replica": replica, "stages": child_stages})
                    snapshot["topology"]["replica_stages"] = replica_stages
                    snapshot["topology"]["mode"] = ("layer split (engine reported)" if stages else
                                                     getattr(svc, "terminal_topology_mode", None))
                    snapshot["topology"]["configured_split"] = getattr(svc, "terminal_configured_split", None)
                    snapshot["topology"]["stages"] = stages
                    snapshot["topology"]["resolved"] = bool(stages) and all(
                        stage["device_index"] is not None for stage in stages)
                    snapshot["topology"]["source"] = "engine_start_log" if stages else None
                    snapshot["quality"]["placement"] = ("reported" if snapshot["topology"]["resolved"] else
                                                         "partial" if stages else "unavailable")
                    present = {d.get("index") for d in snapshot["devices"]}
                    for index in indices:
                        if index not in present:
                            snapshot["devices"].append({"index": index, "name": None, "mem_used": None,
                                                        "mem_total": None, "util": None, "temp": None, "power": None})
                    self._json(200, snapshot)
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    request_id = parse_qs(urlsplit(self.path).query).get("id", [None])[0]
                    records = svc.request_records(request_id)
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "retention": 100, "persistent": False,
                                                          "loaded": svc.loaded(), "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/api/expert-heat":                   # #5723: the web page's Experts view (serve/expert_heat.py)
                if self._authorized():
                    try:
                        cfg = runconfig.load(svc.config_path) if svc.config_path else None
                    except (OSError, ValueError):
                        cfg = None
                    self._json(*expert_heat.view(cfg))
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/config":                            # #564: the Settings view's keys of the run config
                if self._authorized():
                    self._config_get()
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web page's Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "" or (path == "/api-monitor" and svc.api_monitor):
                body = (ROOT / "serve" / "web" / ("monitor.html" if path else "index.html")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                if not path:
                    self.send_header("Content-Security-Policy", PAGE_CSP)     # the page has no frames
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                self._json(200, {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                                 "images": svc.vision is not None or svc.has_vision(), "api_key": bool(svc.api_key),
                                 "image_generation": svc.images is not None, "api_monitor": svc.api_monitor,
                                 "loaded": svc.loaded(), "service": "strata"})
            elif path.startswith("/v1/images/files/"):
                # response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
                f = svc.images.file(path[len("/v1/images/files/"):]) if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps the newest images only)"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path in ("/v1/models", "/models") or path.startswith(("/v1/models/", "/models/")):
                if self._authorized():
                    data = svc.v1_models()
                    if path in ("/v1/models", "/models"):
                        self._json(200, {"object": "list", "data": data})
                    else:                                 # #5460: GET /v1/models/{model_id} (OpenAI model retrieve)
                        head = "/v1/models/" if path.startswith("/v1/models/") else "/models/"
                        asked = unquote(path[len(head):])
                        item = next((m for m in data if m["id"] == asked), None)
                        if item is None:
                            self._json(404, {"error": {"message": f"The model '{asked}' does not exist",
                                                       "type": "invalid_request_error", "param": "model",
                                                       "code": "model_not_found"}})
                        else:
                            self._json(200, item)
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                        # llama.cpp's name for what the slot's context holds: the running request's prompt size,
                        # kept after it ends (the conversation cache carries it on).  A front-end's context meter
                        # divides it by n_ctx; without the key it reads 0 % against PolyStrata forever (#562).
                        in_use = int(svc.status.get("prompt_tokens") or 0)
                    if getattr(svc.engine, "batch", 0) and hasattr(svc.engine, "slots_view"):
                        # --batch: one entry per slot (the same view /metrics has), not one for the whole engine
                        n_ctx = svc.reported_ctx()
                        slots = [{"id": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                  "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                 for s in svc.engine.slots_view()]
                    else:
                        slots = [{"id": 0, "n_ctx": svc.reported_ctx(), "is_processing": busy,
                                  "n_prompt_tokens": in_use}]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif path in ("/api/models", "/api/models/current"):
                if self._authorized():
                    models = svc.models()
                    current = next((e for e in models if e["current"]), None)
                    if path == "/api/models":
                        self._json(200, {"models": models, "current": current["id"] if current else None})
                    else:
                        self._json(200, {"model": current, "name": svc.model, "loaded": svc.loaded()})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                self._post()
            except BadBody as e:                              # #893: a malformed or oversized chunked body
                self.close_connection = True
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _post(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            path = V1_V1_ALIASES.get(path, path)         # an Anthropic client given ".../v1" as its base posts /v1/v1/messages
            if path.startswith("/v1/") and self._foreign_page():
                return
            if path == "/settings":
                self._settings()
                return
            if path == "/config":
                self._config_post()
                return
            if path in ("/api/models/load", "/api/models/unload"):
                self._models_post(path)
                return
            if path in ("/unload", "/load") and not self._control_body():
                return
            # JSON from PolyStrata's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load") and not self._own_page("the model can be loaded or unloaded"):
                return
            # the same for the slot files: else any site could overwrite a saved conversation or replace the live one
            if path.startswith("/slots/") and not self._own_page("conversations can be saved or restored"):
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load()
                    self._json(200, {"status": "loaded"})
                except (GpuBusy, EngineStarting) as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                except EngineDied as e:                      # #2497: a program that cannot start (or died at READY)
                    self._json(503, {"error": {"type": "server_error", "message": died_note(e)}})
                except EngineStuck as e:                     # is a 503 with the reason, as on the request routes,
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})   # not a dropped connection
                return
            reserved = False
            try:
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    reserved = svc.reserve_inference()
                    if reserved is None:
                        error = {"type": "server_error", "code": "server_draining",
                                 "message": "this instance is draining; retry against the next instance"}
                        body = responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(503, body, retry_after=1)
                        return
                    if not reserved:
                        error = {"type": "rate_limit_error", "code": "admission_full",
                                 "message": "the inference admission limit is full; retry later"}
                        body = responses_error_body(error["message"], "server_error", code=error["code"]) \
                            if path == "/v1/responses" else {"error": error}
                        self._json(429, body, retry_after=1)
                        return
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if path.startswith("/v1/responses/"):        # retrieve/delete/cancel/compact: nothing is stored
                    self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                         "whole conversation to POST /v1/responses", code="not_found"))
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    if req.get("model") not in (None, svc.model):
                        # #38: with switch_on_request another installed model's name loads it (and is not loaded to
                        # unload); any other name is not found, as before
                        other = svc.requested_model(req.get("model"))
                        if other is None:
                            self._json(404, {"error": {"message": "model not found"}})
                            return
                        if not other["current"]:
                            if path == "/v1/load":
                                svc.switch_model(other["id"])
                            self._json(200, {"status": "loaded" if path == "/v1/load" else "not loaded",
                                             **svc.v1_status()})
                            return
                    if path == "/v1/unload":
                        wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            svc.ensure_loaded()
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/vram":                       # #533: give VRAM back to other programs, or take it
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    d = req.get("device")                     # per-GPU (#533): free only this CUDA card; null/absent: every card.
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    if d is not None and (isinstance(d, bool) or not isinstance(d, int) or d < 0):
                        raise ValueError("device: a CUDA device index (0 or more), or null for every card")
                    if d is not None and r is None:
                        raise ValueError("device needs an explicit reserve_mib to free")
                    try:
                        self._json(200, svc.vram(r, d))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    model_err = svc.check_model(req)
                    if model_err is not None:
                        self._json(404, responses_error_body(model_err["message"], "invalid_request_error",
                                                             code="model_not_found")
                                   if path == "/v1/responses" else {"error": model_err})
                        return
                    self.record = svc.begin_request(path, req)
                    # #38: the request holds its model to its end (no switch comes between its prompt and its answer);
                    # with switch_on_request a request naming another installed model loads it first.  Its client is
                    # watched from here (#430 #431, #1999), so a client that leaves while it waits gives up its place.
                    self.cancel = threading.Event()
                    self._watch_client(self.cancel)
                    self.held.enter_context(svc.use_model(req.get("model"), self.cancel))
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except EngineDied as e:                  # EngineSilent included: the engine was ended
                        code, body = 500, {"error": {"code": 500, "message": str(e) + "; the next request starts "
                                                     "the engine again", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                elif path == "/v1/images/generations":
                    self._images(req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except EngineNonFinite as e:                    # #879, twice: not the request's fault
                print(f"[strata] 503: {e}", flush=True)
                self._json(503, responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except ValueError as e:
                print(f"[strata] 400 invalid request: {e}", flush=True)
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                else:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except QueueWaitExpired as e:
                error = {"type": "rate_limit_error", "code": "queue_wait_timeout", "message": str(e)}
                self._note(error=error)
                body = responses_error_body(str(e), "server_error", code="queue_wait_timeout") \
                    if path == "/v1/responses" else {"error": error}
                self._json(429, body, retry_after=1)
            except StructuredOutputError as e:
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                          "message": str(e)}})
            except SwitchFailed as e:                        # #38: the model the request named did not start
                self._json(503, responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                ra = getattr(e, "retry_after", None)       # #1997 / #1994: a refusal that is worth retrying
                self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as e:
                # a body that is JSON but the wrong shape ("messages": 5, a content part that is a number): a 400 that
                # says so, with the traceback in the log, instead of a dropped connection - unless the answer began
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[strata] 400 malformed request ({type(e).__name__}: {e}):\n" + traceback.format_exc(),
                      flush=True)
                body = {"error": {"type": "invalid_request_error",
                                  "message": f"the request is malformed ({type(e).__name__}: {e})"}}
                self._json(400, responses_error_body(body["error"]["message"]) if path == "/v1/responses" else body)
            except EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, {"error": {"type": "server_error", "message": died_note(e)}})
            except EngineStuck as e:                         # an unload or restart that could not end the engine
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except ClientGone:                               # #1999: the client left while the request was prepared
                self._note(outcome="disconnected")
            except (ConnectionError, TimeoutError):
                self._note(outcome="disconnected")
                raise                                        # as before #332: the server's own handling
            except BadBody:
                raise
            except Exception as e:
                if getattr(self, "answer_started", False):
                    raise
                import traceback
                print(f"[strata] 500 internal error ({type(e).__name__}: {e}):\n" + traceback.format_exc(), flush=True)
                self._note(error=f"{type(e).__name__}: {e}")
                message = f"internal server error ({type(e).__name__}: {e})"
                self._json(500, responses_error_body(message, "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": message}})
            finally:
                if self.held is not None:
                    self.held.close()                        # #38: the model is free to switch
                if reserved:
                    svc.release_inference()
                svc.drop_embeddings()                        # the images' file of a request that never got to run()
                if self.watch_done is not None:
                    self.watch_done.set()
                if self.cancel_event is not None:
                    with svc.status_lock:
                        svc.active_cancels.discard(self.cancel_event)
                record = self.record
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    svc.request_trace.record = None

        def _images(self, req):
            """POST /v1/images/generations (serve/images.py): one sd-cli job in the GPU's turn."""
            gen = svc.images
            if gen is None:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "images_not_set_up",
                                           "message": "image generation is not set up on this server (run setup "
                                                      "with --images qwen-image)"}})
                return
            job = images_api.parse_request(req, gen.cfg)        # ImageRequestError (a ValueError): 400
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            print(f"[strata] image: {job['width']}x{job['height']}, n={job['n']}, {job['steps']} steps, "
                  f"seed {job['seed']}", flush=True)
            try:
                with images_api.gpu_turn(svc, gen, job, cancel) as policy:
                    images, figures = gen.run(job, cancel)
            except images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "image_generation_failed",
                                           "message": str(e)}})
                return
            figures["gpu_policy"] = policy
            print(f"[strata] image done in {figures['seconds']:.1f} s ({policy})", flush=True)
            host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            self._json(200, gen.response(images, job, figures, f"{scheme}://{host}"))

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            card_defaults = {} if (svc.has_mtp and not request_asks_sampling(svc.shared, svc.sampling_defaults)) else \
                model_card_sampling(svc.model_arch, True, greedy=asks_greedy(svc.shared, svc.sampling_defaults))
            defaults = {**card_defaults,
                        **svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),   # #1004: the batch slots
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "modalities": {"vision": svc.has_vision()}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "PolyStrata " + str(version)
            self._json(200, props)

        def _control_body(self) -> bool:
            """Consume the unused control body before replying/closing (Windows otherwise sends a TCP reset)."""
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(2.0)
                    self._read_chunked(65536, keep=False)
                except BadBody as e:
                    self.close_connection = True
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self.close_connection = True
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            length = int(getattr(self, "_content_length", 0))
            if not 0 <= length <= 65536:
                self.close_connection = True
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                complete = len(self.rfile.read(length)) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True                    # nothing left for the drain to wait for (#594)
            if not complete:
                self.close_connection = True
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _models_post(self, path):
            """POST /api/models/load {"model": name}: switch to that model (Service.switch_model).
            POST /api/models/unload: stop the one that is loaded; the next request, or a load, starts it again."""
            if self._chunked():
                self.close_connection = True
                self._json(400, {"error": {"message": "chunked Transfer-Encoding is not supported on this route"}})
                return
            length = int(getattr(self, "_content_length", 0))
            if not 0 <= length <= 65536:
                self.close_connection = True
                self._json(400, {"error": {"message": "send a JSON object of at most 64 KiB"}})
                return
            if not self._own_page("the model can be switched"):
                return
            self.body_read = True
            raw = self.rfile.read(length) if length else b""
            try:
                req = json.loads(raw or b"{}")
                if not isinstance(req, dict):
                    raise ValueError
            except ValueError:
                self._json(400, {"error": {"message": "send a JSON object"}})
                return
            if path.endswith("/unload"):
                try:
                    r = svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            name = req.get("model")
            if not isinstance(name, str) or not name.strip():
                self._json(400, {"error": {"message": 'send {"model": "<name>"}; GET /api/models lists the names'}})
                return
            try:
                self._json(200, {"status": "loaded", "model": svc.switch_model(name)})
            except KeyError:
                self._json(404, {"error": {"message": f"no model named {name!r}",
                                           "models": [e["id"] for e in svc.models()]}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "busy", "message": str(e)}})
            except ValueError as e:
                self._json(422, {"error": {"type": "invalid_request_error", "message": str(e)}})
            except (SwitchFailed, GpuBusy, EngineStuck, RuntimeError, OSError) as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what} only from PolyStrata's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _config_get(self):
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                cfg = runconfig.load(svc.config_path)
            except (OSError, ValueError) as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be read: {e}"}})
                return
            self._json(200, runconfig.view(cfg, svc.config_path))

        def _config_post(self):
            """#564: change a few documented keys of the run config - JSON from PolyStrata's own page only, as
            /settings (the key is checked before); every other key of the file stays as it is."""
            body = self._body()
            if not self._own_page("the run config can be changed"):
                return
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                req = json.loads(body or b"{}")
                with svc.config_lock:
                    cfg = runconfig.load(svc.config_path)
                    new, changed = runconfig.apply(cfg, req.get("set") if isinstance(req, dict) else None)
                    if changed:
                        bak = runconfig.save(svc.config_path, new)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be written: {e}"}})
                return
            if changed:
                print(f"[strata] the Settings view changed {', '.join(changed)} in {Path(svc.config_path).name} "
                      f"(the earlier file: {bak.name}); used from the next start", flush=True)
            self._json(200, {**runconfig.view(new, svc.config_path), "changed": changed})
        def _foreign_origin(self) -> bool:
            """A web page of another origin sent this.  The Origin must be this server's own address (host and port),
            or an origin the config trusts (trusted_origins: the web app behind a reverse proxy or tunnel); no Origin
            is a client that is no browser.  Headers a proxy adds (X-Forwarded-*, CF-Ray, CF-Connecting-IP) prove
            nothing about the page that sent the request, so they open nothing."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                origin not in svc.trusted_origins

        def _no_local_images(self, messages):
            """A web page of another origin must not have a file on this computer read as an image.  Without an
            api_key, _foreign_page refuses such a page unless cors_origins lets it in - and a page cors_origins lets
            in (["*"]: every page) could name any file and, CORS allowing, read what the model says about it.  data:
            and http(s) images are the page's own to send; files come from PolyStrata's own page, a trusted origin or a
            client that is no browser.  ValueError (a 400)."""
            if self._foreign_origin() and any(not src.startswith(("data:", "http://", "https://"))
                                              for src in images_of(messages)):
                raise ValueError("a web page of another origin cannot have a file on this computer read as an "
                                 "image: send it as a data: URL (or add the page's origin to the config's "
                                 "trusted_origins)")

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                              "message": 'the body must be {"defaults": {...}} to set them, '
                                                         'or {"defaults": null} to clear them'}})
                    return
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[strata] other apps now use the settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[strata] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            use_chunked = (getattr(self, "request_version", "") >= "HTTP/1.1") and not self.close_connection
            self._sse_chunked = use_chunked
            if not use_chunked:
                self.close_connection = True
            self._note(http_status=200)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            if use_chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self._cors()
            self.end_headers()
            # (#4271) a stuck write ends as OSError: disconnected.  The connection's own PEER_STALL_S deadline stays the
            # bound when it is the shorter one: one stall rule for every socket operation.
            limits = [x for x in (STREAM_WRITE_TIMEOUT_S, self.timeout) if x]     # self.timeout: PEER_STALL_S when the class was made
            if limits:
                try:
                    self.connection.settimeout(min(limits))
                except OSError:
                    pass

        def _sse_write(self, data: bytes) -> None:
            if not data:
                return
            if self._sse_chunked:
                self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
            else:
                self.wfile.write(data)

        def _sse_end(self) -> None:
            if self._sse_chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        def _capture(self, items, api):
            """Retain bounded input/output for the monitor without changing the API response (the items as they
            are when the monitor is off)."""
            if self.record is None:
                return items
            return self._captured(items, api)

        def _captured(self, items, api):
            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            delta = item["choices"][0]["delta"]
                            content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                            usage, timings = item.get("usage"), item.get("timings")
                        elif api == "responses":
                            kind = item["type"]
                            content = item["delta"] if kind == "response.output_text.delta" else ""
                            reasoning = item["delta"] if kind == "response.reasoning_text.delta" else ""
                            usage, timings = (item.get("response") or {}).get("usage"), None
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None
                        with svc.status_lock:
                            for name, value in (("output", content), ("reasoning", reasoning)):
                                if value:
                                    combined = self.record[name] + value
                                    self.record[name] = combined[:262144]
                                    self.record[name + "_truncated"] |= len(combined) > 262144
                            if usage:
                                self.record["usage"] = usage
                            if timings:
                                self.record["timings"] = timings
                    yield item
            finally:
                items.close()

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            pin_spec = parse_strata_pin(req)
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            messages, tools, kw = openai_to_messages(req)
            require_messages(messages)                # an empty conversation is a 400, as OpenAI answers it, not a reply to nothing
            self._no_local_images(messages)
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # as the Responses route: no tools are offered
                tools = None
            force = svc.force_text(forced_call(req.get("tool_choice"), tools))      # a bad value is a 400 before anything is sent
            messages, validator = prepare_format(req.get("response_format"), messages, with_tools=bool(tools))
            if validator is not None and req.get("strata_mcp"):
                raise ValueError("structured response_format with MCP is not supported")
            svc.load()
            limit_new = token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
            limit_old = token_limit(req.get("max_tokens"), "max_tokens")      # (both checked, whichever is used)
            max_req = max_new = limit_new or limit_old or 0                   # 0/-1: the rest
            # No cap of our own on the reply's length when logprobs are asked for: the reply is already bounded by
            # max_tokens (by the rest of the context when it is not sent), which is the only bound OpenAI and vLLM
            # put on it either.  A reply that is not streamed does hold every entry (its token, bytes and up to 20
            # alternatives) until it ends, so a long one holds a lot: streaming hands each entry out with its chunk.
            refuse_for_split(svc.engine, req)                 # (before the batch-slot rule below: its message would say to run without --parallel)
            if top_logprobs(req) is not None and batch_slots_on(svc.engine) and max_req != 1:
                # --parallel/--batch: a slot's "BT <slot> <id>" lines carry no LP line, and the batched loop never
                # calls emit_lp_line (src/program/generate.cpp); an admission -- a max_tokens 1 request -- is read
                # as GEN 1, which does write them.  Past that one token a reply would hold entries for a prefix
                # only, which a client cannot tell from the model's own answer, so the longer one is refused.
                raise ValueError('logprobs is available with "parallel" (batch slots) only for max_tokens 1; '
                                 'run the server without "--parallel" for longer replies')
            n_vocab = len(getattr(svc.tok, "tokens", ())) or None
            if top_logprobs(req) is not None and n_vocab:
                # emit_lp_line indexes the logits row with each named id as given, so an id past the vocabulary
                # would read out of bounds: refused here, before anything is sent
                bad = [i for i in allowed_ids(req) if i >= n_vocab]
                if bad:
                    raise ValueError(f"allowed_token_ids: {bad[0]} is outside the vocabulary "
                                     f"(0..{n_vocab - 1})")
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the request's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or [] if isinstance(t, dict)}   # #592: a second line of defence
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            if force and use_mcp:
                raise ValueError("a forced tool_choice with MCP tools is not supported")
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            pin_resolved = req.pop("_strata_pin_resolved", None)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            if pin_resolved is not None and pin_resolved["prefill_only"]:
                pin_info = svc.pin_prefix(pin_resolved["name"], pin_resolved["prefix_ids"],
                                          resident=pin_resolved["resident"], cancel=cancel)
                cid = "chatcmpl-" + uuid.uuid4().hex[:24]
                created = int(time.time())
                model = svc.model_for(req)
                usage = {
                    "prompt_tokens": pin_info["prompt_tokens"],
                    "completion_tokens": 0,
                    "total_tokens": pin_info["prompt_tokens"],
                    "prompt_tokens_details": {"cached_tokens": pin_info["cached_tokens"]},
                }

                def pin_chunks():
                    yield {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                                        "finish_reason": None}]}
                    yield {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                           "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                           "usage": usage, "strata_pin": pin_info}

                chunks = self._capture(pin_chunks(), "openai")
            else:
                pin_info = None
                if pin_resolved is not None:
                    pin_info = svc.pin_prefix(pin_resolved["name"], pin_resolved["prefix_ids"],
                                              resident=pin_resolved["resident"], cancel=cancel)
                run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                                   {t["name"] for t in extra}) if use_mcp else None
                base_chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run, force=force)
                if pin_info is not None:
                    def with_pin(src):
                        for c in src:
                            if c is not None and c.get("usage") is not None:
                                c = {**c, "strata_pin": pin_info}
                            yield c
                    base_chunks = with_pin(base_chunks)
                chunks = base_chunks
                if validator is not None:
                    chunks = structured_chunks(chunks, validator)
                chunks = self._capture(chunks, "openai")
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            self._sse()
            # OpenAI's streaming contract: with "stream_options": {"include_usage": true} the usage rides in its own
            # last chunk, "choices": []. Clients and gateways read it there (LiteLLM ignores a usage that sits on the
            # finish_reason chunk and recounts the tokens itself, too low). Without the option the chunk is unchanged.
            # A value that is not an object is ignored (the spec allows an object or null): an exception here, after the
            # headers are out, would end the stream with an empty 200.
            stream_options = req.get("stream_options")
            split_usage = isinstance(stream_options, dict) and bool(stream_options.get("include_usage"))
            fast_ext = _fast_stream()
            plain_meta = None
            try:
                for c in chunks:
                    if c is None:
                        self._sse_write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    elif split_usage and c.get("usage") is not None:
                        head = {k: v for k, v in c.items() if k != "usage"}
                        tail = {"id": c["id"], "object": c["object"], "created": c["created"], "model": c["model"],
                                "choices": [], "usage": c["usage"]}
                        for part in (head, tail):
                            self._sse_write(b"data: " + json.dumps(part, ensure_ascii=False).encode() + b"\n\n")
                    elif (
                        not split_usage and len(c) == 5 and "choices" in c
                        and len(c["choices"]) == 1 and len(c["choices"][0]) == 3
                        and c["choices"][0].get("index") == 0
                        and c["choices"][0].get("finish_reason") is None
                        and len(c["choices"][0]["delta"]) == 1
                    ):
                        delta = c["choices"][0]["delta"]
                        key = "content" if "content" in delta else ("reasoning_content" if "reasoning_content" in delta else None)
                        if key is not None and isinstance(delta[key], str):
                            if plain_meta is None:
                                meta_head = (
                                    b'data: {"id": ' + json.dumps(c["id"], ensure_ascii=False).encode()
                                    + b', "object": ' + json.dumps(c["object"], ensure_ascii=False).encode()
                                    + b', "created": ' + str(c["created"]).encode("ascii")
                                    + b', "model": ' + json.dumps(c["model"], ensure_ascii=False).encode()
                                    + b', "choices": [{"index": 0, "delta": {'
                                )
                                plain_meta = (
                                    meta_head + b'"content": ',
                                    meta_head + b'"reasoning_content": ',
                                    b'}, "finish_reason": null}]}\n\n',
                                )
                            pfx = plain_meta[0] if key == "content" else plain_meta[1]
                            sfx = plain_meta[2]
                            frame = fast_ext.sse_delta_frame(pfx, delta[key], sfx) if fast_ext is not None else None
                            if frame is None:
                                frame = pfx + json.dumps(delta[key], ensure_ascii=False).encode() + sfx
                            self._sse_write(frame)
                        else:
                            self._sse_write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    else:
                        self._sse_write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self._sse_write(b"data: [DONE]\n\n")
                self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)           # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                self._chat_failed(died_note(e))
            except QueueWaitExpired as e:
                self._chat_failed(str(e), "rate_limit_error", "queue_wait_timeout")
            except StructuredOutputError as e:
                self._chat_failed(str(e), "structured_output_failed", "structured_output_failed")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                self._chat_failed(str(e))   # headers are sent, so no 400 now
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:
                self._chat_failed(str(e))   # _post's handler would write HTTP into the stream's body
            except ClientGone:
                self.close_connection = True
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._chat_failed(self._stream_crashed())

        def _stream_crashed(self):
            """An unexpected error in a started stream: the traceback for the log, a plain sentence for the client."""
            import traceback
            print("[strata] error in a started stream:\n" + traceback.format_exc(), flush=True)
            return "the server failed while answering; the server's log has the details"

        def _chat_failed(self, message, kind="server_error", code=None):
            """A chat stream that cannot finish: the error object, then [DONE] (#5633).  No chunk with a made-up
            finish_reason: "error" is outside OpenAI's list and strict clients reject the chunk; the OpenAI SDKs raise
            on the error object itself, and the web app reads it."""
            error = {"type": kind, **({"code": code} if code else {}), "message": message}
            self._note(error=error)
            try:
                write = self._sse_write if getattr(self, "_sse_chunked", False) else self.wfile.write
                write(b"data: " + json.dumps({"error": error}).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
                if getattr(self, "_sse_chunked", False):
                    self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")

        def _responses_ready(self, req, events):
            """Send a finished Responses result that did not run on the engine."""
            if not req.get("stream"):
                return self._json(200, responses_api.collect(events))
            self._sse()
            try:
                for e in events:
                    self._sse_write(f"event: {e['type']}\n".encode() + b"data: " +
                                    json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")

        def _responses(self, req):
            """#451: POST /v1/responses - OpenAI's Responses API, stateless (serve/responses.py), on the chat path.
            Errors use the Responses format; once the stream has started they arrive as a response.failed event."""
            try:
                title = (responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            try:
                ids, thinking, tools, max_new, asm, validator, req, force = self._responses_prepare(req, cancel)
            except ClientGone:
                self._note(outcome="disconnected")
                return
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                ra = getattr(e, "retry_after", None)         # #1997: as chat and messages (only GpuBusy carries one)
                return self._json(503, responses_error_body(str(e), "server_error", code="server_error"),
                                  headers={"Retry-After": int(ra)} if ra else None)

            def check(text, finish):
                return validated_json(text, validator, finish)

            def events():
                yield from asm.start()
                done = None
                for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force):
                    if kind == "ping":
                        yield None
                    elif kind == "event":
                        yield from asm.feed(x)
                    elif kind == "done":
                        done = x
                        if x.get("timings"):
                            self._note(timings=x["timings"])    # the monitor's speed, as for Anthropic
                if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                    yield from asm.finish(done, check)
                elif cancel.is_set() or (done or {}).get("finish") == "cancel":
                    # no final event exists: collect() must not read the last delta as the answer, a stream must not
                    # end without response.failed.  Cancelled by cancel_owned_requests, or by a client that left
                    if svc.draining:
                        raise ServerStopping("this instance is draining; retry against the next instance")
                    raise ClientGone()
            items = self._capture(events(), "responses")
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except StructuredOutputError as e:
                    return self._json(502, responses_error_body(str(e), "server_error",
                                                                code="structured_output_failed"))
                except QueueWaitExpired as e:
                    return self._json(429, responses_error_body(str(e), "server_error",
                                                                code="queue_wait_timeout"), retry_after=1)
                except ServerStopping as e:                  # as a request refused while draining
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_draining"),
                                      retry_after=1)
                except EngineDied as e:
                    return self._json(503, responses_error_body(died_note(e), "server_error",
                                                                code="server_error"))
                except EngineNonFinite as e:                 # #879, twice: not the request's fault
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine's ERR line
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                return self._json(200, result)
            self._sse()
            last = time.monotonic()

            def send(e):
                self._sse_write(f"event: {e['type']}\n".encode() + b"data: " +
                                json.dumps(e, ensure_ascii=False).encode() + b"\n\n")

            try:
                for e in items:
                    if e is None:
                        # Codex's idle timeout (5 minutes by default) counts events, not SSE comments: while a long
                        # prompt is read, a response.in_progress every 15 s tells it the server is still working
                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self._sse_write(b": keep-alive\n\n")
                    else:
                        send(e)
                        last = time.monotonic()
                    self.wfile.flush()
                self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)           # client went away: stop the engine
                items.close()
            except EngineDied as e:                          # mid-stream: response.failed, then the stream ends
                self._responses_failed(asm, died_note(e), "server_error", send)
            except ServerStopping as e:                      # server_error: ResponseErrorCode is a closed list
                self._responses_failed(asm, str(e), "server_error", send)
            except QueueWaitExpired as e:
                self._responses_failed(asm, str(e), "queue_wait_timeout", send)
            except StructuredOutputError as e:
                self._responses_failed(asm, str(e), "structured_output_failed", send)
            except ValueError as e:                          # the engine's ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:   # _post would write HTTP into the stream's body
                self._responses_failed(asm, str(e), "server_error", send)
            except ClientGone:
                self.close_connection = True
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._responses_failed(asm, self._stream_crashed(), "server_error", send)

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            self._note(error=e["response"]["error"])
            try:
                send(e)
                self.wfile.flush()
                self._sse_end()
            except OSError:
                self.close_connection = True

        def _responses_prepare(self, req, cancel=None):
            responses_api.check_request(req)
            messages = responses_api.input_messages(req)
            tools, names, skipped = responses_api.request_tools(req)
            force = svc.force_text(forced_call(req.get("tool_choice"), tools))   # "required" / {"type": "function", "name": N}
            kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()})
            try:
                self._no_local_images(messages)              # as on the chat route: no file read for a foreign page
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None
            try:
                messages, validator = prepare_format(responses_api.text_format(req), messages, with_tools=bool(tools))
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            noted = svc.__dict__.setdefault("hosted_tools_noted", set())   # said once per tool, not per request
            if set(skipped) - noted:
                print(f"[strata] /v1/responses: left out the hosted tools {', '.join(sorted(set(skipped) - noted))} "
                      f"(this server cannot run them)", flush=True)
                noted.update(skipped)
            if req.get("max_output_tokens") is None and "max_tokens" in svc.shared:   # the shared settings
                req = {**req, "max_output_tokens": svc.shared["max_tokens"]}
            try:
                svc.reasoning_budget(req)                    # a bad value is a 400 before anything is sent
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            try:
                check_request_sampling(req)                   # the request is also the sampling dict (see below)
            except ValueError as e:                           # its message starts with the field's name: the param
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            svc.load()
            # #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt
            # starts as the cached one did; the parser and the response keep the request's own tools
            shown = responses_api.prompt_tools(req, tools) if svc.codex_compaction_cache else tools
            try:
                try:
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, int(req.get("max_output_tokens") or 0), force=force,
                                                          req=req, cancel=cancel)
                except ValueError:
                    if shown is tools:
                        raise
                    shown = tools                            # too long with the kept tools: the request as sent
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, int(req.get("max_output_tokens") or 0), force=force,
                                                          req=req, cancel=cancel)
            except ResponsesError:
                raise
            except ValueError as e:                          # too long for the context, an image without vision
                raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            if svc.codex_compaction_cache:
                responses_api.prompt_made(req, shown)
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
            # #4621 / #1917: what the client's own tool_search returned in THIS request's input is declared in the
            # conversation where the search answered; after the prompt is made (so its start, and the conversation
            # cache, stay as they were) the parser and the response accept exactly those names as declared - never a
            # guessed one.  tool_choice "none" (tools None) hides the found tools too.
            found, found_names = responses_api.client_found_tools(req)
            if tools is not None and found:
                tools = tools + [t for t in found if t["name"] not in names]
                names = {**found_names, **names}
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = responses_api.Assembler(req, svc.model_for(req), len(ids), names,
                                          "reasoning.encrypted_content" in include, validator is not None)
            # the request is also the sampling dict, as on the chat path (temperature, top_p, top_k, seed, ...)
            return ids, thinking, tools, max_new, asm, validator, req, force

        def _count_tokens(self, req):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run."""
            counter = svc.counter_for(req.get("model"))     # #38: another installed model's, its engine not started
            req = counter.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, counter.anthropic_think_unasked)
            stop_strings(req)                                 # the same 400 as the request itself would get
            check_request_sampling(req)                       # ... likewise a sampling field of the wrong type
            self._json(200, {"input_tokens": len(counter.encode_prompt(messages, tools, kw, store=False))})

        def _anthropic(self, req):
            svc.load()
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw = anthropic_to_messages(req, svc.anthropic_think_unasked)
            self._no_local_images(messages)
            callable_tools, deferred = anthropic_tools(req)     # #4663: the deferred tools are callable, unlisted
            if tool_choice_of(req.get("tool_choice"))[0] == "none":   # Anthropic's {"type": "none"}: no tools offered
                tools = callable_tools = None
            force = svc.force_text(forced_call(req.get("tool_choice"), tools, callable_tools))   # "any" / {"type": "tool", "name": N}
            max_new = token_limit(req.get("max_tokens"), "max_tokens") or 0   # 0/-1: the rest of the context
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            cancel = self.cancel                             # watched since _post() (#430 #431 #1999)
            try:
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, force=force, req=req, cancel=cancel)
            except ContextOverflow as e:
                raise ValueError(e.anthropic_text()) from None       # #4838: Anthropic's own wording first, PolyStrata's sentence after it
            # #6460: Claude Code's auto-compaction summary omits `thinking` and runs near the context limit. Under the
            # default `"anthropic_thinking": "model"`, unasked thinking can burn the little remaining output room and
            # produce an empty summary ("summarization produced empty response"). Disable unasked thinking when the
            # request did not ask for thinking/effort/budget and the prompt is near the context ceiling.
            req_effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
            asked_thinking = (req.get("thinking") is not None or bool(req_effort)
                              or req.get("reasoning_budget_tokens") is not None)
            ctx_limit = int(getattr(svc.engine, "max_context", 0) or 0)
            req_max = token_limit(req.get("max_tokens"), "max_tokens") or 0
            near_limit = bool(ctx_limit >= 32768 and len(ids) >= int(ctx_limit * 0.85))
            if thinking and not asked_thinking and near_limit and kw.get("enable_thinking") is not False:
                kw_no_think = {**kw, "enable_thinking": False}
                try:
                    ids, thinking, max_new = svc.prepare(messages, tools, kw_no_think, req_max, force=force, req=req, cancel=cancel)
                except ContextOverflow as e:
                    raise ValueError(e.anthropic_text()) from None
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            events = anthropic_events(svc, req, ids, thinking, callable_tools, max_new, cancel, force=force,
                                      deferred=deferred, note=self._note)
            events = self._capture(events, "anthropic")
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self._sse_write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self._sse_write(f"event: {name}\n".encode() + b"data: " +
                                        json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")
                svc.note_client_disconnect(cancel)
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                self._anthropic_failed(died_note(e), "api_error")
            except QueueWaitExpired as e:
                self._anthropic_failed(str(e), "rate_limit_error", code="queue_wait_timeout")
            except ValueError as e:                          # the engine's ERR after the stream started
                self._anthropic_failed(str(e), "api_error")
            except (GpuBusy, EngineStarting, EngineStuck, ModelBusy) as e:   # _post would write HTTP into the stream's body
                self._anthropic_failed(str(e), "overloaded_error" if isinstance(e, GpuBusy) else "api_error")
            except ClientGone:
                self.close_connection = True
                raise
            except Exception:                                # no silent end: the client would take it for a whole answer
                self._anthropic_failed(self._stream_crashed(), "api_error")

        def _anthropic_failed(self, message, kind, code=None):
            error = {"type": kind, **({"code": code} if code else {}), "message": message}
            err = {"type": "error", "error": error}
            self._note(error=err["error"])
            try:
                write = self._sse_write if getattr(self, "_sse_chunked", False) else self.wfile.write
                write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
                self.wfile.flush()
                if getattr(self, "_sse_chunked", False):
                    self._sse_end()
            except OSError:
                self.close_connection = True
                self._note(outcome="disconnected")

    return Handler


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def machine_ip() -> str | None:
    """The PC's real network IP (what another device types in): its IPv4 addresses on the networks, without loopback
    or link-local. None when the machine has none (only loopback, or only IPv6)."""
    ips = lan_addresses()
    return ", ".join(ips) if ips else None


def host_names_for(bind_host: str, allowed_hosts=(), trusted_origins=()) -> set[str]:
    """Every name this server answers to besides an IP address: localhost, the address it listens on, the config's
    allowed_hosts and trusted_origins' hosts, and - listening beyond this PC (0.0.0.0 or a LAN address) - this PC's
    name and LAN addresses (the LAN addresses matter for the Origin check, which takes no IP on trust)."""
    names = set(LOOPBACK_NAMES)
    bind = host_name(bind_host)
    if bind and bind not in ("0.0.0.0", "::"):
        names.add(bind)
    if bind not in LOOPBACK_NAMES:
        try:
            pc = socket.gethostname().lower()
            names.update((pc, pc + ".local"))
        except OSError:
            pass
        names.update(("host.docker.internal", *lan_addresses()))
    names.update(x for x in allowed_hosts if x != "*")
    names.update(filter(None, (host_name(o.split("://", 1)[-1]) for o in trusted_origins)))
    return names


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.server_ip = machine_ip()                       # About > This PC: the PC's real IP, worked out once at start
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.svc = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def start_engine_or_fallback(cfg: dict, exe: str, effort_end: list[str] | None, env: dict, lazy: bool, tok, *, offline: bool = False,
                             batch_telemetry=None):
    """Start the run config's engine. A config written for the all-cards split engine (strata_control/split_engine.py) carries the
    normal layer-split config under "split_fallback": if that engine refuses or fails to come up, say so in one plain line and start the
    normal one instead, so a start never fails because of the option. Any other config starts exactly as before."""
    fb = cfg.get("split_fallback")
    try:
        return StrataEngine(exe, engine_args(cfg, exe) + (effort_end or []), cwd=cfg.get("cwd"), log=cfg.get("log"), env=env, lazy=lazy,
                            retry_args=mtp_retry_args(cfg, exe, effort_end), retry_vram_args=nodraft_retry_args(cfg, exe, effort_end))
    except Exception as e:
        if not isinstance(fb, dict) or not fb.get("exe"):
            raise
        msg = str(e).strip()
        why = msg.splitlines()[0][:200] if msg else type(e).__name__
        # the engine's own reason ("sfnx: failed: ..." in its log tail, which the exception carries) is what a person needs to read
        own = next((ln.split("sfnx: failed: ", 1)[1].strip() for ln in reversed(msg.splitlines()) if "sfnx: failed: " in ln), "")
        if own:
            why = own[:300]
        log = cfg.get("log")
        if log:                                     # the normal engine writes the same log file: keep the split engine's
            try:
                os.replace(log, str(log) + ".split-engine")
            except OSError:
                pass
        print(f"[strata] The all-cards split engine could not start ({why}). Starting the normal layer split instead.", flush=True)
    cfg2 = {k: v for k, v in cfg.items() if k not in SPLIT_KEYS + ("exe", "args", "env", "layer_split", "replicas", "user_args", "drafting")}
    cfg2.update(fb)
    cfg2 = with_component_engine(cfg2)
    if engine_component.is_reference(cfg2["exe"]):
        exe2 = _component_exe(cfg2["exe"], cfg2)
    else:
        exe2 = cfg2["exe"] if os.path.isabs(cfg2["exe"]) else os.path.abspath(os.path.join(cfg2.get("cwd") or ".", cfg2["exe"]))
    env2 = child_env(cfg2, offline=offline)
    configure_batch_telemetry_env(env2, cfg2, batch_telemetry)
    effort2 = effort_end_args(cfg2, exe2, tok)
    engine = StrataEngine(exe2, engine_args(cfg2, exe2) + (effort2 or []), cwd=cfg2.get("cwd"), log=cfg2.get("log"), env=env2, lazy=lazy,
                          retry_args=mtp_retry_args(cfg2, exe2, effort2), retry_vram_args=nodraft_retry_args(cfg2, exe2, effort2))
    engine.info["split_fallback"] = True
    return engine


def start_replicas(cfg: dict, groups: list[list[int]], exe: str, effort_end: list[str], lazy: bool,
                   *, offline: bool = False):
    """Opt-in data-parallel replicas (serve/replicas.py): one StrataEngine per card group, each with its own cards, log
    and CPU cores, started together; the ReplicaEngine in front spreads the requests."""
    from serve import replicas as rp
    n = len(groups)
    cpus = rp.cpu_sets(n, cfg.get("replica_cpus") is not False)
    print(f"[strata] {n} replicas on the cards {' | '.join(','.join(map(str, g)) for g in groups)}"
          f"{' (own CPU cores each)' if cpus else ''}: requests go to the least busy one, a conversation back to its own",
          flush=True)
    engines: list = [None] * n
    errors: list = []
    arena, arena_note = rp.shared_arena_plan(cfg, n)         # opt-in: one copy of the experts in RAM for all replicas
    if arena_note:
        print(f"[strata] {arena_note}", flush=True)

    def one(i: int):
        rc = rp.replica_cfg(cfg, i, groups[i])
        if arena:
            rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
        try:
            engines[i] = StrataEngine(exe, engine_args(rc, exe) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                      env=child_env(rc, offline=offline), lazy=lazy, cpus=cpus[i] if cpus else None,
                                      retry_args=mtp_retry_args(rc, exe, effort_end), retry_vram_args=nodraft_retry_args(rc, exe, effort_end))
        except BaseException as e:        # noqa: BLE001
            errors.append((i, e))
    rc0 = rp.replica_cfg(cfg, 0, groups[0])
    warn_budget_over_ram(engine_args(rc0, announce=False) if "args" in rc0 else [])
    if os.environ.get("STRATA_REPLICA_START", "") == "serial":
        for i in range(n):
            one(i)
    else:
        ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if errors and arena and len(errors) < n:
        # a replica that died while it was reading the experts into the shared arena (or any other one that failed) while
        # another one is up: the living engine took the read over (the state word in the arena), so start the failed ones
        # once more on the same arena instead of giving up the sharing
        failed = sorted(i for i, _ in errors)
        errors.clear()
        print(f"[strata] replica(s) {', '.join(map(str, failed))} did not start; starting again on the shared expert arena",
              flush=True)
        for i in failed:
            one(i)
    if errors:
        for e in engines:
            if e is not None:
                try:
                    e.close()
                except Exception:        # noqa: BLE001
                    pass
        rp.remove_arena(arena)
        i, e = errors[0]
        if arena:       # a shared arena that could not be made (no room in /dev/shm, a file of another pack): as before
            print(f"[strata] replica {i} did not start with the shared expert arena ({e}); starting every replica with "
                  "its own copy of the experts instead", flush=True)
            return start_replicas({**cfg, "replica_shared_arena": False}, groups, exe, effort_end, lazy, offline=offline)
        raise SystemExit(f"[strata] replica {i} did not start: {e}")
    load = int(cfg.get("replica_load_tokens") or rp.LOAD_TOKENS)
    eng = rp.ReplicaEngine(engines, load_tokens=load)
    if arena:
        eng.__dict__["arena_file"] = arena
        import atexit
        atexit.register(rp.remove_arena, arena)             # (a killed server leaves the file: the next start sweeps it)
    return eng


def start_split(cfg: dict, spec: dict, exe: str, effort_end: list[str], lazy: bool, *, offline: bool = False):
    """Opt-in split serving (serve/split.py): a prefill engine and a decode engine, one card each, the same model and the
    same session settings.  Started one after the other, so a shared expert arena is filled once; the SplitEngine in
    front hands a long prompt from the first to the second."""
    from serve import split as sp
    sp.check_cfg(cfg, spec)
    arena, arena_note = sp.arena_path(cfg, spec)
    work = sp.session_dir(spec)
    print(f"[strata] split serving: the prompt is read on card {spec['prefill_gpu']}, the answer is made on card "
          f"{spec['decode_gpu']} (prompts with {spec['min_prompt_tokens']}+ new tokens are handed over); {arena_note}",
          flush=True)
    engines = {}
    try:
        for role in ("prefill", "decode"):
            rc = sp.role_cfg(cfg, spec, role)
            if arena:
                rc["args"] = list(rc["args"]) + ["--shared-expert-arena", arena]
            if role == "prefill":
                warn_budget_over_ram(engine_args(rc, announce=False) if "args" in rc else [])
            engines[role] = StrataEngine(exe, engine_args(rc, exe) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                         env=child_env(rc, offline=offline), lazy=lazy, retry_args=mtp_retry_args(rc, exe, effort_end), retry_vram_args=nodraft_retry_args(rc, exe, effort_end))
    except BaseException:
        for e in engines.values():
            try:
                e.close()
            except Exception:        # noqa: BLE001
                pass
        shutil.rmtree(work, ignore_errors=True)
        raise
    return sp.SplitEngine(engines["prefill"], engines["decode"], min_tokens=spec["min_prompt_tokens"], work_dir=work,
                          arena_file=arena)


#: AMD (HIP): the rule works there (the HIP reader starts on the first picture, +5.4 s on an R9700, and stops when idle) but is OFF by default: with no shrinking
#: expert cache on HIP the room has to stay in the reserve, so the engine gets no more slots (R9700, Qwen UD-Q4_K_XL: 7,959 against 7,943 with the reader on the card).
#: "elastic": true in the vision section asks for it.  Set True if the expert cache can give its room on HIP.
VISION_ON_DEMAND_AMD_BY_DEFAULT = False
#: Owner 11-11: on NVIDIA the on-demand reader holds no room back before the first picture (apply_vision_defaults); the shrinking expert cache
#: makes it.  In the resident RAM mode, where the cache cannot resize, the engine keeps the reader's room in its reserve itself
#: (include/strata/core/reader_room.hpp).
VISION_NO_RESERVE_BY_DEFAULT = True


def vision_on_demand_by_default(cfg: dict) -> bool:
    """True when this config's GPU reader should start on demand without the config saying so: a GPU reader (vision.gpu) of the NVIDIA
    kind (or AMD's, with its CPU reader) on one GPU, no batch slots, no --kv-grow, no helper caches, and nothing in the vision section that says otherwise.  Not Intel or a Mac (not measured there), not a reader pinned to another card (vision.cuda_device)."""
    vis = cfg.get("vision")
    if not VISION_ON_DEMAND_BY_DEFAULT or not isinstance(vis, dict) or vis.get("gpu") is not True or "elastic" in vis:
        return False
    if vis.get("cuda_device") is not None or sys.platform == "darwin":
        return False
    backend = cfg.get("backend")
    if backend not in (None, "cuda", "hip"):
        return False
    args = [str(a) for a in (cfg.get("args") or [])]
    if len(gpu_list(cfg)) > 1 or parallel_slots(cfg) or any(a in args for a in _ON_DEMAND_NOT_WITH):
        return False
    name = re.split(r"[\\/:]", str(vis.get("exe") or ""))[-1].lower()      # a path or a "component:..." reference
    if backend == "hip":       # AMD: the HIP reader, with the CPU reader setup wrote beside it to read when the card has no room
        return VISION_ON_DEMAND_AMD_BY_DEFAULT and name in (vision_reader.GPU_READER, vision_reader.GPU_READER + ".exe") and bool(vis.get("cpu_exe"))
    if vision_reader.shared_memory_nvidia_host():      # a DGX Spark: the reader stays loaded (owner 2026-11-11; vision_reader.shared_memory_nvidia_host)
        return False
    return name in (vision_reader.CPU_READER, vision_reader.CPU_READER + ".exe")


def apply_vision_defaults(cfg: dict) -> dict:
    """cfg with the on-demand reader switched on (vision.elastic) where vision_on_demand_by_default says so; the same dict.
    NVIDIA (owner 11-11, "picture reader loaded on demand with no memory reserve": Ok): no room is held back for the reader before the first
    picture.  The expert cache is started in segments ("vram_elastic": the engine's --vram-elastic) and makes the reader's room when a picture
    arrives, then takes it back after vision.elastic_idle_s; the reserve setup wrote (700 MiB, or none) stays as it is.  Measured on an RTX A6000
    (UD-Q4_K_XL partly streamed): 13,526 expert slots before any picture, as with the processor reader, against 13,077 with the room held back.
    A config that says "vram_elastic" itself, and AMD (no shrinking expert cache on HIP), keep the room in the reserve as before: the reserve
    setup writes for a GPU reader that stays on the card (700 MiB, or none) becomes VISION_RESERVE_MIB; a reserve the person or the app chose
    (any other number) is kept."""
    if not vision_on_demand_by_default(cfg):
        return cfg
    cfg["vision"] = {**cfg["vision"], "elastic": True}
    if VISION_NO_RESERVE_BY_DEFAULT and cfg.get("backend") != "hip" and "vram_elastic" not in cfg:
        cfg["vram_elastic"] = True                     # the cache gives the reader its room when a picture comes; nothing is held back before
        return cfg
    args = list(cfg.get("args") or [])
    if "--vram-reserve-mib" not in args[:-1]:
        args += ["--vram-reserve-mib", str(VISION_RESERVE_MIB)]
    elif args[args.index("--vram-reserve-mib") + 1] == "700":
        args[args.index("--vram-reserve-mib") + 1] = str(VISION_RESERVE_MIB)
    cfg["args"] = args
    return cfg


def main(argv=None, *, lifecycle_event=None, interrupt_exit_code: int = 0) -> int:
    """Serve until stopped. For as long as it runs this server holds the shared activity lease of the runtime folder (the same one `strata serve` and
    a runtime host take), so `strata update` and a calibration run see an engine that was started by running this file directly - the desktop app's
    source install does - and wait for it or refuse, instead of test-starting a second copy of the model beside it (#4463). A lease that cannot be
    taken (an exclusive holder, a runtime folder that is not usable) never stops the server.

    Its console output goes through a bounded queue (serve/nonblocking_out.py, #4479 / #2481): a console that stops taking output must not hold a
    request's turn, a cancel or an admission.  STRATA_BLOCKING_CONSOLE=1 turns it off (testers)."""
    quiet_crash_env()                                  # every child inherits it: no gdb on a user's machine (strata_control/childenv.py)
    limit_own_arenas()                                 # a server started by hand: glibc arenas capped as the managed one is (childenv.arena_env)
    arm_faulthandler()                                 # #5787: a native death names its Python line in this server's own output
    lease = None
    try:
        from strata_control import runtime as _runtime
        lease = _runtime.acquire_activity_lease(shared=True)
    except Exception:                                  # noqa: BLE001 - serving never depends on the lease
        lease = None
    last_run = lastrun.begin(os.environ.get("STRATA_RUNTIME_PROFILE")) if lastrun.wants(argv) else None   # P4b: says what happened to the last run, if it did not end normally
    try:
        if os.environ.get("STRATA_BLOCKING_CONSOLE") == "1":
            return _main(argv, lifecycle_event=lifecycle_event, interrupt_exit_code=interrupt_exit_code)
        from serve.nonblocking_out import decoupled_console
        with decoupled_console():
            return _main(argv, lifecycle_event=lifecycle_event, interrupt_exit_code=interrupt_exit_code)
    finally:
        lastrun.end(last_run)
        if lease is not None:
            try:
                os.close(lease)
            except OSError:
                pass


def run_config(path, overrides: dict | None = None) -> dict:
    """A run config as the server uses it, at the start and at every switch to it (#37): read_config(), an option
    written as one entry of "args" split (#2267), "--reasoning-effort" lifted out of them (#1641), and the command
    line's --gpu / --replicas / --parallel (`overrides`) written in.  SystemExit for JSON that cannot be read."""
    cfg = read_config(path)
    split_joined_args(cfg)
    lift_reasoning_effort_arg(cfg)
    cfg.update(overrides or {})
    return cfg


def model_settings(cfg: dict, overrides: dict | None = None) -> dict:
    """#37: what a model's own run config sets on the Service ({attribute: value}), read at the start and again at every
    switch to that model (Service.apply_settings).  `overrides` are the command line's --(no-)fit-max-tokens, --idle-unload,
    --min-free-vram-mib and --before-load, which win for every model.  ValueError names a bad value; nothing is set
    then, so a switch to a model with a bad config leaves the loaded one alone.  The keys of the server itself (host,
    api_key, allowed_hosts, cors_origins, ...) are main()'s: they come from the config the server started with."""
    over = {k: v for k, v in (overrides or {}).items() if v is not None}

    def flag(key):                                     # an opt-in that is true or false (absent: false)
        v = cfg.get(key, False)
        if not isinstance(v, bool):
            raise ValueError(f"\"{key}\" must be true or false, not {v!r}")
        return v

    def number(key, kind, words):
        try:
            return kind(cfg.get(key) or 0)
        except (TypeError, ValueError):
            raise ValueError(f"\"{key}\" must be {words}, not {cfg.get(key)!r}") from None

    effort = None
    if cfg.get("reasoning_effort") is not None:        # #1641: the thinking level of requests that name none
        is_ink = ("inkling" in str(cfg.get("model_name") or "").lower()
                  or any("inkling" in str(x).lower() for x in (cfg.get("args") or ())))
        is_q4 = ("qwen4" in str(cfg.get("model_name") or "").lower()
                 or (poly_engine(cfg) and cfg.get("arch") == "qwen4exp")
                 or any("qwen4" in str(x).lower() for x in (cfg.get("args") or ())))
        effort = clean_shared_defaults({"reasoning_effort": cfg["reasoning_effort"]},
                                       hy4=hy4_kind.is_hy4(cfg), inkling=is_ink, qwen4=is_q4).get("reasoning_effort")
    mode = str(cfg.get("anthropic_thinking") or "model")   # #278: "on_request" = only when the request asks
    if mode not in ("model", "on_request"):
        raise ValueError(f"anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    warm = cfg.get("warm_start", False)                # true, or the chat request whose first turn is the start
    if not isinstance(warm, (bool, str)) or warm == "":
        raise ValueError(f"\"warm_start\" must be true, false or the path of a chat request (a JSON file), not {warm!r}")
    rs = cfg.get("repeat_stop_tokens", REPEAT_STOP_TOKENS)   # #606: opt-out with 0
    if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
        raise ValueError(f"\"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not {rs!r}")
    budget = cfg.get("reasoning_budget_tokens")        # #123: a default thinking budget for every request
    if budget is not None:
        budget_tokens(budget)
    loops = cfg.get("reasoning_loop_recovery", False)  # #728: false (default) | "stop" | "recover" (true)
    if loops is True:
        loops = "recover"
    if loops is not False and loops not in ("stop", "recover"):
        raise ValueError(f"\"reasoning_loop_recovery\" must be false, \"stop\" or \"recover\", not {loops!r}")
    try:
        timeout = float(cfg.get("before_load_timeout_s") or BEFORE_LOAD_TIMEOUT_S)
    except (TypeError, ValueError):
        timeout = BEFORE_LOAD_TIMEOUT_S
        print(f"[strata] \"before_load_timeout_s\" in the config is not a number; using {timeout:g} s", flush=True)
    return {
        # on unless the command line or the config turns it off (0.2.17: a max_tokens that does not fit is shortened, not a 400)
        "fit_max_tokens": over["fit_max_tokens"] if "fit_max_tokens" in over else cfg.get("fit_max_tokens") is not False,
        "reasoning_close_retry": cfg.get("reasoning_close_retry") is True,   # #1053: opt-in, off by default
        "drop_oldest": cfg.get("drop_oldest") is True,                       # #17: opt-in, off by default
        "truncate_middle": cfg.get("truncate_middle") is True,               # opt-in, off by default
        "preserve_thinking": cfg.get("preserve_thinking") is True,           # #25: opt-in, off by default
        "config_effort": effort,
        "codex_thread_titles": cfg.get("codex_thread_titles") is True,       # #923: opt-in, off by default
        "codex_compaction_cache": cfg.get("codex_compaction_cache") is True,  # #924: opt-in, off by default
        "aliases": alias_list(cfg.get("aliases")),                           # #297: other names the model answers to
        "anthropic_think_unasked": mode == "model",
        "tool_call_recovery": flag("tool_call_recovery"),                    # opt-in: see OutputParser's recover
        "warm_start": warm,                                                  # opt-in: see Service.start_warm
        "pin_dir": over["pin_dir"] if "pin_dir" in over else cfg.get("pin_dir") or None,
        "cache_dir": over["cache_dir"] if "cache_dir" in over else cfg.get("cache_dir") or None,
        "pin_cache_mib": over["pin_cache_mib"] if "pin_cache_mib" in over else number("pin_cache_mib", int, "a whole number of MiB"),
        "repeat_stop_tokens": rs,
        "reasoning_budget_tokens": budget if budget is not None else 0,
        "reasoning_loop_recovery": loops,
        "idle_unload_s": over["idle_unload_s"] if "idle_unload_s" in over else
        number("idle_unload_s", float, "a number of seconds"),
        "min_free_vram_mib": over["min_free_vram_mib"] if "min_free_vram_mib" in over else
        number("min_free_vram_mib", int, "a whole number of MiB"),
        "before_load": over.get("before_load") or cfg.get("before_load") or None,
        "before_load_timeout_s": timeout,
        "before_load_ignore_failure": cfg.get("before_load_ignore_failure") is True,
        "before_load_strict": cfg.get("before_load_strict") is True,
        "memory_debug": bool(os.environ.get("STRATA_MEMORY_DEBUG")) or cfg.get("memory_debug") is True,
        # 0.1.45: the model card's sampling (MODEL_CARD_SAMPLING) for the Strata project's families and Qwen4 on
        # strata-poly (which declares "arch": "qwen4exp"); other models on strata-poly have no "arch" and keep
        # their own defaults
        "model_arch": "qwen4exp" if cfg.get("arch") == "qwen4exp" else (
            None if poly_engine(cfg) else cfg.get("arch") or "qwen4exp"),
        "answer_room": cfg.get("answer_room") is not False,                 # 0.1.45: see ANSWER_ROOM_MIN_CAP
    }


def load_tokenizer(tpath: Path):
    """The tokenizer of a model's tokenizer directory (tools/strata_tokenizer.py wrote it), or None when the
    directory has none."""
    if not (tpath / "vocab.json").exists():
        return None
    import strata_tokenizer as ST
    return ST.Tokenizer.from_dir(tpath)


def engine_exe(cfg: dict) -> str:
    """The config's engine as an absolute path.  A relative "exe" is the config's cwd's: Windows' CreateProcess resolves
    "engine/strata.exe" against nothing it is told about (WinError 2)."""
    return cfg["exe"] if os.path.isabs(cfg["exe"]) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))


_start_options = {"offline": False, "batch_telemetry": None}   # the command line's: the same for every model this process starts


def start_model(cfg: dict, tok, lazy: bool = False):
    """A run config's engine, started (with `lazy`: left for the first request to start), and its vision encoder:
    (engine, vision, sampling defaults, the engine's arguments for an effort at the end or None, and the replica
    card groups).  SystemExit for
    a config that cannot be used, RuntimeError for an engine that does not start."""
    offline, batch_telemetry = _start_options["offline"], _start_options["batch_telemetry"]
    vision = None
    # The engine's own environment. It carries the offline policy too: an engine that fetched a
    # missing shard or a plugin would break the promise the flag makes.
    env = child_env(cfg, offline=offline)
    configure_batch_telemetry_env(env, cfg, batch_telemetry)
    sampling_defaults = sampling_defaults_from_config(cfg)
    if sampling_defaults:
        pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
        print(f"[strata] sampling defaults from the config: {pretty}", flush=True)
    for line in card_roles_lines(cfg):             # the card roles: said first; every card Off stops here, before anything touches a card
        print(line, flush=True)
    if cfg.get("vision"):
        elastic = cfg["vision"].get("elastic") is True
        print("the vision encoder starts with the first picture (elastic) ..." if elastic else
              "loading the vision encoder ..." if not lazy else
              "vision encoder unloaded; it starts with the model ...", flush=True)
        # relative paths are the config's cwd's, as for the engine below
        vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                for k, v in cfg["vision"].items() if not (k == "exe" and engine_component.is_reference(v))}
        if engine_component.is_reference(cfg["vision"].get("exe")):     # the engine from the component folder
            vcfg["exe"] = _component_exe(cfg["vision"]["exe"], cfg)
        pw_cap = _configured_pool_workers(cfg)
        if pw_cap is not None and not vcfg.get("threads"):              # #6497: inherit explicit CPU thread cap
            vcfg["threads"] = pw_cap
        if vcfg.get("elastic") is True and vcfg.get("gpu") and poly_engine(cfg):
            # the turns around the encoder ask for a reserve of 0: the whole cache for the Strata project's engine,
            # strata-poly's smallest reserve (256 MiB, under the one it started with)
            print('[strata] the vision section\'s "elastic" does not start a GPU encoder on demand with strata-poly: '
                  "the encoder starts with the model (an encoder on the CPU starts with the first picture)", flush=True)
            vcfg["elastic"] = False
        elif vcfg.get("elastic") is True and layer_split_of(cfg):
            # the engine turns --vram-elastic off on a layer split (a cache per GPU): the encoder still starts
            # with the first picture and stops when idle, but its VRAM has to be free already
            print('[strata] images: on a layer split the expert cache cannot make room for the image encoder (the '
                  'engine turns --vram-elastic off); keep its VRAM free with "--vram-reserve-mib" on the '
                  "encoder's GPU, or the first picture may not get it", flush=True)
        vision = Vision(vcfg, log=appendlog.open_append(cfg["log"]) if cfg.get("log") else None,
                        env=vision_env(cfg, env), lazy=lazy)
    print("model unloaded; the first request loads it ..." if lazy else
          "loading the model (the first start takes a minute or two) ...", flush=True)
    warn_budget_over_ram(engine_args(cfg, announce=False) if "args" in cfg else [])      # #1080
    note = card_note(cfg, env)
    if note:
        print(note, flush=True)
    arch_line = engine_arch_note(cfg)
    if arch_line:
        print(arch_line, flush=True)
    igpu_line = igpu_split_warning(cfg)
    if igpu_line:
        print(igpu_line, flush=True)
    if layer_split_of(cfg):
        try:
            split = layer_split_value(cfg)          # #644: before the (minutes-long) start
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        print(f"[strata] layer split across GPUs {gpu_list(cfg)} ({split})", flush=True)
    elif len(gpu_list(cfg)) > 1:
        print(f"[strata] GPUs {gpu_list(cfg)}: the later card(s) serve as the peer expert tier (--peer-device)",
              flush=True)
    # a relative "exe" is the config's cwd's: Windows' CreateProcess resolves "engine/strata.exe" against nothing
    # it is told about (WinError 2), so it is made absolute here
    if engine_component.is_reference(cfg["exe"]):      # "component:strata-engine": the engine package for this PC
        exe = _component_exe(cfg["exe"], cfg)
    else:
        exe = cfg["exe"] if os.path.isabs(cfg["exe"]) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
    try:
        silence = engine_silence_s(cfg)             # #481: checked before the (minutes-long) start
        apply_ready_timeout(cfg)
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    try:
        effort_end = effort_end_args(cfg, exe, tok)  # #458
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    from serve import replicas as rp
    try:
        groups = rp.gpu_groups(cfg)
    except rp.ReplicaConfigError as e:
        raise SystemExit(f"[strata] config {e}")
    from serve import split as split_mod
    try:
        split = split_mod.split_spec(cfg)
        if split:
            split_mod.check_cfg(cfg, split)
    except split_mod.SplitConfigError as e:
        raise SystemExit(f"[strata] config {e}")
    if groups:
        engine = start_replicas(cfg, groups, exe, effort_end or [], lazy, offline=offline)
    elif split:
        engine = start_split(cfg, split, exe, effort_end or [], lazy, offline=offline)
    else:
        engine = start_engine_or_fallback(cfg, exe, effort_end, env, lazy, tok, offline=offline, batch_telemetry=batch_telemetry)
    engine.silence_s = silence                      # an attribute of its own: restart() keeps it
    warn_tight_ram(engine.info.get("arena_mib"))
    note = desktop_vram_note(cfg.get("backend"), engine.info.get("vram_free_mib"), engine.spawn[1],
                             linux_desktop()) if not groups and not split else None
    if note:                                        # #560 #516: before --open starts a browser on that card
        print(note, flush=True)
    return engine, vision, sampling_defaults, effort_end, groups


def shutdown(svc: Service, httpd, hub=None) -> None:
    """Ctrl+C / SIGTERM: stop serving, then end the engine and the vision encoder that run now - after a switch not the
    ones the server started with (#37) - and the MCP servers PolyStrata started."""
    engine, vision = svc.engine, svc.vision
    svc.idle_stop.set()                                 # no idle unload of an engine that is being closed
    closers = [httpd.shutdown, getattr(engine, "close", None), vision.shutdown if vision else None,
               hub.close if hub is not None else None]
    for close in filter(None, closers):
        try:
            close()
        except KeyboardInterrupt:                       # a second Ctrl+C: don't wait for the engine to free its memory
            if getattr(engine, "proc", None):
                engine.proc.kill()
    try:
        from serve import cache_drop
        cache_drop.drop_after_exit(engine)               # opt-in (STRATA_DROP_CACHE_ON_EXIT=1), default unchanged
    except Exception as e:  # noqa: BLE001 - never block the exit
        print(f"[strata] could not release the model files' cache: {e}", flush=True)


def _autocorrect_shape_config(cfg: dict) -> None:
    """Auto-correct misconfigured Hy4-Flash run configs whose `--native` / `--model` points to a shape-engine
    `.strata`/`.gguf` file while `arch` / `exe` were left as the generic `strata-engine`."""
    if not isinstance(cfg, dict):
        return
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    model_val = None
    for i, tok in enumerate(args):
        if tok in ("--native", "--model") and i + 1 < len(args):
            model_val = str(args[i + 1])
            break
    if not model_val:
        return
    exe = str(cfg.get("exe") or "")
    exe_base = exe.replace("\\", "/").rsplit("/", 1)[-1].lower()
    generic_exe = (not exe) or exe == "component:strata-engine" or exe_base in ("strata", "strata.exe")
    if hy4_kind.is_hy4_model_path(model_val) or "--engram" in args:
        if cfg.get("arch") != hy4_kind.ARCH:
            cfg["arch"] = hy4_kind.ARCH
        if generic_exe:
            cfg["exe"] = hy4_kind.REFERENCE


def _ensure_shape_tokenizer(cfg: dict, tpath: Path) -> bool:
    """Auto-generate missing `vocab.json` on the fly locally for Hy4-Flash (`.strata`/`.gguf`) models before failing
    with 'the model's tokenizer is missing'. Local-only (zero network calls on the start path)."""
    if (tpath / "vocab.json").exists():
        return True
    if not isinstance(cfg, dict):
        return False
    args = cfg.get("args") if isinstance(cfg.get("args"), list) else []
    model_raw = next((str(args[i + 1]) for i, tok in enumerate(args) if tok in ("--native", "--model") and i + 1 < len(args)), None)
    if not hy4_kind.is_hy4(cfg) and not (model_raw and hy4_kind.is_hy4_model_path(model_raw)):
        return False
    cwd = Path(str(cfg.get("cwd") or "."))
    model_path = None
    if model_raw:
        p = Path(model_raw)
        model_path = p if p.is_absolute() else (cwd / p)
    tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        tok_mod = __import__("hy4_tokenizer")
    except Exception:                                   # noqa: BLE001
        return False
    # 1. Direct Python Section 0 read from `.strata`
    if model_path is not None and model_path.is_file() and model_path.suffix.lower() == ".strata":
        try:
            tok_mod.convert_manifest(tok_mod.read_manifest(model_path), tpath)
            if (tpath / "vocab.json").exists():
                print(f"[strata] generated missing tokenizer from {model_path.name} -> {tpath}", flush=True)
                return True
        except Exception:                               # noqa: BLE001
            pass
    # 2. Companion tokenizer.json / tokenizer.hf.json + chat_template.jinja
    search_dirs: list[Path] = []
    if model_path is not None:
        search_dirs.append(model_path.parent)
    for d in (tpath, tpath.parent):
        if d not in search_dirs:
            search_dirs.append(d)
    for base in search_dirs:
        if not base.is_dir():
            continue
        for tok_name in ("tokenizer.json", "tokenizer.hf.json"):
            tj = base / tok_name
            ct = base / "chat_template.jinja"
            if tj.is_file() and ct.is_file():
                try:
                    tok_mod.convert_files(tj, ct, tpath)
                    if (tpath / "vocab.json").exists():
                        print(f"[strata] generated missing tokenizer from {tj} -> {tpath}", flush=True)
                        return True
                except Exception:                       # noqa: BLE001
                    pass
    # 3. Export via the shape engine binary (`--export-tokenizer`)
    if model_path is not None and model_path.is_file() and model_path.suffix.lower() == ".strata":
        try:
            resolved = with_component_engine(dict(cfg))
            exe_raw = resolved.get("exe")
            exe = Path(exe_raw) if exe_raw else None
            if exe is not None and not exe.is_absolute():
                exe = cwd / exe
            if exe is not None and exe.is_file():
                raw = tpath.with_name(tpath.name + "-export")
                raw.mkdir(parents=True, exist_ok=True)
                env = quiet_crash_env(dict(os.environ))
                var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
                dirs = [str(exe.resolve().parent)] + [str(d) for d in (resolved.get("lib_dirs") or []) if Path(d).is_dir()]
                env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
                done = subprocess.run([str(exe), "--export-tokenizer", str(model_path), str(raw)],
                                      capture_output=True, text=True, errors="replace", timeout=60, env=env)
                if done.returncode == 0 and (raw / "tokenizer.hf.json").is_file() and (raw / "chat_template.jinja").is_file():
                    tok_mod.convert_files(raw / "tokenizer.hf.json", raw / "chat_template.jinja", tpath)
                    if (tpath / "vocab.json").exists():
                        print(f"[strata] exported missing tokenizer via {exe.name} -> {tpath}", flush=True)
                        return True
        except Exception:                               # noqa: BLE001
            pass
    return (tpath / "vocab.json").exists()


def _main(argv=None, *, lifecycle_event=None, interrupt_exit_code: int = 0) -> int:
    try:                                               # files made by a run as administrator still belong to the user
        from strata_control import private_files as _pf
        _pf.adopt_user_defaults()
    except Exception:
        pass
    event_sink = lifecycle_event

    def notify_lifecycle(kind: str, payload: dict) -> None:
        nonlocal event_sink
        if event_sink is None:
            return
        try:
            event_sink(kind, payload)
        except (OSError, ValueError):
            # A closed event consumer must not strand the owned engine or API.
            event_sink = None

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "strata"], default="mock")
    ap.add_argument("--config", help="strata engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network, :: = all IPv6 interfaces (set an API key); also \"host\" in the config")
    ap.add_argument("--script-cycle", action="store_true",
                    help="with --script given more than once: repeat the scripts by position instead of advancing "
                         "to the last one and staying there, so extra requests a harness makes (a session title, "
                         "a re-ask after a tool result) cannot shift the sequence")
    ap.add_argument("--script-delay", type=float, default=0.0,
                    help="seconds to wait between the mock engine's tokens, so a turn stays live long enough for a "
                         "client to cancel it; the mock honours cancellation between tokens")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--ready-file", help="write a JSON instance record once the API is bound and model state is known")
    ap.add_argument("--owner-fd", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--shutdown-timeout", type=float, default=None,
                    help="opt-in graceful drain deadline in seconds (0..300) before owned requests are cancelled")
    ap.add_argument("--parallel", type=int, default=None,
                    help="request this many simultaneous engine slots without changing the saved config")
    ap.add_argument("--batch-groups", default=None,
                    help="pipeline groups: auto or a positive integer, without changing the saved config")
    ap.add_argument("--max-queue", type=int, default=None,
                    help="maximum inference calls waiting beyond effective engine slots; 0 refuses overload")
    ap.add_argument("--queue-timeout", type=float, default=None,
                    help="maximum seconds waiting for the first engine turn (0.1..600; off by default)")
    ap.add_argument("--batch-telemetry", action=argparse.BooleanOptionalAction, default=None,
                    help="opt in to low-rate engine decode-window samples for /v1/telemetry")
    ap.add_argument("--offline", action="store_true",
                    help="do not fetch remote image URLs or start MCP/tool subprocesses")
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(the default; kept so older scripts keep working)")
    ap.add_argument("--no-fit-max-tokens", action="store_true",
                    help="answer 400 when prompt + max_tokens does not fit the context, like llama.cpp "
                         "(also \"fit_max_tokens\": false in the config). A prompt that alone does not fit is always 400")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $STRATA_API_KEY. "
                         "Several keys: separate them with commas (key1,key2), as llama.cpp does")
    ap.add_argument("--no-api-key", action="store_true",
                    help="serve on the network without an API key (anyone who can reach the port can use the model; "
                         "also \"api_key\": \"none\" in the config). Warns once, never refuses")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); a request with \"strata_mcp\": true can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true", help="start the API unloaded (the engine and the vision encoder start with the first request)")
    ap.add_argument("--api-monitor", action="store_true",
                    help="the API request monitor at /api-monitor: keeps the last 100 requests' prompts and answers in "
                         "memory (also \"api_monitor\": true in the config; off by default)")
    ap.add_argument("--strict-model", action="store_true",
                    help="reject requests whose 'model' is not the loaded model or an alias "
                         "(also \"strict_model\": true in the config or $STRATA_STRICT_MODEL=1)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME (also \"slot_save_path\" in the config)")
    ap.add_argument("--pin-dir", default=None, metavar="DIR",
                    help="opt-in directory for persisted <name>.bin Host-RAM prefix pins (also \"pin_dir\" in the config)")
    ap.add_argument("--cache-dir", default=None, metavar="DIR",
                    help="opt-in cache directory (<dir>/pins holds persisted prefix pins; also \"cache_dir\" in the config)")
    ap.add_argument("--pin-cache-mib", type=int, default=None, metavar="MIB",
                    help="RAM budget in MiB for named pinned prefixes (default 0 = unlimited)")
    ap.add_argument("--replicas", type=int, default=None, metavar="N",
                    help="data-parallel replicas (opt-in): cut the \"gpu\" list into N equal groups and run one engine on "
                         "each, requests spread over them (also \"replicas\" in the config: a number, or "
                         "[{\"gpus\": [0, 1]}, {\"gpus\": [2, 3]}])")
    ap.add_argument("--switch-on-request", action="store_true",
                    help="list every installed model (each strata-<model>.json beside the config) in /v1/models, and "
                         "load the one a request names, the loaded one stopped first (also \"switch_on_request\": "
                         "true in the config; default: every request is answered by the loaded model)")
    ap.add_argument("--split-serve", default=None, metavar="PREFILL,DECODE",
                    help="split serving (opt-in): one engine on card PREFILL reads the prompt, a second on card DECODE makes "
                         "the answer, the session handed over in RAM (also \"split_serve\" in the config: "
                         "{\"prefill_gpu\": 0, \"decode_gpu\": 1}; docs/SPLIT_SERVE.md)")
    launch_args = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(launch_args)
    cfg_overrides = {}                                  # #37: written into every model's config, this one's and a switch's
    if a.engine == "strata" and (_rt := rttime_limit_note()):   # #3238: say it before the first unexplained -9
        print("[strata] WARNING: " + _rt, flush=True)
    global OPENS_BROWSER
    OPENS_BROWSER = bool(a.open)
    # Every ordinary way of being asked to stop takes Ctrl+C's path (QUIT to the engine, then exit): SIGTERM (#96 docker
    # stop; systemd), SIGHUP (the terminal closed, ssh dropped), and on Windows Ctrl+Break and the console's close,
    # logoff and shutdown events. They are installed before anything slow starts, so one that arrives while the model
    # loads is not the default "die at once". SIGINT keeps Python's own handler (a second Ctrl+C stops waiting).
    termination = "sigint"
    finished = threading.Event()                        # set when the clean stop is over (a Windows console handler waits for it)

    def request_stop(reason: str):
        nonlocal termination
        termination = reason
        if threading.current_thread() is threading.main_thread():
            raise KeyboardInterrupt
        import _thread
        _thread.interrupt_main()
    lifeline.install_stop_handlers(request_stop, finished)
    if a.owner_fd is not None:
        try:
            owner_guard.start(a.owner_fd, grace=(a.shutdown_timeout or 0) + 40)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
    if a.shutdown_timeout is not None and not 0 <= a.shutdown_timeout <= 300:
        ap.error("--shutdown-timeout must be in 0..300 seconds")
    config_bytes = Path(a.config).read_bytes() if a.config else b""
    cfg = parse_config_text(config_bytes.decode("utf-8-sig"), a.config) if a.config else {}   # Notepad adds a BOM
    split_joined_args(cfg)
    from strata_control import retired
    _ds = retired.config_reason(cfg) if a.config else None
    if _ds:                                             # DeepSeek: this PolyStrata no longer runs it; stop before the engine starts (retired.py)
        print(retired.server_line(_ds), flush=True)
        return 2
    if a.config and a.engine == "strata" and not hy4_kind.is_hy4(cfg):     # (the Hy4-Flash engine has no tuning knobs)
        cfg = apply_saved_tuning(cfg)
    attestation_key = os.environ.pop("STRATA_OWNER_ATTEST_KEY", None)
    launch_attestation = None
    if a.owner_fd is not None:
        if attestation_key is None or not re.fullmatch(r"[0-9a-f]{64}", attestation_key):
            ap.error("owned server needs a private launch attestation key")
        launch_attestation = launch_identity.attestation(bytes.fromhex(attestation_key),
                                                          config_bytes, launch_args)
    if "batch_telemetry" in cfg and type(cfg["batch_telemetry"]) is not bool:
        ap.error("batch_telemetry must be true or false")
    try:
        ready_path = ready_file.preflight(a.ready_file) if a.ready_file else None
    except ValueError as e:
        ap.error(str(e))
    max_queue = a.max_queue if a.max_queue is not None else cfg.get("max_queue")
    if max_queue is not None and (isinstance(max_queue, bool) or not isinstance(max_queue, int)
                                  or not 0 <= max_queue <= 4096):
        ap.error("--max-queue / max_queue must be a whole number in 0..4096")
    queue_timeout = a.queue_timeout if a.queue_timeout is not None else cfg.get("queue_timeout")
    if queue_timeout is not None and (isinstance(queue_timeout, bool) or not isinstance(queue_timeout, (int, float))
                                      or not math.isfinite(queue_timeout) or not 0.1 <= queue_timeout <= 600):
        ap.error("--queue-timeout / queue_timeout must be finite seconds in 0.1..600")
    if queue_timeout is not None and max_queue is None:
        ap.error("--queue-timeout requires --max-queue / max_queue to bound pending calls")
    if a.parallel is not None:
        if a.parallel < 1 or a.parallel > 1024:
            ap.error("--parallel must be in 1..1024; the engine may reduce it to the supported count")
        if parallel_flag_conflicts(cfg):
            ap.error("--parallel conflicts with an explicit --batch/--slots in the saved engine args")
        cfg["parallel"] = cfg_overrides["parallel"] = a.parallel
    if a.batch_groups is not None:
        if a.batch_groups != "auto" and (not a.batch_groups.isdecimal() or int(a.batch_groups) < 1):
            ap.error("--batch-groups must be auto or a positive integer")
        if not cfg or "args" not in cfg:
            ap.error("--batch-groups needs an engine config")
        if "--batch-groups" in cfg["args"]:
            ap.error("--batch-groups conflicts with the saved engine args")
        cfg["args"] = [*cfg["args"], "--batch-groups", a.batch_groups]
    lift_reasoning_effort_arg(cfg)
    if a.replicas is not None:
        cfg["replicas"] = cfg_overrides["replicas"] = a.replicas
    if a.split_serve is not None:
        pair = [x.strip() for x in a.split_serve.split(",")]
        if len(pair) != 2 or not all(x.isdecimal() for x in pair):
            ap.error("--split-serve takes two card numbers: PREFILL,DECODE (for example 0,1)")
        cfg["split_serve"] = {**(cfg.get("split_serve") if isinstance(cfg.get("split_serve"), dict) else {}),
                              "prefill_gpu": int(pair[0]), "decode_gpu": int(pair[1])}
    if a.gpu is not None:
        cfg_overrides["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    if a.pin_dir is not None:
        cfg_overrides["pin_dir"] = a.pin_dir
    if a.cache_dir is not None:
        cfg_overrides["cache_dir"] = a.cache_dir
    if a.pin_cache_mib is not None:
        if a.pin_cache_mib < 0:
            ap.error("--pin-cache-mib must be 0 or more")
        cfg_overrides["pin_cache_mib"] = a.pin_cache_mib
    # (the file was read above, its saved tuning, --parallel, --batch-groups and --split-serve put on it: read again,
    # it lost them, and a server started with --parallel 16 answered one request at a time)
    cfg = {**cfg, **cfg_overrides} if a.config else dict(cfg_overrides)
    if a.config and not cfg.get("pin_dir") and not cfg.get("cache_dir"):
        default_pins = Path(a.config).with_name(Path(a.config).stem + ".pins")
        if default_pins.is_dir() and any(default_pins.glob("*.bin")):
            cfg["_existing_pin_dir"] = str(default_pins)
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    supplied_args = argv if argv is not None else sys.argv[1:]
    if ("STRATA_API_KEY" in os.environ and not os.environ["STRATA_API_KEY"].strip()) or \
            any((x == "--api-key" and i + 1 < len(supplied_args) and not supplied_args[i + 1].strip()) or
                x.strip() == "--api-key=" for i, x in enumerate(supplied_args)):
        print("[strata] an API key was given but it is empty: set a key, or leave it out", file=sys.stderr)
        return 2
    raw_key = a.api_key or cfg.get("api_key", "")
    no_key_chosen = bool(getattr(a, "no_api_key", False)) or explicit_no_key(raw_key)
    if explicit_no_key(raw_key):
        raw_key = ""
    try:
        preflight_api_key = api_key_of(raw_key)
    except ValueError as e:
        print(f"[strata] {e}: set a key, or leave it out", file=sys.stderr)
        return 2
    # A key is recommended on a network, never required (owner decision 2026-10-20): the banner below warns once.
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        ap.error(listen_problem(a.host, a.port, e))
    if cfg:
        _autocorrect_shape_config(cfg)
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tcfg = {}
    tpath = Path(a.tokenizer)
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        _ensure_shape_tokenizer(cfg, tpath)
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if (tpath / "vocab.json").exists():
        import strata_tokenizer as ST
        try:                                            # the pack's pre-tokenizer name and special ids
            tcfg = json.loads((tpath / "tokenizer.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        try:
            tok = load_tokenizer(tpath)                 # as a switch reads it: Tokenizer.from_dir, which takes merges.json too
        except ST.UnknownPreTokenizer as e:             # a model with its own splitting rule: stop here, never split with another's
            ap.error(f"the model's tokenizer ({tpath}): {e}")
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    if a.offline and (hub is not None or cfg.get("before_load") or a.before_load):
        ap.error("--offline requires MCP servers and before_load commands to be disabled in this profile")
    if a.offline:
        # The same decision, reported through the policy module so the two cannot drift: a profile
        # that permits a network source is refused here rather than on its first request.
        try:
            from strata_control import offline as offline_policy
            blocked = offline_policy.ensure_strictly_offline(cfg)
        except ImportError:
            blocked = []
        if blocked:
            ap.error("--offline cannot be strict for this profile: " + "; ".join(blocked))
    lazy = False
    overrides = {"fit_max_tokens": True if a.fit_max_tokens else False if a.no_fit_max_tokens else None, "idle_unload_s": a.idle_unload,
                 "min_free_vram_mib": a.min_free_vram_mib, "before_load": a.before_load}
    if a.pin_dir is not None:
        overrides["pin_dir"] = a.pin_dir
    if a.cache_dir is not None:
        overrides["cache_dir"] = a.cache_dir
    if a.pin_cache_mib is not None:
        overrides["pin_cache_mib"] = a.pin_cache_mib
    try:
        settings = model_settings(cfg, overrides)       # #37: the model's own settings, read again at every switch
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if a.engine == "strata":
        if not cfg:
            ap.error("--engine strata needs --config")
        cfg = apply_vision_defaults(with_component_engine(cfg))
        _start_options.update(offline=a.offline, batch_telemetry=a.batch_telemetry)
        lazy = a.lazy or cfg.get("lazy_load") is True
        env = child_env(cfg, offline=a.offline)        # for the monitor's lines below; start_model() makes the engine's own
        # one start for the first model and for a switch to another: start_model()
        engine, vision, sampling_defaults, effort_end, groups = start_model(cfg, tok, lazy)
        from serve import split as split_mod
        split = None if groups else split_mod.split_spec(cfg)     # (start_model() has checked it)
    else:
        effort_end = None
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."],
            cycle=getattr(a, "script_cycle", False),
            delay_s=getattr(a, "script_delay", 0.0) or 0.0), None, {}
    # the model's own chat template (exported with its tokenizer), else the original model's
    tpl = tpath / "chat_template.jinja"
    svc = Service(engine, tok, ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja"),
                  model_name=default_model_name(cfg), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or (not a.no_fit_max_tokens and cfg.get("fit_max_tokens") is not False))
    svc.launch_attestation = launch_attestation
    svc.offline = a.offline
    svc.max_queue = max_queue
    svc.queue_timeout_s = float(queue_timeout) if queue_timeout is not None else None
    if a.engine == "strata":                            # the model card's sampling when nothing else is said (see MODEL_CARD_SAMPLING)
        svc.model_arch = cfg.get("arch") or "qwen4exp"
        svc.set_family("hy4" if svc.hy4 else "inkling" if svc.call_format == "inkling"
                       else "qwen4" if svc.qwen4 else None)
        if svc.hy4:
            svc._force_text = hy4_dialect.force_text
        requested = cfg.get("parallel")
        if requested is None:
            args = cfg.get("args", [])
            for flag in ("--batch", "--slots"):
                if flag in args and args.index(flag) + 1 < len(args):
                    try:
                        requested = int(args[args.index(flag) + 1])
                    except ValueError:
                        pass
        per_replica = requested if isinstance(requested, int) and not isinstance(requested, bool) and requested > 0 else 1
        svc.requested_slots = per_replica * len(groups) if groups else per_replica
    # #37: the command line's options a switch to another model applies again, and the model's own settings
    # (model_settings()): here, so that the lines below can say them, and once more after those lines, which set
    # some of the same attributes from the config as the Strata project's server does
    svc.overrides, svc.cfg_overrides = overrides, cfg_overrides
    svc.apply_settings(settings)                        # (the lines below say some of them; applied again before serve())
    if a.engine != "strata" or (poly_engine(cfg) and cfg.get("arch") != "qwen4exp"):
        svc.model_arch = None
    svc.answer_room = cfg.get("answer_room") is not False
    svc.reasoning_close_retry = cfg.get("reasoning_close_retry") is True    # #1053: opt-in, off by default
    if cfg.get("images"):                               # image generation (serve/images.py), set up by setup --images
        icfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "diffusion_model", "vae", "llm", "out_dir") and isinstance(v, str)
                    and not os.path.isabs(v) else v)
                for k, v in cfg["images"].items()}
        try:
            svc.images = images_api.ImageGen(icfg, log=appendlog.open_append(cfg["log"]) if cfg.get("log") else None)
        except ValueError as e:
            raise SystemExit(f"[strata] config: {e}")
        gone = svc.images.missing()
        if gone:
            print(f"[strata] image generation: missing {', '.join(gone)} - requests fail until setup --images has run "
                  "again", flush=True)
        noise_problem = svc.images.noise_problem()
        if noise_problem:
            print(f"[strata] image generation: {noise_problem}", flush=True)
        vae_problem = svc.images.vae_problem()
        if vae_problem:
            print(f"[strata] image generation: {vae_problem}", flush=True)
        print(f"[strata] image generation: {svc.images.model} {icfg.get('quant') or ''} on "
              f"{icfg.get('backend') or '?'} (POST /v1/images/generations; GPU policy {svc.images.policy})", flush=True)
    if cfg.get("prevent_sleep") is not None and not isinstance(cfg["prevent_sleep"], bool):
        raise SystemExit(f"[strata] config \"prevent_sleep\" must be true or false, not {cfg['prevent_sleep']!r}")
    from serve.keepawake import KeepAwake
    svc.keep_awake = KeepAwake.create(cfg.get("prevent_sleep") is True)      # #1727: opt-in, Windows only
    if svc.config_effort is not None:                   # #1641: the thinking level of requests that name none
        print(f"[strata] thinking level: {svc.config_effort} (reasoning_effort in the config; a request, or the "
              "settings shared with other apps, can set its own)", flush=True)
    if svc.aliases:
        print(f"[strata] model aliases: {', '.join(svc.aliases)}", flush=True)
    if a.strict_model or cfg.get("strict_model") is True:
        svc.strict_model = True
    svc.api_key = preflight_api_key
    try:
        svc.telemetry_key = api_key_of(os.environ.get("STRATA_TELEMETRY_KEY") or cfg.get("telemetry_read_key", ""))
    except ValueError as e:
        print(f"[strata] invalid telemetry_read_key: {e}", file=sys.stderr)
        return 2
    if set(key_list(svc.api_key)) & set(key_list(svc.telemetry_key)):
        print("[strata] telemetry_read_key must differ from every inference API key", file=sys.stderr)
        return 2
    if not svc.api_key and "api_key" in cfg and not no_key_chosen:             # #569: written, but empty: the server has none (a warning, not a stop)
        print("[strata] the api_key in the config is empty: this server has no API key (anyone who can reach it can "
              "use it); set one, or leave api_key out", file=sys.stderr, flush=True)
    svc.cors_origins = origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), os.environ.get("STRATA_ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.allowed_hosts:
        print("[strata] Host check off: any name reaches this server (allowed_hosts \"*\")" if "*" in svc.allowed_hosts
              else f"[strata] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)", flush=True)
    svc.api_monitor = a.api_monitor or cfg.get("api_monitor") is True
    if svc.api_monitor:
        print("[strata] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept in "
              "memory" + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.cors_origins:
        print(f"[strata] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    # --slot-save-path is relative to the working directory the server was started in; the config's slot_save_path
    # to the config's "cwd" (the engine's folder) when it has one.  Either way the engine gets an absolute path.
    if a.slot_save_path or cfg.get("slot_save_path"):
        try:
            svc.slot_save_path = slot_save_dir(a.slot_save_path) if a.slot_save_path else \
                slot_save_dir(cfg["slot_save_path"], cfg.get("cwd"))
        except (ValueError, OSError) as e:
            raise SystemExit(f"[strata] {e}")
        print(f"[strata] slot save/restore on: {svc.slot_save_path} (session files are kept until deleted: "
              "about 1.2 GB per 63K-token conversation; restore only files this server wrote)", flush=True)
    mode = str(cfg.get("anthropic_thinking") or "model")   # #278: "on_request" = only when the request asks
    if mode not in ("model", "on_request"):
        raise SystemExit(f"[strata] config anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    svc.anthropic_think_unasked = mode == "model"
    svc.tool_call_recovery = tool_call_recovery_setting(cfg)
    svc.undeclared_tool_calls = undeclared_tool_calls_setting(cfg)
    retry = cfg.get("tool_markup_retry", True)         # (a): false (or STRATA_TOOL_MARKUP_RETRY=0) sends the markup as text
    if not isinstance(retry, bool):
        raise SystemExit(f"[strata] config \"tool_markup_retry\" must be true or false, not {retry!r}")
    svc.tool_markup_retry = svc.tool_markup_retry and retry
    etu = cfg.get("env_to_user", False)                # opt-in: see frontend._env_to_user
    if not isinstance(etu, bool):
        raise SystemExit(f"[strata] config \"env_to_user\" must be true or false, not {etu!r}")
    import serve.frontend as _frontend
    _frontend.ENV_TO_USER = etu
    svc.effort_end = bool(effort_end)                   # #458: "effort_position": "end" with an engine that has it
    if cfg.get("reasoning_budget_tokens") is not None:  # #123: a default thinking budget for every request
        svc.reasoning_budget_configured = True
        try:
            svc.reasoning_budget_tokens = cfg["reasoning_budget_tokens"]
            budget = svc.reasoning_budget({})
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if budget:
            print(f"[strata] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
                  flush=True)
    recovery = cfg.get("reasoning_loop_recovery", False)   # #728: false (default) | "stop" | "recover" (true)
    if recovery is True:
        recovery = "recover"
    if recovery is not False and recovery not in ("stop", "recover"):
        raise SystemExit("[strata] config \"reasoning_loop_recovery\" must be false, \"stop\" or \"recover\", "
                         f"not {recovery!r}")
    svc.reasoning_loop_recovery = recovery
    svc.gpu_index = monitored_gpu(gpu_list(cfg), env if a.engine == "strata" else None, cfg.get("backend"))   # the card the engine runs on (#51, #4640)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    if a.engine == "strata" and groups:                 # replicas: every card of every group
        svc.gpu_indices = [c for g in groups for c in g]
        svc.gpu_index = svc.gpu_indices[0]
        svc.replica_gpu_groups = groups
    if a.engine == "strata" and split:                  # split serving: the two cards (the prefill card first)
        svc.gpu_indices = [split["prefill_gpu"], split["decode_gpu"]]
        svc.gpu_index = split["decode_gpu"]
    if a.engine == "strata" and not groups and not split:    # helper / peer cards too, so the Monitor samples them
        roles = {}
        base = list(svc.gpu_indices or [svc.gpu_index])
        for card, role in helper_gpus(cfg, env):
            if card not in base:
                base.append(card)
                roles[card] = role
        if len(base) > len(svc.gpu_indices or []):
            svc.gpu_indices = base
            print("[strata] Monitor: watching " + ", ".join(
                f"GPU {c} ({roles.get(c, 'main')})" for c in base) + " (as nvidia-smi numbers them)", flush=True)
    svc.terminal_visibility_order = visible_device_order(env, cfg.get("backend")) if a.engine == "strata" else []
    svc.terminal_topology_mode = ("replicas (configured)" if a.engine == "strata" and groups
                                  else "split serve (configured)" if a.engine == "strata" and split
                                  else "layer split (configured)" if a.engine == "strata" and layer_split_of(cfg)
                                  else "single GPU or CPU" if a.engine == "strata" else "mock")
    svc.terminal_configured_split = (layer_split_value(cfg) if a.engine == "strata" and layer_split_of(cfg)
                                     else None)
    svc.backend = cfg.get("backend")                    # "hip": the AMD cards' readings come from sysfs (#301)
    if a.config:
        svc.config_path = a.config                      # #564: the web page's Settings view
        svc.models_root = Path(a.config).resolve().parent   # the other models' configs are beside this one
    if a.config:                                        # the settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        svc.shared = load_shared_settings(svc.shared_path)      # #4933: one unknown key no longer clears the rest
        if svc.shared:
            print("[strata] other apps use the settings: " +
                  ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
    switch = cfg.get("switch_on_request", False)        # #38: opt-in, read from the config the server starts with
    if not isinstance(switch, bool):
        raise SystemExit(f"[strata] config \"switch_on_request\" must be true or false, not {switch!r}")
    svc.switch_on_request = a.switch_on_request or switch
    if svc.switch_on_request:
        names = [e["id"] for e in svc.models() if e["status"] != "unavailable"]
        print(f"[strata] switch_on_request: a request naming another installed model loads it ({len(names)} in "
              f"/v1/models: {', '.join(names)})", flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub
        # #2343: tool images reach a model that reads pictures unless the config says "image_results": false
        hub.settings["image_results"] = resolve_image_results(hub.settings, svc.has_vision())
        if hub.settings["image_results"]:
            hub.media_dir = Path(a.config).with_suffix(".tool-media") if a.config else Path.cwd() / ".tool-media"
        print(f"[strata] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for requests with "
              f"\"strata_mcp\": true: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers PolyStrata started end with it
    svc.apply_settings(settings)                        # #37: the model's own settings last, as a switch to it applies them
    svc.start_warm()                                    # before serve(): a first request finds its stop event
    httpd = serve(svc, host=a.host, port=a.port)
    bound_port = httpd.server_address[1]               # --port 0: report the port the OS actually assigned
    svc.start_idle_unload()
    svc.start_vision_idle()
    here = "[::1]" if a.host == "::" else "127.0.0.1" if a.host in ("0.0.0.0", "") else f"[{a.host}]" if ":" in a.host else a.host
    print(f"ready: http://{here}:{bound_port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if svc.has_vision() else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    print(f"       Monitor: http://{here}:{bound_port}/ in a browser; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = [f"[{a.host}]"] if ":" in a.host and a.host != "::" else [] if a.host == "::" else lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{bound_port}/   (API: http://{ip}:{bound_port}/v1)", flush=True)
        if not ips:
            address = "[<this PC's IPv6 address>]" if a.host == "::" else "<this PC's IP address>"
            print(f"       from other devices: http://{address}:{bound_port}/", flush=True)
        if not svc.api_key:
            print("       WARNING: " + open_server_warning(bound_port, tools=svc.mcp is not None),
                  flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"PolyStrata " + str(bound_port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(bound_port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open and cfg.get("open_browser") is not False:   # #609: the config's "open_browser": false wins (an older
        import webbrowser                                  # run-<model>.bat still passes --open)
        # on its own thread: webbrowser.open waits for the browser launcher, which on Linux can run for as long as
        # the browser does, and the main thread must be free to take Ctrl+C and SIGTERM (#1872)
        threading.Thread(target=webbrowser.open, daemon=True, name="strata-open-browser",
                         args=(f"http://{here}:{bound_port}/",)).start()
    if ready_path is not None or event_sink is not None:
        ready_host = f"[{here}]" if ":" in here and not here.startswith("[") else here
        record = {"schema_version": 1, "instance_id": svc.instance_id, "pid": os.getpid(),
                  "api_url": f"http://{ready_host}:{bound_port}", "bound_host": a.host, "bound_port": bound_port,
                  "model_id": svc.model, "model_state": "unloaded" if lazy else "ready",
                  "api_state": "ready", "created_at": time.time()}
    interrupted = False
    drained = True
    try:
        # inside the try: a SIGTERM that arrives the moment the ready file is visible (a supervisor that reads it and
        # stops the server at once) takes the clean stop below, not an uncaught KeyboardInterrupt with the file left behind
        if ready_path is not None:
            try:
                ready_file.publish(ready_path, record)
            except OSError as e:
                print(f"[strata] could not write ready file ({type(e).__name__})", file=sys.stderr)
                return 6                                # the finally below closes everything once
        if event_sink is not None:
            notify_lifecycle("ready", record)
        while True:
            time.sleep(1)                               # Windows never delivers Ctrl+C to an untimed Event.wait()
    except KeyboardInterrupt:
        interrupted = True
        notify_lifecycle("stopping", {"reason": termination, "instance_id": svc.instance_id})
        print("\n[strata] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
    finally:
        cancelled = 0
        if a.shutdown_timeout is not None:
            pending = svc.begin_drain()
            notify_lifecycle("draining", {"instance_id": svc.instance_id,
                                          "pending_requests": pending,
                                          "deadline_s": a.shutdown_timeout})
            if pending:
                print(f"[strata] draining {pending} inference call(s) for up to {a.shutdown_timeout:g} s ...",
                      flush=True)
            pending = svc.wait_for_drain(a.shutdown_timeout)
            if pending:
                cancelled = svc.cancel_owned_requests()
                print(f"[strata] drain deadline expired; cancelling {cancelled} owned request(s) ...", flush=True)
                svc.wait_for_drain(5)
                drained = False
        else:
            # #6055: without --shutdown-timeout there is no wait, but a request that arrives while the engine closes is
            # still refused (503 server_draining, retry elsewhere) instead of being accepted and cut off with 0 tokens
            svc.begin_drain()
        closers =[httpd.shutdown, getattr(engine, "close", None), vision.shutdown if vision else None,
                   hub.close if hub is not None else None]
        try:
            for close in filter(None, closers):
                try:
                    close()
                except KeyboardInterrupt:               # a second Ctrl+C: don't wait for the engine to free its memory
                    if getattr(engine, "proc", None):
                        engine.proc.kill()
                        try:
                            from serve import cache_drop
                            cache_drop.drop_after_exit(engine)       # opt-in (STRATA_DROP_CACHE_ON_EXIT=1), default unchanged
                        except Exception as e:  # noqa: BLE001 - never block the exit
                            print(f"[strata] could not release the model files' cache: {e}", flush=True)
        finally:
            if ready_path is not None:
                ready_file.remove_if_owned(ready_path, svc.instance_id)
            finished.set()
        if interrupted:
            print("[strata] stopped", flush=True)
    exit_code = (8 if not drained else
                 interrupt_exit_code if interrupted and termination == "sigint" else 0)
    notify_lifecycle("stopped", {"instance_id": svc.instance_id, "reason": termination if interrupted else "normal",
                                 "drained": drained, "cancelled_requests": cancelled,
                                 "exit_code": exit_code})
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
