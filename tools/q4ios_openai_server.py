#!/usr/bin/env python3
"""Serve one resident q4ios-server over the OpenAI chat and text completion APIs."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
import uuid


ROOT = Path(__file__).resolve().parents[1]
CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
UINT32_MAX = (1 << 32) - 1
DEFAULT_MAX_TOKENS = 32768
EFFORTS = ("off", "low", "high", "xhigh")
DEFAULT_EFFORT = "high"


class APIError(ValueError):
    def __init__(self, message, code="invalid_request", status=400):
        super().__init__(message)
        self.code = code
        self.status = status

    def payload(self):
        kind = "server_error" if self.status >= 500 else "invalid_request_error"
        return {"error": {"message": str(self), "type": kind, "param": None, "code": self.code}}


def check(condition, message):
    if not condition:
        raise APIError(message)


def normalize_thinking_controls(enable_thinking=None, reasoning_effort=None, default_effort=DEFAULT_EFFORT):
    """Apply Qwen4ChatEncoder.THINKING_MAPPING with a configurable default effort."""
    check(enable_thinking is None or isinstance(enable_thinking, bool), "Invalid enable_thinking")
    check(reasoning_effort is None or reasoning_effort in EFFORTS, "Invalid reasoning_effort")
    check(default_effort in EFFORTS, "Invalid default_effort")
    if reasoning_effort is None:
        if enable_thinking is False:
            return "off"
        if enable_thinking and default_effort == "off":
            return "high"
        return default_effort
    check(enable_thinking is None or enable_thinking == (reasoning_effort != "off"),
          "Conflicting enable_thinking and reasoning_effort")
    return reasoning_effort


def sampling_defaults(effort):
    thinking = effort != "off"
    return dict(temperature=1.0 if thinking else 0.7, top_p=0.95 if thinking else 0.80,
                top_k=20, min_p=0.0, presence_penalty=0.0 if thinking else 1.5,
                repetition_penalty=1.0)


class Qwen4ReasoningStreamFilter:
    """Consume the worker's token-separated phases, never reparsing literal tags."""

    def __init__(self, effort="high", parser="qwen4"):
        self.parse = parser == "qwen4"
        self.thinking = self.parse and effort != "off"
        self.started = set()
        self.trailing = ""

    def feed(self, phase, text):
        if not self.thinking:
            return {"content": text} if text else {}
        field = "reasoning_content" if phase == "reasoning" else "content"
        if field not in self.started:
            self.trailing = ""
            text = text.lstrip()
        if not text:
            return {}
        trimmed = text.rstrip()
        if not trimmed:
            self.trailing += text
            return {}
        self.started.add(field)
        out = self.trailing + trimmed
        self.trailing = text[len(trimmed):]
        return {field: out}

    def finish(self):
        self.trailing = ""
        if not self.thinking:
            return {}
        return {field: "" for field in ("reasoning_content", "content") if field not in self.started}


def optional_object(value, name):
    if value is None:
        return {}
    check(isinstance(value, dict), f"{name} must be an object")
    return value


def unpack(body):
    check(isinstance(body, dict), "Expected a JSON object")
    extra = optional_object(body.get("extra_body"), "extra_body")
    # Clients may serialize every unset option as null. Only explicit values
    # override extra_body, including False and zero.
    params = {k: v for source in (extra, body) for k, v in source.items() if v is not None}
    controls = {}
    for source in (extra, body):
        kwargs = optional_object(source.get("chat_template_kwargs"), "chat_template_kwargs")
        for layer in (source, kwargs):
            for key in ("enable_thinking", "reasoning_effort", "preserve_thinking"):
                value = layer.get(key)
                if value is not None:
                    check(key not in controls or (type(value) is type(controls[key]) and value == controls[key]),
                          f"Conflicting {key} settings")
                    controls[key] = value
    params.update(controls)
    return params


def uint(value, name, low=0):
    check(type(value) is int and low <= value <= UINT32_MAX, f"Invalid {name}")
    return value


def flag(params, key, default=False):
    value = params.get(key)
    if value is None:
        return default
    check(type(value) is bool, f"{key} must be a boolean")
    return value


def normalize_message(message):
    check(isinstance(message, dict) and message.get("role") in ("system", "developer", "user", "assistant", "tool"),
          "Invalid message role")
    message = message.copy()
    for key in ("content", "reasoning_content", "reasoning"):
        value = message.get(key)
        if value is None or isinstance(value, str):
            continue
        check(isinstance(value, list), f"Expected string or list of text parts for {key}")
        parts = []
        for part in value:
            if isinstance(part, dict):
                check(part.get("type") in (None, "text"), f"Unsupported {key} part type")
                part = part.get("text", "")
            check(isinstance(part, str), f"Expected text in {key} part")
            parts.append(part)
        message[key] = "".join(parts)
    return message


def prepare(body, chat, model, parser, default_max_tokens=DEFAULT_MAX_TOKENS, default_effort=DEFAULT_EFFORT):
    """Validate before writing SSE headers. Each job represents one distinct prompt."""
    p = unpack(body)
    requested_model = p.get("model", model)
    check(isinstance(requested_model, str), "Invalid model")
    if requested_model != model:
        raise APIError("Unknown model", "model_not_found", 404)
    job = dict(cmd="generate", mode="chat" if chat else "completion", parse_reasoning=chat and parser == "qwen4")
    echo = flag(p, "echo")
    allow_special = flag(p, "allow_special")
    if chat:
        effort = normalize_thinking_controls(p.get("enable_thinking"), p.get("reasoning_effort"), default_effort)
        messages = body.get("messages")
        check(isinstance(messages, list) and messages, "Expected non-empty messages")
        messages = [normalize_message(m) for m in messages]
        preserve = p.get("preserve_thinking")
        check(preserve is None or isinstance(preserve, bool), "Invalid preserve_thinking")
        job.update(messages=messages, reasoning_effort=effort, preserve_thinking=preserve is not False)
        prompts = [None]
    else:
        effort = "off"
        prompts = body.get("prompt")
        if isinstance(prompts, str):
            prompts = [prompts]
        check(isinstance(prompts, list) and prompts and all(isinstance(t, str) and t for t in prompts),
              "Expected non-empty prompt string or list of strings")
        job["allow_special"] = allow_special

    for name, default in sampling_defaults(effort).items():
        value = p.get(name, default)
        if name == "top_k":
            job[name] = uint(0 if type(value) is int and value == -1 else value, name)
        else:
            check(type(value) in (int, float) and -sys.float_info.max <= value <= sys.float_info.max,
                  f"Invalid {name}")
            job[name] = float(value)
    check(job["temperature"] >= 0, "temperature must be non-negative")
    check(0 < job["top_p"] <= 1, "top_p must be in (0, 1]")
    check(0 <= job["min_p"] <= 1, "min_p must be in [0, 1]")
    check(job["repetition_penalty"] > 0, "repetition_penalty must be positive")
    job["max_tokens"] = uint(p.get("max_tokens", default_max_tokens), "max_tokens", 1)
    if "max_completion_tokens" in p:
        job["max_tokens"] = uint(p["max_completion_tokens"], "max_completion_tokens", 1)
    for key in ("break_thinking_loops", "reuse_prefix"):
        if key in p:
            job[key] = flag(p, key)
    if "thinking_reserve" in p:
        job["thinking_reserve"] = uint(p["thinking_reserve"], "thinking_reserve")
    stop = p.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            stop = [stop]
        check(isinstance(stop, list) and all(isinstance(t, str) and t for t in stop),
              "Expected stop string or array of non-empty strings")
        job["stop"] = stop
    seed = p.get("seed")
    check(seed is None or type(seed) is int, "Invalid seed")
    n = uint(p.get("n", 1), "n", 1)
    stream_options = optional_object(p.get("stream_options"), "stream_options")
    return dict(job=job, prompts=prompts, n=n, seed=seed, echo=not chat and echo,
                stream=flag(p, "stream"), include_usage=flag(stream_options, "include_usage"))


def choice_seed(seed, index):
    return secrets.randbits(63) if seed is None else (seed + index) & 0xFFFFFFFFFFFFFFFF


def encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


class Worker:
    def __init__(self, command, timeout, stopping):
        self.worker_lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        ready = threading.Event()

        def startup():
            try:
                self.first = self.proc.stdout.readline()
            finally:
                ready.set()

        self.first = b""
        threading.Thread(target=startup, daemon=True).start()
        try:
            deadline = time.monotonic() + timeout
            while not ready.wait(0.1):
                if stopping.is_set():
                    raise RuntimeError("Startup interrupted")
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Worker ready timeout after {timeout:g}s")
            if not self.first:
                raise RuntimeError(f"Worker exited before ready (status {self.proc.poll()})")
            self.info = json.loads(self.first)
            if self.info.get("event") != "ready" or self.info.get("pid") != self.proc.pid:
                raise RuntimeError("Invalid ready event from worker")
        except BaseException:
            self.close()
            raise

    def alive(self):
        return self.proc.poll() is None

    def send(self, data):
        with self.write_lock:
            try:
                self.proc.stdin.write(encode(data) + b"\n")
                self.proc.stdin.flush()
            except (OSError, ValueError) as exc:
                raise APIError("Worker input unavailable", "worker_unavailable", 503) from exc

    def read(self, request_id):
        try:
            event = json.loads(self.proc.stdout.readline())
            if event["request_id"] == request_id and event["event"] in ("delta", "done", "error"):
                return event
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if self.alive():
            self.proc.terminate()
        raise APIError("Worker exited or returned an invalid event", "worker_unavailable", 503)

    def generate(self, job, on_delta):
        # No new request may start until the previous terminal event has been consumed.
        with self.worker_lock:
            self.send(job)
            key = job["request_id"]
            while True:
                event = self.read(key)
                if event["event"] == "done":
                    return event
                if event["event"] == "error":
                    raise APIError(event["message"], event["code"], 500 if event["code"] == "server_error" else 400)
                try:
                    on_delta(event["phase"], event["text"])
                except BaseException:
                    self.send({"cmd": "cancel", "request_id": key})
                    while self.read(key)["event"] == "delta":
                        pass
                    raise

    def close(self):
        if self.alive():
            try:
                self.send({"cmd": "shutdown"})
            except APIError:
                pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()


class Service:
    def __init__(self, args, worker):
        self.worker = worker
        self.args = args
        self.model = dict(id=args.served_model_name, object="model", owned_by="q4ios", created=int(time.time()),
                          max_model_len=self.worker.info["context"])
        self.lock = threading.Lock()
        self.requests = self.failures = self.in_flight = 0
        self.totals = dict(prompt_tokens=0, completion_tokens=0, reasoning_tokens=0, reused_tokens=0,
                           prefill_seconds=0.0, decode_seconds=0.0, peak_footprint_mb=0.0)

    def health(self):
        ready = self.worker.alive()
        with self.lock:
            return dict(status="ok" if ready else "unavailable", ready=ready, model=self.model["id"],
                        worker_pid=self.worker.proc.pid, context=self.worker.info["context"],
                        reasoning_parser=self.args.reasoning_parser, requests_total=self.requests,
                        requests_completed=self.requests - self.in_flight, requests_failed=self.failures,
                        in_flight=self.in_flight, telemetry_totals=self.totals.copy())

    def start(self):
        with self.lock:
            self.requests += 1
            self.in_flight += 1

    def record(self, record, generation):
        rows = record["results"]
        telemetry = [r["telemetry"] for r in rows]
        peak = max((t["peak_footprint_mb"] for t in telemetry), default=0)
        record["peak_footprint_mb"] = peak
        for phase in ("prefill", "decode"):
            seconds = sum(t[phase]["seconds"] for t in telemetry)
            tokens = sum(t[phase]["tokens"] for t in telemetry)
            record[phase + "_seconds"] = seconds
            record[phase + "_tok_s"] = tokens / seconds if seconds else 0
        demand = sum(t["decode"]["demand_records"] for t in telemetry)
        record["hot_pct"] = 100 * sum(t["decode"]["hot_records"] for t in telemetry) / demand if demand else 0
        record["reused_tokens"] = sum(t["reused_tokens"] for t in telemetry)
        with self.lock:
            if generation:
                self.in_flight -= 1
                self.failures += record["status"] >= 400
                for key in self.totals:
                    if key == "peak_footprint_mb":
                        self.totals[key] = max(self.totals[key], peak)
                    else:
                        self.totals[key] += record[key]
            print(("{request_id} {endpoint} status={status} prompt={prompt_tokens} completion={completion_tokens} "
                   "reasoning={reasoning_tokens} finish_reason={finish_reason} latency_s={latency_s:.3f} "
                   "prefill_tok_s={prefill_tok_s:.2f} decode_tok_s={decode_tok_s:.2f} "
                   "peak_footprint_mb={peak_footprint_mb:.1f} hot_pct={hot_pct:.1f}").format(**record),
                  file=sys.stderr, flush=True)
            if self.args.request_log:
                try:
                    with self.args.request_log.open("ab") as log:
                        log.write(encode(record) + b"\n")
                except OSError as exc:
                    print(f"Cannot append request log: {exc}", file=sys.stderr)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass  # Service.record logs one summary after the response ends.

    def reply(self, value, status=200):
        data = encode(value)
        self.record["status"] = status
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def sse(self, obj):
        if not self.streaming:
            self.streaming = self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
        self.wfile.write(b"data: " + (encode(obj) if obj is not None else b"[DONE]") + b"\n\n")
        self.wfile.flush()

    def body(self):
        try:
            length = int(self.headers.get("Content-Length", ""))
            check(0 < length <= 32 * 1024 * 1024, "Invalid request size")
            check("Transfer-Encoding" not in self.headers, "Expected Content-Length")
            data = self.rfile.read(length)
            check(len(data) == length, "Incomplete request")
            return json.loads(data.decode("utf-8"), parse_constant=lambda _: check(False, "Invalid JSON number"))
        except (ValueError, RecursionError) as exc:
            raise APIError("Invalid JSON body or Content-Length") from exc

    def dispatch(self):
        service = self.server.service
        key = service.args.api_key
        if key is not None and not secrets.compare_digest(
                self.headers.get("Authorization", "").encode(), ("Bearer " + key).encode()):
            raise APIError("Invalid API key", "invalid_api_key", 401)
        path = self.record["endpoint"]
        if self.command == "GET":
            if path == "/health":
                health = service.health()
                return self.reply(health, 200 if health["ready"] else 503)
            if path == "/v1/models":
                return self.reply(dict(object="list", data=[service.model]))
            if path == "/v1/models/" + service.model["id"]:
                return self.reply(service.model)
        if self.command == "POST" and path in (CHAT, TEXT):
            args = service.args
            self.complete(**prepare(self.body(), path == CHAT, service.model["id"], args.reasoning_parser,
                                    default_max_tokens=args.default_max_tokens, default_effort=args.default_effort))
            return
        raise APIError("Unknown endpoint or model", "not_found", 404)

    def request_handler(self):
        start = time.monotonic()
        service = self.server.service
        path = self.path.partition("?")[0]
        generation = self.command == "POST" and path in (CHAT, TEXT)
        self.streaming = False
        self.record = dict(request_id=("chatcmpl-" if path == CHAT else "cmpl-") + uuid.uuid4().hex,
                           endpoint=path, status=200, created=int(time.time()), model=service.model["id"],
                           prompt_tokens=0, completion_tokens=0, reasoning_tokens=0, finish_reason="-", results=[])
        if generation:
            service.start()
        try:
            try:
                self.dispatch()
            except APIError as exc:
                self.close_connection = True
                self.record.update(status=exc.status, finish_reason="error", error=exc.payload()["error"])
                if self.streaming:
                    self.sse(exc.payload())
                    self.sse(None)
                else:
                    self.reply(exc.payload(), exc.status)
        except OSError:
            self.close_connection = True
            self.record.update(status=499, finish_reason="cancelled")
        finally:
            self.record["latency_s"] = time.monotonic() - start
            service.record(self.record, generation)

    do_GET = do_POST = request_handler

    def complete(self, job, prompts, n, seed, echo, stream, include_usage):
        service = self.server.service
        record = self.record
        chat = job["mode"] == "chat"
        obj = "chat.completion.chunk" if chat and stream else "chat.completion" if chat else "text_completion"
        base = dict(id=record["request_id"], object=obj, created=record["created"], model=record["model"])
        record.update(stream=stream, n=n, sampling={k: v for k, v in job.items() if k not in ("messages", "cmd")})
        choices = []
        for prompt_idx, prompt in enumerate(prompts):
            for i in range(n):
                index = prompt_idx * n + i
                key = f"{base['id']}-{index}"
                request = dict(job, request_id=key, seed=choice_seed(seed, index))
                if not chat:
                    request["prompt"] = prompt
                choice, result = self.choice(service, request, base, index, chat, stream, echo)
                record["results"].append(dict(result, seed=request["seed"]))
                record["finish_reason"] = result["finish_reason"]
                # OpenAI bills each input prompt once even with multiple sampled choices.
                if i == 0:
                    record["prompt_tokens"] += result["prompt_tokens"]
                for name in ("completion_tokens", "reasoning_tokens"):
                    record[name] += result[name]
                if not stream:
                    choices.append(choice)
        usage = dict(prompt_tokens=record["prompt_tokens"], completion_tokens=record["completion_tokens"],
                     total_tokens=record["prompt_tokens"] + record["completion_tokens"])
        if chat:
            usage["completion_tokens_details"] = {"reasoning_tokens": record["reasoning_tokens"]}
        if stream:
            if include_usage:
                self.sse(dict(base, choices=[], usage=usage))
            self.sse(None)
        else:
            self.reply(dict(base, choices=choices, usage=usage))

    def choice(self, service, job, base, index, chat, stream, echo):
        parser = Qwen4ReasoningStreamFilter(job.get("reasoning_effort", "off"), service.args.reasoning_parser)
        parts = {"content": [], "reasoning_content": []}
        started = False

        def chunk(delta, finish=None):
            choice = dict(index=index, finish_reason=finish)
            if chat:
                choice["delta"] = delta
            else:
                choice.update(text=delta.get("content", ""), logprobs=None)
            self.sse(dict(base, choices=[choice]))

        def output(delta):
            nonlocal started
            if not started:
                # Delay committing HTTP 200 until the worker accepts this request.
                started = True
                if chat and stream:
                    chunk({"role": "assistant"})
                if echo:
                    if stream:
                        chunk({"content": job["prompt"]})
                    else:
                        parts["content"].append(job["prompt"])
            if stream:
                if any(isinstance(value, str) and value for value in delta.values()):
                    chunk(delta)
            else:
                for field, value in delta.items():
                    parts[field].append(value)

        result = service.worker.generate(job, lambda phase, text: output(parser.feed(phase, text)))
        output(parser.finish())
        finish = result["finish_reason"]
        if stream:
            chunk({}, finish)
            return None, result
        choice = dict(index=index, finish_reason=finish)
        content = "".join(parts["content"])
        if chat:
            message = dict(role="assistant", content=content)
            if parser.parse:
                message["reasoning_content"] = "".join(parts["reasoning_content"]) if parser.thinking else None
            choice["message"] = message
        else:
            choice.update(text=content, logprobs=None)
        return choice, result


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--served-model-name", default="Qwen4-35B-A3B-v3")
    p.add_argument("--api-key")
    p.add_argument("--reasoning-parser", choices=("qwen4", "none"), default="qwen4")
    p.add_argument("--default-max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                   help="Default generation limit, capped by remaining context (default: %(default)s)")
    p.add_argument("--default-effort", choices=EFFORTS, default=DEFAULT_EFFORT,
                   help="Default chat reasoning effort (default: %(default)s)")
    p.add_argument("--request-log", type=Path)
    p.add_argument("--ready-file", type=Path)
    p.add_argument("--worker", type=Path, default=ROOT / "build/q4ios-server")
    p.add_argument("--startup-timeout", type=float, default=120)
    group = p.add_argument_group("native worker")
    group.add_argument("--model", required=True)
    group.add_argument("--profile", choices=("mini", "v1"), default="v1")
    values = ("tokenizer", "hot-ranking", "ram-cap-mb", "guard-mb", "context", "mtp", "ngram-draft",
              "io-split", "prefetch", "segmented", "prefix-cache-dir", "prefix-cache-max-mb", "thinking-reserve",
              "moe-topk", "moe-adaptive-mass", "moe-adaptive-min-k", "ple-mode", "ple-top-k", "mini-think-end-id")
    flags = ("iphone18pro-profile", "cold", "reuse-prefix", "break-thinking-loops", "no-break-thinking-loops")
    for name in values:
        group.add_argument("--" + name)
    for name in flags:
        group.add_argument("--" + name, action="store_true")
    args = p.parse_args()
    if not 1 <= args.default_max_tokens <= UINT32_MAX:
        p.error(f"--default-max-tokens must be between 1 and {UINT32_MAX}")
    if args.break_thinking_loops and args.no_break_thinking_loops:
        p.error("Choose only one thinking loop option")
    command = [str(args.worker), "--model", args.model, "--profile", args.profile]
    for name in values + flags:
        value = getattr(args, name.replace("-", "_"))
        if value is not None and value is not False:
            command.append("--" + name)
            if value is not True:
                command.append(value)
    return args, command


def main():
    args, command = arguments()
    stopping = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    if args.request_log:
        args.request_log.parent.mkdir(parents=True, exist_ok=True)
        args.request_log.touch(exist_ok=True)
    worker = Worker(command, args.startup_timeout, stopping)
    try:
        with ThreadingHTTPServer((args.host, args.port), Handler) as httpd:
            httpd.service = Service(args, worker)
            httpd.timeout = 0.2
            ready = dict(host=args.host, port=httpd.server_port, pid=os.getpid(), worker_pid=worker.proc.pid,
                         model=args.served_model_name, context=worker.info["context"])
            if args.ready_file:
                path = args.ready_file
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
                tmp.write_bytes(encode(ready) + b"\n")
                tmp.replace(path)
            print(f"Serving {ready['model']} on {args.host}:{httpd.server_port} (worker {worker.proc.pid})",
                  file=sys.stderr, flush=True)
            while not stopping.is_set():
                httpd.handle_request()
    finally:
        worker.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(f"q4ios-openai-server: {exc}")
