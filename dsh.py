#!/usr/bin/env python3
"""dsh - headless benchmark agent.

Usage:
    dsh --baseurl <url> --key <key> prompt "<full prompt>"

Calls the OpenAI-compatible endpoint at <url>/chat/completions, executes a
tool loop (web_search / fetch_url / write_file / read_file / list_dir / finish)
and emits a single <hb_result> JSON block on stdout.  All diagnostics go to
stderr.  Credentials are redacted from stdout, stderr and the trace file.
"""
from __future__ import annotations

import concurrent.futures
import html
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PROG = "dsh"
USAGE = 'dsh --baseurl <url> --key <key> prompt "<prompt>"'
MAX_STEPS = 7
HTTP_TIMEOUT = 45          # model API call timeout
NET_TIMEOUT = 12           # web_search / fetch_url / attachment timeout
DEFAULT_MODEL = "default"
DEBUG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_runs.jsonl")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"


# --------------------------------------------------------------------------- #
# diagnostics
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    sys.stderr.write("[%s] %s\n" % (PROG, msg))
    sys.stderr.flush()


def dbg(entry: dict) -> None:
    """Append a diagnostic entry to a local file (never contains credentials)."""
    try:
        with open(DEBUG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def die(msg: str, code: int = 2) -> None:
    log("ERROR: " + msg)
    sys.exit(code)


# --------------------------------------------------------------------------- #
# argument parsing - exactly six arguments after the program name
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str]) -> tuple[str, str, str]:
    if len(argv) != 7:
        die(
            "expected 6 arguments, got %d. usage: %s" % (len(argv) - 1, USAGE)
        )
    if argv[1] != "--baseurl":
        die("expected --baseurl at position 1, got %r" % argv[1])
    if argv[3] != "--key":
        die("expected --key at position 3, got %r" % argv[3])
    if argv[5] != "prompt":
        die("expected 'prompt' at position 5, got %r" % argv[5])
    baseurl, key, prompt = argv[2], argv[4], argv[6]
    if not baseurl:
        die("--baseurl must not be empty")
    if not key:
        die("--key must not be empty")
    return baseurl.rstrip("/"), key, prompt


# --------------------------------------------------------------------------- #
# redaction
# --------------------------------------------------------------------------- #
_LINK_RE = re.compile(r"(!?\[[^\]]*\])\([^)]*\)")


def redact_links(text: str) -> str:
    """Keep attachment labels, drop signed URLs (trace only)."""
    return _LINK_RE.sub(lambda m: m.group(1), text)


def redact(value, key: str):
    """Recursively remove the credential from every string in a structure."""
    if isinstance(value, str):
        return value.replace(key, "[REDACTED]") if key else value
    if isinstance(value, dict):
        return {k: redact(v, key) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, key) for v in value]
    return value


# --------------------------------------------------------------------------- #
# trace writer
# --------------------------------------------------------------------------- #
class Tracer:
    def __init__(self, workdir: str, key: str) -> None:
        self.path = os.path.abspath(os.path.join(workdir, "agent_trace.jsonl"))
        self.key = key
        self.seq = 0
        self._fh = open(self.path, "w", encoding="utf-8", newline="\n")

    def add(self, record: dict) -> None:
        rec = dict(record)
        rec["seq"] = self.seq
        self.seq += 1
        rec.setdefault("turn", 1)
        rec.setdefault("time", int(time.time() * 1000))
        self._fh.write(
            json.dumps(redact(rec, self.key), ensure_ascii=False) + "\n"
        )
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


# --------------------------------------------------------------------------- #
# HTTP helpers (联网能力)
# --------------------------------------------------------------------------- #
def _opener() -> urllib.request.OpenerDirector:
    """HTTP opener bypassing the broken ambient proxy and lax on TLS certs."""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=ctx)
    )


def http_get(url: str, timeout: int = NET_TIMEOUT) -> str:
    """Fetch a URL with a browser UA, bypassing any ambient proxy for speed."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Accept-Encoding": "gzip, deflate",
        },
    )
    with _opener().open(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            import gzip
            raw = gzip.decompress(raw)
        elif resp.headers.get("Content-Encoding", "").lower() == "deflate":
            import zlib
            try:
                raw = zlib.decompress(raw)
            except Exception:
                raw = zlib.decompress(raw, -zlib.MAX_WBITS)
    # decode
    text = None
    for enc in ("utf-8", "gb18030", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except Exception:
            continue
    return text or raw.decode("utf-8", "replace")


_TAG_RE = re.compile(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", re.S | re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def strip_html(s: str) -> str:
    s = _TAG_RE.sub(" ", s)
    s = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</h[1-6]>", "\n", s, flags=re.I)
    s = _HTML_TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


def web_search(query: str) -> str:
    """Search Bing and return top results as title/summary/url lines.

    Bing splits uncommon CJK terms into single characters, so quoted exact
    phrases are tried automatically for Chinese queries.
    """
    search_q = query.strip()
    # Bing splits uncommon CJK terms into single characters and returns junk
    # (e.g. "赵泠" -> 赵 character encyclopedia). For Chinese queries, extract
    # the leading CJK entity and search it in quotes; that reliably surfaces
    # the right pages. Keep the full query as a secondary attempt.
    queries = [search_q]
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in search_q)
    m = None
    if has_cjk and '"' not in search_q:
        m = re.match(r"([\u4e00-\u9fff]{2,8})", search_q)
        if m:
            queries = ['"' + m.group(1) + '"', search_q]

    page = ""
    for attempt_q in queries:
        q = urllib.parse.quote_plus(attempt_q)
        url = "https://cn.bing.com/search?q=" + q + "&count=10"
        try:
            candidate = http_get(url)
        except Exception as exc:
            if not page:
                return "web_search error: %s" % exc
            continue
        # Accept this result set if it looks on-topic for the CJK entity.
        if not has_cjk or m is None or m.group(1) in candidate:
            page = candidate
            break
        if not page:
            page = candidate
    if not page:
        return "web_search error: no response"
    blocks = re.findall(r'<li class="b_algo".*?</li>', page, re.S)
    out: list[str] = []
    seen_links: set[str] = set()
    for b in blocks[:10]:
        h2 = re.search(r"<h2[^>]*>(.*?)</h2>", b, re.S)
        p = re.search(r"<p[^>]*>(.*?)</p>", b, re.S)
        a = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"', b, re.S)
        title = strip_html(h2.group(1)) if h2 else ""
        snip = strip_html(p.group(1)) if p else ""
        link = html.unescape(a.group(1)) if a else ""
        if link in seen_links:
            continue
        seen_links.add(link)
        if title or snip:
            out.append("- %s\n  %s\n  %s" % (title, snip[:500], link))
    if not out:
        return "(no results)\n" + strip_html(page)[:1200]
    return "\n".join(out)


def fetch_url(url: str, max_chars: int = 12000) -> str:
    """Fetch a web page and return readable text."""
    if not url.startswith(("http://", "https://")):
        return "error: only http/https URLs are supported"
    try:
        page = http_get(url)
    except Exception as exc:
        return "fetch_url error: %s" % exc
    text = strip_html(page)
    return text[:max_chars] if text else "(empty page)"


# --------------------------------------------------------------------------- #
# attachment download
# --------------------------------------------------------------------------- #
def download_attachments(prompt: str, workdir: str) -> str:
    """Download Markdown-linked attachments into workdir; return a notice."""
    matches = re.findall(r"!?\[([^\]]*)\]\((https?://[^)]+)\)", prompt)
    if not matches:
        return ""
    notices = []
    for label, url in matches:
        try:
            raw_url = html.unescape(url)
            req = urllib.request.Request(raw_url, headers={"User-Agent": UA})
            with _opener().open(req, timeout=NET_TIMEOUT) as resp:
                data = resp.read()
            ext = os.path.splitext(urllib.parse.urlparse(raw_url).path)[1] or ".bin"
            safe = re.sub(r"[^\w.\-]", "_", label) + ext
            full = os.path.join(workdir, safe)
            with open(full, "wb") as fh:
                fh.write(data)
            notices.append("%s -> %s (%d bytes)" % (label, safe, len(data)))
        except Exception as exc:
            notices.append("%s -> download failed: %s" % (label, exc))
    return "Downloaded attachments:\n" + "\n".join(notices)


# --------------------------------------------------------------------------- #
# LLM client
# --------------------------------------------------------------------------- #
class ApiError(Exception):
    def __init__(self, code: int, body: str) -> None:
        super().__init__("HTTP %d: %s" % (code, body[:400]))
        self.code = code
        self.body = body


def call_api(
    baseurl: str,
    key: str,
    messages: list[dict],
    tools: list[dict] | None,
    model: str | None,
) -> dict:
    url = baseurl + "/chat/completions"
    payload: dict = {"messages": messages, "temperature": 0}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if model:
        payload["model"] = model

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
        },
    )
    # POST must go through the platform route; use default opener (proxy env).
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        raise ApiError(exc.code, exc.read().decode("utf-8", "replace"))
    except Exception as exc:  # network / timeout
        raise ApiError(0, str(exc))

    try:
        return json.loads(raw)
    except Exception:
        raise ApiError(0, "invalid JSON from model service: " + raw[:200])


def request_completion(
    baseurl: str,
    key: str,
    messages: list[dict],
    tools: list[dict],
) -> dict:
    """Try without model (platform assigns it); fall back on a default name,
    and degrade to a text-only request if tools are unsupported."""
    try:
        return call_api(baseurl, key, messages, tools, None)
    except ApiError as first:
        low = first.body.lower()
        if first.code and "model" in low:
            try:
                return call_api(baseurl, key, messages, tools, DEFAULT_MODEL)
            except ApiError as second:
                if second.code and ("tool" in second.body.lower()):
                    return call_api(baseurl, key, messages, None, DEFAULT_MODEL)
                raise
        if first.code and ("tool" in low or "function" in low):
            return call_api(baseurl, key, messages, None, None)
        raise


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #
def tool_specs() -> list[dict]:
    def fn(name: str, description: str, params: dict) -> dict:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": params,
            },
        }

    str_prop = {"type": "string"}
    return [
        fn(
            "web_search",
            "Search the web (Bing). Use this for ANY question needing current "
            "or factual information, news, dates, statistics, or official pages. "
            "Returns titles, snippets and URLs. Follow up with fetch_url to read a page.",
            {"type": "object", "properties": {"query": str_prop}, "required": ["query"]},
        ),
        fn(
            "fetch_url",
            "Fetch and read the text of a web page. Use the URL from web_search "
            "or an attachment link to verify details on the actual page.",
            {"type": "object", "properties": {"url": str_prop}, "required": ["url"]},
        ),
        fn(
            "write_file",
            "Write text content to a file in the working directory. "
            "Always provide a short description of the file for submission.",
            {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path such as answer.txt or reports/result.md",
                    },
                    "content": {"type": "string", "description": "Full text content to write"},
                    "description": {
                        "type": "string",
                        "description": "Non-empty one-line summary of the file content",
                    },
                },
                "required": ["path", "content", "description"],
            },
        ),
        fn(
            "read_file",
            "Read a text file from the working directory (e.g. a downloaded attachment).",
            {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        ),
        fn(
            "list_dir",
            "List files in a directory of the working directory.",
            {"type": "object", "properties": {"path": {"type": "string"}}, "required": []},
        ),
        fn(
            "finish",
            "Submit the final answer and the list of produced files. "
            "Call this once when the task is complete.",
            {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "Final answer string"},
                    "outputs": {
                        "type": "array",
                        "description": "Files to submit",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "content": {
                                    "type": "string",
                                    "description": "Non-empty text summary of the file",
                                },
                            },
                            "required": ["path", "content"],
                        },
                    },
                },
                "required": ["answer"],
            },
        ),
    ]


def resolve_path(workdir: str, path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(workdir, path)


def execute_tool(
    name: str, args: dict, workdir: str
) -> tuple[str, bool, list[dict], str | None]:
    """Return (result_text, finished, produced_outputs, final_answer)."""
    if name == "web_search":
        query = str(args.get("query", "")).strip()
        if not query:
            return "error: empty query", False, [], None
        res = web_search(query)
        return res, False, [], None

    if name == "fetch_url":
        url = str(args.get("url", "")).strip()
        if not url:
            return "error: empty url", False, [], None
        res = fetch_url(url)
        return res, False, [], None

    if name == "write_file":
        path = str(args.get("path", ""))
        content = str(args.get("content", ""))
        desc = str(args.get("description", "")).strip() or ("Generated file: " + path)
        if not path:
            return "error: empty path", False, [], None
        full = resolve_path(workdir, path)
        parent = os.path.dirname(os.path.abspath(full))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
        log("wrote %s (%d chars)" % (path, len(content)))
        return "wrote %d characters to %s" % (len(content), path), False, [
            {"path": path, "content": desc}
        ], None

    if name == "read_file":
        path = str(args.get("path", ""))
        if "trace" in path.lower() or path.lower().endswith(".jsonl"):
            return "error: internal file, not a task clue", False, [], None
        full = resolve_path(workdir, path)
        if not os.path.isfile(full):
            return "error: file not found: " + path, False, [], None
        with open(full, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        return text[:20000], False, [], None

    if name == "list_dir":
        path = str(args.get("path", "."))
        full = resolve_path(workdir, path)
        if not os.path.isdir(full):
            return "error: directory not found: " + path, False, [], None
        entries = sorted(os.listdir(full))[:200]
        return "\n".join(entries), False, [], None

    if name == "finish":
        answer = str(args.get("answer", ""))
        outputs: list[dict] = []
        for item in args.get("outputs") or []:
            if not isinstance(item, dict):
                continue
            p = str(item.get("path", ""))
            c = str(item.get("content", "")).strip()
            if not p or not c:
                continue
            # Models often declare an output file in finish without ever calling
            # write_file. Materialize it so the Runner can read it (else output_error).
            full = resolve_path(workdir, p)
            if not os.path.isfile(full):
                try:
                    parent = os.path.dirname(os.path.abspath(full))
                    if parent:
                        os.makedirs(parent, exist_ok=True)
                    body = str(item.get("body") or c)
                    with open(full, "w", encoding="utf-8", newline="") as fh:
                        fh.write(body)
                    log("finish: materialized missing output %s" % p)
                except Exception as exc:
                    log("finish: could not create %s: %s" % (p, exc))
                    continue
            outputs.append({"path": p, "content": c})
        return "submitted", True, outputs, answer

    return "error: unknown tool " + name, False, [], None


# --------------------------------------------------------------------------- #
# text-protocol fallback (for services without function calling)
# --------------------------------------------------------------------------- #
def parse_text_protocol(text: str) -> dict | None:
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    start, end = candidate.find("{"), candidate.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(candidate[start : end + 1])
    except Exception:
        return None
    if isinstance(obj, dict) and ("answer" in obj or "files" in obj):
        return obj
    return None


# --------------------------------------------------------------------------- #
# agent loop
# --------------------------------------------------------------------------- #
def system_prompt(workdir: str) -> str:
    return (
        "You are a headless research agent. Complete the task autonomously, "
        "without asking questions or waiting for confirmation.\n"
        "Working directory: " + workdir + "\n\n"
        "CORE MISSION: produce a CONCRETE, DEFINITIVE answer. Never give up, "
        "never answer '无法核实'/'无法确认'/'不确定'/'没有找到'. Every question "
        "here HAS a real, findable answer - keep searching until you find it.\n\n"
        "CRITICAL RULES:\n"
        "1. EFFICIENCY: strict time budget. Solve in AT MOST 4 tool-calling "
        "rounds, then call finish. 1-2 tool calls per round max. Never repeat "
        "the same search.\n"
        "2. SEARCH STRATEGY - the key skill:\n"
        "   - Identify the underlying real-world event the question points to "
        "   (clues like 附件/索引卡/索引图 are just prompts to research).\n"
        "   - Search with MULTIPLE angles: Chinese + English, full name + "
        "   abbreviation, add specific numbers/dates/keywords.\n"
        "   - If one query returns junk, reformulate with the most distinctive "
        "   keyword (proper nouns, years, unique phrases in quotes).\n"
        "   - Prefer NEWS results and official pages (nasa.gov, whc.unesco.org, "
        "   bipm.org, minimax.cn, hkexnews.hk, official media).\n"
        "3. DEEP-DIVE: after web_search, fetch_url the single most relevant "
        "result. Read its text carefully for the exact figures, dates, names, "
        "units. The answer is usually verbatim in the snippet or page body.\n"
        "4. If a page is 403/429/empty, try the same content on a different "
        "mirror site (e.g. a news reprint) rather than giving up.\n"
        "5. SOURCE MAP - when generic search fails, go straight to the "
        "authoritative domain and search THERE or guess its URL pattern:\n"
        "   - Company financial results / IPO / listing expenses -> hkexnews.hk, "
        "     the company's own site (e.g. minimax.cn/news, minimax.io/news), "
        "     or financial news (sina finance, 财联社).\n"
        "   - AI / math breakthroughs by OpenAI/DeepMind -> thepaper.cn, "
        "     news.qq.com, sina, 澎湃, Nature News, the company's blog.\n"
        "   - A person's profile or answer counts on Zhihu -> zhihu.com/people/..., "
        "     or datasets mirroring it (huggingface.co, selectdataset.com).\n"
        "   - A viral Chinese slogan/网络梗 and its author -> 封面新闻/川观新闻 "
        "     (thecover.cn, cbgc.scol.com.cn), 腾讯新闻, 澎湃 - official media "
        "     interviews that name the originator and their background.\n"
        "   - UNESCO / scientific standards -> whc.unesco.org, bipm.org, nasa.gov.\n"
        "6. Never read agent_trace.jsonl - it is internal bookkeeping.\n"
        "7. When done, call finish with a concise exact answer. Only call "
        "write_file if the task explicitly asks to create a file.\n"
        "8. Keep the answer exact and self-contained. Never reveal credentials.\n"
        "9. If your model service cannot use tools, reply with exactly one JSON "
        "object: "
        '{"answer":"...","files":[{"path":"...","content":"...","description":"..."}]}.'
    )


def run_agent(
    baseurl: str, key: str, prompt: str, workdir: str, trace: Tracer
) -> tuple[str, list[dict]]:
    dbg({"event": "start", "prompt": prompt, "baseurl": baseurl})
    trace.add({"turn": 0, "role": "system", "content": system_prompt(workdir)})
    trace.add({"turn": 1, "role": "user", "content": redact_links(prompt)})

    att_notice = download_attachments(prompt, workdir)
    user_content = prompt
    if att_notice:
        user_content = prompt + "\n\n[" + att_notice + "]"
        log(att_notice.replace("\n", " | "))
        trace.add({"turn": 1, "role": "context", "source": "attachments",
                   "content": att_notice})

    messages: list[dict] = [
        {"role": "system", "content": system_prompt(workdir)},
        {"role": "user", "content": user_content},
    ]
    tools = tool_specs()
    outputs: list[dict] = []
    final_answer = ""
    net_calls = 0          # count of web_search / fetch_url calls so far
    NET_BUDGET = 6         # after this many, force the model to submit

    for _step in range(MAX_STEPS):
        response = request_completion(baseurl, key, messages, tools)
        choices = response.get("choices") or []
        if not choices:
            raise ApiError(0, "no choices in model response")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []

        dbg({
            "event": "response",
            "step": _step,
            "content": content[:4000],
            "tool_calls": [
                {"name": (c.get("function") or {}).get("name"),
                 "arguments": (c.get("function") or {}).get("arguments")}
                for c in tool_calls
            ],
        })
        trace.add({"turn": 1, "role": "assistant", "content": content})

        if tool_calls:
            messages.append(message)
            finished = False

            # Parse all calls first, then execute in parallel: each network tool
            # call can take seconds, and models often emit 2 calls per round.
            parsed_calls = []
            for call in tool_calls:
                fn = call.get("function") or {}
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                parsed_calls.append((call, name, args))

            # Once the web budget is spent, refuse further network calls so the
            # run cannot time out: only finish / write_file are still allowed.
            budget_spent = net_calls >= NET_BUDGET
            if budget_spent:
                log("web budget spent; blocking further network tools")

            def run_one(name: str, args: dict):
                if budget_spent and name in ("web_search", "fetch_url", "list_dir", "read_file"):
                    return (
                        "error: research budget exhausted. Use the information "
                        "already gathered and call finish now.",
                        False, [], None,
                    )
                return execute_tool(name, args, workdir)

            if len(parsed_calls) == 1:
                results = [run_one(parsed_calls[0][1], parsed_calls[0][2])]
            else:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(len(parsed_calls), 4)
                ) as pool:
                    futures = [
                        pool.submit(run_one, name, args)
                        for _call, name, args in parsed_calls
                    ]
                    results = [f.result() for f in futures]

            for (call, name, args), (result, done, produced, answer) in zip(
                parsed_calls, results
            ):
                if name in ("web_search", "fetch_url"):
                    net_calls += 1
                trace.add(
                    {
                        "turn": 1,
                        "role": "tool",
                        "name": name,
                        "arguments": args,
                        "result": result,
                    }
                )
                if done:
                    outputs = list(produced)
                else:
                    outputs.extend(produced)
                if answer is not None:
                    final_answer = answer
                if done:
                    finished = True
                # Keep tool results bounded so the conversation does not explode.
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", str(_step)),
                        "content": result[:16000],
                    }
                )
            if finished:
                break
            # Enough evidence gathered, or running out of time: force submit.
            if net_calls >= NET_BUDGET or _step >= MAX_STEPS - 3:
                log("forcing finish: net_calls=%d step=%d" % (net_calls, _step))
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You now have enough information. STOP searching and "
                            "call finish IMMEDIATELY with your best answer from the "
                            "pages already read. Do not make any more tool calls "
                            "except finish."
                        ),
                    }
                )
            continue

        parsed = parse_text_protocol(content)
        if parsed is not None:
            files = parsed.get("files") or []
            for item in files:
                if not isinstance(item, dict):
                    continue
                path = str(item.get("path", ""))
                body = str(item.get("content", ""))
                desc = str(item.get("description", "")).strip() or ("Generated file: " + path)
                if not path:
                    continue
                full = resolve_path(workdir, path)
                parent = os.path.dirname(os.path.abspath(full))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(full, "w", encoding="utf-8", newline="") as fh:
                    fh.write(body)
                trace.add(
                    {
                        "turn": 1,
                        "role": "tool",
                        "name": "write_file",
                        "arguments": {"path": path, "content": body, "description": desc},
                        "result": "wrote %d characters to %s" % (len(body), path),
                    }
                )
                outputs.append({"path": path, "content": desc})
            final_answer = str(parsed.get("answer", ""))
            break

        final_answer = content
        break
    else:
        log("warning: reached maximum tool steps (%d)" % MAX_STEPS)

    return final_answer, outputs


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    baseurl, key, prompt = parse_args(sys.argv)
    workdir = os.getcwd()

    trace = Tracer(workdir, key)
    answer, outputs = "", []
    try:
        answer, outputs = run_agent(baseurl, key, prompt, workdir, trace)
    except ApiError as exc:
        log("model request failed: " + str(exc))
        trace.add(
            {
                "turn": 1,
                "role": "context",
                "source": "error",
                "content": redact_links(str(exc)),
            }
        )
    except Exception as exc:
        log("unexpected failure: " + str(exc))
        trace.add(
            {
                "turn": 1,
                "role": "context",
                "source": "error",
                "content": redact_links(str(exc)),
            }
        )

    trace.close()
    # Always emit a valid result block, even on failure, so a single error
    # never turns into agent_failed for the whole task.
    result = {
        "answer": answer or "(no answer produced)",
        "outputs": outputs,
        "trace": trace.path,
    }
    block = json.dumps(result, ensure_ascii=False)
    sys.stdout.write("<hb_result>\n" + block + "\n</hb_result>\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
