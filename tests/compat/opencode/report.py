"""Summarize actual captures. Missing evidence must never count as a successful run."""

import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def report(root, case):
    events = rows(root / "events.jsonl")
    wire = rows(root / "wire.jsonl")
    cli = rows(root / "stdout")
    requests = [r for r in events if r["event"] == "request" and r["body"].get("tools")]
    require(requests, "no provider request")
    deck = requests[0]["body"]["tools"]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in deck}
    code_mode = case in ("default", "search") or case.startswith("code-")
    if case in ("direct", "default"):
        expected = json.loads(Path(__file__).with_name("tool-parameters.json").read_text())
        if code_mode:
            del expected["sim_probe"]
        require(schemas == expected, "tool schemas changed, inspect events.jsonl")
    require(("sim_probe" in schemas) != code_mode, "unexpected tool catalog")
    rpcs = [r["rpc"] for r in wire if r["event"] == "in"]
    calls = [r for r in rpcs if r["method"] == "tools/call"]
    expected_calls = 2 if case == "pair" else int(case != "search" and not case.startswith("read"))
    require(len(calls) == expected_calls, f"expected {expected_calls} MCP calls, saw {len(calls)}")
    handshake = next(r["rpc"]["result"] for r in wire if r["event"] == "out")
    if rpcs[0]["method"] == "initialize":
        protocol = handshake["protocolVersion"]
    else:
        listing = next(r for r in rpcs if r["method"] == "tools/list")
        protocol = listing["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"]
        require(protocol in handshake["supportedVersions"], "unconfirmed revision")
    for call in calls:
        meta = call["params"]["_meta"]
        require(meta.get("ai.opencode/sessionID") == cli[0]["sessionID"], "session ID mismatch")
        require("progressToken" in meta, "missing progress token")
    status = next(r["status"] for r in events if r["event"] == "exit")
    require(any(r["event"] == "exit" for r in wire), "MCP peer did not log clean exit")
    if case in ("sigint", "abort"):
        sent = next(r["t"] for r in events if r["event"] in ("SIGINT", "interrupt"))
        require(status == (130 if case == "sigint" else 1), f"unexpected status {status}")
        result = f"exit {status}"
    else:
        require(
            status == 0 and any(r.get("part", {}).get("text") == "SIMULATED-FINISH" for r in cli),
            f"turn incomplete (exit {status})",
        )
        require(len(requests) >= 2, "missing follow-up")
        messages = requests[-1]["body"]["messages"]
        replies = [m["content"] for m in messages if m["role"] == "tool"]
        require(replies, "no tool result in follow-up")
        result = " | ".join(replies).replace(str(root), "<tmp>").replace("\n", "\\n")
        if "data:image/png;base64," in json.dumps(messages):
            result += " + PNG"
        if case in ("retry2", "retry15", "noheader", "refused"):
            require(
                all(r["body"]["messages"] == messages for r in requests[1:]),
                "history changed between retries",
            )
            require(
                messages[: len(requests[0]["body"]["messages"])] == requests[0]["body"]["messages"]
                and messages[-2]["tool_calls"][0]["id"] == messages[-1]["tool_call_id"]
                and replies == ["TEXT-" + case],
                "conversation lost",
            )
            delays = [(r["nextRetryAt"] - r["timestamp"]) / 1000 for r in cli if r["type"] == "retry"]
            require(delays, "no retry event")
            start = next(r["t"] for r in events if r["event"] in ("down", "503"))
            result += f" planned={delays} recovered={requests[-1]['t'] - start:.3f}s"
        if case == "pair":
            starts = [r["t"] for r in wire if r["event"] == "start"]
            ends = [r["t"] for r in wire if r["event"] == "end"]
            require(len(starts) == len(ends) == 2 and len(replies) == 2, "incomplete pair")
            result += f" overlap={max(0, min(ends) - max(starts)):.3f}s"
        if "timeout" in case:
            sent = next(r["t"] for r in wire if r["event"] == "start")
        if case.endswith(("long", "progress")):
            require(replies == ["TEXT-" + case.removeprefix("code-")], "blocking result lost")
            start = next(r["t"] for r in wire if r["event"] == "start")
            result += f" elapsed={requests[-1]['t'] - start:.3f}s"
    if case in ("sigint", "abort") or "timeout" in case:
        cancel = next(r for r in wire if r.get("rpc", {}).get("method") == "notifications/cancelled")
        require(cancel["rpc"]["params"]["requestId"] == calls[0]["id"], "wrong cancellation ID")
        eof = next(r for r in wire if r["event"] == "EOF")
        result += f" cancel={cancel['t'] - sent:.3f}s EOF={eof['t'] - sent:.3f}s"
    progress = sum(r.get("rpc", {}).get("method") == "notifications/progress" for r in wire)
    if case.endswith(("long", "progress")):
        require(progress == (14 if case.endswith("progress") else 0), "unexpected progress count")
    if progress:
        result += f" progress={progress}"
    return f"{protocol} {result}"
