import json

def collect_tool_calls(events) -> list[dict]:
    """Rebuild tool calls from streamed Messages API events (dicts)."""
    pending, calls, stop = {}, [], None
    for ev in events:
        kind, i = ev["type"], ev.get("index")
        if kind == "content_block_start":
            b = ev["content_block"]
            if b["type"] == "tool_use":
                pending[i] = {"id": b["id"], "name": b["name"], "raw": ""}
        elif kind == "content_block_delta" and i in pending:
            if ev["delta"]["type"] == "input_json_delta":
                pending[i]["raw"] += ev["delta"]["partial_json"]
        elif kind == "content_block_stop" and i in pending:
            calls.append(pending.pop(i))
        elif kind == "message_delta":
            stop = ev["delta"].get("stop_reason") or stop
        elif kind == "error":
            raise RuntimeError(f"stream failed: {ev['error']}")
    if pending or (calls and stop != "tool_use"):  # cut off: run nothing
        raise ValueError(f"incomplete tool call, stop reason: {stop}")
    for call in calls:
        call["input"] = json.loads(call.pop("raw") or "{}")
    return calls
