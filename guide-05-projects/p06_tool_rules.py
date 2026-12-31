from dataclasses import dataclass

# Tools each context may call. Rules are data, so they can be reviewed.
ALLOWLIST = {
    "screen_upload":  {"extract_fields", "summarize"},
    "recruiter_chat": {"extract_fields", "summarize", "draft_email",
                       "fetch_url", "send_email", "update_ats_status"},
}
EGRESS = {"send_email", "fetch_url"}            # can carry data out
IRREVERSIBLE = {"send_email", "update_ats_status"}

@dataclass(frozen=True)
class Decision:
    action: str                                 # allow | confirm | block
    rule: str                                   # logged on every call

def check(context: str, tool: str, args: dict, tainted: bool,
          known_emails: set[str]) -> Decision:
    """tainted = text from outside is in context: an upload, the form
    that was made from it, or a fetched page."""
    if tool not in ALLOWLIST.get(context, set()):
        return Decision("block", f"R1.not_allowed:{context}:{tool}")
    if tool == "send_email" and args.get("to") not in known_emails:
        return Decision("block", "R2.unknown_recipient")
    if tainted and tool in EGRESS:
        return Decision("block", f"R3.tainted_egress:{tool}")
    if tool in IRREVERSIBLE:
        return Decision("confirm", f"R4.human_confirms:{tool}")
    return Decision("allow", f"R0.ok:{tool}")
