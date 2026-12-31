import subprocess

def co_changes(repo: str, since: str = "3 years ago") -> list[dict]:
    """Commits that changed code AND docs: candidate positive cases."""
    log = subprocess.run(
        ["git", "-C", repo, "log", f"--since={since}", "--no-merges",
         "--name-only", "--format=%x1e%H%x1f%P%x1f%s"],
        capture_output=True, text=True, check=True).stdout
    cases = []
    for record in log.split("\x1e")[1:]:
        header, *files = [ln for ln in record.splitlines() if ln.strip()]
        sha, parents, subject = header.split("\x1f")
        docs = [f for f in files if f.startswith("docs/")
                and f.endswith((".md", ".rst", ".mdx"))
                and "release-notes" not in f]
        code = [f for f in files if f.endswith(".py") and not
                f.startswith(("tests/", "docs", "scripts/", ".github/"))]
        if docs and code and len(parents.split()) == 1:   # skip the root
            cases.append({"sha": sha, "parent": parents, "subject": subject,
                          "code": code, "docs": docs})
    return cases
