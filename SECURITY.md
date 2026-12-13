# Security Policy

## Supported Scope

Security protections in CampaignGuard AI cover:

- **Parameterized Read-Only SQLite Access:** `ReadOnlySQLiteRepo` opens SQLite databases using `?mode=ro` URI mode and parameterized `?` placeholders, blocking SQL injection and unrequested table mutation.
- **Strict Media Path Containment:** `ensure_safe_subpath` enforces canonical path resolution inside `media_root`, rejects absolute paths and `..` traversal, and restricts loaded files to allowlisted media extensions (`.jpg`, `.jpeg`, `.png`, `.webp`, `.mp4`, `.mov`, `.webm`, `.mkv`, `.wav`).
- **Prompt Injection Delimiting:** Untrusted briefs, ad copy, OCR outputs, and request strings undergo zero-width Unicode stripping (`NFKC`), instruction-pattern detection (`detect_prompt_injection`), and passive `<UNTRUSTED_DATA>` wrapping.
- **CSV Formula Injection Defense:** Spreadsheet exports can escape leading `=`, `+`, `-`, `@`, `\t`, `\r` prefixes without corrupting internal machine-readable JSON.
- **Credential Redaction:** Runtime logs and API outputs scrub provider key patterns (`AIza...`, `AQ....`, `sk-...`, `ghp_...`).

## Reporting a Vulnerability

Please do not open public issues with live exploits or credentials. Report security findings privately to the repository maintainer with minimal reproducible steps.
