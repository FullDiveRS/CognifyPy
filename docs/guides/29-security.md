# 29 — Security

> **C#:** `src/Cognify/Security/SecurityModule.cs` · **Python:** `cognify/capabilities/security.py` · **Tests:** `CapabilityPackTests` (C#) · `test_capability_packs.py` (Python)

## What it is

The defensive auditor: it **audits code and logs, it never exploits anything**. Three surfaces — static code rules, password strength, log screening — each returning named findings with severities and concrete fixes. Available in **both twins** since the parity round (Python: `cognify/capabilities/security.py`, enabled with `MindBuilder("Sentry").enable_security()`).

## Code audit — the eleven rules

`AuditCode(code)` runs each rule (id, severity, regex, message, fix):

| ID | Severity | Catches | Fix |
|---|---|---|---|
| `SQLI-CONCAT` | high | SQL built by string concatenation/formatting/f-strings | parameterized queries |
| `EVAL-USE` | high | `eval`/`exec` on input | strict parsing / lookup dispatch |
| `SHELL-TRUE` | high | `subprocess` with `shell=True` | argument list + `shell=False` |
| `OS-SYSTEM` | high | `os.system`/`os.popen` | `Process.Start` with argument list |
| `PICKLE` | medium | untrusted deserialization | JSON; pickle only for trusted data |
| `YAML-LOAD` | medium | `yaml.load` without `Loader` | `yaml.safe_load` |
| `HARDCRED` | high | hardcoded credentials (`password=`, `api_key=`, tokens) | environment variables / secret manager |
| `WEAK-HASH` | medium | MD5/SHA-1 over password-like input | a slow KDF (argon2, scrypt, bcrypt, PBKDF2) |
| `TLS-DISABLE` | high | `CERT_NONE`, `verify=False`, `check_hostname=False`, `InsecureSkipVerify` | keep verification on; pin certs |
| `XSS-DOM` | medium | `innerHTML=`, `document.write`, `dangerouslySetInnerHTML`, `v-html` | textContent / escaping / DOM purifier |
| `RAND-TOKEN` | low | security tokens from a non-cryptographic RNG | `RandomNumberGenerator` / crypto randomness |

Findings are severity-ranked and deduplicated (`Vulnerability(Id, Severity, Line, Message, Fix)`); `SecurityScore(findings)` = **100 − 18/9/4 per high/medium/low finding**.

## Password strength

`PasswordStrength(pw)` scores length + the four character classes + Shannon entropy **bits**, normalizes **leetspeak** before checking weak fragments ("p@ssw0rd" does not pass), and returns `PasswordReport(Score, Verdict, EntropyBits, Suggestions)` with verdicts from *very weak* to *very strong* and concrete suggestions.

## Log screening

`AuditLog(text)` parses auth-style logs and flags:

- **failed-login bursts per source IP** — ≥ `SecurityOptions.BruteForceThreshold` (default 5) = brute force;
- **repeated 4xx/5xx per path** — ≥ 5 = a misbehaving client;

returning `LogReport(Entries, PerIp, PerPath, Findings)`.

```csharp
using var guard = MindBuilder.Create("Sentry").WithSecurity().Build();
var reply = guard.Ask("audit this code for security issues:\npassword = 'hunter2'");
Console.WriteLine(reply.Content);
Console.WriteLine(Security.Audit.PasswordStrength("P@ssw0rd!").Verdict);
```

## Options & defaults

`SecurityOptions`: `Enabled = true`, `BruteForceThreshold = 5`, fluent `.Enable(bool)`.

## Python twin

Fully ported: `cognify.capabilities.security` mirrors all eleven rule ids with their regexes, severities and fixes, the 100 − 18/9/4 scoring, the leet-normalizing password report and the brute-force/repeated-error log screening (threshold 5).

## Gotchas

- Rule matching is regex-based over source text — it audits code it can *see* (paste it, or point it at fenced blocks), not your filesystem.
- Findings are advisory with fixes attached; nothing is rewritten automatically.
- PasswordStrength normalizes leetspeak before weak-fragment checks — substitutions don't rescue a weak password.
