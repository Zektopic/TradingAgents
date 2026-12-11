# Security Policy

## Supported Versions

Security fixes are applied to the latest release series on `main`:

| Version | Supported          |
| ------- | ------------------ |
| 0.7.x   | :white_check_mark: |
| < 0.7   | :x:                |

## Reporting a Vulnerability

If you discover a security vulnerability in TradingAgents, please report it responsibly **without** opening a public GitHub issue:

1. Use GitHub's **Private Vulnerability Reporting** ("Security" -> "Report a vulnerability") on the repository, or contact the maintainers privately.
2. Include a clear description of the issue, affected files/versions, reproduction steps, and potential impact.
3. Allow reasonable time for triage and a fix before any public disclosure.

## Operational Security Guidance

- **API Keys & Tokens**: Never commit `.env`, `.env.enterprise`, or `~/.tradingagents/chatgpt-auth.json` to version control. Use `.env.example` / `.env.enterprise.example` as templates.
- **File Permissions**: TradingAgents writes credentials created through interactive prompts (`.env`) and ChatGPT OAuth tokens (`~/.tradingagents/chatgpt-auth.json`) with owner-only (`0600`) permissions.
- **Untrusted Market & Social Feeds**: News headlines, SEC filings, Reddit posts, and StockTwits messages are external untrusted text fed into LLM prompts. Treat generated reports as research output and never wire automated order execution directly to unvalidated LLM decisions.
- **HTML Reports**: `complete_report.html` disables raw HTML and remote images during CommonMark rendering and sets a strict Content-Security-Policy (`default-src 'none'; style-src 'unsafe-inline'`).
