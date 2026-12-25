# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `0.1.x` | Yes |

## Security Controls Built In
- **Parameterized SQL**: All `pgvector` and PostgreSQL metadata filter queries use strict parameter binding (`%s`), never string interpolation of user inputs.
- **Prompt-Injection Defense**: Candidate transcripts and external documents are treated as untrusted data; adversarial override phrases are detected, penalized, and logged to the immutable audit trail.
- **API Authentication**: Set `RAG_API_KEY` in production deployments (via Google Secret Manager or AWS Secrets Manager) to enforce Bearer authentication on all `/v1/*` endpoints.
- **Non-Root Container Runtime**: The production `Dockerfile` runs as non-root user `appuser`.

## Reporting a Vulnerability
Please report security issues privately to `syedshariq7633@gmail.com` rather than opening a public GitHub issue.
