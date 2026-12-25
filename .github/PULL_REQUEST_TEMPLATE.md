## Summary
<!-- Briefly describe what this PR adds or changes. -->

## Type of Change
- [ ] Feature (retrieval, ingestion, citation verification, API, or deployment)
- [ ] Bug fix
- [ ] Documentation / Deployment guide update
- [ ] Tests / Golden evaluation benchmark update

## Verification Checklist
- [ ] `ruff check src tests` and `ruff format --check src tests` pass
- [ ] `pytest -m "unit or integration"` passes
- [ ] `pytest -m eval` passes with 100% verbatim citation verification
- [ ] SQL queries remain strictly parameterized (zero string interpolation)
