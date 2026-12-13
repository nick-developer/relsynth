# Reporting an issue

relsynth 2.4 is an alpha release, and your reports decide what 3.0 fixes first. Open an issue on
GitHub: [new issue](https://github.com/nick-developer/relsynth/issues/new/choose). The bug form asks
for what we need; this page says why, and how to share it safely.

**Security problems** (a way to read data you should not, a secret in a log, a vulnerable dependency)
go to a [private security advisory](https://github.com/nick-developer/relsynth/security/advisories/new),
never a public issue ([SECURITY.md](../SECURITY.md)).

## Never share data

Do not paste rows from your database, real or synthetic, personal data, connection strings,
passwords, privacy salt files (`privacy_salt.key`) or diagnostics you have not read. A synthetic row
is still derived from your data. relsynth's own output masks secrets and its diagnostics bundle holds
aggregates only, but check anything you paste.

## What helps

1. **The version**: `relsynth version --json`, and whether you used pip or the Docker image (with its
   tag or digest).
2. **The commands** you ran, in order. A problem that shows on `examples/quickstart` or on a small
   fake database is fixed fastest.
3. **The spec, anonymised.** Keep the structure (types, keys, relationships, rules, settings), and
   remove hostnames, user names and secret names. Rename tables and columns whose names are
   confidential; keep the renaming consistent.
4. **Logs, anonymised**: the error and the lines before it (run with `--log-level debug`). For a
   quality problem, the score section of the report and the failed checks, or the
   `relsynth doctor` report of the run's diagnostics bundle.
5. **What you expected**, and for a quality or privacy question, which check or number surprised you.

## Feature requests and questions

Use the feature request form for something relsynth does not do yet. Questions about reading a
report are welcome as issues too: if the documentation did not answer them, the documentation is
the bug.
