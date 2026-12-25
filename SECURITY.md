# Security Policy

## Supported versions

Only the latest commit on the `main` branch is supported. There are no maintained release
branches.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

While the repository is private, the private vulnerability reporting form below is not available; contact the maintainer through GitHub directly instead. Once the repository is public, report it privately through GitHub: open the **Security** tab of this repository, choose
**Report a vulnerability** (private vulnerability reporting), and describe the problem. The direct
link is
<https://github.com/adham-harp/docs-rag-assistant/security/advisories/new>.

Please include:

- what you found and where (file, endpoint, setting),
- steps or a request that reproduces it,
- the commit or version you tested.

This is a personal project maintained in spare time, so there is no guaranteed response time. I
will read reports and reply on the advisory as soon as I can.

## Scope and known limits

The following are documented design limits, not vulnerabilities by themselves:

- **No authentication.** The service is for localhost use only. Anyone who can reach the port can
  read and write the index. Do not expose it to a network. Requests whose `Host` is not `localhost`
  or `127.0.0.1` are rejected, but this is not an access-control mechanism.
- **Prompt injection with `openai_compat`.** With the `openai_compat` answer backend, text in an
  indexed document can try to steer the model, and neither the answer nor its citations are checked
  against the sources.
- **The index is not encrypted.** The index stores document text unencrypted in `INDEX_DIR`.
  Protect that directory with normal file permissions.
- **Single process.** The service is designed for one worker.

Reports about problems beyond these limits are welcome, for example path handling in `/ingest`,
parsing of untrusted files, or leaking of settings or secrets.
