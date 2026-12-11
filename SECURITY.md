# Security policy

## Reporting a vulnerability

Please **do not open a public issue**. Report privately through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on this repository. You should get an acknowledgement within 7 days.

## Scope notes

- RiskPulse processes **synthetic data only**. The simulator generates every identifier, and
  IP addresses are drawn from the IPv6 documentation prefix `2001:db8::/32` (RFC 3849).
  Never load real cardholder data into this project.
- `infra/docker-compose.yml` is a **development** stack: plaintext listeners, no
  authentication, a default Grafana password. It is not a deployment template.
- Secrets never belong in the repository. Configuration comes from environment variables
  (`.env` is gitignored), and pre-commit runs `detect-private-key`.

## Supply chain

- Dependencies are pinned in `uv.lock`. CI installs with `--frozen` and fails if the lockfile
  is stale.
- Dependabot keeps Python packages, GitHub Actions and Docker base images current.
- CodeQL scans every pull request.
- Released images are multi-arch, ship with an SBOM, and carry a signed build-provenance
  attestation (`gh attestation verify oci://ghcr.io/<owner>/<repo>:<tag> --owner <owner>`).
