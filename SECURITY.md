# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately, through GitHub's
[private vulnerability reporting form](https://github.com/mmacpherson/raso/security/advisories/new), also reachable
from the repository's Security tab under "Report a vulnerability". Do not open a public issue or pull request for them.

Say which package and version you used (crate, Python or JavaScript), the platform, and how to reproduce the problem.
A fix and an advisory are published together.

## Supported versions

Security fixes go into the latest released minor version. Before 1.0 that means a new patch release of the newest
`0.y` line; older lines are not patched.

| Version | Supported |
| --- | --- |
| 0.3.x (latest release) | yes, until 0.4.0 is released |
| 0.2.x and earlier | no |

## Scope

raso computes on arrays its caller supplies; it reads no files and opens no network connections. Of interest are, for
example, memory exhaustion or a panic that a hostile but well-typed input can trigger, and problems in how the
packages are built or published. A numerical result you believe is wrong is a normal bug: please open an issue.
