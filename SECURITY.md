# Security policy

## Supported versions

Only the latest version on the `master` branch (and the live site built from it) is supported.

## Reporting a vulnerability

Please report privately, not in a public issue:

- GitHub: [report a vulnerability](https://github.com/guilyx/neural-network-logicgates/security/advisories/new) from the Security tab, or
- email erwin.lejeune15@gmail.com with "security" in the subject.

You should get a reply within 7 days. Once a fix is out, you'll be credited unless you'd rather not be.

## Scope

The playground is a static site with no server, accounts or stored data: all training runs in
your browser and the only state is the URL hash. The Python package runs locally and only writes
the files you ask it to (`plot`, `fixtures`). Relevant reports include script injection through
the URL hash, and vulnerable dependencies that reach the shipped bundle or the package.
