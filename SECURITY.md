# Security

[English](SECURITY.md) · [简体中文](SECURITY.zh-CN.md)

LabViz runs on one computer by default. What protects it is the operating system account, the
permissions of the disk, the backup media, the browser session, and whether anyone can reach the
ports LabViz uses on that computer. `start-labviz.cmd` uses 3001 (web) and 8001 (API) by default;
the installed program picks free ports each time it starts.

## Supported versions

Only the latest release is supported: a problem is fixed in the next one. Older releases stay
available for download and get no fixes. Work saved in an older version opens in a newer one.

## Reporting a security problem

Report a security problem that can be reproduced through a private GitHub Security Advisory. If the
repository does not offer that, open a public issue that holds only a request for contact, without
any sensitive detail. Do not paste experimental data, keys, database files, sign-in codes or share
links that still work. A report should give the affected version, the operating system, the steps to
reproduce the problem, and the expected and the actual result.

## When you run LabViz locally

- It binds to `127.0.0.1` by default. Do not open the ports to others without HTTPS, sign-in and
  access control.
- Treat the data folder and every backup as sensitive: `V2.0/api/.labviz/` when you run from source,
  `%LOCALAPPDATA%\LabVizDesktopPreview` for the installed program.
- Do not commit `.env`, credentials of remote databases or object storage, or real experimental data
  to Git.
- Install and upgrade dependencies from the lock files in the repository, and run the full
  verification after an upgrade.
- If data have been exposed, stop the service at once, withdraw share links, protect or replace the
  credentials concerned, and keep a timeline.

Cloud, multi-host and remote object storage deployments are extensions that a maintainer sets up.
Ordinary local use does not need them.
