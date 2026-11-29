# Security

If you find a vulnerability, do not open a public issue: use the private
report of the repository ("Report a vulnerability" in the Security tab), with
the version, the steps to reproduce it and what it allows. You will get an
answer within 7 days.

What the project handles, to judge a report:

- **Keys.** The providers take API keys as arguments; the package never
  writes them to logs, files or answers. Keep them in the environment of the
  application that builds the `LlmConfig`.
- **Servers.** `limen-agents-mcp --http` and `limen-agents-a2a` listen on `127.0.0.1`
  by default and have no authentication: put a proxy with authentication in
  front of them before exposing them to a network.
- **Tools.** Every tool of the MCP server reads public open data and changes
  nothing. A tool an application adds with `extra_tools` is that
  application's responsibility.
- **What a model reads.** The evidence given to a model is marked as data,
  not instructions; a text inside a source's answer is still untrusted input.
