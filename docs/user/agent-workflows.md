# Work flows around the coding agent: removed with it

Specs, steering files, hooks, auto approval, sub-agents, review, the heartbeat gateway, worktrees, spinning the agent
into other programs and agent plugins were parts of fLLM's built-in coding agent. They are removed together with it: the
Code page, `fllm-rs agent` and `fllm-rs gateway` are gone, and `/api/studio/agent/*`, `/api/studio/hooks`,
`/api/studio/agents` and `/api/studio/plugins` answer as unknown routes.

For programming with an agent, use [PrimeCortex](https://github.com/Marco-Lu2508/PrimeCortex) or another agent (Claude Code,
Codex, OpenCode) with fLLM as its server at `http://127.0.0.1:8000/v1` — see [Coding with fLLM](coding.md) for the
settings of the common tools (`fllm-rs connect TOOL` prints them).

What stayed: the chat with its tools and MCP servers, web search and research, scheduled chat tasks, skills as ordinary
folders you read and edit by hand, and every HTTP API other programs use (`/v1/chat/completions`, `/v1/responses` with
tools, `/v1/messages`, `/infill`, realtime).
