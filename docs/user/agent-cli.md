# `fllm-rs agent`: removed with the coding agent

fLLM no longer has a coding agent of its own: the Code page, `fllm-rs agent`, `fllm-rs gateway` and their routes
(`/api/studio/agent/*`, `/api/studio/hooks`, `/api/studio/agents`, `/api/studio/plugins`) are gone, and each command now
answers one sentence saying so, with a non-zero exit code. Sessions the Code page saved stay as JSON files in the folder
they used (`code-sessions.json` of the app data folder); nothing reads them any more, and the chat list does not break on
them. Old settings files with the agent's keys load unchanged.

For programming with an agent, use [PrimeCortex](https://github.com/Marco-Lu2508/PrimeCortex) or another agent (Claude Code,
Codex, OpenCode) with fLLM as its server: start `fllm-rs serve --model <model>` and point the agent at the
OpenAI-compatible address `http://127.0.0.1:8000/v1` (see [Coding with fLLM](coding.md) and `fllm-rs connect TOOL`).

What stayed: the chat and its tools (`web_fetch`, `web_search`, `memory`, `search_chats`, `skill`, `schedule`), MCP
servers and tools in the chat, scheduled chat tasks, skills as ordinary folders, and the HTTP APIs other programs drive
(`/v1/chat/completions`, `/v1/responses`, `/v1/messages` with tools, `/infill`, realtime). Learning from sessions was
already removed earlier; its section below is kept as history.

## Learning from runs: removed

The agent no longer learned from a run on its own: no background step after a run or during a long one, no skill usage
notes or revisions, no skill written for you, no memory or profile reflection, no log to undo. `fllm-rs learn ...` and the
flags `--learn`, `--no-learn`, `--ask-first`, `--nudge-every` and `--auto-memory` answer that learning from sessions was
removed. Your files were not deleted: a skill the learning wrote is an ordinary `SKILL.md` folder, the memory files stay
and still enter the prompt when you ask for them.
