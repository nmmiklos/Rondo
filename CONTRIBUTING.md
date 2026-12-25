# Contributing

Reports, questions and changes are welcome. Most useful at the moment: what happens on
[hardware that nobody has tried yet](ROADMAP.md#not-tried-yet), and backends for other programs.

## Before you write code

For anything larger than a small fix, please open an issue first and say what you have in mind. A new
[backend](docs/adding-a-backend.md) needs no change in the core, so it can also live in a repository of its own.

[AGENTS.md](AGENTS.md) is written for coding agents, but the sections *What must stay true*, *Conventions* and *Tests* are for
everybody. The hard rules at its beginning protect the computer that this project is developed on. On yours, you decide.

## Setting it up

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[mcp,dev]'
.venv/bin/python -m pytest -n 4
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy
```

The tests take about 20 seconds. They need no graphics card, no LLM and no network, and never touch your real
configuration: everything that could do harm is simulated. All four commands have to be clean.

## What makes a change easy to accept

- A test that fails without it.
- If it touches the order of steps in a job: the crash tests, and 300 random stories with
  `.venv/bin/python tests/support/trouble.py 1 300`.
- Documentation that says what was measured, what was only read somewhere, and what is assumed.
- You have run it yourself and can explain it. Whether an AI has helped you does not matter.

What you contribute is published under the [MIT licence](LICENSE) of this project.
