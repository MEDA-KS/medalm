# .ai — this project's instructions for AI agents

MedaCrew reads this folder every time an agent starts a run in this project.
Commit it: everyone who works on the project — people and bots — gets the same rules and skills.

## rules/

What every agent must know about this project, always in context:
conventions, architecture, commands, traps.

- `rules/AGENTS.md` is the main rules file. Write your rules at the top.
  MedaCrew keeps a clearly marked block at the bottom up to date (current
  state, project map, open to-dos) — do not edit inside those markers.
- Agents may add one approved, dated line under "Notes from the assistant".
- Any other `rules/*.md` file (e.g. `testing.md`, `style.md`) is read too,
  after AGENTS.md, in name order.
- The `AGENTS.md` at the project root only points here, for tools that look for it there.

## skills/

A **skill** is a folder of instructions for one kind of task: its steps, rules,
checklists and scripts. The agent sees one line per skill (its name and
description) and loads the full instructions only when a task matches — so a
project can keep many skills without filling every conversation with them.

```
.ai/skills/
└── deploy-staging/            one folder per skill; the folder name is the skill's name
    ├── SKILL.md               required: the header below, then the instructions
    ├── reference/             optional: checklists, API notes — read when the skill says so
    └── scripts/               optional: scripts the skill tells the agent to run
```

Start from `skills/SKILL.template.md`: copy it to `skills/<name>/SKILL.md` and fill it in.

### The header (all options)

| Option        | Required | What it does |
|---------------|----------|--------------|
| `name`        | no       | How the skill is called and typed (`/name`). Lower-case letters, digits, `.` `_` `-`. Defaults to the folder name — leave it out unless you want a different one. |
| `description` | yes      | One or two sentences: what the skill does and **when to use it**. This is all the agent reads before deciding to load the skill — name the situations and the words people use. |
| `tools`       | no       | The tools this skill may use. While it runs, the agent is limited to these (plus `use_skill`, `ask_user`, `current_time`) — fewer tools, fewer wrong turns. Leave it out to keep the agent's usual tools. |
| `mode`        | no       | `auto` (default): listed to the agent, which loads it when a task matches. `manual`: not listed — it runs only when someone types `/name`. |

### Using a skill

- **The agent picks it**: ask for the task in your own words; when it matches a
  description, the agent loads the skill (you see "📘 Skill … loaded").
- **You pick it**: type `/name` (optionally followed by the task) in the chat.
- A skill's tool limit lasts for that one run; the next message starts fresh.
- Skills are read at the start of every run: a new or edited skill counts from the next message.

MCP servers connected in MedaCrew can offer skills too (their prompts appear
in the same list); those live on the server, not here.
