---
# name: defaults to this skill's folder name — set it only to use a different one
description: What this skill does, and when to use it — name the situations and the words people use for them.
# tools: the only tools this skill may use while it runs. Delete the list to keep the agent's usual tools.
tools:
  - read_file
  - write_file
  - run_command
# mode: auto (the agent may pick it) or manual (only /<folder-name> starts it)
mode: auto
---
# My skill

Write the procedure the agent should follow, step by step. Be concrete: exact
commands, file paths, what to check, and what to do when a step fails.

1. First step.
2. Second step.
3. Finish with a short report of what was done.

Longer material (checklists, API notes) goes in reference/ beside this file —
say here when to read it, e.g. "Read reference/checklist.md before step 2".
