# g1-find-the-mug

Search the room for a mug and stop in front of it. Use as the reference search task (standing only: it walks).

How it is set up on the twin and the robot, and what the model is not told: `notes` in twin.json (host-only: the runner never lets the model read it).

Converted from `tasks/find_the_mug/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode standing --sim      # then /skill g1-find-the-mug
```
