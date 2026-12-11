# g1-find-the-mug

Search the room for a mug and stop in front of it. Use as the reference search task (standing only: it walks).

The reference task: a mug on the floor of the room, 1.5 m ahead and 1.2 m to the left of the start. The room's own safety notes (walls, the table, the doorway) are added by the scene. Needs HF_TOKEN. Twin: a g1t bench suite listing it (g1-training). Robot: put a mug on the floor and, once it is offered in g1 start ("session": true), g1 start --mode standing, /camera on, /task find_the_mug.

Converted from `tasks/find_the_mug/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode standing --sim      # then /skill g1-find-the-mug
```
