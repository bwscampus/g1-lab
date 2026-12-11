# g1-find-and-point-at-the-laptop

Explore the room on foot, walk close enough to see the laptop clearly, then point at it with the right arm. Use when the laptop is across the room (standing only: it walks).

Demo 2: the twin starts at the room's origin and the laptop is on the table 2.3 m away, too high to see from there (the model is told none of this), so it has to explore, walk around the table's chairs to its near corner, turn to the laptop and point. --mode standing only (it walks). Needs HF_TOKEN. Twin: a g1t bench suite listing it (g1-training). Robot: an open laptop on a table across the room, once it is offered in g1 start ("session": true), g1 start --mode standing, /camera on, /task find_and_point_at_the_laptop.

Converted from `tasks/find_and_point_at_the_laptop/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode standing --sim      # then /skill g1-find-and-point-at-the-laptop
```
