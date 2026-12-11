# g1-find-and-point-at-the-laptop

Explore the room on foot, walk close enough to see the laptop clearly, then point at it with the right arm. Use when the laptop is across the room (standing only: it walks).

How it is set up on the twin and the robot, and what the model is not told: `notes` in twin.json (host-only: the runner never lets the model read it).

Converted from `tasks/find_and_point_at_the_laptop/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode standing --sim      # then /skill g1-find-and-point-at-the-laptop
```
