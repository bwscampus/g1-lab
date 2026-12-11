# g1-point-at-the-laptop

Find the laptop by turning the waist, without walking, and point at it with the right arm. Use as the first pointing demo: the robot beside a table with an open laptop on it.

How it is set up on the twin and the robot, and what the model is not told: `notes` in twin.json (host-only: the runner never lets the model read it).

Converted from `tasks/point_at_the_laptop/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode gantry --sim      # then /skill g1-point-at-the-laptop
```
