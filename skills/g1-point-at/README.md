# g1-point-at

Find something by turning the waist, without walking, and keep pointing at it with the right arm until told to stop. Use when someone asks the robot to point at or show them something; fill object with what they named.

How it is set up on the twin and the robot, and what the model is not told: `notes` in twin.json (host-only: the runner never lets the model read it).

Converted from `tasks/point_at/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode gantry --sim      # then /skill g1-point-at
```
