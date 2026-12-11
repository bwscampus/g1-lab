# g1-point-at-what-you-hear

Listen for spoken requests and point at each thing named with the right arm, without walking, until told to stop. Use when people will call out things for the robot to point at.

How it is set up on the twin and the robot, and what the model is not told: `notes` in twin.json (host-only: the runner never lets the model read it).

Converted from `tasks/point_at_what_you_hear/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode gantry --sim      # then /skill g1-point-at-what-you-hear
```
