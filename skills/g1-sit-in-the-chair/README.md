# g1-sit-in-the-chair

Find a chair, walk up and line up in front of it, turn around, back up and sit with the onboard controller's sit. Use when someone asks the robot to sit in a chair it can see (standing only).

How it is set up on the twin and the robot, and what the model is not told: `notes` in twin.json (host-only: the runner never lets the model read it).

Converted from `tasks/sit_in_the_chair/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode standing --sim      # then /skill g1-sit-in-the-chair
```
