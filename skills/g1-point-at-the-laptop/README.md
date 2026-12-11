# g1-point-at-the-laptop

Find the laptop by turning the waist, without walking, and point at it with the right arm. Use as the first pointing demo: the robot beside a table with an open laptop on it.

Demo 1: the twin starts beside the table, 0.8 m from an open laptop on it about 45 degrees to the right, so the laptop is only at the edge of the first view (the model is told none of this) and the model has to turn the waist (look) to centre it, then point (about 15 degrees down: it is raised, not on the floor). Needs HF_TOKEN. Twin: a g1t bench suite listing it (g1-training; gantry too: nothing walks). Robot: stand it about 0.8 m from a table with an open laptop on it, 45 degrees to its right, and, once it is offered in g1 start ("session": true), g1 start --mode gantry (or standing), /camera on, /task point_at_the_laptop.

Converted from `tasks/point_at_the_laptop/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode gantry --sim      # then /skill g1-point-at-the-laptop
```
