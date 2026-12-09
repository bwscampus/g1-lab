# Tasks

A task is a folder with what to do and its context, no code: `task.json` holds an `instruction`
(the vision model decides, one tool at a time). A fixed motion with no model is a routine
(`routines/`, `docs/writing-a-routine.md`), which `g1 run` plays; a task runs from `g1 start`.

```
g1 start --mode standing --sim        # then /task point_at laptop (or say "point at the laptop"); in the MuJoCo window
g1 start --mode gantry                # on the robot, then /camera on, /task point_at laptop
```

The rest are not offered in g1 start yet (`"session": false`, not tried on the robot); a g1t bench suite
(bwscampus/rl-training, `g1-training/`) runs them on the twin:

```
find_the_mug                          # the model searches the room
point_at_the_laptop                   # demo: start beside the table, turn the waist to the laptop, point at it (gantry too)
find_and_point_at_the_laptop          # demo: explore the room, walk to the table, point at the laptop (standing only)
point_at_what_you_hear                # spoken requests: "point at the mug", then the next, until "stop" (hears; gantry too)
sit_in_the_chair                      # demo: find the chair, line up, turn around, back up and sit (standing mode only on the robot)
```

Runs land under `tasks/NAME/runs/` (git-ignored), each with its `trace.npz`, and one line per run
in `tasks/NAME/results.jsonl`. A successful run a person promotes becomes a demo in
`tasks/NAME/demos/` (committed), shown to the model on the task's next runs. See `docs/writing-a-task.md`.
Each `task.json` lists the `modes` it runs in: the ones that walk or sit are standing only.
