# g1-sit-in-the-chair

Find a chair, walk up and line up in front of it, turn around, back up and sit with the onboard controller's sit. Use when someone asks the robot to sit in a chair it can see (standing only).

Demo 2: a chair 1.5 m straight ahead of the start, facing the robot (its seat's front edge about 1.28 m away). The model is not told where it is: it finds it in the camera, walks about 0.8 m, turns around, looks back to check, backs up 0.3 m and sits. Needs HF_TOKEN. Twin: a g1t bench suite listing it (g1-training; the twin sits; it does not play the stand-up, so the run ends seated with a warning). Robot: put a chair about 1.5 m in front of it, facing it, with clear floor between; --mode standing only, with a spotter and the remote ready; the teardown stands it up with SetFsmId(801). Before the first robot run, try the sit by hand with a chair already behind the heels (g1 start --mode standing: /fsm 3, then /fsm 801).

Converted from `tasks/sit_in_the_chair/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode standing --sim      # then /skill g1-sit-in-the-chair
```
