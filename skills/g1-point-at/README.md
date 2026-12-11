# g1-point-at

Find something by turning the waist, without walking, and keep pointing at it with the right arm until told to stop. Use when someone asks the robot to point at or show them something; fill object with what they named.

No walking or exploring (walks: false). The waist turns (yaw: look, point_to aims by it) but never tilts: tilts_waist false holds its roll and pitch at 0 and the whole waist stiff (waist_lock_kp/kd) in every arm_sdk message; tilting the torso tipped the robot (2026-11-07). Keep pointing until told to stop (said, or typed in g1 start while it runs; Esc stops it at once): the model finds the object again in each new image after a ~3 s listen and re-points when it has moved (the image decides: the measured aim is relative to the last target) or the arm is off it. g1 start fills {object} from the request ("point at the water bottle": the model's run_task object, or /task point_at water bottle). A run without a value (g1t bench) uses the default, the laptop, in point_at_the_laptop's scene (45 degrees to the right: the waist turns), scored by the twin; a voice says stop after 60 s. Budget: 300 decisions or 30 min (a guess).

Converted from `tasks/point_at/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode gantry --sim      # then /skill g1-point-at
```
