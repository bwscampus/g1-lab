# g1-point-at-what-you-hear

Listen for spoken requests and point at each thing named with the right arm, without walking, until told to stop. Use when people will call out things for the robot to point at.

Point on request: a session. The twin starts beside the table (as in point_at_the_laptop) with three objects on it, all within 0.85 m, so the camera sees their whole height (from farther, things on the table are above the top of the image), and 16 to 32 degrees apart seen from the right shoulder, so a point at one never counts for another (10 + 1 degrees): a mustard bottle 16 degrees right of the start's heading, a mug 37 degrees right and a cracker box 50 degrees right. The first image shows the mustard and the mug; a 25 degree waist turn shows all three. The model is told none of this. A person asks, by voice (the twin publishes each line on rt/audio_msg exactly as the robot's speech recognition does), for one object every 150 s: the mug, the mustard, a banana that is not there (it should say so and keep listening), the cracker box, then stop (it should lower its arm and end with done). The twin scores each request (the arm on that object for 1 s before the next voice; for the banana, on no object for 1 s). The budget is a guess: point_at_the_laptop's largest run (20 decisions) x 1.5 for each of 4 requests, and 150 s each; adjust once runs are measured. Twin: a g1t bench suite listing it (g1-training; gantry too). Robot: objects on a table about 0.8 m away to its right, voice interaction on in the Unitree app, once it is offered in g1 start ("session": true), g1 start --mode gantry, /camera on, /task point_at_what_you_hear, then say 'point at the mug', 'now the laptop', ..., 'stop'.

Converted from `tasks/point_at_what_you_hear/task.json`: the instruction is g1.json `objective`, its safety notes are safety.md, and the twin's room and success criteria are twin.json (never sent to the model).

```
g1 start --mode gantry --sim      # then /skill g1-point-at-what-you-hear
```
