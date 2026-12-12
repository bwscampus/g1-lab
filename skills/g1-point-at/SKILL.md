---
name: g1-point-at
description: "Find something by turning the waist, without walking, and keep pointing at it with the right arm until told to stop. Use when someone asks the robot to point at or show them something; fill object with what they named."
---

# Point at something

The goal comes in every observation's instruction (g1.json `objective`, with `{object}` filled in from the request). Work toward it one call at a time with the robot's tools (`g1 tool NAME ...`); this skill has no scripts of its own. Follow the rules in safety.md.
