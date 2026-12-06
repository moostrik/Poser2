---
description: Panels: the settings follow the code
paths:
  - "apps/*/settings.py"
  - "modules/**/*settings*.py"
---
# Panels

- A panel holds the settings of its classes, a group each, in the order of its pipeline or execution
- Within a group, prefer the fields in the order the code uses them
- A panel that is not one pipeline (an app's root, the render tab) may order its groups by use
- When a panel's groups or their order read wrong, fix the classes they come from, not the panel
