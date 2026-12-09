---
description: App composition, startup/shutdown flow, and app-level callback wiring
paths:
  - "apps/**/*.py"
---
# App Lifecycle Guidelines

- `main.py` composes the app from reusable modules
- Start workers/services only after wiring is complete
- Wire producers to board setters via callbacks
- `Render` owns the per-frame tick
- Prefer the concrete `RenderBoard` over a protocol as the board's type hint in app code
