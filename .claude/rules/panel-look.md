---
description: The panel's look: what each color and shape means
paths:
  - "modules/panel/**"
---

# Panel look

- The look is CSS written once, not set per control
- A widget takes the hue of the group it sits in
- Grey text is a name or a hint
- In the interface white is for values you can change
- Hue marks what is on, chosen or how much, and what you hold while you hold it; nothing else marks it
- A box with a white edge is a button
- Green, amber and red mark a status or an action, nothing else; a dialog's main action is green, one that stops or loses something red, any other white
- Dim is what cannot be changed now
- A small icon is a bare Material icon, no box
- In a row, the eye sits just before the remove, which is last
- Prefer every control as one box of the row height, its name inside at the left and its control at the right
- A control taller than a row is a whole number of rows high; a layer list is as high as its layers, as a group box is
