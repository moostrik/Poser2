// Settings-panel number: its digits are dragged. A vertical drag on a digit steps that digit's place (the ones, the
// tenths, …) once every PIXELS, up raising it, clamped to the min and the max; the pointer leaves the digits' line at
// once, so it never covers them; the held digit is drawn in the
// group's hue. A click without a drag types the value. It works by pointer events, a mouse and a touch alike; the
// digits take no touch gesture of the page's (`touch-action: none` in panel.css).
//
// It emits "change" on every new value while the user changes it; the server throttles these. It shows its own
// value while the user is busy with it; the server answers every change, and every external change, with a new
// "revision", after which it shows the server's value again. With `bar` and a min and a max, a small upright bar
// beside the value is filled from the bottom to where the value sits in its range. The digits and the editor are both
// `width` characters wide, right-aligned, so neither a new value nor an edit changes the number's width.

const PIXELS = 8;           // pointer travel per step of the held place
const SLOP = 3;             // pointer travel under which a press is a click

export default {
  template: `
    <div class="poser-number" :class="{ 'poser-number-readonly': readonly, 'poser-number-dragging': held !== null }">
      <span v-if="!editing" class="poser-digits" :style="{ width: width + 'ch' }"
            @pointerdown="onPointerDown" @pointermove="onPointerMove"
            @pointerup="onPointerUp" @pointercancel="onPointerUp">
        <span v-for="(c, i) in chars" :key="i" :data-index="i"
              :class="{ 'poser-digit-held': i === heldIndex }">{{ c }}</span>
      </span>
      <input v-else ref="editor" class="poser-number-editor" :style="{ width: width + 'ch' }"
             @keydown.enter.prevent="finishEdit(true)" @keydown.esc.prevent="finishEdit(false)"
             @blur="finishEdit(true)" />
      <span v-if="bar" class="poser-range"><span class="poser-range-fill" :style="{ height: fill + '%' }"></span></span>
    </div>`,
  // Declared, so the "change" listener is not also bound to the root as a native DOM listener, where the editor's
  // own change event would bubble into it.
  emits: ["change"],
  props: {
    value: Number,
    min: Number,
    max: Number,
    step: Number,
    decimals: Number,
    readonly: Boolean,
    bar: Boolean,
    revision: Number,
    width: Number,          // the characters of its widest text, which the digits and the editor both take
  },
  data() {
    return {
      local: null,          // value while the user is changing it; null shows the server's value
      held: null,           // the place of the held digit (1, 0.1, …) while it is dragged
      startY: 0,
      startValue: 0,
      moved: false,
      pressed: false,
      editing: false,
    };
  },
  computed: {
    shown() {
      return this.local !== null ? this.local : this.value;
    },
    text() {
      return this.shown === null || this.shown === undefined ? "" : Number(this.shown).toFixed(this.decimals);
    },
    chars() {
      return this.text.split("");
    },
    point() {
      const at = this.text.indexOf(".");
      return at < 0 ? this.text.length : at;
    },
    heldIndex() {
      if (this.held === null) return -1;
      const power = Math.round(Math.log10(this.held));
      return power >= 0 ? this.point - 1 - power : this.point - power;
    },
    fill() {
      if (!(this.max > this.min) || this.shown === null || this.shown === undefined) return 0;
      return 100 * Math.min(1, Math.max(0, (this.shown - this.min) / (this.max - this.min)));
    },
  },
  watch: {
    revision() {
      // The server has answered; show its value unless the user is still changing this number.
      if (!this.pressed && !this.editing) this.local = null;
    },
  },
  methods: {
    clamp(v) {
      if (this.min !== null && this.min !== undefined) v = Math.max(this.min, v);
      if (this.max !== null && this.max !== undefined) v = Math.min(this.max, v);
      return Number(v.toFixed(this.decimals));
    },
    change(v) {
      if (v === this.shown) return;
      this.local = v;
      this.$emit("change", v);
    },
    // The place of the digit at *index*; a sign or the point gives the ones.
    place(index) {
      if (!/[0-9]/.test(this.chars[index] || "")) return 1;
      return index < this.point ? 10 ** (this.point - 1 - index) : 10 ** (this.point - index);
    },
    onPointerDown(e) {
      if (this.readonly || e.button !== 0) return;
      const digit = e.target.closest("[data-index]");
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      this.pressed = true;
      this.moved = false;
      this.startY = e.clientY;
      this.startValue = this.shown;
      this.held = this.place(digit ? Number(digit.dataset.index) : this.point - 1);
    },
    onPointerMove(e) {
      if (!this.pressed) return;
      e.preventDefault();
      const dy = this.startY - e.clientY;       // up is positive
      if (!this.moved && Math.abs(dy) < SLOP) return;
      this.moved = true;
      this.change(this.clamp(this.startValue + Math.trunc(dy / PIXELS) * this.held));
    },
    onPointerUp(e) {
      if (!this.pressed) return;
      this.pressed = false;
      this.held = null;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
      if (!this.moved) {
        this.startEdit();
        return;
      }
      // The server's answer to the last change may have come in during the drag.
      if (this.local === this.value) this.local = null;
    },
    startEdit() {
      if (this.readonly) return;
      this.editing = true;
      // The editor's text is set once here, not bound: a bound value is written back into the input on every
      // re-render (a server update), wiping what is being typed.
      this.$nextTick(() => {
        this.$refs.editor.value = this.text;
        this.$refs.editor.focus();
        this.$refs.editor.select();
      });
    },
    finishEdit(accept) {
      if (!this.editing) return;
      const typed = parseFloat(this.$refs.editor.value);
      this.editing = false;
      if (accept && Number.isFinite(typed)) this.change(this.clamp(typed));
    },
  },
};
