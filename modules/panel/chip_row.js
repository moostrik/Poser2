// A row of chips dragged into the lists of one SortableJS group as copies. The row takes no drop and keeps its order;
// a chip with `poser-off` does not drag. SortableJS moves the dragged chip into the target list and leaves a copy in
// its place; at the end the chip goes back where its copy stands and the copy goes, so the page's elements stay as
// the server built them, and the row emits "drop" with the chip's kind, the target list's element id and the index.
// The target list builds its rows again from its value. While a chip is held the body has `poser-chip-held`, so a
// list that is one row (the new list) can open its rows to the drop.

export default {
  template: `<div><slot></slot></div>`,
  emits: ["drop"],
  props: {
    group: String,
  },
  async mounted() {
    const { Sortable } = await import("nicegui-sortable");
    this.sortable = Sortable.create(this.$el, {
      group: { name: this.group, pull: "clone", put: false },
      sort: false,
      animation: 0,
      filter: ".poser-off",
      forceFallback: true,
      fallbackClass: "poser-row-held",
      fallbackOnBody: true,
      onStart: () => document.body.classList.add("poser-chip-held"),
      onEnd: (evt) => {
        document.body.classList.remove("poser-chip-held");
        if (evt.to === evt.from) return;
        evt.clone.replaceWith(evt.item);
        const listId = parseInt(evt.to.id.substring(1));
        if (isNaN(listId)) return;
        this.$emit("drop", { kind: evt.item.dataset.kind, list_id: listId, index: evt.newIndex });
      },
    });
  },
  unmounted() {
    this.sortable?.destroy();
  },
};
