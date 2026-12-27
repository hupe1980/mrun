// Sheets are native modal dialogs: the browser traps focus in them, makes the page behind inert
// and shows them above everything else. This opens one with its component, closes it with Esc or a
// click beside it, and gives the focus back where it was.

export function modal(node: HTMLDialogElement, onclose: () => void) {
  const before = document.activeElement;
  let close = onclose;
  const listeners = {
    keydown: (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      // Esc closes this sheet only, not the one below, and does not stop a reply.
      e.stopPropagation();
      close();
    },
    // Esc while nothing in the dialog has the focus.
    cancel: (e: Event) => (e.preventDefault(), close()),
    click: (e: MouseEvent) => {
      const box = node.getBoundingClientRect();
      const inside = e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom;
      if (e.target === node && !inside) close();
    },
  };
  for (const [type, listener] of Object.entries(listeners)) node.addEventListener(type, listener as EventListener);
  node.showModal();
  // Svelte's `autofocus` only acts when nothing has the focus.
  [...node.querySelectorAll<HTMLButtonElement | HTMLInputElement>("button, input")].find((e) => e.autofocus)?.focus();
  return {
    update: (next: () => void) => void (close = next),
    destroy: () => {
      node.close();
      if (before instanceof HTMLElement) before.focus();
    },
  };
}
