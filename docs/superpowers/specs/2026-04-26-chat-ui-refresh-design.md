# Chat UI Refresh Design

**Goal:** Make the chat interface feel more like ChatGPT by removing the composer overlay from the reading area, keeping one-click send on Enter, and updating the color theme to a softer dark palette.

**Architecture:** Keep the current document/chat structure intact and only adjust the presentation layer in `app/static/index.html`, `app/static/styles.css`, and, if needed, a tiny interaction tweak in `app/static/app.js`. The main change is to let the message area and the composer participate in normal vertical layout so the input does not sit on top of rendered answers. The color system should move from the current blue-green enterprise glow to a restrained charcoal/slate surface with a green accent, while preserving the existing document sidebar and inspector structure.

**Tech Stack:** Vanilla HTML, CSS, and JavaScript.

---

### Layout

The main chat column should be split into two stacked regions:
- a scrollable message area that owns the available height
- a bottom composer that sits below the content instead of overlaying it

The current absolute-positioned composer should be replaced with a flow-based footer so long answers are always readable without being hidden behind the input bar.

### Interaction

Enter should send the current message. Shift+Enter should continue to create a newline. Clicking the send button should still behave the same way. The composer should remain usable with the current auto-selection and auto-scroll behavior already in place.

### Visual Theme

The palette should move toward:
- near-black page background
- charcoal panels
- softer slate borders
- muted text grays
- a single green accent for active states and primary controls

The goal is not to copy ChatGPT exactly, but to match the feel: calm, low-contrast surfaces with a clear active input and a cleaner reading flow.

### Testing

Verify by loading `/ui` in a browser and confirming:
- the chat input no longer obscures the bottom of long answers
- Enter sends a message
- Shift+Enter inserts a newline
- the theme reads as a ChatGPT-like dark interface rather than the current blue-forward treatment

Potential visual regressions to watch:
- the right inspector panel still needs its own scroll
- the document list and summary strip should remain readable after the palette shift
- the composer should stay usable on smaller window sizes
