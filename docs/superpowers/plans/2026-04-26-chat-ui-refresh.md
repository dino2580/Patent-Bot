# Chat UI Refresh Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the composer overlay from the reading area, keep Enter-to-send behavior, and restyle the UI toward a ChatGPT-like dark theme.

**Architecture:** Keep the existing single-page layout and update only the static presentation layer. Rework the chat column so the message list scrolls independently and the composer sits in normal layout flow beneath it. Shift the palette to a calm charcoal/slate system with a restrained green accent, while preserving the document sidebar and evidence inspector structure.

**Tech Stack:** Vanilla HTML, CSS, and JavaScript.

---

### Task 1: Reflow the chat column and composer

**Files:**
- Modify: `app/static/styles.css`

- [ ] **Step 1: Write the layout change**

```css
.chat-main {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-height: 0;
}

.messages-container {
    flex: 1;
    min-height: 0;
    overflow-y: auto;
    padding: 32px 14% 24px;
}

.chat-controls {
    position: relative;
    padding: 16px 14% 20px;
}
```

- [ ] **Step 2: Verify the layout with the browser**

Open `/ui` and confirm the answer text is no longer hidden behind the composer.

- [ ] **Step 3: Commit**

```bash
git add app/static/styles.css
git commit -m "feat: reflow chat composer layout"
```

### Task 2: Refresh the dark theme colors

**Files:**
- Modify: `app/static/styles.css`

- [ ] **Step 1: Update the design tokens**

```css
:root {
    --bg-main: #0f1115;
    --bg-sidebar: #111318;
    --bg-panel: #161a21;
    --bg-panel-strong: #1b2028;
    --bg-surface: rgba(255, 255, 255, 0.03);
    --bg-input: rgba(22, 26, 33, 0.96);
    --accent-primary: #10a37f;
    --accent-secondary: #34d399;
    --accent-gradient: linear-gradient(135deg, #10a37f 0%, #2dd4bf 100%);
    --text-main: #eceff4;
    --text-muted: #a7b0bc;
    --text-dim: #7d8694;
    --border-color: rgba(255, 255, 255, 0.08);
}
```

- [ ] **Step 2: Update the page surfaces and composer styling**

```css
body {
    color-scheme: dark;
    background:
        radial-gradient(circle at top, rgba(16, 163, 127, 0.08), transparent 24%),
        var(--bg-main);
}

.chat-header,
.inspector-header {
    background: rgba(15, 17, 21, 0.9);
}

.input-glass,
.welcome-card,
.evidence-row,
.summary-strip {
    background: var(--bg-panel);
}
```

- [ ] **Step 3: Verify the palette in the browser**

Open `/ui` and confirm the interface reads as a softer dark theme with a green accent rather than the current blue-forward palette.

- [ ] **Step 4: Commit**

```bash
git add app/static/styles.css
git commit -m "feat: refresh ui theme colors"
```

### Task 3: Confirm Enter-to-send still works

**Files:**
- Modify: `app/static/app.js` if a small interaction tweak is needed

- [ ] **Step 1: Verify the current keyboard behavior**

```javascript
this.els.chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        this.handleSendMessage();
    }
});
```

- [ ] **Step 2: Make only the minimum change if needed**

If the send button or composer focus behavior needs adjustment after the layout change, update only the small interaction edge.

- [ ] **Step 3: Verify in the browser**

Press Enter to send and Shift+Enter to insert a newline.

- [ ] **Step 4: Commit**

```bash
git add app/static/app.js
git commit -m "feat: preserve enter to send chat behavior"
```
