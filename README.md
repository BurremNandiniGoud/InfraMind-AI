# TaskPilot

**A Chrome extension for movie booking assistance and everyday browser tasks.** Type or dictate a request, review the details in the side panel, and follow along as TaskPilot works in your current Chrome window.

![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![Chrome](https://img.shields.io/badge/Chrome-Manifest%20V3-4285F4?logo=googlechrome&logoColor=white)
![Gemini](https://img.shields.io/badge/AI-Google%20Gemini-8E75B2)
![OpenAI](https://img.shields.io/badge/AI-OpenAI-412991)
![Vite](https://img.shields.io/badge/Vite-646CFF?logo=vite&logoColor=white)

> **You control checkout.** TaskPilot asks for approval before opening BookMyShow for a booking. It verifies selected seats and hands control back to you for price review and payment.

[Quick start](#quick-start) · [Example commands](#example-commands) · [How it works](#how-it-works) · [Testing](#testing) · [Privacy and limits](#privacy-and-limits)

## Quick start

Use **Node.js 22.13 or later**, npm and Google Chrome. Run these commands from the repository root.

```bash
npm install
npm run build
```

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select the generated **`dist/`** directory. The files in `browser-extension/` are the uncompiled source.
3. Pin TaskPilot and open the popup. Choose **Movie booking** or **Browser agent**.
4. To use a model, open **Settings**, select **Google Gemini** or **OpenAI**, enter your own API key and save. You can start with local text parsing and browser commands without a key.

After changing the extension code, rebuild it, click **Reload** on the extension card and refresh any affected tabs. Use **Live panel** in the popup to reopen the side panel.

### Which features require a model?

| Feature | Requirement |
| --- | --- |
| Parse a supported booking request locally | No API key |
| Extract booking details with a language model | A configured Gemini or OpenAI key |
| Open sites, search YouTube or use supported Classroom commands in Chrome | No model key. Some actions need site permission |
| Rank individually accessible HTML seat controls | Local TypeScript logic |
| Analyse a visual seat map drawn on a canvas | Gemini key and screenshot consent for the current task |

## Example commands

### Movie booking

> Book two Gold tickets for Idupu Kayitham in Hyderabad tomorrow evening in Telugu 2D with centre seats.

1. TaskPilot extracts the movie, city, language, format, date, time range, ticket count, category and seat preference. It asks for missing details one at a time.
2. Review the summary. **Gold** is the ticket category. **Centre**, **row G** or **G5 and G6** describe where you want to sit.
3. Approve the request. TaskPilot checks the city, movie, date and showtime against the page. It also checks a specified cinema or area when available.
4. TaskPilot verifies the ticket quantity and category, looks for adjacent seats and checks the result after each selection. If the evidence is unclear, it pauses for review.
5. Review the selected seats, final price, fees and taxes on BookMyShow. Complete checkout yourself.

For late shows, use an explicit range such as **9 PM to midnight**. If a place name is missed, try a labelled field such as **City: Mysuru**. Recognising a city does not guarantee that a screening is available.

### Browser agent

| Try saying or typing | Expected behaviour |
| --- | --- |
| “Open Google Classroom” | Open Classroom in your current browser session |
| “Open YouTube and play Python tutorials” | Search for a matching video and check whether playback advances |
| “Search for Python lists” with YouTube active | Reuse the active YouTube tab and show results |

Choose **Run** in the extension. Explicit YouTube commands open a new tab. If playback needs additional access, choose **Allow YouTube and continue** or select a result yourself.

### Voice input

Select **Dictate**, allow microphone access and wait for **Listening**. Speak in English, then pause or select **Stop**. Review the transcript before submitting. Use **Discard** or Escape to cancel. The browser tries English (India) first and can fall back to English (US). You can still request a screening in another language.

## How it works

```mermaid
flowchart TD
    UI[React popup and side panel] --> Worker[Manifest V3 service worker]
    Worker <--> Storage[Chrome storage]
    Worker --> Parser[Local booking parser]
    Worker --> Model[Optional Gemini or OpenAI extraction]
    Parser --> Review[Validate and review details]
    Model --> Review
    Review -->|User approves| Page[BookMyShow content script]
    Page --> DOM[HTML seat controls]
    Page -->|Consent| Vision[Visible canvas image and Gemini]
    DOM --> Rank[Rank adjacent seats]
    Vision --> Rank
    Rank --> Check[Verify selection and return control]
    Worker --> Tabs[Current-window browser commands]
```

The extension uses **React, TypeScript, Vite and Chrome Manifest V3**. The service worker saves task progress in Chrome storage. Content scripts read the live page and perform supported actions. The controller checks the result before continuing.

### Booking instructions

The local parser recognises common wording, dates, ticket quantities and city aliases. When a provider is configured, TaskPilot requests structured fields and validates the response with Zod. Local rules reconcile those fields with explicit preferences. Eligible temporary failures can trigger up to three HTTP attempts, followed by local preparation for recoverable text errors.

### Seat selection

| HTML controls | Canvas maps |
| --- | --- |
| Read labels and availability from individual controls. | Capture the visible seat-map region with consent. |
| Group eligible seats by row and slide a window of the requested size over consecutive seat numbers. | Use iterative depth-first search to find connected green outlines. Gemini helps interpret labels, categories and candidate groups. |
| Rank groups by row and seat position, then apply the requested preference. | Check spacing and availability, then rank eligible groups by weighted horizontal and vertical distance. |
| Recheck selected labels after each click. | Compare images locally where possible. Additional Gemini requests may be needed for verification. |

A visible crop may exclude off-screen rows. If the map is cut off, scroll to another section and request a fresh analysis. Each view is evaluated separately. The extension cannot guarantee the best group across unseen sections.

## Optional local dashboard

The standalone extension runs without a dashboard, local server or separately launched browser. For development, the repository also includes a React dashboard and a Node.js server using Express and Socket.IO.

```bash
npx playwright install chromium
npm run dev
```

Open [the local dashboard](http://127.0.0.1:5173). The server uses port 3001. Use **Open in new tab** for supported extension commands or **Run in separate browser** for managed automation. The latter uses Playwright Chromium with a separate session. The managed agent exposes four MCP browser tools for opening, searching, following results and playing videos.

For local server configuration, consult [`.env.example`](.env.example). Keep credentials in a private `.env` file. Extension keys are configured separately in **Settings**.

## Project structure

| Path | Purpose |
| --- | --- |
| [browser-extension/](browser-extension/) | Extension manifest, React views, service worker, content scripts, parsers and seat analysis |
| [server/](server/) | Local server and managed browser automation |
| [web/](web/) | Optional dashboard |
| [test/](test/) | Unit tests and browser scenarios |
| [demo/](demo/) | Demo resources |
| `dist/` | Generated extension that Chrome loads |

## Testing

```bash
npm run typecheck
npm test
```

The npm test script rebuilds the extension through `pretest`. To preserve an existing `dist/`, set `TASKPILOT_BUILD_OUT_DIR` to a separate output directory before running validation.

For selected browser scenarios, build the extension and install Playwright Chromium first.

```bash
npm run build
npx playwright install chromium
node --test test/browser-panel.test.mjs
node --test test/voice-browser.test.mjs
node --test test/seat-category-browser.test.mjs
node --test test/seat-popup-browser.test.mjs
node --test test/best-seats-browser.test.mjs
node --import tsx --test test/booking-browser.test.mjs
```

The dense seat-map test draws **15 rows × 30 seats** on a synthetic canvas. It uses mocked model responses to test how local checks handle inconsistent labels, sold seats and candidate ranking. This test measures behaviour on a controlled layout. It does not establish live Gemini accuracy or confirm a ticket purchase.

## Privacy and limits

- Review extracted details before approving. Unfamiliar city names and implied quantities such as “my friend and I” may require clarification.
- Model-assisted text extraction sends booking details to the selected provider. Visual analysis sends a cropped image to Gemini with task-specific consent. Check the visible region for personal information before sharing it. Provider charges may apply.
- Keep API keys, local profiles, screenshots and private diagnostic exports out of version control. Never commit `.env`.
- Availability can change between observation and selection. If the site changes layout, requires login or rejects an action, inspect the current tab and take over when prompted.
- The extension checks visible base prices against a supplied budget where possible. Final charges may include additional fees.
- Use automation only where permitted by the site. No payment is submitted by TaskPilot.

### Development diagnostics

For local troubleshooting, run `npm run build:extension:dev` and reload the unpacked extension. Treat page snapshots as sensitive. Inspect and redact them before sharing. Return to the standard build with `npm run build` and reload the extension when finished.
