<note>This doc describes the higher-level product behavior and UI/UX of speech-to-text. Low-level backend implementation is intentionally left to the code; only design-level decisions and contracts are captured here.</note>

# Speech-to-Text (STT)

CARIS' web chat lets a user speak a message instead of typing it. The browser
records audio, uploads it to the backend, and the backend transcribes it with
OpenAI's `gpt-4o-transcribe` model. The transcribed text becomes a normal chat
turn.

The target audience is older adults going through the TJR process, for whom
typing on a phone or tablet can be slow, painful, or error-prone. Voice input
lowers that friction. Because transcription is imperfect, CARIS is also told,
per message, when a turn came from speech so it interprets the text charitably
rather than literally.

---

# Scope

In scope:

- A "Speak instead of typing" entry point in the chat composer.
- A recording modal with explicit record / stop / cancel / send controls.
- Server-side transcription via `gpt-4o-transcribe` and submission of the
  resulting text as a chat turn.
- Prompt changes so CARIS handles likely typos generally, and likely
  transcription errors specifically when STT was used.

Out of scope:

- Text-to-speech / reading responses aloud.
- Live/streaming transcription as the user speaks (see
  [Alternatives considered](#alternatives-considered)).
- Voice input anywhere other than the SimpleChat composer.
- Storing or replaying the raw recorded audio.

---

# User Experience

## Composer entry point

The chat composer (`templates/simple_chat.html`) currently shows a single
right-aligned filled **Send** button. STT adds a second button on the same row,
to the left of Send:

```
[ Mic  Speak instead of typing                         ] [ Send ]
```

- The speak button is an **outlined** (non-filled) button in CARIS blue, matching
  the existing Home / New chat button style, and stretches to fill the width left
  of Send. Send keeps its filled primary style.
- Clicking it opens the recording modal. Typing in the message box and pressing
  Send is completely unchanged.

## Recording modal

Clicking "Speak instead of typing" opens a modal dialog:

- **Clicking outside the modal does nothing.** This deliberately prevents
  misclicks from discarding a recording in progress. Pressing **Escape** behaves
  like Cancel (stops any recording and closes).
- A large circular **microphone button** dominates the modal.
- Below it, two equal-width buttons sit side by side at the bottom:
  - **Cancel** (outlined): closes the modal. If a recording is in progress, it
    is stopped first. Any recording is discarded.
  - **Send** (filled, primary): disabled until a recording exists. When enabled
    and clicked, the recording is transcribed and submitted as a chat turn.

The dialog should follow the existing native `<dialog>` precedent used by the
reference-document viewer in `simple_chat.html`, which does not dismiss on
backdrop click by default, rather than fighting a Material `md-dialog` scrim.
Material Web components are still used for the buttons and icons for visual
consistency (`design_docs/system.md`).

## Microphone button states

The microphone button is a two-state toggle. It follows the conventional
recording semantics (red means "recording / live"):

- **Idle (not recording):** a solid circular button in CARIS blue with a
  microphone icon. Label/`aria-label`: "Start recording". Tapping it requests
  microphone access (if not already granted) and begins recording.
- **Recording:** the button turns **red** and gently pulses, the icon becomes a
  **square stop** glyph, and a live elapsed-time readout appears. Label: "Stop
  recording". Tapping it stops recording.

The circle-to-square shape change reinforces the start-to-stop affordance.

Recording lifecycle:

- Tapping the mic while idle starts a recording.
- Tapping it while recording stops the recording; Send becomes enabled.
- Tapping the mic again after a recording exists starts a **fresh** recording,
  discarding the previous take, and disables Send until the new recording stops.
- The elapsed-time readout doubles as a countdown toward the client-side
  recording cap (see [Limits](#request-size-limits-and-performance)).

## Send flow (transcribe, then send directly)

Send in the modal submits the message directly; there is no separate
review/edit step. On Send:

1. The modal enters a transcribing state (mic and buttons disabled, a
   "Transcribing..." indicator shown).
2. The recorded audio is uploaded to the backend, transcribed, and submitted as
   a chat turn in a single request (the transcript is never round-tripped back
   to the browser to be re-trusted; it goes straight into the conversation).
3. On success, the modal closes and the user's message appears in the transcript
   through the existing job-polling render path. Because the browser does not
   hold the transcript at submit time, the optimistic local echo used for typed
   messages is skipped for STT; the message appears once the turn is created.
4. On failure or an empty transcription, the modal stays open and shows an
   error so the user can re-record rather than posting a blank or garbled turn.

Submitting directly (rather than dropping the text into the box for review)
makes the "this was spoken" signal unambiguous: every modal-sent message is an
STT message, so the per-message caveat to CARIS always applies. It also raises
the importance of the prompt notes below, since the user does not proofread the
transcript before it reaches CARIS.

## Permissions, errors, and unsupported environments

The UI must handle, with clear non-technical messaging:

- Microphone permission denied or dismissed.
- No microphone / capture device available.
- Browser without `MediaRecorder` / `getUserMedia` support.
- Insecure context: microphone capture requires a secure context. This is fine
  in production (HTTPS) and on `http://localhost`, but not over a plain
  `http://<LAN-IP>` dev address.
- Transcription request failure, timeout, oversize audio, or empty transcript.

When STT is unavailable for any reason, typing remains fully functional, so the
feature degrades gracefully.

## Accessibility

Because the audience skews older:

- Large tap targets and generous spacing.
- An `aria-live` status region announcing recording start/stop, elapsed time,
  transcribing, and errors.
- Clear focus management when the modal opens and closes.
- Text labels alongside icons, not icon-only controls.

---

# Transcription Model and Contract

- Model: `gpt-4o-transcribe` via OpenAI's `/v1/audio/transcriptions` endpoint.
- The audio is captured with the browser `MediaRecorder` API, producing a
  `Blob` whose type depends on the browser: typically `audio/webm` (Opus) on
  Chromium/Firefox and `audio/mp4` (AAC) on Safari. Both are in the endpoint's
  supported set (`mp3, mp4, mpeg, mpga, m4a, wav, webm`), so no client-side
  transcoding is needed. The blob is uploaded as a multipart file with a
  matching extension.
- **Non-streaming.** The endpoint supports `stream=true`, but
  `policies/concurrency.md` (Rule 5) forbids keep-alive transports for core
  product flows. CARIS uses a single request that returns the full transcript.
- Transcription is **not** a generative completion call, so it does not belong
  in `backend.llm.generate_structured_llm_response`. Like embeddings
  (`backend.rag.embeddings.embed_texts`), it gets its own canonical entry point,
  and `policies/llm.md` is updated to carve transcription out explicitly so the
  "all generative calls go through one helper" rule is not misread as covering
  audio transcription.

---

# Prompt Changes

Two distinct, complementary prompt updates. Both live in
`backend/simple_chat.py`'s `SYSTEM_PROMPT` and must stay synced with the
mirrored "System Prompt" section of `design_docs/chat.md` (per the in-file
"Keep this prompt synced" requirement).

## 1. General typo note (always on)

A standing line in the user-facing style guide telling CARIS that users may make
typos or small input mistakes, and that it should interpret messages reasonably
in context rather than fixating on a literal reading. This applies to every turn
and is independent of STT.

## 2. Per-message STT caveat (only when STT was used)

When, and only when, a turn originated from speech-to-text, CARIS is told that
this particular message was dictated and may contain transcription errors, so it
should not take the wording overly literally or stubbornly, and should ask for
clarification if a key detail seems garbled or implausible.

This is realized through the existing split between the two message histories
(`backend/simple_chat.py`):

- `chat.messages` (the model-replay history) carries the STT caveat alongside
  the transcribed text, so CARIS sees that the message was spoken.
- `chat.visible_messages` (the user-visible transcript) shows only the clean
  transcribed text. A small "spoken" indicator may be attached via the existing
  visible-message `metadata` field, but the caveat itself is not shown to the
  user.

The caveat is attached per message, so a later typed message in the same chat is
not marked as STT.

---

# Privacy and Consent

Decision: **transcript only, reuse existing consent.**

- The transcribed text is treated exactly like typed user input: stored under
  the same rules, hashed with `sha3_256`, and stored in plaintext only behind the
  existing `CARIS_RAG_LOG_USER_INPUTS_PLAINTEXT` toggle, which is currently
  enabled together with the `/agree` data-use agreement gate.
- The raw recorded audio is **not persisted.** It exists transiently for the
  duration of the transcription request and is then discarded. CARIS does not
  store, log, or replay voice recordings.
- No change to `USER_DATA_CONSENT_TEXT` / `USER_DATA_CONSENT_VERSION` is made.
  The agreement already covers stored typed inputs, and the transcript is the
  stored artifact.
- Documented acceptance: the audio does transit OpenAI's transcription endpoint
  to be turned into text, the same external-processing posture CARIS already has
  for chat text and embeddings. This is an accepted, documented choice, not an
  oversight. If voice is later treated as materially more sensitive, updating the
  consent text and bumping its version is the clean follow-up.

---

# Request Size Limits and Performance

- `config.py`'s `MAX_REQUEST_BODY_BYTES` is raised from `1_000_000` (1 MB) to
  **30 MiB** (`31_457_280`). It is applied both as Flask's `MAX_CONTENT_LENGTH`
  (`backend/entrypoint.py`) and as Waitress' `max_request_body_size`
  (`backend/entrypoint.py`), so both must reflect the new value. This sits just
  above OpenAI's own 25 MB audio cap, leaving headroom for multipart overhead.
  This bump lands with the transcription endpoint, not as a standalone change,
  so the larger accepted body size always has a real consumer.
- A **client-side recording cap of about 3 minutes** is enforced, with the
  elapsed-time readout doubling as the countdown. At typical Opus bitrates a
  3-minute clip is only a few MB, comfortably under both the 30 MiB body budget
  and OpenAI's 25 MB cap, while keeping a single chat turn to a sensible length.
- Oversize uploads must fail with a clear, non-technical error in the modal
  (Flask returns HTTP 413 when the body exceeds `MAX_CONTENT_LENGTH`), letting
  the user re-record a shorter message.
- Note: the body limit is process-global, so raising it widens the accepted
  payload size for all routes. This is acceptable for the current application;
  per `policies/network_identity.md`, request rate limiting / abuse controls are
  deferred and must not key on IP address when introduced.

---

# Observability

Consistent with `policies` and `design_docs/observability.md`:

- STT usage is recorded as an operational event (e.g. in `rag_logs` and/or the
  turn's observability details): whether the turn used STT, the transcription
  model, audio byte size and duration, transcription latency, and
  success/failure.
- The transcript, being user-specific input, is hashed with `sha3_256`;
  plaintext is stored only under the existing plaintext toggle / consent gate.
- Every persistent record stores `caris_version` from `version.py`. Structured
  `jsonb` details are preferred over free text.

---

# Security

- The audio upload is an unsafe (POST) authenticated request, so it requires the
  session CSRF token via the `X-CSRF-Token` header (enforced by the
  `before_request` hook in `backend/auth.py`).
- The endpoint is `login_required` and behind the `/agree` consent gate, like
  the rest of the patient-facing product surface.
- Client IP is never used for identity or throttling
  (`policies/network_identity.md`).

---

# Alternatives Considered

- **Browser Web Speech API (client-side STT).** Free and zero-upload, but
  accuracy and availability vary widely across browsers and devices, and it
  bypasses the chosen `gpt-4o-transcribe` quality. Rejected in favor of
  server-side transcription.
- **Streaming transcription (`stream=true`).** Would show text as the user
  speaks, but requires a held-open transport, which `policies/concurrency.md`
  forbids for product flows. Rejected; a single non-streaming request is used.
- **Transcribe into the message box for review before sending.** Safer against
  transcription errors, but adds a step and complicates the "was this STT"
  signal across edits. Rejected in favor of sending directly, with the
  per-message STT caveat compensating for the missing proofread.
- **Persisting the raw audio** for debugging/research. Rejected for privacy and
  storage simplicity; only the transcript is kept.

---

# Future Work

- Optional in-modal playback of the recording before sending, if user feedback
  asks for it.
- Per-language hinting or a `prompt` priming string to improve transcription of
  TJR-specific terminology. See `design_docs/multilingual.md` for the
  per-language accuracy evidence that motivates this.
- Revisiting the consent text if voice is later deemed materially more sensitive
  than typed input.

---

# Sources

- **gpt-4o-transcribe model reference:**
  <https://developers.openai.com/api/docs/models/gpt-4o-transcribe>
- **OpenAI Speech-to-Text guide** (endpoint, supported formats, 25 MB cap,
  streaming, parameters):
  <https://developers.openai.com/api/docs/guides/speech-to-text>
- **MDN - `MediaRecorder` API:**
  <https://developer.mozilla.org/en-US/docs/Web/API/MediaRecorder>
- **MDN - `MediaDevices.getUserMedia()` and secure-context requirement:**
  <https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia>
- **Material Web:** <https://material-web.dev/>
