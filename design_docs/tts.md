<note>This doc describes the higher-level product behavior and UI/UX of text-to-speech. Low-level backend implementation is intentionally left to the code; only design-level decisions and contracts are captured here.</note>

# Text-to-Speech (TTS)

CARIS' web chat can read an assistant response aloud. Each CARIS message has a
speaker button; on click, the backend synthesizes speech for that message with
OpenAI's `gpt-4o-mini-tts` model and the browser plays the returned audio.

The target audience is older adults going through the TJR process, some of whom
find reading on a phone or tablet tiring, have low vision, or simply absorb
spoken guidance more easily. Listening complements the written answer; it does
not replace it.

This is the counterpart to speech-to-text (`design_docs/stt.md`): STT turns the
user's voice into a chat message; TTS turns CARIS' written reply into speech.

---

# Scope

In scope:

- A speaker button on every completed assistant (CARIS) message.
- On-demand, server-side synthesis via `gpt-4o-mini-tts` and in-browser playback.
- Reading the clean spoken prose of a response (not its markup, citations, or
  reference list).

Out of scope:

- Auto-playing responses (see [Alternatives considered](#alternatives-considered)).
- Reading user messages aloud.
- Live/streaming synthesis as the model writes.
- Persisting or caching synthesized audio server-side (see
  [Privacy](#privacy-and-consent) and [Alternatives considered](#alternatives-considered)).
- Per-user voice/speed preferences.

---

# User Experience

## Speaker button

Every completed assistant message carries a speaker control at the bottom of its
message card (next to where references appear). It is shown only on assistant
("CARIS") messages, never on user messages, and only once the message is final
(not on the optimistic/partial streamed response).

The button is a two-state toggle that moves through:

- **Idle:** a speaker icon. Label/`aria-label`: "Read aloud". Tapping it requests
  synthesis.
- **Synthesizing:** a small progress indicator while the background job runs;
  the button is disabled so a double-tap cannot start a second job.
- **Playing:** a stop/pause icon. Tapping it stops playback. Label: "Stop".
- After playback finishes (or is stopped), it returns to idle and can replay.

Only one message plays at a time: starting playback on one message stops any
other message that is currently playing.

Replays within the same page session do not re-synthesize: the browser keeps the
audio it already fetched and replays it directly (see
[Request flow](#request-flow)).

## Errors and accessibility

The UI must handle, with clear non-technical messaging:

- Synthesis failure or timeout (show a brief error on the message; the button
  returns to idle so the user can retry).
- Audio playback being blocked by the browser (surface a clear "tap to play"
  affordance rather than failing silently).

Because the audience skews older:

- Large, clearly labelled controls with text or `aria-label`, not icon-only
  ambiguity.
- An `aria-live` status region announcing synthesizing / playing / errors.
- Playback is always user-initiated; nothing speaks unprompted.

---

# What Gets Voiced

The stored assistant content is Markdown that may include `$cite{...}` and
`$image{...}` markers, links, a trailing References section, and other markup.
Reading that verbatim would speak things like "dollar cite c one".

CARIS therefore synthesizes the **clean spoken prose** of the response, derived
server-side from the stored message:

- Remove `$cite{...}` and `$image{...}` markers entirely.
- Strip Markdown formatting (headings, emphasis, list bullets, code) to plain
  text; for links, keep the link text and drop the URL.
- Drop the References list and any non-prose UI scaffolding.
- Collapse whitespace into natural sentence flow.

This extraction is done on the server from the persisted message, so the spoken
text is consistent, is never supplied by the client, and matches what the user
sees written.

---

# Synthesis Model and Contract

- Model: `gpt-4o-mini-tts` via OpenAI's `/v1/audio/speech` endpoint. The
  configured model name lives in `config.py`, consistent with the other audio
  model constants.
- Browser output format: `mp3` (`audio/mpeg`), for broad `<audio>` playback
  support.
- Voice: configured `TTS_VOICE = "marin"` for clear browser and phone playback.
- Speed: configured `TTS_SPEED = 1.1`. This is modestly faster than default while
  staying within OpenAI's supported speech speed range and preserving clarity
  with the selected voice.
- Delivery steering: configured `TTS_INSTRUCTIONS` sends the model's free-text
  `instructions` field. It makes the supplied text authoritative—no added,
  omitted, or paraphrased words—while steering tone toward a warm, kind,
  clearly enunciated delivery suited to older adults. The text deliberately
  contains no pacing directives (the model can also steer speaking speed from
  instructions), so `TTS_SPEED` remains the single source of pace. The same
  instructions apply to browser read-aloud and phone-call playback; an empty
  value omits the field.
- **Browser non-streaming.** `/v1/audio/speech` supports HTTP chunked streaming,
  but the browser read-aloud feature requests the complete MP3 file. Held-open
  browser streaming responses are discouraged by `policies/concurrency.md` (Rule
  5); the background-job + polling pattern below means the client fetches the
  finished bytes, not a streamed body.
- Synthesis is **not** a generative completion call. Like embeddings
  (`backend.rag.embeddings.embed_texts`) and transcription
  (`backend.transcription.transcribe_audio`), it has its own canonical entry
  point (`backend.tts.synthesize_speech`) for browser MP3 audio. Phone-call
  playback uses the same OpenAI speech endpoint through
  `backend.tts.stream_speech_pcm_chunks`, which streams PCM chunks to the ACS
  media gateway as the approved WebSocket exception described in
  `design_docs/phone_calls.md` and `policies/llm.md`.

---

# Request Flow

Synthesis is on-demand and runs off the request thread, per
`policies/concurrency.md` (Rule 4: no blocking API calls in request threads;
Rule 5: short HTTP requests and polling, no held-open transports).

1. The speaker button posts a request that **addresses the message**, not its
   text: the chat ID plus the message's index. The backend looks up the
   persisted assistant message for that chat and user, confirms it is an
   assistant message, and extracts the clean spoken text. The client never sends
   the text to be spoken, so the endpoint cannot be used as an open TTS service.
2. The backend enqueues a TTS synthesis job and returns a job handle and poll
   URL immediately.
3. The browser polls the job status until it is finished or failed.
4. When finished, the client fetches the audio **as binary** from a dedicated
   audio endpoint (`audio/mpeg`); audio bytes are never base64-encoded into JSON
   status payloads. The browser plays the fetched audio and keeps it for the
   session so replays do not re-synthesize.

The TTS background work is **independent of the per-chat turn queue**. Chat turns
are serialized per chat to keep transcript order linear; TTS changes no chat
state and needs no per-chat ordering, so reading an earlier message must not
queue behind an in-progress turn. TTS jobs therefore run on their own parallel
background runner (still threads + polling, coordinated with locks per
`policies/concurrency.md`).

Synthesized audio is **transient**: a finished job and its audio are retained
briefly and then evicted by an active retention sweeper even if no later request
arrives; nothing is written to a database. There is no
server-side audio store (see [Privacy](#privacy-and-consent) and
[Alternatives considered](#alternatives-considered)).

---

# Privacy and Consent

Decision: **on-demand synthesis, no server-side audio storage.**

- The text sent to OpenAI for synthesis is CARIS' own generated response, which
  may be personalized from memory/RAG. Sending it to the TTS endpoint is the
  same external-processing posture CARIS already has for the chat model and
  embeddings; no new user input leaves CARIS as a result of pressing play.
- Synthesized audio is **not persisted**. It exists only transiently for
  playback and is then evicted. CARIS does not store or cache TTS audio
  server-side.
- No change to `USER_DATA_CONSENT_TEXT` / `USER_DATA_CONSENT_VERSION` is needed;
  the response text is already stored under the existing data-use agreement, and
  TTS produces no new stored artifact.
- Documented acceptance: the response text transits OpenAI's speech endpoint to
  be turned into audio, the same accepted posture documented for chat and STT.

---

# Limits and Performance

- `gpt-4o-mini-tts` has roughly a 2000-token input limit. When a response's
  spoken text exceeds the limit, CARIS caps it at a sentence boundary near the
  limit rather than failing; very long answers are read up to that cap. (Reading
  long answers in full is possible future work via chunked synthesis.)
- Each synthesis costs money. On-demand synthesis plus in-browser session reuse
  bounds repeat cost; the button is disabled while a job is running so a message
  is not synthesized twice concurrently.
- Per `policies/network_identity.md`, request rate limiting / abuse controls are
  deferred and must not key on IP address when introduced.

---

# Observability

Consistent with `policies` and `design_docs/observability.md`:

- TTS usage is recorded as an operational event (e.g. in `rag_logs`): the
  model, voice, speed, delivery-instructions length, character count, audio
  byte size, synthesis latency, and success/failure.
- The voiced text is CARIS-generated content (already stored as the turn's
  response), not user-secret input, so it does not require the user-input
  plaintext gate; the event logs counts and identifiers rather than re-storing
  the audio or the full text.
- Every persistent record stores `caris_version` from `version.py`, with
  structured `jsonb` details.

---

# Security

- The synthesis request is an authenticated `POST` and carries the session CSRF
  token via the `X-CSRF-Token` header (enforced by the `before_request` hook in
  `backend/auth.py`). It is a JSON request, so the auth/consent gates return
  JSON rather than redirects.
- The endpoints are `login_required` and behind the `/agree` consent gate, like
  the rest of the patient-facing surface, and verify the addressed chat/message
  belongs to the requesting user.
- The message to speak is resolved server-side by identity (chat + message
  index); arbitrary client-supplied text is never synthesized.
- Client IP is never used for identity or throttling
  (`policies/network_identity.md`).

---

# Alternatives Considered

- **Realtime API (`/v1/realtime`).** Designed for low-latency bidirectional
  streaming over WebSocket/WebRTC. Driving it one-shot is possible but wrong
  here: client-side use needs a held-open transport (forbidden by
  `policies/concurrency.md` Rule 5), and server-side use adds session/WebSocket
  machinery for no benefit over `/v1/audio/speech`. Rejected.
- **Auto-playing every response.** Intrusive, frequently blocked by browser
  autoplay policies, and poor for shared/quiet settings. Rejected in favor of an
  explicit per-message play button.
- **Streaming the audio body to the client** (HTTP chunked). A held-open
  response conflicts with the short-request + polling model; rejected in favor
  of background synthesis then a binary fetch of the finished audio.
- **Accepting client-supplied text to synthesize.** Would let the endpoint be
  used as an open TTS service and could speak text that does not match the
  transcript. Rejected in favor of server-side message addressing.
- **Persisting/caching synthesized audio server-side.** Would save repeat
  cost/latency but is a cache, which `policies/cache.md` forbids without an
  explicit approved exception. Deferred; on-demand synthesis with in-browser
  session reuse was chosen instead.

---

# Future Work

- Persistent audio reuse (keyed by message + voice), if cost/latency warrants
  it. This would require an approved `policies/cache.md` exception, like
  `pdf_visual_assets`.
- Chunked synthesis to read very long responses in full.
- Per-user voice and playback-speed preferences (profile/memory backed) and a
  voice picker.
- Per-language voice selection and delivery instructions. CARIS currently speaks
  every language with one English-authored configuration; see
  `design_docs/multilingual.md`.
- Read-along highlighting of the text as it is spoken.

---

# Sources

- **OpenAI text-to-speech guide** (`/v1/audio/speech`, models, voices, formats,
  streaming): <https://developers.openai.com/api/docs/guides/text-to-speech>
- **gpt-4o-mini-tts model reference** (status, ~2000-token input
  limit): <https://developers.openai.com/api/docs/models/gpt-4o-mini-tts>
- **MDN - HTMLAudioElement / `Audio()` playback:**
  <https://developer.mozilla.org/en-US/docs/Web/API/HTMLAudioElement>
- **Material Web:** <https://material-web.dev/>
