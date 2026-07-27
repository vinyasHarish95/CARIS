<note>This doc collects the cross-cutting language question that spans speech-to-text, text-to-speech, phone calls, and retrieval. Component-level design stays in `design_docs/stt.md`, `design_docs/tts.md`, `design_docs/phone_calls.md`, and `design_docs/chat.md`.</note>

# Multilingual Reliability

CARIS answers in the language of the user's latest turn. Voice input, spoken
output, and phone calls therefore run in languages other than English, while
CARIS' evidence base does not: every document in `rag_docs/` is English, and all
retrieval, monitoring, memory, and review surfaces operate in English.

This document records what that costs, with the published evidence for it. It
exists because "is multilingual speech reliable enough?" is a fair question to
ask of a patient-facing medical artifact, and the answer is neither a flat yes
nor a flat no: it is strongly language-dependent, condition-dependent, and in
one respect not really a *language* question at all.

---

## What CARIS actually does per language

- **Response language** follows the user's latest turn, switching turn by turn
  (`design_docs/chat.md`). Everything internal stays English: retrieval queries,
  monitoring fields, memory values, summaries.
- **Retrieval is English-only.** CARIS internally translates a non-English
  question, queries the English corpus, and answers in the user's language with
  citations unchanged. A non-English answer is therefore a translation of
  English source material, not a retrieval over sources in that language.
- **Transcription** uses one configured model for every language, with no
  language parameter or priming prompt (`policies/llm.md`). Language is
  inferred by the model.
- **Synthesis** uses one configured voice, speed, and delivery-instruction
  string for every language (`design_docs/tts.md`).
- **Phone control flow is English.** The greeting, safety disclosure, consent
  classification, and error prompts stay English on the working assumption that
  GTA TJR callers have at least minimal English; substantive turns then follow
  the per-turn language rule (`design_docs/phone_calls.md`).

---

## Where the evidence supports the design

**For high-resource languages, the English gap is not the dominant error term.**
FLEURS ([Conneau et al., 2022](https://arxiv.org/abs/2205.12446)) is the standard
multilingual reference point: 102 languages built on parallel text, so scores are
comparable across languages rather than across unrelated corpora. OpenAI reports
lower WER and "strong multilingual performance" for the `gpt-4o-transcribe`
family across FLEURS' 100-plus languages
([OpenAI, 2025](https://openai.com/index/introducing-our-next-generation-audio-models/)).

Two honest qualifications on that claim. It is the provider's own, and OpenAI has
not published a per-language FLEURS table for the configured model, so the
language-by-language spread cannot be checked independently; the strongest
independent measurement available for this model is an aggregate 4.0% WER on an
English-centric index
([Artificial Analysis, AA-WER v2](https://artificialanalysis.ai/speech-to-text/models/openai-gpt-4o-transcribe)),
which says nothing about parity. And "high-resource" does not describe CARIS'
whole catchment. Toronto's non-English language profile is broad -- Mandarin is
the most common non-official language spoken at home in the city, ahead of a
long tail that includes languages with far less speech-training data behind them
([City of Toronto, 2021 Census language backgrounder](https://www.toronto.ca/wp-content/uploads/2022/08/868f-2021-Census-Backgrounder-Language-FINAL.pdf);
[Statistics Canada, 2021](https://www12.statcan.gc.ca/census-recensement/2021/as-sa/98-200-X/2021014/98-200-X2021014-eng.cfm))
-- and CARIS' onboarding language picker is deliberately wide enough to accept
that tail. The supportable statement is therefore narrow: for the well-resourced
languages, the English-to-other-language gap on clean speech is smaller than the
condition effects described below. It does not generalize across every language
a CARIS user might speak.

**LLM post-processing measurably repairs speech-recognition error, and CARIS
already has that shape.** Chaining an LLM after the recognizer recovers accuracy
lost to speaker variation, and specifically attenuates the non-native-speaker
penalty
([Nature *npj Digital Medicine*, 2026](https://www.nature.com/articles/s41746-026-02490-z);
preprint: [medRxiv 2025.08.29.25333548](https://www.medrxiv.org/content/10.1101/2025.08.29.25333548v1.full)).
CARIS does not run a dedicated correction pass, but its per-message STT caveat
tells the chat model that a turn was dictated and may be garbled, and instructs
it to interpret charitably and to ask rather than act on an implausible detail
(`design_docs/stt.md`). That is the same mitigation acting inside the answering
model instead of in front of it. On phone calls CARIS additionally re-transcribes
the finalized utterance with the high-accuracy path rather than trusting the
realtime partial stream (`policies/llm.md`).

---

## Where the evidence does not support a parity claim

Four limits are real and are not closed by the above. They are recorded here
rather than argued away.

**1. Low-resource languages are worse, and this is acknowledged by the model
family itself.** The Whisper lineage that these models descend from
"perform[s] unevenly across languages," with "lower accuracy on low-resource
and/or low-discoverability languages or languages where we have less training
data"
([OpenAI Whisper large-v3 model card](https://huggingface.co/openai/whisper-large-v3);
[Radford et al., 2022](https://arxiv.org/abs/2212.04356)). CARIS' language
picker in onboarding is deliberately broad, so a user may legitimately select a
language for which speech accuracy is materially weaker than the scoped claim
above covers. Nothing in the runtime detects or discloses that, and CARIS has
not measured the size of the drop for any specific language it offers.

**2. Accent and non-native speech within English is a larger exposure than
language choice, and it is a health-equity issue, not only an accuracy one.**
Recognition error rises significantly for non-native English speakers in clinical
speech ([npj Digital Medicine, 2026](https://www.nature.com/articles/s41746-026-02490-z)),
and a study of real nurse-patient home-healthcare conversations found systematic
racial disparity: median WER 33% for White versus 50% for Black patients on AWS
General Transcribe, and 37% versus 54% on AWS Medical Transcribe
([Zolnoori et al., *JAMIA Open* 7(4), 2024](https://doi.org/10.1093/jamiaopen/ooae130)).
For CARIS' population -- a linguistically diverse older-adult catchment in the
GTA, many of whom will speak accented English rather than switch languages
outright -- this axis is likely to be encountered more often than a genuine
language switch, and it is invisible to any per-language benchmark.

**3. Benchmark conditions are not CARIS' conditions.** Published FLEURS and
Common Voice ([Ardila et al., LREC 2020](https://aclanthology.org/2020.lrec-1.520/))
figures come from read, clean, wideband speech. CARIS' audio is spontaneous,
older-adult, frequently paused, and on the phone path additionally narrowband:
telephony ASR operates on roughly 8 kHz audio, and models trained for 16 kHz
degrade on it because high-frequency information is lost
([Apple ML Research, bandwidth embeddings for mixed-bandwidth ASR](https://machinelearning.apple.com/research/bandwidth-embeddings)).
The *JAMIA Open* study above is the honest illustration of the size of this
effect. On that real clinical conversation audio, Whisper -- which reports
low single-digit WER on curated read-speech benchmarks
([Radford et al., 2022](https://arxiv.org/abs/2212.04356)) -- scored a median
72-75%, and the AWS systems 33-54%. Whatever the per-language spread is, it is
small next to the gap between benchmark conditions and real ones. Any benchmark
number cited in this document should be read as a ceiling on CARIS' real
accuracy, not an estimate of it.

**4. Text-to-speech in non-English is not evidenced at all.** Synthesis quality
is judged by mean-opinion-score listening tests, which need native speakers of
each target language and therefore scale badly; multilingual TTS is benchmarked
far less thoroughly, and far less publicly, than ASR. No citation in this
document speaks to the quality of CARIS' configured voice outside English, and
CARIS compounds the uncertainty by using one voice, one speed, and one
English-authored delivery-instruction string for every language. For this
surface the honest answer is "not measured," not "measured and acceptable."

---

## Position

The defensible claim is scoped, and CARIS should not make a broader one:

> For high-resource languages under good audio conditions, the
> English-to-other-language gap in current speech recognition is small relative
> to the other error sources CARIS already tolerates. That set does not cover
> CARIS' whole catchment. The gap is not small for low-resource languages, it is
> not small under telephony conditions, and accent-related disparity within
> English is a separate and better-evidenced risk than language choice.

Two design consequences follow, and both are already in place. The English-first
phone control flow is justified on these grounds rather than on convenience:
consent classification is the one place where a mis-recognition changes whether
a conversation is legally permitted to continue, so it runs in the
best-supported language. And the per-message dictation caveat is a
reliability control, not a courtesy, which is why it is attached per message
rather than per chat.

The residual risk is accepted and recorded here rather than handled in the
runtime: CARIS does not measure its own per-language accuracy, does not warn a
user when their selected language is weakly supported, and does not adapt voice
or delivery per language.

---

## What would close the gap

In rough order of value per effort:

- A held-out evaluation set of older-adult telephony audio in the languages
  actually seen in the deployment, consented for testing. This is already listed
  as future work in `design_docs/phone_calls.md`; it is the only thing that
  replaces published benchmarks with CARIS' own numbers.
- Per-language hinting on transcription, listed as future work in
  `design_docs/stt.md`. The onboarding survey already records preferred spoken
  languages, so the hint is available without asking again.
- Localized greeting, consent, disclosure, and control prompts on the phone
  path, listed as future work in `design_docs/phone_calls.md`.
- Per-language voice selection and delivery instructions for TTS.

None of these are required for the current prototype. They are what an
evaluation section would need before CARIS claimed multilingual parity in
writing.

---

## Sources

- **FLEURS** (the 102-language parallel benchmark the parity comparisons rest
  on): Conneau et al. (2022), "FLEURS: Few-shot Learning Evaluation of Universal
  Representations of Speech." <https://arxiv.org/abs/2205.12446>
- **Whisper** (the model lineage behind CARIS' transcription models, and the
  source of the explicit uneven-across-languages caveat): Radford et al. (2022),
  "Robust Speech Recognition via Large-Scale Weak Supervision."
  <https://arxiv.org/abs/2212.04356>; model card:
  <https://huggingface.co/openai/whisper-large-v3>
- **Common Voice** (the other standard multilingual corpus these figures are
  reported on): Ardila et al. (2020), LREC.
  <https://aclanthology.org/2020.lrec-1.520/>
- **OpenAI next-generation audio models** (the provider's own FLEURS and WER
  claims for the configured transcription and synthesis models):
  <https://openai.com/index/introducing-our-next-generation-audio-models/>
- **Artificial Analysis speech-to-text index** (the independent aggregate WER
  measurement for `gpt-4o-transcribe`; English-centric datasets, so it does not
  speak to per-language parity):
  <https://artificialanalysis.ai/speech-to-text/models/openai-gpt-4o-transcribe>
- **Accent-related clinical transcription error and LLM remedy** (non-native
  speaker penalty, and that LLM post-processing attenuates it): *npj Digital
  Medicine* (2026). <https://www.nature.com/articles/s41746-026-02490-z>;
  preprint <https://www.medrxiv.org/content/10.1101/2025.08.29.25333548v1.full>
- **Racial disparity in clinical ASR** (the realistic-conditions WER figures
  quoted above): Zolnoori et al., *JAMIA Open* 7(4), 2024, "Decoding
  disparities." <https://doi.org/10.1093/jamiaopen/ooae130>
- **Narrowband/telephony bandwidth mismatch** (why phone audio is harder than
  benchmark audio): Apple Machine Learning Research, "Bandwidth Embeddings for
  Mixed-Bandwidth Speech Recognition."
  <https://machinelearning.apple.com/research/bandwidth-embeddings>
- **Language profile of the catchment** (that CARIS' population extends past the
  high-resource tier): City of Toronto, 2021 Census language backgrounder,
  <https://www.toronto.ca/wp-content/uploads/2022/08/868f-2021-Census-Backgrounder-Language-FINAL.pdf>;
  Statistics Canada, "Multilingualism of Canadian households," 2021 Census,
  <https://www12.statcan.gc.ca/census-recensement/2021/as-sa/98-200-X/2021014/98-200-X2021014-eng.cfm>
