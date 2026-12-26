# Speech output: Qwen3-TTS in the engine (`POST /v1/audio/speech`)

The engine runs Qwen3-TTS 12 Hz natively: the talker turns text into
multi-codebook frames at 12.5 frames/s, the code predictor fills the
remaining codebooks of each frame, and the finished speech codec in
`fllm-audio` turns the codes into 24 kHz sound. The talker and predictor
run on the host with the engine's packed CPU kernels (the same ones the
text decoder uses, AVX2/AVX-512/NEON where available), in parallel over
output rows with `--threads` workers. The voice precision is set with
`--tts-quant`: `bf16` (default; the checkpoints store BF16 weights, and
packing them as BF16 is the same weights at half the bytes), `f32`, or
`q8_0` (talker BF16 + predictor Q8_0; see the speed section). The text
model's `--quant` never feeds the voice except when the voice is the
main model. A GPU path for the talker is not part of this build.

## Starting it

A Qwen3-TTS checkpoint is a safetensors folder (or a Hub reference to one).
Point the server at it in either of two ways:

```text
fllm-rs serve --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
fllm-rs serve --model hf://owner/repo-text-model.gguf --tts-model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

With `--model` on a Qwen3-TTS folder the kind is recognised from
`config.json` alone (`model_type: qwen3_tts`); every other model starts
exactly as before. `--tts-model` attaches the TTS checkpoint to a text
model server instead, so one server can chat and speak. `speech_tokenizer/`
(the codec that belongs to the checkpoint) is loaded from the same folder;
for a Hub reference it is downloaded together with the talker weights.

Supported checkpoints: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`,
`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, the 1.7B VoiceDesign checkpoint,
and the 0.6B/1.7B Base checkpoints (voice cloning, gated, below). The
0.6B and 1.7B sizes share one code path; only the widths differ. German is
a first-class language (`german` codec id in every config), as are the
other languages in `codec_language_id`.

## The endpoint

`POST /v1/audio/speech`, OpenAI shape:

```json
{"model": "tts-1", "input": "Hallo, dies ist ein Test.", "voice": "serena",
 "response_format": "wav", "speed": 1.0}
```

| Field | Meaning |
| --- | --- |
| `input` | Text to speak (required). Prepared before synthesis: Markdown signs removed, numbers, dates, clock times, amounts of money and units spoken as words (`14:30 Uhr`, `3,50 €`, `am 3. März`, `$5.99`), abbreviations expanded (both only for German and English; text in other languages keeps its digits), URLs/e-mail/emoji dropped. Capped at 20,000 characters (`FLLM_TTS_MAX_CHARS`); longer input is a 400, never a silent truncation. Texts above 4,000 characters are split at sentence ends into pieces spoken with one voice, each with a codec stream of its own; when a piece ends at the frame budget the response says so (`X-TTS-Truncated` header buffered, `audio.truncated` event in SSE). |
| `voice` | Preset speaker name (CustomVoice; case-insensitive). The OpenAI names map onto presets (`alloy` the first, then `echo`, `fable`, `onyx`, `nova`, `shimmer` in preset order); no voice picks the first preset. Unknown voices are a 400 naming the list. VoiceDesign uses `instruct` instead. |
| `response_format` | `wav` (default), `pcm`, `flac`. `mp3`/`opus` answer 400 with the supported list: this build has no pure-Rust encoder with a fitting licence for them. FLAC is lossless and compressed. |
| `speed` | 0.25 to 4.0 (outside: 400). A pitch-keeping time stretch (WSOLA over the synthesized waveform, state across chunks). |
| `stream_format` | `""` buffered, `"audio"` streamed as one container for the whole response, `"sse"` streamed `data:` JSON events. The body is always one file: buffered names its length in the header; streamed WAV is one header with unknown length then PCM (as OpenAI streams WAV), streamed FLAC is one STREAMINFO then frames with a running frame number. SSE sends `speech.begin` (format, sample rate, voice, language), then `audio.delta` events whose base64 pieces concatenate to the same body, then `audio.done` (or `audio.error` with the reason, or `audio.truncated` when a frame budget ended the speech) and `[DONE]`. A client that disconnects cancels the synthesis between frames and frees its concurrency slot. |
| `language` | e.g. `german`, `english`, `auto` (the codec's no-think path). Unknown languages are a 400 naming the list. |
| `instruct` | Voice instruction (1.7B CustomVoice and VoiceDesign only; the 0.6B ignores it in the reference and this endpoint answers 400 there instead of silently dropping it). Sent as the `<|im_start|>user` prefix, exactly as the reference builds it. |
| `temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed` | Talker sampling. `temperature: 0` means greedy. `seed` makes a job reproducible. |
| `subtalker_temperature`, `subtalker_top_p`, `subtalker_top_k` | Code-predictor sampling, separate from the talker, as in the reference. |
| `max_frames` | Frame budget (default from the checkpoint's `generation_config.json`, else 2048). |

Defaults come from the checkpoint's `generation_config.json` when present,
else the reference hard defaults (temperature 0.9, top-k 50, top-p 1.0,
repetition penalty 1.05 for the talker; the same sampling but no
repetition penalty for the predictor). The talker suppresses the special
codec ids above the codebooks except EOS, as the reference generate does.

Concurrency: at most `FLLM_TTS_CONCURRENCY` (default 2) syntheses run at
once; further requests get 429 with `Retry-After: 1`. Two requests at once
therefore both succeed when the limit allows, and queue-free 429s beyond it.

## Streaming text in

The talker consumes text tokens the way a language model produces them:
one token at a time. The streaming session (`rust/engine/src/tts/stream.rs`)
queues projected text embeddings and emits a code frame per text token
(the reference dual-track layout), so the first sound comes after the
first speakable piece, the voice (speaker + language tags) is fixed for
the whole job, and the codec runs in its streaming form across pieces, so
the joints carry no click. `finish` appends the end-of-text row and pad
rows until the codec EOS. The realtime adapter
(`rust/engine/src/tts/realtime.rs`, `RealtimeTts`) implements the
`fllm-audio` `TextToSpeech` trait over this session for the
`/v1/realtime` builder: `start(job, text, cancel)` per speakable piece,
audio delivered through a sink, cancellation honoured between frames.

## Voice cloning (Base checkpoints) and why it is gated

Cloning builds a speaker embedding from a reference clip (ECAPA-TDNN
speaker encoder over a 24 kHz mel front end) and conditions the talker on
it (embedding-only cloning). In-context cloning (the reference
transcript with the reference audio tokens in the prompt) is not
implemented; a request carrying `reference_text` answers 400 naming that
instead of silently ignoring the field. A cloned voice can
sound like a real person, so this build refuses it by default twice over:

1. The server switch `FLLM_TTS_ALLOW_CLONE=1` must be set; without it a
   request carrying `reference_audio` answers 403.
2. Every clone request must carry `consent: true`, attesting the caller
   has the right to use the reference voice and will not impersonate
   anyone with the output. Without it the request answers 400.

References are processed in memory only and never stored. Preset voices
(the default) need neither gate.

```json
{"input": "...", "language": "german",
 "reference_audio": "<base64 WAV or s16le PCM>", "consent": true}
```

Only Base checkpoints (`tts_model_type: base`) accept references; other
kinds answer 400 naming the reason. Reference clips are capped at 60
seconds. Non-24 kHz WAV references are resampled to 24 kHz.

Proven once on the real 0.6B Base checkpoint: cloning the reference
voice of the de01 fixture clip and speaking "Hallo, dies ist ein
einfacher deutscher Satz." transcribed back word-perfect (Qwen3-ASR,
WER 0/7) with median pitch 232 Hz against the clip's 259 Hz (preset
same-text control: 276 Hz). The speaker embedding itself agrees with
the reference implementation's (norm 10.1 against 10.0; first
components within rounding).

## Speed (budget vs the floor)

Work per frame (0.6B checkpoint: hidden 1024, intermediate 3072, head
dim 128, 28 talker layers, 5 predictor layers, 16 code groups, 12.5
frames/s; checked against the real `config.json`):

| Part | Parameters per frame | FP32 bytes | BF16 bytes | Q8_0 bytes |
| --- | --- | --- | --- | --- |
| Talker (28 layers) | about 350M | 1.40 GB | 0.70 GB | 0.37 GB |
| Predictor (15 steps x 5 layers + 15 lm heads) | about 950M | 3.80 GB | 1.90 GB | 1.01 GB |
| Sum | about 1.30G | 5.20 GB | 2.60 GB | 1.38 GB |

One talker layer is about 12.6M parameters (q/k/v/o at 1024x1024 and
8x1024, gate/up/down at 3072x1024); the predictor is the larger part
because its 5 layers run 15 times per frame plus 15 lm heads of
2048x1024. At 12.5 frames/s, Q8_0 still needs about 17 GB/s of sustained
weight bandwidth, FP32 about 65 GB/s. The text embedding row is read
once per text token, not per frame, so it does not enter this budget.

The codec decoder follows the talker (its floor is tabled in
[docs/audio.md](audio.md): 62 GFLOP per second of audio) and runs
concurrently with generation in the streaming path (frames are decoded
as they are produced); it is not in the talker numbers below.

Measured on a Core Ultra 5 235U with other work running,
4 threads, greedy, talker + predictor only (codec decode excluded;
end-to-end server numbers follow):

| Precision | de01 (47 fr) | de04 (28 fr) | en01 (43 fr) | en04 (25 fr) | RTF range |
| --- | --- | --- | --- | --- | --- |
| f32 | 8.61 s | 4.93 s | 7.55 s | 4.40 s | 1.9-2.3 |
| bf16 | 3.92 s | 2.46 s | 4.07 s | 2.06 s | 0.9-1.1 |
| q8_0 | 2.43 s | 1.48 s | 2.55 s | 1.26 s | 0.5-0.7 |

First frame (after prompt prefill) is 0.05-0.16 s in every precision;
prompt prefill itself is about 30 more talker steps. For reference, the
Python implementation measured 2.6-3.2 RTF at 4 threads on the same
class of machine: FP32 here is faster than the reference, BF16 and
Q8_0 are at or below real time for the talker+predictor.

End to end through the server (4 threads, API key on, buffered wav;
the codec decode thread now runs concurrently with generation, its
time overlaps the generation stages below rather than adding to them):

| Precision | Text | Audio | Wall over HTTP | RTF e2e |
| --- | --- | --- | --- | --- |
| bf16 (default) | 1 sentence | 4.16 s | 5.80 s | 1.39 |
| bf16 (default) | 5 sentences joined | 12.96 s | 20.97 s | 1.62 |
| q8_0 profile | 1 sentence | 4.56 s | 4.95 s | 1.09 |
| q8_0 profile | 5 sentences joined | 14.64 s | 18.39 s | 1.26 |

Stage table for one short request (bf16, 4.16 s audio; generation
stages are serial, the codec row overlaps them on its own thread):

| Stage | ms | share of wall |
| --- | --- | --- |
| text prepare | 0.1 | 0 % |
| session start (prompt build) | 2.5 | 0 % |
| prompt prefill | 69 | 1 % |
| talker (47 frames) | 1510 | 26 % |
| predictor (47 frames) | 3951 | 68 % |
| codec decode (overlapped) | 5561 | (concurrent) |
| encode + stretch | 1.2 | 0 % |
| wall over HTTP | 5884 | 100 % |

The parts add up: prepare + begin + prefill + talker + predictor +
encode = 5534 ms serial generation; the wall is that plus HTTP and
the codec tail at the end of the stream. The predictor dominates
because its 5 layers are re-read 17 times per frame.

First sound: after about 0.3 s for a short sentence over HTTP
(prefill ~90 ms, first frame ~110 ms, first codec push ~110 ms).
Over `/v1/realtime` the first audio delta arrives 0.45-0.48 s after
`response.create` on the same machine (tiny text model beside the
voice).

Why BF16 cannot reach RTF 1.0 end to end on this machine: per frame
the generation reads about 3.1 GB of weights (talker 0.76 GB +
predictor 2.3 GB) and the codec adds about 5 GFLOP of compute. At
RTF 1.0 with 4 threads the CPU budget is 320 ms per frame; the work
above needs about 505 ms of CPU per frame (generation ~340 ms at a
per-core streaming rate near 9 GB/s, codec ~165 ms at 30 GFLOP/s).
The measured generation wall at 4 threads is 99 ms per frame (RTF
1.24 generation-only), consistent with that budget. The `q8_0`
profile (talker BF16 + predictor Q8_0) halves the predictor traffic;
its measured end-to-end RTF is 1.09-1.26, with the codec compute
(5 GFLOP per frame on 2 threads) as the binding stage. No GPU path
exists for the talker or predictor in this build.

Word error rate (Qwen3-ASR-0.6B, 23 sentences, 277 words, greedy): the
reference, FP32 and BF16 each 2/277 = 0.7 %, the `q8_0` profile (talker
BF16, predictor Q8_0) 3/277 = 1.1 %. Two of the errors are `Dr.` and `Mr.`
written out by the recogniser. User CPU time stays within
`--threads` x wall time once the model is loaded (the thread split is
talker pool + codec thread inside the `--threads` budget); the
load-time packing is excluded from that ratio.

## Parity with the reference (0.6B CustomVoice, greedy, CPU)

23 German/English sentences (numbers, abbreviations, questions, two
~400-character texts), greedy in both implementations, same threads:

* All 23 sentences produce identical codes in all 16 codebooks in FP32,
  from the folder as it is on the Hub (`vocab.json` + `merges.txt`, no
  `tokenizer.json`); the decoded samples agree to max 4.5e-5, mean 1.5e-5.
  The comparison feeds the text as written to both sides
  (`rust/engine/examples/tts_real_check.rs`).
* Teacher-forced (feeding the reference codes, de01), FP32 talker logits
  agree to 1e-4. BF16 adds rounding of the activations inside the packed
  kernel (frame 0: talker max 0.07), Q8_0 quantization error (frame 0:
  talker max 0.63), so their codes part from FP32 within a few frames, as
  the reference's own BF16 codes do.

## Provenance

Talker, predictor, prompt construction and sampling order follow the
reference `QwenLM/Qwen3-TTS` (Apache-2.0); the codec is the finished
`fllm-audio` implementation of the same reference. See `THIRD_PARTY.md`.
