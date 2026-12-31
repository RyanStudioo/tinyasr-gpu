# Models

The `models/` directory contains 38 gzip-compressed recognizer models plus three auxiliary assets. Sizes below are compressed model sizes; the Python manifest (`python/tinyasr_gpu/models.json`) stores exact byte sizes, raw sizes, and SHA-256 hashes.

## Recognizer catalog

| Model ID | Size | Languages / scripts |
|---|---:|---|
| `am` | 35.0 MiB | Amharic |
| `ar` | 29.8 MiB | Arabic |
| `be` | 35.1 MiB | Belarusian |
| `bg-sr-hr-bs-sl-mk` | 35.1 MiB | Bulgarian, Serbian, Croatian, Bosnian, Slovenian, Macedonian |
| `bn` | 34.2 MiB | Bengali |
| `el` | 34.2 MiB | Greek |
| `en-es-it-pt` | 30.7 MiB | English, Spanish, Italian, Portuguese |
| `en-fa` | 28.7 MiB | English, Persian |
| `en-km` | 28.7 MiB | English, Khmer |
| `en-ru-uk` | 31.9 MiB | English, Russian, Ukrainian |
| `fa` | 34.2 MiB | Persian |
| `fr-de` | 30.8 MiB | French, German |
| `gu-bn-pa-si-or-as` | 36.5 MiB | Gujarati, Bengali, Punjabi, Sinhala, Odia, Assamese |
| `he` | 36.0 MiB | Hebrew |
| `hi-mr-ur` | 30.4 MiB | Hindi, Marathi, Urdu |
| `hu-fi-et` | 36.0 MiB | Hungarian, Finnish, Estonian |
| `id-ms` | 29.9 MiB | Indonesian, Malay |
| `ja` | 37.0 MiB | Japanese (Kanji+Kana, Hiragana, Katakana variants) |
| `ka-hy` | 35.1 MiB | Georgian, Armenian |
| `kk-ky` | 36.0 MiB | Kazakh, Kyrgyz |
| `ko` | 36.0 MiB | Korean |
| `ku` | 35.1 MiB | Kurdish (Kurmanji, Sorani) |
| `lt-lv` | 35.1 MiB | Lithuanian, Latvian |
| `mn` | 35.0 MiB | Mongolian |
| `my` | 34.2 MiB | Burmese |
| `nl-sv-no-da-is-af` | 36.5 MiB | Dutch, Swedish, Norwegian, Danish, Icelandic, Afrikaans |
| `pl-cs-sk` | 30.3 MiB | Polish, Czech, Slovak |
| `ro-sq` | 35.1 MiB | Romanian, Albanian |
| `ta-te-kn-ml` | 37.0 MiB | Telugu, Tamil, Kannada, Malayalam |
| `tg` | 35.0 MiB | Tajik |
| `th-lo` | 35.1 MiB | Thai, Lao |
| `tk` | 35.1 MiB | Turkmen |
| `tr-az` | 29.9 MiB | Turkish, Azerbaijani |
| `tt-ba` | 36.0 MiB | Tatar, Bashkir |
| `uz` | 32.6 MiB | Uzbek (Latin, mixed, Cyrillic variants) |
| `vi` | 35.1 MiB | Vietnamese |
| `yue` | 37.9 MiB | Cantonese |
| `zh` | 35.5 MiB | Chinese (Simplified and Traditional) |

## Auxiliary assets

| Asset | Size | Purpose |
|---|---:|---|
| `silero_vad.onnx` | 1.9 MiB | Silero VAD v5/v6, required by `Models::load` |
| `tinylid.bin` | 3.7 MiB | Spoken language identification (78 languages + `other`) |
| `tinypar.tpar` | 0.7 MiB | Paragraph / line-break formatting (TPAR4, int4) |

## Model formats and behavior

- Recognizer files use the TZF format; TZF7/6/5/4/3/2/1 are supported. Newer files carry per-language writing rules, end-of-turn heads, and optional VAD thresholds.
- API/model compatibility version is **10** (one language per recognition).
- Files in `models/` are gzipped; Rust/C/Python APIs accept uncompressed bytes/files. The Python package downloads, verifies, decompresses, and caches models automatically; wheels do not bundle them.
- `tinypar` inserts `\n`/`\n\n` for transcripts over 300 characters when attached.
- `tinylid` can run over VAD-segmented speech (`tinylid_set_vad` / `tinylid_speech`) so music, noise, and silence are excluded.

## Benchmarks

The [full WER/CER benchmark](https://dkaraush.github.io/tinyasr/benchmark.html) compares tinyasr against MLKit and Apple Speech/Dictation. Backend throughput results are in [Backends](backends.md).

## License and attribution

tinyasr, including the model files in `models/`, is licensed under the [Apache License 2.0](https://github.com/RyanStudioo/tinyasr-gpu/blob/main/LICENSE).

- Models were trained primarily on [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (ESPnet, CC BY 3.0); see the dataset card for per-source attribution.
- Voice activity detection uses [Silero VAD](https://github.com/snakers4/silero-vad) (MIT).
- The Uzbek model was trained in collaboration with [kotib.ai](https://kotib.ai/), which contributed dataset collection and benchmarking.
