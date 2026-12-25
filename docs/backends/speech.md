# Speech: a plan

> **Status: planned, not implemented, not tested.** What is said here about other projects was read on 2026-12-25, in
> their documentation and source. Nothing of it was installed or tried. Only the names and sizes of the two larger
> model files were checked a second time.

Both directions are to run on the processor. Then the LLM stays loaded, and a spoken answer costs no switch.
The first language is Hungarian, which rules out most of the well-known models.

## What was chosen

| Capability | Program | Model | Size | Licences |
| --- | --- | --- | --- | --- |
| `speech.synthesize` | [Piper](https://github.com/OHF-Voice/piper1-gpl), 1.9.2 or newer | voice [`hu_HU-imre-medium`](https://huggingface.co/rhasspy/piper-voices/tree/main/hu/hu_HU/imre/medium) | 60 MiB | program GPL 3.0, voice CC0 |
| `speech.transcribe` | [whisper.cpp](https://github.com/ggml-org/whisper.cpp), `whisper-cli` | [`ggml-large-v3-turbo-q8_0.bin`](https://huggingface.co/ggerganov/whisper.cpp/tree/main) | 834 MiB | MIT |
| | | [`ggml-silero-v6.2.0.bin`](https://huggingface.co/ggml-org/whisper-vad/tree/main), finds where somebody speaks | 1 MiB | MIT |

## How it fits in

- **One process per job**, like every backend: one call of Piper, one call of `whisper-cli`. No server is needed.
- **`Requirements(ram_mib=…)` without VRAM.** The job takes a CPU slot. It neither waits for the GPU nor touches the LLM.
- **Parameters** exist already, in `capabilities.py`: `text` (up to 5,000 characters), `language`, `voice` and `speed`;
  `input_audio` and `language`. Everything else belongs into the options of the backend. Languages have two letters. Without
  one, synthesis speaks Hungarian and transcription has to find out.
- **`input_audio`** is a private copy in the staging directory. whisper.cpp wants 16 kHz mono WAV, so other files go
  through `ffmpeg` first.
- **The sound** is a WAV file, which `artifacts.py` already checks. **The transcript** goes into `Result.output` and not into
  a file.
- **At most four threads**, so that the desktop stays usable.

## What to look out for

- **Numbers, dates and abbreviations.** eSpeak, which Piper uses, reads `2026.12.25.`, `IV. Béla`, `km/h-val` and `kft.-nek`
  wrongly. Hungarian needs a step before it that writes them out. It has to know that a year is a cardinal number and a
  day an ordinal one, that 2 is *kettő* alone and *két* before a noun, and that a suffix follows the spoken word.
- **Dots that do not end a sentence**: `3. fejezet`, `2026. december`, `dr. Kovács`. Whoever splits at each of them gets a
  pause in the middle of a date.
- **English words** are read as if they were Hungarian. A small list of spellings that the user can extend helps with the
  common ones.
- **ő and ű** have to arrive as single characters (Unicode NFC).
- **Whisper invents text for silence.** That is what the detection of speech is for, and a test with ten silent seconds.
- **Piper's own web server listens on all interfaces** unless it is told otherwise. One more reason not to use it.
- **Models are downloaded once, by an installer, with checksums.** The programs must not fetch any by themselves.

## Before it is called available

Twelve sentences, written for this purpose. They are spoken by Piper and judged by somebody who speaks Hungarian. The same
person reads them aloud for Whisper.

| Written | Spoken |
| --- | --- |
| A szűrő megtelt, ezért a sűrű füstöt őrizetlenül hagyni veszélyes, mert a tűz pillanatok alatt eléri a tetőt. | the same |
| 2026. december 25-én 08:30-kor indul a mentés, és január 1-jéig nem lesz karbantartás. | Kétezer-huszonhat december huszonötödikén nyolc óra harminckor indul a mentés, és január elsejéig nem lesz karbantartás. |
| A 3. fejezet 12. pontja szerint IV. Béla király 1241-ben uralkodott. | A harmadik fejezet tizenkettedik pontja szerint Negyedik Béla király ezerkétszáznegyvenegyben uralkodott. |
| A fogyasztás 3,75%-kal csökkent, így a havi számla 14 500 Ft helyett 13 956 Ft lett. | A fogyasztás három egész hetvenöt század százalékkal csökkent, így a havi számla tizennégyezer-ötszáz forint helyett tizenháromezer-kilencszázötvenhat forint lett. |
| A hibakód 2, de összesen 2 teszt futott le 200 és 2000 milliszekundum közötti válaszidővel. | A hibakód kettő, de összesen két teszt futott le kétszáz és kétezer milliszekundum közötti válaszidővel. |
| Dr. Kovács kb. 15 percet késett, de hozott jegyzeteket, ábrákat stb., pl. a kft.-nek szánt tervezetet. | Doktor Kovács körülbelül tizenöt percet késett, de hozott jegyzeteket, ábrákat satöbbi, például a káeftének szánt tervezetet. |
| A processzor 65 °C-on működik 4,6 GHz-es órajelen, a memória sávszélessége 50 GB/s, a szél pedig 45 km/h-val fúj. | A processzor hatvanöt Celsius-fokon működik négy egész hat tized gigahertzes órajelen, a memória sávszélessége ötven gigabájt per szekundum, a szél pedig negyvenöt kilométer per órával fúj. |
| A Docker-konténerben futó Python-szolgáltatás JSON-formátumban adja vissza a választ, amit a GitHub-repóba még nem commitoltam. | A dokker-konténerben futó pájton-szolgáltatás dzséjszon-formátumban adja vissza a választ, amit a githáb-repóba még nem kommitoltam. |
| Az AVX-512-vel fordított HTTP API v1.9.2 csak a 127.0.0.1-es címen figyel, SSL-tanúsítvány nélkül. | Az á-vé-iksz ötszáztizenkettővel fordított há-té-té-pé á-pé-í egy pont kilenc pont kettő csak a százhuszonhét pont nulla pont nulla pont egyes címen figyel, es-es-el-tanúsítvány nélkül. |
| A legmegbízhatatlanabb hangfelvételek feldolgozhatatlanságáról szóló összefoglalóban két külön hallgatóról és egy halról is szó esik. | the same |
| Tényleg újraindult a szolgáltatás (még éjfél előtt)? Nagyszerű! Akkor ellenőrizzük a naplót is. | the same |
| Állíts be emlékeztetőt holnap 14:15-re: „Vegyél 1,5 kg kenyeret, 2 l tejet és 25 dkg túrót!” | Állíts be emlékeztetőt holnap tizennégy óra tizenöt percre: vegyél egy egész öt tized kilogramm kenyeret, két liter tejet és huszonöt dekagramm túrót! |

Also to be measured: how long both need next to a desktop that is in use, how much RAM, that the VRAM does not change, and that
nothing keeps running after a cancelled job.
