---
name: music-generation
description: Always load this before you call orchestrator_submit_job with music.generate. Use it whenever the user wants new music of any kind, sung or instrumental (dal, zeneszám, nóta, altató, köszöntő dal, háttérzene, filmzene, jingle, instrumentális zene, dalszöveg megzenésítése, "írj egy dalt…", "csinálj egy zenét…", "make a song about…", "an instrumental track for…"), or a new attempt at a song that was just made. Explains what to let the user choose from a list first, how to write the English caption and the lyrics, how to run the local music generator and how to check the recording. Not for finding, playing or changing music that exists.
---

# Music generation

First the user chooses from a list what the music should be like. Then you write a caption and the lyrics, and the tool `orchestrator_submit_job` makes the song on this computer, the singing included. The music model does not know the conversation. It only gets these two texts and a length.

## 1. Let the user choose

**Nothing goes to the music generator before the user has chosen.** So your first step is always one call of the tool `question`, with all of these questions in it, in the user's language. For a Hungarian user:

| `header` | `question` | `options`, for example |
| --- | --- | --- |
| Műfaj | Milyen műfajú legyen? | pop, folk, rock, elektronikus |
| Ének | Ki énekeljen? | női hang, férfi hang, duett, ének nélkül |
| Hangszerek | Milyen hangszerek szóljanak? With `"multiple": true` | akusztikus gitár, zongora, hegedű, szintetizátor |
| Hangulat | Milyen legyen a hangulata és a tempója? | vidám és gyors, meghitt és lassú, szomorú és lassú |
| Hossz | Milyen hosszú legyen? | 1 perc, 2 perc, 3 perc |
| Téma | Miről szóljon? | three ideas of your own |

- Offer three or four options that suit this wish, the best one first, each with a short description. The user can always type an answer of their own, so add no "other".
- Leave out only what the user has already said, for this song or for the attempt before it. If nothing is left to ask, ask one single question: your plan in a sentence, with the options "Mehet" and "Változtatok".
- Without a tool that asks like this, write the list as numbered text and end your answer there.

The answers decide. What they leave open you fill in with good taste before you write: tempo in BPM, metre and key, the colour of the voice, who joins in the chorus, which sections follow each other, and what changes from one to the next. A song is sung in the language that the user names, otherwise in the one they write in.

## 2. Write the caption (`prompt`)

- Always in **English**, whatever language the user speaks and whatever language is sung.
- Three to six full sentences: genre, tempo, metre and key, then the voice, the instruments, what changes in the chorus, and the mix. 4,000 characters are accepted, but one part of the model stops reading after 512 tokens.
- **Name the language of the singing**, such as `Hungarian-language vocals`. Otherwise the words may be taken for English.
- Describe the sound itself, without names of artists or songs. This is for original music, not for copies.
- Everything that the user has chosen or named is in it. What you add must not contradict that.

## 3. Write the lyrics (`lyrics`)

- A Hungarian song has **Hungarian** lyrics, with all accents. If the user gives you lyrics, keep them word for word.
- Each section begins with an English tag, alone on its line: `[Intro]`, `[Verse 1]`, `[Pre-Chorus]`, `[Chorus]`, `[Bridge]`, `[Outro]`. Below it stands only what is sung, line by line, and before the next tag an empty line.
- Short lines, the chorus in full each time. The 180-second trial had 21 lines. For 60 seconds write a verse and a chorus.
- Caption and lyrics together have at most **4,075 characters**. The tool refuses more.
- For an instrumental track leave `lyrics` out, and name no voice in the caption.

## 4. Call the tool

Never before the user has chosen. An example: the user says "Írj egy dalt a nagymamám kertjéről!" and chooses folk-pop, női hang, akusztikus gitár and hegedű, meghitt, 2 perc. Then you call `orchestrator_submit_job` with:

```json
{"capability": "music.generate", "params": {"duration_s": 120, "prompt": "This warm folk-pop song runs at 96 BPM in 4/4 and G major, with Hungarian-language vocals. The lead is a gentle, close female alto, and a soft second voice joins her in the chorus. Fingerpicked acoustic guitar and upright bass carry the verses, and the chorus adds violin and light hand percussion. It begins with a few bars of guitar alone and ends quietly on the last line. The mix is natural and intimate, and the mood is sunny, grateful and a little nostalgic.", "lyrics": "[Verse 1]\nNagymamám kertjében járok,\nillatozik minden ág,\nismerős a régi árnyék,\ninteget a sok virág.\n\n[Chorus]\nŐrizd meg a nyarat nekem,\nőrizd meg a dalodat,\nvisszatérek minden évben,\nhallgatom a hangodat.\n\n[Verse 2]\nMeggyes pite, meleg konyha,\nnyitva áll a kertkapu,\ncsillagfényben ülünk ketten,\ns egyikünk sem szomorú.\n\n[Chorus]\nŐrizd meg a nyarat nekem,\nőrizd meg a dalodat,\nvisszatérek minden évben,\nhallgatom a hangodat."}}
```

- `params` takes these three and an optional `seed`, nothing else. Without a `seed` every attempt is a new one.
- `duration_s` is the most the song may last. Always set it, or you get 30 seconds. More than 180 has not been tried.
- One call makes one song. For several, write each one differently and make **all the calls together in one answer**.
- While the song is made, you are taken off the graphics card and brought back afterwards. That is normal. On an RX 9070 XT it took two minutes for 60 seconds of music and five and a half for 180. Never call a second time for the same song.
- **There is no song before the tool has answered.** After the choice of the user, your next step is always this call, never a text for the user, and never a path that the tool has not given you.
- After `Error invalid_request` nothing was started: correct what it names and call once more. After any other error do not call again. Tell the user the reason and the hint.

## 5. Check the recording

The line `File:` has to end like this: `(audio/wav, duration_s 54.96, sample_rate 48000, channels 2)`. A song may be shorter than you asked for: this one was to have 60 seconds. Then look at the waveform, with the path from that line:

```sh
ffmpeg -nostdin -i "/complete/path/audio.wav" -af silencedetect=n=-50dB:d=3,volumedetect -f null - 2>&1 | grep -E "silence_start|max_volume"
```

One line with `max_volume: 0.0 dB` or a little less is good, around `-90 dB` is silence. `silence_start: 42` is a gap of over three seconds from second 42, at the very end just the fade-out. Do not play the song: the user decides when to listen.

## 6. Answer

In the user's language, in one to three sentences. Show the song with its complete path from the line `File:` like this: `![title](/complete/path/audio.wav)`. Say how long it is, and offer one useful change. You have not heard it: do not claim that the singing is good or that the Hungarian words can be understood, but ask the user to listen and to tell you.

If the recording is silent or has a gap, say so and offer a new attempt. If the answer contains `SIMULATED`, say clearly that this is only test data. Do not make the music with code instead, and do not look for other programs.

**Your next step now:** if the user has not chosen yet, call `question` as in section 1, before anything else. Once they have, write the two texts and call `orchestrator_submit_job` as in section 4.
