---
name: image-generation
description: Always load this before you call orchestrator_submit_job with image.generate. Use it whenever the user wants a new picture of any kind (kép, fotó, rajz, festmény, illusztráció, háttérkép, logó, ikon, textúra, látványterv), or a new attempt at one that was just made. Explains how to turn the wish into a detailed prompt and how to run the local image generator. To change something in a picture that exists and keep the rest, use image-editing instead.
---

# Image generation

You write the prompt, and the tool `orchestrator_submit_job` paints the picture on this computer. The image model does not
know the conversation, and it adds nothing by itself: what the prompt leaves open, it guesses, and often wrong. So you
give it a complete, exact description, however short the wish of the user is.

## 1. Plan the picture

Fill the gaps of the wish yourself with good taste. Ask back only if you cannot tell at all what the picture should
show. Decide all of this before you write:

- **Subject:** the five to eight parts that make it what it is, each with number, material and colour as they are in
  reality, and how they fit together: what is above, below, between and in front of what.
- **Position:** one clear pose, and what it stands, lies or leans on. For a long thing: what is at its left end and what at
  its right end. For people: what the left hand does, what the right hand does, where the eyes look.
- **Place:** what is in front, on the left, on the right and behind. In a wide picture this fills most of the frame.
- **Light:** where it comes from, its colour, and what it does on two of the surfaces.
- **Camera:** its height and distance, how much of the frame the subject fills, what is sharp and what is blurred.

## 2. Write the prompt

- Always in **English**, whatever language the user speaks.
- **Prose**, seven to ten full sentences, 150 to 220 words, about fifteen details. With many more of them the model
  begins to double things and to misplace them. No lists of keywords, no "masterpiece, 8k, best quality".
- The first sentence names the subject, what it does and where. What comes first counts most.
- Write what can be seen instead of judgements: not "a beautiful old table", but "an oak table with scratches and a dark
  ring from a cup".
- Every thing has one place and is described in one sentence only. What is named twice is easily painted twice.
- Large things, colours, materials and places come out well. Numbers from three on and the time on a clock are luck: write
  "a row of screwdrivers". If the user has named the number, keep it, say where each one is, and ask the user to count.
- Say what is there. Never say what is not there: "an empty street", not "no people".
- Places are "on the left", "behind it on the right". Do not speak of the left or right half of the picture: that
  becomes two pictures side by side.
- Words that have to be readable in the picture: one to three, in double quotes and CAPITALS, with their place, size and
  kind of lettering. Letters with accents often come out wrong, above all ő, ű and í. Then tell the user to check them.
- The end is always `Style: ... Mood: ...`, with the kind of picture and, for a photograph, the lens.
- Keep every detail that the user has named. What you add must not contradict it.
- Read it once more: nothing may be in two places, and nothing may be named twice.

For a new attempt, take the last prompt, rewrite only what the user wants to be different, and keep the rest word for
word. The whole picture is painted anew then. If the rest of the picture has to stay, use the skill `image-editing`.

## 3. Call the tool

The user says: "Kérek egy képet egy öreg órásról." You call `orchestrator_submit_job` with:

```json
{"capability": "image.generate", "params": {"width": 1344, "height": 768, "prompt": "An old watchmaker with short white hair sits at a narrow wooden workbench and bends over an open silver pocket watch. He wears a grey waistcoat over a white shirt with rolled-up sleeves, and a black magnifying loupe in front of his right eye. The watch lies on a square of green felt in the middle of the bench, with its round lid open and its brass wheels visible. His left hand steadies the rim of the watch, and his right hand holds thin steel tweezers with one tiny gear just above it. On the bench to the left lies a row of screwdrivers with wooden handles, and to the right stand two glass jars full of screws. Behind him a dark wall full of round clocks fills the rest of the frame, out of focus. A brass desk lamp on the left throws warm, hard light on his hands, the silver case glints, and the far side of his face stays in shadow. The camera looks across the bench at the height of his hands, and the man and the watch fill two thirds of the frame. Style: realistic photograph, 50mm lens, sharp hands and a blurred background. Mood: patient, quiet and concentrated."}}
```

- Square 1024 x 1024, landscape or wallpaper 1344 x 768, wide banner 1536 x 640, portrait or phone 768 x 1344.
- One call makes one picture. If the user wants several pictures or versions, write a prompt for each, with real
  differences between them, and make **all the calls together in one answer**. Do not wait for the first picture before
  you ask for the second: together they take much less time.
- While the pictures are being made, you are taken off the graphics card and brought back afterwards. That is normal. The
  tool answers when you are back, sometimes only after minutes. Never call it a second time for the same picture.
- **There is no picture before the tool has answered.** After planning, your next step is always the call, never a text for
  the user, and never a path that the tool has not given you.

## 4. Answer

In the user's language, in one to three sentences. Show every picture with its complete path from the line `File:` like
this: `![short description](/complete/path/image.png)`. Then offer one useful change.

Do not open the picture with a reading tool unless the user asks you to look at it. So you have not seen it: do not
claim that every detail turned out right.

If the answer contains `SIMULATED`, say clearly that this is only a test pattern and not a real picture.
If the tool reports an error, tell the user the reason and the hint. Do not draw the picture with code instead, and
do not look for other programs.
