---
name: image-editing
description: Always load this before you call orchestrator_submit_job with image.edit. Use it whenever the user wants something changed in a picture that exists (kép módosítása, átszínezés, háttércsere, valami hozzáadása, eltávolítása vagy kicserélése, felirat átírása, stílusváltás, "ezen a képen legyen…"), whether they attached it or it was made before. Explains how to find the file, how to write the instruction and how to run the local image editor.
---

# Changing a picture

You write the instruction. The tool `orchestrator_submit_job` changes the picture on this computer and saves the
result as a new file. The original stays as it is.

## Steps

1. Find the complete path of the picture:
   - a picture that the user attached: its path is in the message or in the answer of the reading tool;
   - a picture that was made before: the path from the line `File:`.

   Never guess a path. If you cannot find it, ask the user to attach the picture.
2. Write the instruction by the rules below. If the user attached the picture, you see it. If you wrote its prompt, you
   know what is in it. Only if you know neither, open it with your reading tool: the first look at a picture can take you
   half a minute.
3. Call `orchestrator_submit_job` once for each picture that is to come out, with nothing else in `params`:

   ```json
   {"capability": "image.edit", "params": {"prompt": "…", "input_image": "/complete/path/picture.png"}}
   ```

   The result has the proportions of the original and about one megapixel.

   Everything that is to change in one picture belongs into one instruction. If the user wants several versions, or the
   same for several pictures, that is one call for each, and **all the calls together in one answer**: that takes much
   less time than one after the other.
4. Meanwhile you are taken off the graphics card and brought back afterwards. That is normal. The tool answers when
   you are back, sometimes only after minutes. Never repeat a call because the answer takes long.
5. Answer in the user's language, in one to three sentences. Show every picture with its complete path from the line
   `File:` like this: `![short description](/complete/path/image.png)`. You have not seen the result. So say what you
   asked for, do not claim that it turned out right, and offer to try again.

If the answer contains `SIMULATED`, say clearly that this is only a test pattern and not a real picture.
If the tool reports an error, tell the user the reason and the hint. Do not change the picture with code instead, and
do not look for other programs.

## The instruction

- Always in **English**, whatever language the user speaks, in one to five full sentences.
- **Say what changes, and into what.** Not "make the car nicer" but "Change the paint of the car to glossy dark green".
- **Name the thing so that only one fits**, by its place, colour, size or neighbour: "the red car on the left", "the
  woman with the yellow scarf". Never "it", "he" or "the other one".
- Exact colours as hex codes, for example `#1F3A93`, if the user has named one.
- Words that have to be readable: in double quotes, with their place. `Replace the text "OPEN" on the door with "CLOSED".`
  Letters with accents often come out wrong, above all ő, ű and í. Then tell the user to check them.
- **To add something, one short sentence:** what it is, how such a thing normally lies, stands or hangs there, and one
  place. "Add a red wooden sled lying in the snow to the left of the cabin." You are taken at your word: a sled
  "standing upright" came out as a chair, and with two places there were two of them.
- To remove something, say what is there instead: "Remove the lamp post on the right and continue the hedge behind it."
- Several changes at once are fine. Give each its own sentence with its place.
- **The last sentence names what stays:** "Keep …, … and … exactly as they are." List what matters in this picture:
  faces, the pose, the background, the light, the camera angle.
- Do not describe the rest of the picture. The editor sees it.

If a change went wrong, take the original again and say more exactly what you want. If the user wants one more change,
take the last result.

Photos of real people: nothing sexual, and nothing that makes a fool of them.

## Example

The user has a picture of a sailing boat and says: "Legyen a vitorla kék, egy nagy fehér csillaggal!"

> Change both sails of the boat from white to deep blue, with one large white star on the main sail. Keep the red hull,
> the sailor, the misty lake, the hills and the light exactly as they are.
