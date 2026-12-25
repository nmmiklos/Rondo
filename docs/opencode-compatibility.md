# OpenCode compatibility with a blocking stdio MCP peer

**2026-12-25 · OpenCode 2.6.7 · Python 3.14.10 · MCP Python SDK 2.3.0 · Linux x86-64**

[The last section](#t3-code) is about T3 Code with a real model and real pictures. For everything before it,
the installed OpenCode CLI ran against a **simulated** OpenAI-compatible provider
(streaming chat completions) and a **simulated** stdio orchestrator using the real
SDK. No GPU, inference server or real model was exercised there. The
provider scripted the tool calls and recorded every POST body. “Model received”
below means the next HTTP request from OpenCode. It says nothing about a particular
model's ability to select a tool or interpret its result.

[Run the probes](../tests/compat/opencode/README.md) with `--keep` to see the raw
captures. All cases used fresh homes, project configs, the Build agent and
non-interactive `run --standalone --format json`, except the API interrupt case
which attached to a private `serve`. Unless stated otherwise, the protocol was
unset, `codemode` was false, and the simulated model accepted text and images.
All 39 cases completed in 122.5 seconds with four workers.
Times use monotonic logs unless otherwise stated. Captures shorten paths, session IDs and PNG data.

## Q1. Which protocol did OpenCode use?

| Server option | First message and response | Subsequent calls |
| --- | --- | --- |
| Omitted or `"auto"` | `server/discover` with `io.modelcontextprotocol/protocolVersion: "2026-07-28"` → `supportedVersions: ["2026-07-28"]` | `tools/list` and `tools/call` carried the same revision in `_meta` |
| `"legacy"` | `initialize` requested and received `protocolVersion: "2025-11-25"` | `notifications/initialized`, then list and call |

Both paths supplied `_meta["ai.opencode/sessionID"]` and `progressToken` on
`tools/call`. No protocol warning appeared in the captured logs. The SDK's
dual-era stdio server works with the default. Keep the legacy setting available
for handshake-only peers. Automatic fallback against such a peer was not tested.

## Q2. How is the tool advertised?

With `codemode` omitted, the request's ordered function names were
`edit, glob, grep, question, read, shell, skill, subagent, webfetch, websearch, write, execute`.
With `codemode: false`, OpenCode inserted `sim_probe` between `shell` and `skill`.
All functions had `strict: false`. The [exact parameter schemas](../tests/compat/opencode/tool-parameters.json)
cover both captures. Omit only the `sim_probe` entry for the default.

```json
{
  "execute": {"type":"object","properties":{"code":{"type":"string"}},"required":["code"],"additionalProperties":false},
  "sim_probe": {"type":"object","properties":{"job":{"type":"string"}},"required":["job"],"additionalProperties":false}
}
```

The default system message listed the namespace `sim`. Calling `execute` with
`{"code":"return await search({namespace:\"sim\"})"}` returned a catalog item
with path `tools.sim.probe` and signature `tools.sim.probe({ job: string, }): Promise<unknown>`.
Both probes below reached MCP method `tools/call`, name `probe`.

| Mode | Function | Arguments | Tool reply |
| --- | --- | --- | --- |
| Default | `execute` | `{"code":"return await tools.sim.probe({job:\"default\"})"}` | `TEXT-default` |
| Disabled | `sim_probe` | `{"job":"direct"}` | `TEXT-direct` |

For a local model that handles JSON tool calls more reliably than JavaScript,
set `mcp.servers.<name>.codemode` to false. This also changes result formatting (Q5).

## Q3. How long can a tool block?

**All four 75-second waits succeeded** with the execution timeout omitted.
Times run from the SDK handler start to the next provider request.

| Mode | No progress | Progress every 5 s |
| --- | --- | --- |
| Direct | 75.107 s, `TEXT-long` | 75.103 s, `TEXT-progress` |
| Code Mode | 75.039 s, `TEXT-long` | 75.102 s, `TEXT-progress` |

Both progress captures contained 14 `notifications/progress` messages from
5 through 70 seconds. The following is the direct `timeout` case with
`mcp.servers.sim.timeout.execution` set to `5000`. It sent more frequent ticks
so that two reached OpenCode before the deadline.

```text
+2.002 s  → notifications/progress  {"progressToken":1,"progress":2,"total":75,"message":"tick"}
+4.004 s  → notifications/progress  {"progressToken":1,"progress":4,"total":75,"message":"tick"}
+5.021 s  ← notifications/cancelled {"requestId":1,"reason":"SdkError: Request timed out",…}
+5.021 s  provider request with tool error
+5.022 s  SDK handler caught CancelledError
+5.072 s  stdin EOF
```

The silent control was cancelled at 5.020 s. Both direct calls produced this
string in `role:"tool"`, and the simulated model finished the turn.

```json
{"error":{"type":"tool.execution","message":"MCP tool \"probe\" on server \"sim\" failed: Request timed out"},"content":[]}
```

Code Mode with ticks was cancelled at 5.025 s. Its tool string was
`Error: MCP tool "probe" on server "sim" failed: Request timed out\n    at <program>:1:14`.

Progress did **not** extend this deadline. Budget for queueing, work and LLM
restoration in the execution timeout. The experiment establishes a lower bound
of 75 seconds for the default. Neither the suspected 43,200,000 ms default
nor the 30,000 ms catalog timeout was measured.

## Q4. What happens when the user interrupts?

The harness interrupted a pending asynchronous MCP call about half a second
after the handler started. Times below are relative to the interrupt, with
CLI exit measured by polling at up to 40 ms intervals.

| Trigger | MCP cancellation | SDK handler cancelled | MCP stdin EOF | CLI outcome |
| --- | --- | --- | --- | --- |
| SIGINT to the standalone CLI PID only | +7.1 ms | +7.4 ms | +38 ms | exit 130 by +161 ms |
| HTTP POST `/api/session/{sessionID}/interrupt` | +3.3 ms | +3.6 ms | +1.059 s, after deliberate server shutdown | exit 1 by +44 ms |

Both sent `notifications/cancelled` with
`{"requestId":1,"reason":"AbortError: The operation was aborted.",…}`.
Neither made a second model request. The API returned HTTP 200, and the
attached CLI reported `{"type":"aborted","message":"Session interrupted: user"}`.
The API case deliberately kept the server alive for another second. EOF came
about 15 ms after the harness sent SIGTERM to **OpenCode serve**.

The MCP process logged EOF and normal return in both cases. It logged no
SIGINT or SIGTERM. SIGKILL cannot be caught. There was no indication that
one was needed, and the harness did not measure the peer's OS wait status.
These results cover a cooperative handler. Escalation against a stuck peer
was not tested.

Treat request cancellation as the primary signal. The orchestrator must own
recovery even if the stdio peer disconnects. The next provider request can
race the cancelled handler's cleanup (Q3).

## Q5. What reaches the model from MCP results?

The table shows the exact `role:"tool"` content string after decoding the outer
HTTP JSON, with newlines shown as `\n`. The tool message had `tool_call_id:"call_0"`.
The two declared input types agreed for results without images.

| MCP result | Direct function | Default Code Mode with explicit return |
| --- | --- | --- |
| Text `TEXT-structured` and `structuredContent: {"onlyHere":"STRUCTURED"}` | `TEXT-structured` | `{"onlyHere":"STRUCTURED"}` |
| Text `TEXT-error` and `isError: true` | `{"error":{"type":"tool.execution","message":"TEXT-error"},"content":[]}` | `Error: TEXT-error\n    at <program>:1:14` |

For text plus an image block, **both modes** yielded the following messages
when the model accepted `["text","image"]`. The separate user message carried
the original 1×1 PNG.

```json
{"role":"tool","tool_call_id":"call_0","content":"TEXT-image"}
{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,<PNG>"}}]}
```

With `["text"]`, the tool content was
`TEXT-image\nERROR: Cannot read image (this model does not support image input). Inform the user.`
and there was no image message. The direct PNG-only controls yielded an empty
tool string followed by the same image message, or just the error sentence for
text-only input.

Include essential job ID, status and output path in both text and structured
data. Provide a usable text description even for image outputs. Code Mode
scripts can catch thrown errors or transform the return value.

## Q6. Can the built-in reader open a PNG outside the project?

The built-in function was `read` with `{"path":"<path>"}`. Inside a fresh Git
project and in its sibling directory, both absolute paths worked under the
defaults, without a permission prompt or denial. No `--auto` flag was used.

```json
{"role":"tool","tool_call_id":"call_0","content":"Image read successfully: <path> [image/png]"}
{"role":"user","content":[{"type":"text","text":"<path>"},{"type":"image_url","image_url":{"url":"data:image/png;base64,<PNG>"}}]}
```

With text-only input, the inside case appended
`\nERROR: Cannot read "<path>" (this model does not support image input). Inform the user.`
to the success string and sent no image.

In OpenCode v2, the tested top-level `permissions` array below restricted
external access and allowed the one output directory. Substitute its absolute
path for `/example/output`. Order matters for this example.

```json
{
  "permissions": [
    {"action":"external_directory","resource":"*","effect":"deny"},
    {"action":"external_directory","resource":"/example/output/*","effect":"allow"}
  ]
}
```

With only the deny rule the tool returned
`{"error":{"type":"permission.rejected","message":"Permission denied: external_directory"},"content":[]}`.
With only an ask rule, stderr said `permission requested: external_directory (<outside>/*); auto-rejecting`
and the error message was `This non-interactive run cannot ask the user for permission, so the request was rejected. Continue without this action.`
Adding the specific allow rule after deny restored the image. Choose a known
output directory and check the active permissions before relying on a later read.

## Q7. Does an interrupted provider recover?

**All four turns recovered automatically**, each with one MCP invocation and
a final `SIMULATED-FINISH` followed by CLI exit 0. The simulated provider emitted a tool
call on the first successful stream. The outage affected the continuation
after that call. Time zero is the first 503 or the moment the listener closed.

| Simulated outage | CLI scheduled waits in seconds | Observed failures, seconds from zero | Successful continuation |
| --- | --- | --- | --- |
| Three 503s, `Retry-After: 2` each | 2.176, 4.092, 9.254 | 0, 2.194, 6.299 | 15.570 s |
| One 503, `Retry-After: 15` | 15.000 | 0 | 15.018 s |
| Three 503s, no header | 2.170, 4.301, 9.128 | 0, 2.187, 6.505 | 15.651 s |
| Listener closed 15.020 s and reopened on the same port | 1.626, 4.541, 6.430, 10.614 | 4 refusals, see below | 23.324 s |

Scheduled waits are `(nextRetryAt - timestamp) / 1000` from CLI JSON events. The HTTP times
are observed at the simulated provider. A closed socket cannot capture requests,
so the refusal times come from CLI `retry` events, at +0, 1.639, 6.192 and
12.635 s **from the first refusal**. OpenCode reported `provider.transport`
with `ECONNREFUSED`, versus `provider.internal` with status 503. It reported
`retryAfterMs: 2000` for the short header even when its actual waits grew.
In an earlier run the same three short-header responses led to success at
13.742 s. The header did not force a fixed polling interval.

For each 503 scenario the complete `messages` array matched across the failed
and successful continuations. In all four, the initial system and user messages
were preserved, followed by the assistant call and corresponding result.
For example, the successful request after connection refusal ended with

```json
[
  {"role":"user","content":"SIMULATED-USER"},
  {"role":"assistant","content":null,"tool_calls":[{"id":"call_0","type":"function","function":{"name":"sim_probe","arguments":"{\"job\":\"refused\"}"}}]},
  {"role":"tool","tool_call_id":"call_0","content":"TEXT-refused"}
]
```

Restore the LLM before returning a tool result. Retries covered a short gap
but could add seconds after readiness. Maximum attempts, permanent outages,
loss of an already streaming response and other providers were not measured.

## Q8. Can two calls overlap?

**Yes.** One assistant message requested `sim_probe` twice, IDs `call_0` and
`call_1`. Both ran in the same stdio process. Relative to the first start,
the second handler started at +0.4 ms, and the handlers ended at +2.002 and +2.003 s.
The next POST at +2.024 s contained both `TEXT-pair1` and `TEXT-pair2`, in call
order. Enforce resource serialization in the daemon, including for two jobs
from the same session.

## Q9. The real orchestrator

On 2026-12-25 [e2e.py](../tests/compat/opencode/e2e.py) ran nine cases with
the same OpenCode and SDK versions, the installed `ai-orchestrator daemon`
and `ai-orchestrator mcp`, and the [example MCP settings](../examples/opencode.json).
The provider, GPU, LLM and backends were **simulated**. Each case had its own
home and Git project. Times comparing journal and provider use the wall clock.

**Catalog.** With `codemode: false`, the seven functions below appeared between
`grep` and `question` in the Q2 list. Sizes count only `function.parameters`
in compact UTF-8 JSON, 2,091 bytes together, 8,367 across all 19 tools.

| Function | Bytes |
| --- | ---: |
| `orchestrator_cancel_job` | 153 |
| `orchestrator_get_job_result` | 153 |
| `orchestrator_get_job_status` | 153 |
| `orchestrator_get_status` | 62 |
| `orchestrator_inspect_resources` | 62 |
| `orchestrator_list_backends` | 62 |
| `orchestrator_submit_job` | 1,446 |

`submit_job` had `strict: false`, required `capability` and `params`, and an
optional `backend`. The enum listed `image.generate` and `speech.synthesize`.
One object held both sets of parameters, including integer bounds and
`multipleOf: 16` for image sides. The description says which fields belong
together and which are required. The schema alone accepts a missing prompt
and mixed image and speech fields. This is a compact guide for a small
model. The daemon still has to validate the call. Model accuracy was not tested.

**Image.** The next provider request arrived 28 ms after `completed` (1.026 s
from `planned` to `completed`, including restoration). Its tool text was

```text
Job <id> (image.generate on mock-image): succeeded
Asked for: test pattern
SIMULATED: the output is test data from a mock backend, not a real result.
File: <path> (image/png, width 256, height 256)
If you have to look at it yourself, open this path with your file reading tool.
```

The line `Asked for:` repeats the beginning of the prompt. After three calls at once,
a real model was not sure which file belongs to which of them. The script took the
absolute path from that text and called `read`. The
model got `Image read successfully: <path> [image/png]` and a user message
with the same 45,982 PNG bytes as the file outside the project.

**Two calls.** The daemon accepted both jobs 1 ms apart. The second ran
while the LLM was away for the first: its journal, 0.72 s long, began and
ended within that of the first, 1.75 s, and the mock LLM was unloaded and
restored once. One follow-up contained both results in call order, with
distinct paths. It came 29 ms after the LLM was back.

**Interrupts and environment.** During `executing` with the LLM unloaded,
SIGINT to standalone `run` gave exit 130. The Q4 HTTP interrupt of a session
on `serve` returned 200 and the attached CLI exited 1. Neither sent a second
provider request. Both jobs ended `cancelled`, `llm: restored`, journal
`completed`, with the mock LLM loaded and no active job. No child required
forced cleanup. These cases used the in-process mock image backend.

In both cases a recorder immediately before `exec` of the MCP command saw
the exact private values of `HOME`, `XDG_RUNTIME_DIR`, `XDG_CONFIG_HOME`,
`XDG_STATE_HOME`, `XDG_DATA_HOME` and `XDG_CACHE_HOME`. No socket override
was needed.

**Errors.** Each tool string was `{"error":{"type":"tool.execution","message":"…"},"content":[]}`.
Here are the decoded messages in order for `broken-image`, width 7, omitted
prompt, absent daemon and a daemon killed with SIGKILL and restarted during
`executing`. Paths and job IDs are shortened.

```text
Job <id> (image.generate on broken-image): failed
Asked for: test pattern
SIMULATED: the output is test data from a mock backend, not a real result.
Error backend_crashed: broken-image ended unexpectedly: simulated crash

Error invalid_request: invalid parameters for image.generate: width: Input should be a multiple of 16

Error invalid_request: invalid parameters for image.generate: prompt: Field required

Error daemon_unavailable: the orchestrator does not answer at <socket>
Hint: Start it with `ai-orchestrator daemon`, using the same configuration file.

Job <id> (image.generate on mock-image): failed
Asked for: test pattern
SIMULATED: the output is test data from a mock backend, not a real result.
Error interrupted: the orchestrator stopped before this job had a result
```

Both parameter errors identified the field and created no job. The width
message gave only one constraint. The offline hint named the command to run.
The broken backend restored the mock LLM. After restart the outstanding call
reported a single interrupted job with `llm: restored`, with no resubmission.
The next provider request came 0.9 s after the recovery had written `completed`.
A fresh dry-run daemon starts with the mock LLM already loaded, so this case
does not measure waiting for a real reload.

## T3 Code

On 2026-12-25 with T3 Code 0.1.13, Muse-Glimmer 1.5 30B on Strata, and
[real pictures](backends/comfyui.md). The entry of [examples/opencode.json](../examples/opencode.json) was in
`~/.config/opencode/opencode.json`, the [skills](../examples/skills) in `~/.agents/skills`. Nothing was set in T3 Code
itself.

**It finds both.** T3 Code starts an `opencode serve` of its own for a conversation and ends it when nothing happens there
any more. So a new skill or a new version of the MCP adapter counts from the next one on.

| What was asked | Time to the answer |
| --- | --- |
| A picture, as the first message | 53 s without the skill, 67 s with it. The job took 26 and 24 s of that |
| Three versions of a picture, in one message | 95 s, of which 46 s for the three jobs. They shared one unload |
| "Make the sails blue", in the same conversation | 119 s, of which 42 s for the job and 48 s for looking at the picture twice |
| "A red sled next to the cabin", when the skill said not to look | 44 s, of which 26 s for the job |
| Two versions of a picture that was made before, in one message | 75 s, of which 52 s for the two jobs, and 23 of these for loading the LLM |
| Something else afterwards | 2 s |
| Three pictures in three conversations at the same moment, before jobs could share an unload | 127, 140 and 172 s. The LLM came back in between |

**Where the rest of the time goes:**

- **Reading the conversation again.** It begins with 15,300 tokens of instructions and tools, for which this LLM needs
  10 to 11 s. An unload loses all of it, so that comes back each time the LLM does.
- **Looking at pictures.** Strata's image encoder runs on the processor here and takes 24 s for each. What it has seen is
  lost with an unload as well. With two pictures in the conversation the LLM needed 51 s to look at them again before it
  could answer. So the skill for changes tells the model to open a picture only if it cannot know what is in it. That
  is worth about 50 of the 75 s between the blue sails and the red sled. For the rest, the LLM was loaded in 9 s and not
  in 25, and still had the conversation in memory. All this was before the engine was told to
  [keep what it has seen on the disk](strata-integration.md#looking-at-pictures-only-once). Now only the first look takes
  that long, and every other one 3 s.

**Attached pictures** can be changed. T3 Code stores them in `~/.t3/userdata/attachments` and tells the model the
path, and with this directory in `paths.input_dirs` the orchestrator accepts it.

**The skill has to be named in the tool.** In the first conversation the model saw both and called the tool straight
away, with a decent prompt of its own. Since the description of `submit_job` says which skill to load first, it did so
in 4 of 4 conversations here and in 10 of 10 with OpenCode alone. There it had done so before, too: 4 of 4.

**The wording decides.** Muse asked for a sled "standing upright" beside the cabin and in front of it. The editor painted
two red chairs, and with two other seeds one chair each. A sled "lying in the snow to the left of the cabin" and another one
"resting flat on the snow" came out right, each with both seeds. That is a rule in the skill now. Since the model does not
look at its results, it is also told not to claim that they are right.

**The call has to come last in the skill.** A version with the steps first and long rules after them made the model forget
the tool in 4 of 6 tries. Twice it even showed a picture that did not exist, with a path of its own invention. Now planning
comes first, then writing, then the call, and the example is the whole call. With that it called the tool every time, 42
of 42, asked directly through Strata's API with the skill as the answer of a tool. How long the prompts should
be was [measured as well](backends/comfyui.md#how-long-a-prompt-should-be).

**The picture appears in the answer** when the model writes a Markdown image with the absolute path of the file, also in
the app on the phone.
