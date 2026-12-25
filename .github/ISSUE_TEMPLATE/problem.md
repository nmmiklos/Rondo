---
name: Something does not work
about: A job failed, the LLM did not come back, or the documentation is wrong
---

**What did you do, what happened, and what did you expect?**


**Versions**
<!-- Linux distribution, graphics card, `python3 --version`, LLM server, client, and the commit of this repository -->


**What the orchestrator says**
<!--
`ai-orchestrator status` and, for a job, `ai-orchestrator journal JOB_ID`.

Please look through it before you send it. The journal contains no prompts, but it does contain names of files and
directories, and what other programs have said. `ai-orchestrator job JOB_ID` and the files in `logs/` can contain prompts.
-->

```text

```

<!--
Is the LLM still missing? `ai-orchestrator recover` tries again to load it.
A security problem? Please report it as described in SECURITY.md, and not here.
-->
