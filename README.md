# hermes_llama_cache

Faster prompts for [Hermes Agent](https://github.com/NousResearch/hermes-agent) on
[llama-server](https://github.com/ggml-org/llama.cpp), for small machines running hybrid models
(Qwen 3.5/4 A3B and similar).

Every conversation an agent starts begins with the same long prompt: its system prompt and tools,
often 10-30K tokens. llama-server can reuse that from its cache, but on a hybrid model only from a
saved state, and it keeps a limited number of those per slot. A long conversation, a background job
or another agent on the same slot pushes the useful one out, and the next conversation processes the
whole start again: 20 s to a minute on a Jetson before the first word.

This plugin keeps a library of those starts saved on the server, and loads the right one back into
the slot whenever a conversation starts:

| Measured on a Jetson Orin, Qwen4-35B-A3B, 10,856-token start | New tokens processed | Time |
| --- | --- | --- |
| New conversation after another job used the slot, without the plugin | 10,869 | 18 s |
| The same, with the plugin (load 0.2-0.3 s) | 13 | 0.4 s |

## What it does

1. **A byte-stable start.** Hermes rebuilds the system prompt for every session, and its end
   changes often (memory notes, the skills index, the date). The plugin moves that changing tail into
   a context message of its own, before the conversation's first message, and sorts the tools by
   name. The start is then identical every time; the model sees the same text.
2. **A fingerprint per start.** Before a request, the start (system prompt, tools, context message)
   is rendered by the server's own template and fingerprinted with the model, the server build and
   the context size.
3. **Continue, load or save.**
   - The request continues the conversation the slot last ran (and nothing else used the slot
     since): nothing to do, llama-server resumes on its own.
   - Otherwise, if the library has the start, its snapshot is loaded into the slot first (0.2-0.5 s),
     and only the conversation is processed.
   - A start the library doesn't have is counted. The second time it's seen, it's processed alone and
     saved, then the request carries on from it: no extra processing, since the start had to be
     processed for that request anyway. Something that runs once never takes a place.
4. **Freshness.** Each snapshot's freshness goes up by 1 every time it's loaded and halves every day
   (by default). When the library is full, the least fresh snapshot is overwritten. What's used
   daily stays; a one-off fades out.

Every failure falls back to the normal request: the plugin can only make things faster. It only acts
on requests pinned to a slot on a llama-server; everything else passes through untouched (the stable
start still helps any provider with a prompt cache).

## Install

1. Start llama-server with somewhere to save slots (and keep your other options):

   ```bash
   llama-server -m model.gguf --parallel 2 ... --slot-save-path /home/me/llama-slots
   ```

   Each snapshot is about 25-30 KB per token on a Qwen 3.5/4 A3B model (a 13K-token start is about
   400 MB), so 8 snapshots need a few GB of disk.
2. Pin each agent to a slot in its provider's `extra_body` (in the profile's `config.yaml`), so its
   conversations have a home:

   ```yaml
   custom_providers:
     - name: local
       base_url: http://llama-host:8080/v1
       extra_body:
         id_slot: 0
         cache_prompt: true
   ```
3. Install the plugin in each profile that uses llama-server and enable it:

   ```bash
   git clone https://github.com/JesseCake/hermes_llama_cache ~/hermes_llama_cache
   ln -s ~/hermes_llama_cache ~/.hermes/plugins/llama-cache                       # default profile
   ln -s ~/hermes_llama_cache ~/.hermes/profiles/<profile>/plugins/llama-cache    # other profiles
   hermes plugins enable llama-cache            # per profile: hermes -p <profile> plugins enable llama-cache
   ```
4. Restart the gateway.

## Settings

Optional, in a profile's `config.yaml`:

```yaml
llama_cache:
  enabled: true          # false turns it off for this profile
  max_snapshots: 8       # per server; the least fresh is overwritten when full
  half_life_hours: 24    # how fast freshness fades
  save_after_seen: 2     # save a new start on its 2nd sighting
```

## Commands

```bash
hermes llama-cache status    # saved starts, freshest first: agent, size, freshness, loads, last use
hermes llama-cache clear     # forget them all (the server's files are reused as new ones are saved)
```

## How it works

- llama-server's `/slots/{id}?action=save|restore` writes a slot's whole state (attention cache and
  the hybrid model's recurrent state) to a file in `--slot-save-path` and loads it back. A loaded
  start behaves exactly like a freshly processed one.
- The start is cut where the conversation's first message would begin: the plugin renders the
  messages twice through `/apply-template` with different stand-in first messages, takes what both
  share, and cuts before the stand-in's header. `/tokenize` must confirm the cut's tokens are the
  first tokens of the full prompt, or nothing is cached.
- Whether a request continues the slot is decided from its messages (the previous request's messages
  followed by new ones) and the slot's last task id from `/slots`: if another task ran since, the slot
  no longer holds this conversation.
- The server can't delete saved files, so a fixed set of names (`hermes-llama-cache-0.bin` ...) is
  reused. The index (which start is in which file, and how fresh) is kept on the Hermes machine in
  `~/.cache/hermes-llama-cache/index.json`, shared by every profile and the command.

## Log lines

In the profile's `logs/agent.log`:

- `llama-cache: loaded the saved start of voice/supernova_satellite (12,705 tokens) into slot 1 in 0.31 s`
- `llama-cache: saved the start of default/telegram (...)`, with `replacing ...` when the library was full
- `llama-cache: prompt start changed (system prompt) for voice/...`: the start is different from last
  time, so it's processed (and, on its second sighting, saved) again. Once after a restart, a
  settings change or at midnight (the date) is normal.
- `llama-cache: off for http://...: ...`: the server can't save slots (start it with
  `--slot-save-path`).

## Development

```bash
python -m pytest tests
```

## Licence

MIT, see [LICENSE](LICENSE).
