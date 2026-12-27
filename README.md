# llama-server prompt cache for Hermes

Faster replies from [Hermes Agent](https://github.com/NousResearch/hermes-agent) running on your own
[llama-server](https://github.com/ggml-org/llama.cpp), especially on small machines with hybrid
models (Qwen 3.5/4 A3B and similar). The plugin keeps a library of each agent's prompt start saved
on the server and loads it back when a conversation starts, so the model never has to read the same
10-30K tokens of instructions and tools twice.

| A new conversation, after another job used the model (Jetson Orin, Qwen4-35B-A3B, 10,856-token start) | Tokens processed | Time to answer |
| --- | --- | --- |
| Without the plugin | 10,869 | 18 s |
| With the plugin | 13 | 0.4 s |

## Why this matters

### What the KV cache is

Before a language model can write a reply, it has to read the whole prompt: the system prompt, the
descriptions of every tool, and the conversation so far. Reading means running every token through
every layer of the model, and each attention layer leaves behind a key and a value per token: what
later tokens look back at. That store of keys and values is the **KV cache**. It's what lets the
model write each new word without rereading everything before it.

Reading a prompt is the slow part on small hardware. A Jetson-class board reads a few hundred tokens
a second and writes about fifty, so a 13,000-token prompt costs 20-40 seconds before the first word,
while the reply itself takes a second or two.

The good news is that most of the prompt doesn't change. An agent's system prompt and tools are the
same in every conversation; only the conversation differs. llama-server keeps each slot's KV cache
after a request, and when the next request starts with the same tokens it skips straight to the new
part. When that works, a new conversation costs only what was said: a fraction of a second.

### Why it often doesn't

- **Hermes rebuilds the system prompt for every session**, and its end changes: memory notes, the
  skills index, the date. One changed byte early in the prompt and everything after it has to be
  read again.
- **Slots are shared.** A background job (memory, titles, a cron job) or another agent that runs in
  the same slot replaces its cache with its own prompt. The next conversation starts from nothing.
- **Hybrid models can't step back.** Models such as Qwen 3.5/4 A3B mix attention layers with
  recurrent layers. A recurrent layer keeps one running state that only moves forward; it can't be
  trimmed back to "the end of the system prompt" the way a KV cache can. llama-server works around
  this with **checkpoints**, saved copies of that state at points in the prompt (32 per slot by
  default, about 60 MB each on Qwen4-35B-A3B). A new conversation can only resume from a checkpoint
  taken exactly where it diverges from the last one. Checkpoints are thrown out oldest first, so a
  long conversation full of tool calls pushes out the very one every new conversation needs.

On a desktop GPU this is an annoyance. On a small machine it's the difference between a voice
assistant that answers in under a second and one that goes quiet for half a minute.

### What this plugin does about it

1. **A byte-stable start.** The changing end of Hermes' system prompt moves into a context message of
   its own, before the conversation's first message, and the tools are sorted by name. The date line
   ("Conversation started: ...") gets a small message of its own after that, so a new day doesn't
   change the start; it costs about 25 tokens instead (`drop_date` leaves it out altogether, for
   platforms that put the date on every message). The model sees the same text, and the start is
   now identical every time.
2. **A library of saved starts.** Each agent's start is saved on the server once (llama-server can
   write a slot's whole state, KV cache and recurrent state, to a file). When a conversation starts
   in a slot that something else has used since, its start is loaded back from the file in
   0.2-0.5 s instead of being read again. However the slot was used in between, only the new
   conversation is processed.
3. **Reading from disk only when it helps.** A conversation that simply carries on is left to
   llama-server: nothing is loaded or saved. When the same agent starts a new conversation in its own
   slot after a short one, llama-server still has its checkpoint at the end of the start and resumes
   from it, so again nothing is loaded. The plugin loads a snapshot only when another agent or job
   has used the slot, the last conversation was long enough that llama-server may have dropped that
   checkpoint, or llama-server turned out not to have it. Writes are rarer still: once per distinct
   start, never on an ordinary conversation.
4. **Read once, saved straight after.** A start the library doesn't have is read by llama-server
   with the conversation's first request, as it would be anyway, and the slot is saved right after
   that request. llama-server checkpoints the message boundaries as it reads, so the saved file
   serves any later conversation with the same start: nothing is read twice.
5. **Every agent keeps its own start.** Each agent (a profile on a platform: `voice/discord`,
   `default/telegram`) keeps exactly one saved start, its newest. When its tools, skills or system
   prompt change, the new start overwrites that agent's own file, so agents never compete for files
   and nothing stale lingers. A safety cap (`max_snapshots`, 16) only guards against a flood of
   one-off agents: if it's ever reached, the agent unused for longest gives up its file, never one
   marked keep. Subagents (`delegate_task`) and cron jobs are never saved: their prompts are one-offs.
6. **A conversation survives another agent.** When another agent's message is about to land on a
   slot holding a long conversation (two people sharing a slot, say), that conversation is saved
   first. Its next message loads it back and only the new words are read: 0.8 s instead of reading
   the whole conversation again. Short conversations aren't saved; they're quick to read again.
7. **Ready before you ask.** Each slot has a home agent: the main agent that used it last. When
   something else has used the slot (a background task such as titling a chat, a subagent, another
   program) and it has been quiet for 20 seconds, the home agent's start is loaded back, so its next
   conversation continues from the slot with no load at all. Other plugins can ask for this straight
   away when they know a conversation is over (a smart-speaker plugin calls it on hang-up). Hermes'
   own `on_session_end` isn't used for this: it arrives after every reply, not at the end of a
   conversation, and reloading then would throw the conversation out of the slot. An agent that asks for this is kept
   automatically: its saved start is never taken by the safety cap, and it stays its slot's home
   when another agent borrows the slot.

Everything is decided per request and fails safe: if anything goes wrong, the request goes ahead
exactly as it would have without the plugin.

## Install

No dependencies beyond Python's standard library. Hermes keeps each agent (profile) separate: the
default agent lives in `~/.hermes`, a named one such as `voice` in `~/.hermes/profiles/voice`. Link
the plugin into each agent that uses llama-server; they share one library.

```bash
git clone https://github.com/JesseCake/hermes_llama_cache ~/hermes_llama_cache

# default agent
mkdir -p ~/.hermes/plugins
ln -s ~/hermes_llama_cache ~/.hermes/plugins/llama-cache
hermes plugins enable llama-cache

# a named agent, e.g. "voice"
mkdir -p ~/.hermes/profiles/voice/plugins
ln -s ~/hermes_llama_cache ~/.hermes/profiles/voice/plugins/llama-cache
hermes -p voice plugins enable llama-cache

hermes gateway restart          # if you run the gateway
```

Use `~` or a full path in the link: a relative one is resolved from inside `plugins/` and breaks.
Updating is `cd ~/hermes_llama_cache && git pull` and a gateway restart.

Then set up the server and pin each agent to a slot, below.

## Setting up llama-server

The plugin needs two things from the server: somewhere to save slots (`--slot-save-path`), and
requests pinned to a slot, so it knows where each conversation lives.

### Save slots to disk

Add `--slot-save-path` with a folder on the server's disk:

```bash
mkdir -p ~/llama-slots
llama-server -m model.gguf ... --slot-save-path ~/llama-slots
```

Snapshots are about 25-30 KB per token on Qwen 3.5/4 A3B models (a 12,700-token start saves as
290-360 MB). Saving and loading takes under a second from an SSD. The plugin only ever uses a fixed
set of names and overwrites them in turn, so nothing piles up; nothing else in the folder is touched:

| Files | How many | Size each | Overwritten when |
| --- | --- | --- | --- |
| `hermes-llama-cache-0.bin` ... | one per agent, at most `max_snapshots` (16) | the start, 250-400 MB | the agent's start changes: its own file is reused |
| `hermes-llama-cache-park-0.bin` ... | up to `park_files` (2) | the whole conversation: 0.6-1 GB for 15-45K tokens | all are in use: the oldest goes |

So with the defaults the folder levels off at a few GB, more if very long conversations get saved.

### Example: a RAM-limited board

A board with about 14 GB of memory shared between CPU and GPU (a Jetson-class device), running
Qwen4-35B-A3B at a 2-bit quantisation with two slots, one for a voice assistant and one for
everything else:

```bash
./llama.cpp/build/bin/llama-server \
  -m ~/models/qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  -ngl 99 -fa on \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  -c 196608 --parallel 2 \
  -ctk q4_0 -ctv q4_0 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 0.0.0.0 --port 8080 \
  --mmproj ~/models/qwen4/mmproj-F16.gguf \
  --cache-ram 0 \
  --slot-save-path ~/llama-slots
```

| Option | Why |
| --- | --- |
| `-ngl 99` | Every layer on the GPU |
| `-fa on` | Flash attention: faster, and needed for a quantised KV cache |
| `--load-mode mmap` | Map the model file instead of copying it into memory, so the OS can page it |
| `--lazy-mode on`, `-ot per_layer_token_embd=CPU` | Keep the large per-layer embedding table on the CPU side and read its rows from disk on demand, instead of holding it all in memory |
| `-c 196608 --parallel 2` | Two slots of 98,304 tokens each: long conversations fit, and two agents can work at once |
| `-ctk q4_0 -ctv q4_0` | A 4-bit KV cache: a quarter of the memory of the default, for a small loss of precision |
| `--temp ... --min-p ...` | The model's recommended sampling settings |
| `--host 0.0.0.0` | Reachable from the machine running Hermes. Only do this on a network you trust: llama-server has no authentication unless you add `--api-key` |
| `--mmproj` | The vision projector, so the agent can look at images |
| `--cache-ram 0` | Turns off llama-server's own copy of old prompts in system RAM. On a board with no memory to spare it only adds pressure; this plugin keeps starts on disk instead |
| `--slot-save-path` | Lets the plugin save and load slots |

On a machine with more memory you can leave out the memory-saving options:

```bash
llama-server -m model.gguf -ngl 99 -fa on -c 131072 --parallel 2 \
  --host 0.0.0.0 --port 8080 --slot-save-path ~/llama-slots
```

To keep the server running after you log out, start it in `screen` or `tmux`, or as a systemd
service.

### Behind llama-swap

[llama-swap](https://github.com/mostlygeek/llama-swap) routes requests by model name, but not
`/slots`, which this plugin needs to save and load. Point Hermes at the model's direct path instead,
`/upstream/<model>/v1`, where every llama-server endpoint passes straight through:

```yaml
custom_providers:
  - name: local
    base_url: http://llama-host:8080/upstream/qwen-local/v1
    model: qwen-local
```

Give the llama-server command in llama-swap's config `--alias qwen-local` (the same name), so
`/v1/models` reports it under that name and Hermes finds its context size. Any request to an
upstream path loads that model, swapping out another in the same group, so the plugin's own work
(keeping slots primed, reloading after a conversation) first asks llama-swap's `/running` and does
nothing while another model is loaded. To have the model loaded at startup, add it under
`hooks: on_startup: preload:` in llama-swap's config.

### Pin each agent to a slot

In each agent's `config.yaml`, give the provider an `id_slot` in its `extra_body`. Agents that talk a
lot (a voice assistant) are best given a slot of their own; quieter ones can share.

```yaml
custom_providers:
  - name: local
    base_url: http://llama-host:8080/v1
    extra_body:
      id_slot: 0
      cache_prompt: true
```

Requests without an `id_slot` are left alone (the byte-stable start still helps them). Pinning also
stops an unpinned agent landing in another agent's slot and wiping its cache.

Hermes' background tasks (titles, compression, memory, vision, approvals...) are best sent to a
*different* slot from the agent's own, so they can't wipe a conversation in progress. With two slots,
cross them over: agents on slot 0 send their background tasks to slot 1 and the other way round,
`auxiliary.<task>.extra_body.id_slot: 1` in each task's entry of that agent's `config.yaml`. These
tasks don't pass through the plugin, but it notices when one has used a slot and loads the right
start before the next request there.

Better still is a slot just for them, which costs little when the slots share one pool:

```bash
  -c 131072 --parallel 3 --kv-unified --kv-unified-per-slot 112640
```

| Slot | Who uses it |
| --- | --- |
| 0 | Every agent's background tasks |
| 1 | Chats |
| 2 | The voice assistant |

llama-server empties the lowest-numbered idle slot first when the pool is full, so give the agent that
must always be ready the highest number. A cap per slot a little below the pool (here 18K) leaves room
for that agent's start beside the longest chat.

## Settings

All optional, in an agent's `config.yaml`:

```yaml
llama_cache:
  enabled: true          # false turns it off for this agent
  starts_per_agent: 1    # saved starts each agent keeps; a new start replaces its oldest
  max_snapshots: 16      # safety cap per server; at the cap the agent unused longest gives up its file
  keep: false            # true (or a list of platforms, e.g. [discord]): never give up this agent's
                         # start at the cap, and keep it as its slot's home. Agents whose plugin
                         # reloads their start after each conversation are kept automatically
  skip_platforms: [subagent, cron]  # never saved or parked: their prompts are one-offs
  prime_idle_seconds: 20 # load a slot's home agent back this long after something else used the
                         # slot and went quiet (0 turns this off)
  half_life_hours: 24    # how fast freshness fades (shown by status; breaks ties at the cap)
  save_after_seen: 1     # save a new start after its 1st request (2: wait for a 2nd sighting)
  checkpoint_calls: 8    # after fewer model calls than this, trust llama-server's own checkpoint
                         # (keep it well under --ctx-checkpoints, default 32; 0 always loads)
  park_min_tokens: 3000  # save a conversation before another agent takes its slot, if it has at
                         # least this many tokens beyond the start
  park_files: 2          # reused files for those conversations (0 turns this off); use the same
                         # value in every agent, as the files are shared
  save_for_side_jobs: false # true: also save it before one of Hermes' background tasks takes its slot
                         # (slow: see "How it works"; a slot just for those tasks is better)
  drop_date: false       # true (or a list of platforms, e.g. [supernova_intercom]): leave Hermes'
                         # "Conversation started" date out, for platforms that stamp the date and
                         # time on every message themselves. A saved start then resumes from the
                         # conversation's first message on any day, not only the day it was saved
```

Settings are re-read every 30 seconds, so changes need no restart.

## Commands

```bash
hermes llama-cache status    # the saved starts, freshest first: agent, size, freshness, loads, last use, keep
hermes llama-cache clear     # forget them all; the files on the server are reused as new ones are saved
```

```
llama-cache: 1 saved start per agent, a safety cap of 16 per server; kept in this profile: none; never saved: subagent, cron; home agents primed after 20 s

http://llama-host:8080: 3 saved, 1 seen once
  voice/discord                 12,705 tokens    331 MB  freshness  6.12    41 loads  last 3m ago  hermes-llama-cache-0.bin  keep
  default/telegram              14,210 tokens    368 MB  freshness  2.40    12 loads  last 1h ago  hermes-llama-cache-1.bin
  research/cli                   9,877 tokens    256 MB  freshness  0.71     2 loads  last 9h ago  hermes-llama-cache-2.bin
```

## How it works

Before every request an agent sends to a pinned slot:

1. **Does it continue the slot's conversation?** Its messages are the previous request's messages
   plus new ones, and the slot's last task (from `/slots`) is that request's: nothing else has run
   there since. Then nothing is done; llama-server carries on from its own cache (`continue`).
2. **Was this conversation saved when another agent took the slot?** Load it back (`unparked`); see
   below. If the slot now holds a different agent's long conversation, that one is saved first.
3. **Otherwise, the start is fingerprinted.** The start is the system prompt, the tools and the
   context message. It's rendered by the server's own chat template (`/apply-template`), twice with
   different stand-in first messages; the text both share, cut before the stand-in's header, is the
   start. `/tokenize` must confirm its tokens are exactly the first tokens of the full prompt, or
   nothing is cached. The fingerprint also covers the server's setup: the model file, the build,
   the context per slot, the number of slots and speculative decoding (an MTP draft context changes
   what a slot holds). A snapshot is never loaded into a different setup. When the setup changes,
   for example llama-server restarted with a smaller `-c` or with MTP on, the plugin notices before
   any load and forgets every saved start, parked conversation and slot record from the old one at
   once; each start is read in full once more and saved again. The files are reused.
4. **Can llama-server resume by itself?** The same agent's last request ran on this slot, nothing
   else has run there since, its opening (start and date) was the same, and fewer than
   `checkpoint_calls` model calls have run since the slot last held just the start. Then
   llama-server still has its checkpoint at the end of the start: nothing is loaded (`resumed`).
   Afterwards the reply's cached-token count is checked: if llama-server didn't in fact reuse the
   start, the slot isn't trusted again until it has been loaded.
5. **In the library:** `/slots/{id}?action=restore` loads it, and the request carries on from there.
6. **Not in the library:** the request goes ahead (`new`) and llama-server reads the whole prompt, start
   included. Right after it, if nothing else has run on the slot since (same job number, and the
   slot's last prompt is ours), the slot is saved with `/slots/{id}?action=save`. The start had to be
   read for that request anyway, so saving costs only the write, about a second.

**The slot record.** For each slot the plugin keeps what it last put there: which saved start, which
agent and conversation, how long it is, how many calls since a load, and llama-server's job number
at the time. It's written to the index after every request, so after a Hermes restart the plugin
still knows what each slot holds and decides before the request, not after a slow reread.

**Several agents, one slot.** The plugins don't need to know about each other. llama-server numbers
every job it runs, and `/slots` reports each slot's latest. After each of its requests the plugin
notes that number; if it has moved by the next request, something else used the slot (another
agent, a background job, another program altogether) and the slot isn't trusted. Agents in one
Hermes gateway share the plugin's notes, and requests to one slot are taken one at a time.

**A slot emptied to make room.** With a shared pool (`--kv-unified`) llama-server clears an idle slot
when the pool is full, lowest slot number first. The job number doesn't change, but the slot's token
count drops to 0, so the plugin checks both. It doesn't load the start straight back, which would push
out whoever needed the room: `ensure_start` (a speaker waking) or the agent's next request does.
Give the agent that must always be ready the highest slot number.

llama-server clears idle slots for a request, but not for a load, which just fails when the pool is
full. The plugin then empties idle slots itself until the load fits: slots no agent lives in (background
tasks) first, then other agents' (a long conversation is saved first), never a kept agent's or a busy
one. If there's still no room, the saved start is kept and the request reads its prompt as usual.

**A conversation interrupted by another agent.** Before another agent's request runs on a slot,
if the slot still holds a different agent's conversation (nothing else has run there since) with
at least `park_min_tokens` beyond its start, that conversation is saved to one of `park_files`
reused files (`hermes-llama-cache-park-N.bin`). A save holds the whole slot, start included, so it's
about the size of the conversation's context: 640 MB for a 15,000-token conversation on a hybrid
model. The conversation's next request loads it back (`unparked`) and carries straight on. Each saved
conversation is used once, kept at most 6 hours, and kept only in memory, so after a restart the
conversation falls back to loading its start. 

Hermes' side jobs (titles, memory, compression, plugins' own calls) can be covered too, with
`save_for_side_jobs: true` in `llama_cache` (off by default: a long chat's save can hold more than 1 GB
of checkpoints and keeps llama-server busy for seconds). Better, give them a slot of their own. Hermes tells the
plugin just before it sends one (the `pre_auxiliary_call` hook) and waits while the conversation in that
job's slot is saved. It works for jobs with an `id_slot`; still, send them to the slot you mind least.

**A request that parts from the conversation near its end.** Hermes' background review, a retry or a
trimmed turn repeats most of the conversation in the slot, then differs. llama-server goes back to its
nearest checkpoint by itself, so nothing is loaded (`branched`): loading the bare start would throw
the conversation away. It must share at least half the slot's messages, and the reply's cached-token
count is checked afterwards, as in step 4.

After a conversation ends, `reload_last_start(platform)` loads that platform's last start back into
its slot in the background, unless the slot is busy, or llama-server can resume by itself (step 3)
and the load would be wasted. The slot is then marked as holding it, so the next conversation's
first request goes straight through (`preloaded`); if anything ran on the slot in between, or the
start has changed, it falls back to the steps above.

When a conversation is about to start (a call answered, a speaker woken), `ensure_start(platform)`
checks the slot holds that platform's start and, if not, loads it straight away in the background,
so it's ready before the first request; a request that arrives mid-load waits for it rather than
starting again. Which start each platform used last is kept in the index, so this works after a
restart too. Other plugins can call both:

```python
import sys
for module in list(sys.modules.values()):
    if getattr(module, "__name__", "").endswith(".cache") and hasattr(module, "ensure_start"):
        module.ensure_start("my_platform")        # a conversation on my_platform is starting
        module.reload_last_start("my_platform")   # after a conversation on my_platform ends
```

The library's index (which start is in which file, its freshness and use, and the slot records)
is a JSON file on the Hermes machine, `~/.cache/hermes-llama-cache/index.json`, shared by every agent and the command and
locked while it's changed. llama-server can't delete saved files, so a fixed set of names is reused.

## Troubleshooting

Log lines are in each agent's `logs/agent.log`, all starting `llama-cache:`.

| You see | Fix |
| --- | --- |
| No `llama-cache:` lines at all | `hermes plugins list` (with `-p <agent>`) should show `llama-cache` enabled; restart the gateway after enabling. Check the agent's provider has an `id_slot` |
| `off for http://...: llama-server won't save slots` | Start llama-server with `--slot-save-path DIR` |
| `off for http://...: no llama-server slots endpoint` | The provider isn't llama-server, or it was started with `--no-slots` |
| `reloaded the start of ... ready for the next conversation` | A long conversation ended and its start went back into the slot: the next one starts instantly. Nothing to fix |
| `side job T needs slot N; saved X's conversation` | A background job was about to overwrite a long conversation. It comes back at its next message. Nothing to fix |
| `another agent needs slot N; saved X's conversation` | Two agents share a slot and took turns. The conversation will come back in under a second. Frequent? Give each agent its own slot |
| `slot N for X: ...` | One line per request saying what the plugin did: `loaded the saved start`, `the slot still holds this start`, `a start the library doesn't have` (read now, saved straight after)... A conversation carrying on is logged only at debug level |
| `slot N is busy again` / `slot N moved on` / `last prompt was ... tokens`, then `saving X's start at its next request` | The save after a new start didn't find a quiet moment; it's made before the same conversation's next request instead. If the conversation ends first, the start is saved after its next use |
| `llama-server no longer had this start in slot N` | llama-server had dropped its checkpoint sooner than expected; the next conversation loads the start. If it's frequent, lower `checkpoint_calls` |
| `couldn't load hermes-llama-cache-N.bin (...)`, then normal again | The file was missing or from an old server; the plugin forgot it and saves the start again after its next use. Normal after changing model or llama.cpp build |
| `llama-server at ... now runs a different setup (...)` | llama-server was restarted with other settings (context, slots, speculative decoding), a new model or a new build. Everything saved before was forgotten, since it can't be loaded; each agent's next conversation reads its start once and saves it again |
| `couldn't load hermes-llama-cache-N.bin (...); dropping it from the library` | llama-server refused one file (changed or damaged). It's forgotten and the start is read in full instead |
| `prompt start changed (system prompt) for ...` | The agent's start differs from last time, so it's read in full once and saved right after. Normal once after a restart, or a settings, skills or memory-note change. On every conversation means something puts per-conversation text in the system prompt: check that `privacy.redact_pii` is on and that no plugin adds per-session text |
| Still slow on the first message after a quiet spell | `hermes llama-cache status`: if the agent isn't listed, the safety cap was reached (raise `max_snapshots`, or set `keep: true` for that agent), or it changed since (a skill or instruction edit, a Hermes update that changed bundled skills): the next message saves it again |
| Every request of a conversation says `loaded the saved start` | Something else is using the slot between turns (another agent or a background task). Give the busy agent its own slot, or move background tasks to the shared one |
| The server's disk fills up | Lower `max_snapshots` or `park_files`. Files past the new limit are no longer used but stay: delete them by hand in the slot folder (`hermes-llama-cache-N.bin`, `-park-N.bin`), then `hermes llama-cache clear` |
| Out of memory on the server | The plugin uses no server memory beyond the slots you already have. If memory is tight, keep `--cache-ram 0` and a quantised KV cache, as in the example |

## Files

| File | What |
| --- | --- |
| `__init__.py` | Registers the request middleware, the after-request and session-end hooks, and the command |
| `prefix.py` | Moves the changing end of the system prompt into its own message (and the date into another), sorts the tools |
| `cache.py` | The decision before each request (continue, resume, load, save after), the slot records, saving and loading conversations, reloading after a conversation |
| `library.py` | The index: snapshots, freshness, each agent's file, the cap, and what each slot holds |
| `llama.py` | The llama-server calls: slots, save and restore, rendering and tokenizing the start |
| `cli.py` | `hermes llama-cache status` and `clear` |
| `tests/` | `python -m pytest tests` (needs pytest only) |

Needs Linux or macOS (the index lock uses `fcntl`).

## Licence

MIT: see [LICENSE](LICENSE).
