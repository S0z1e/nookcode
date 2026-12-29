# Videos

The harness can send videos to a model that declares video input
(`"input": ["text", "image", "video"]` or `["text", "video"]` in the config).
Only `api: "chat"` (OpenAI Chat Completions) serializes video content; the
other API shapes refuse newly attached videos with a clear error before any
network request rather than dropping them or treating them as text. Config
validation rejects `"video"` input on a model whose effective `api` is not
`"chat"` at load time. If `-api` or `OPENAI_API_MODE` switches the running
client to another API, `-video`, `/video` and `attach_video` refuse the
attachment.

Three ways in:
- `-video <path>` (repeatable) attaches videos to the first turn,
  in `-p` or the REPL.
- `/video <path>` in the REPL attaches to your next message
  (`/video` alone lists what is attached).
- From a GUI, send the `attach_video` RPC request (see [rpc](rpc.md)).

Supported extensions and MIME types:
- `.mp4`, `.m4v` → `video/mp4`
- `.mov` → `video/quicktime`
- `.webm` → `video/webm`

Container headers are checked on attach (`ftyp` for MP4/M4V/MOV, `ftyp`/`moov`/`mdat`
variants for MOV, EBML magic for WebM). On the Chat Completions wire each video
is sent as a `video_url` content part whose URL is a base64 data URI, never an
`image_url` part:

```json
{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,<...>"}}
```

One video is capped at 50 MiB (`MaxVideoBytes`), at most four videos per message
(`MaxVideosPerMessage`). Sessions store a SHA-256 digest, media type and origin
path in `videos` on the user message; video bytes are saved separately in private,
immutable blobs under `~/.nook/blobs/video-sha256/` (separate from image blobs so
image pruning never touches them). Resuming loads bytes from those blobs only,
never re-reading the origin path; missing or corrupt blobs are reported to the
model as `[Video unavailable: ...]` text. A model without `"video"` in its `input`
refuses the attach with an error that says what to add, and RPC never falls back
to `attach_file` for videos.

Videos count toward the context budget like images, and each model request is
capped at 100 MiB (`llm.MaxRequestVideoBytes`) of raw video bytes across all
carried messages. The cap is checked when attaching a video and again before
every model request.
Attaching a video rejects the candidate only when the pending queue plus the
candidate would exceed the cap; historical videos are left to the request-time
fitter. If a request's carried videos exceed the cap (for example after
resuming an older session or once enough video turns accumulate), the request
view replaces the oldest historical videos with
`[video omitted: request video byte limit exceeded]` without running a summary
compaction just for video bytes, so text history is preserved and normal
context-budget compaction still runs when the text context needs it. The
current turn's videos are never omitted, and an over-cap current turn is
refused with a clear error before any network call. Videos whose blob is
missing (`Data == ""`) are sent as text and do not count toward the cap.
When the active model or API cannot accept video input, the per-request view
replaces historical videos with
`[video omitted: <path>: active model does not support video input]` text while
the session keeps the original `videos` metadata and blobs, so switching back
to a video-capable chat model sends them again. Compaction and checkpoints
summarize videos with short `[video: <path>]` references (never base64) and
hydrate retained videos from the blob store; resumed sessions reuse an
in-memory cache keyed by path and content digest.

## RPC interface (file paths, not base64 JSON)

- `attach_video` `{"path":"/abs/or/workspace-relative/clip.mp4"}` →
  `{"attached":true,"path":"...","media_type":"video/mp4","bytes":N}`.
  Queues the video for the next turn, like `/video` in the REPL. Relative paths
  resolve against `-root`; absolute paths outside `-root` are allowed.
  The RPC JSON frame carries only the path string, so even large videos stay
  well under the 4 MiB RPC input frame limit.
- `list_pending_videos` `{}` → `{"videos":[{"path":"...","media_type":"...","bytes":N}]}`.
- Then send `prompt` as usual; queued videos are attached to that user turn and
  cleared once the turn starts.
