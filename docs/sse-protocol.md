# Server-Sent Events

Open a streaming POST to `/api/v1/generate/stream` with the same JSON as collected generation. Each frame uses `event:` and one JSON `data:` line followed by a blank line.

```text
event: token
data: {"request_id":"local-id","sequence":1,"position":0,"token_id":42,"text_delta":" example"}
```

After admission, `started` supplies the request ID with sequence zero. Each `token` event carries a committed ID, zero-based output position, and incremental text. Byte-level sequences can yield an empty delta. A successful stream emits `metrics` and one `completed` frame. Append its trailing `text_delta` to the token deltas to reconstruct the collected text. The completed frame also contains the collected response fields. A cancelled or failed active stream emits a single corresponding terminal frame when the transport is writable. Pre-admission rejections are ordinary JSON HTTP errors.

The request registry is bounded and request IDs expire at worker completion. Send an empty POST to `/api/v1/requests/{request_id}/cancel` to cancel. A transport disconnect cooperatively signals the worker. An executing CUDA operation can finish before cancellation is observed. The server releases cache ownership and admission when the worker exits. [API](api.md)
