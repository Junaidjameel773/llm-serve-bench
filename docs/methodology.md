# Methodology

What the numbers of llm-serve-bench mean, how they are measured, and what they cannot tell you.

## Metrics

All times are measured by the client, with a monotonic clock. Only successful requests count towards latency and
throughput. A request fails if the server answers with an error status, the connection breaks, no data arrives for
`--timeout` seconds, or the stream reports an error, has no content or ends before `[DONE]`.

| Metric | Definition |
| --- | --- |
| TTFT | Time from sending the request to the first chunk with content. Empty role chunks are ignored. Includes connecting, if no open connection can be reused, and any time the request waits in the server's queue |
| Total time | Time from sending the request to the end of the stream |
| Output tokens | Taken from the server's `usage` data, or the number of content chunks if it sends none |
| Inter-token latency | Per request: time between the first and last content chunk, divided by output tokens minus one |
| Decode speed | The inverse of inter-token latency, for one request. Shown by `probe` |
| Duration | Wall-clock time from the start of the first request to the end of the last one, including failed requests |
| Request rate | Successful requests divided by the duration |
| Output speed | Output tokens of all successful requests divided by the duration |
| Error rate | Failed requests divided by all requests |
| Cost per 1M output tokens | GPU price per hour, divided by the output tokens that the output speed gives in one hour, times one million |

**Percentiles.** p50, p95 and p99 are taken over successful requests and interpolated between the closest values.
With few requests, p95 and p99 are close to the slowest one.

**Inter-token latency** uses the token count, because servers may pack several tokens into one chunk. It is an average
within each request, so its p95 describes slow requests and not single pauses. The gaps between chunks are saved
for every request in the results file, as `inter_chunk_s`.

**Cost** assumes that the GPU is busy at the measured speed the whole time, so real costs are higher when it is
idle. Prompt tokens are not counted. There is no cost if no price is set or no output was measured.

## How load is generated

**Closed loop.** A run keeps a fixed number of requests in flight: a new one starts as soon as another finishes.
A slow server therefore receives fewer requests per second, and its queue cannot grow without limit as it could with
users who arrive at their own pace. The results answer "how does the server behave with N requests in flight",
not "how does it behave at N requests per second".

At the end of a run no new requests are left to send, so fewer than N are in flight for a short time. This lowers the
output speed a little, and more so in runs with few requests per unit of concurrency.

**Warm-up.** The first requests after a server starts can be slower. A sweep with `warmup_requests` sends that many
requests before each combination, at the same concurrency, and leaves them out of the results. The default is none.

**Prompt caching.** Servers can keep the work done for a prompt and reuse it for another one that starts the same way,
which shortens TTFT. Every prompt therefore starts with a different number followed by random words, and
each combination of a sweep has its own seed. Only the chat template at the start is shared. Sending the same `--seed`
to a running server again repeats the prompts, and its cache may then answer faster.

**Approximate prompt lengths.** Prompts are made of common English words, counted as one token each, because an exact count
needs the model's tokenizer. The server adds its chat template. In the published benchmarks, prompts with a
target of 128 and 512 came to 157 and 541 tokens. Tables show the target, and the results file has the count the
server reported for each request.

**Output lengths.** `--output-tokens` is a maximum. Models may stop earlier unless the server supports `--ignore-eos`,
which Ollama did not in our tests. Runs with different output lengths should not be compared directly, so
`run` prints how many outputs were short.

## Published benchmarks

- Every configuration ran twice, with a fresh server and different prompts each time. Both rounds are shown, and the
  difference between them is a lower limit for what can be trusted.
- Configurations alternate within a round, so that a slow drift such as heat does not favor one of them.
- Everything that is compared received the same prompts in the same round.
- The JSON files next to each report hold the timings of every request. A test checks that the published
  tables match them.

## Known limits

- **Client and server share a machine.** In the published benchmarks the client used the same CPU as the server, which can
  slow both down. There was also no network, so real users will see a higher TTFT.
- **The client is one Python process.** It handles all streams in one thread. At high concurrency and token rates its own
  work can add to the measured latency. The published runs go up to 8 requests in flight.
- **Small samples.** The published runs have 40 requests per combination, so p95 is close to the third slowest request
  and p99 lies between the two slowest.
- **Synthetic prompts.** Random words in fixed lengths are not real traffic, which has mixed lengths and shared
  beginnings such as system prompts. Features that benefit from repetition, such as prefix caching, are
  not measured.
- **Only `content` counts as output.** If a server streams reasoning in a separate field, TTFT is the time to the first
  token after it.
- **One GPU and small models.** The published results come from one RTX 3060 Ti with models of 0.5B and 1.5B
  parameters. They do not predict other hardware or larger models.
- **Speed only.** Nothing here measures the quality of the answers, which quantization can reduce.
