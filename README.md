# Bounded incremental inference batching

`Decoder` runs multiple token generation requests against one local
`BigramModel`. The model performs greedy next-token inference from an integer
score table, with ties resolved by token order. The scheduler admits a bounded
number of requests, handles at most `batch_size` requests per step, and rotates
unfinished requests through the queue. Results carry the request ID so the
caller can stream each result separately. End-of-sequence and the token limit
both free a slot immediately.

A single driver submits tokenized prompts and calls `step()`. The bigram model
uses only the last token as context. There is no tokenizer, external inference
runtime or downloadable model. An end marker carries no emitted token. The
request ID can be reused once its request is finished.

## Deadline streams

`submit(request_id, prompt, max_new_tokens, *, deadline_slot=None)` accepts an
optional absolute, exclusive deadline slot. A deadline stream must emit its
finishing `end` event in a slot strictly smaller than `deadline_slot`. The
read-only `next_slot` attribute (initially `0`) names the slot processed by the
next `step()`; every `step()` advances it by one, even for an empty batch.

Admission measures the real number of inferences from the current context to
EOS or the token limit, following the model's scores and token-order tie rule.
The inference that predicts EOS itself occupies a slot and still emits the
empty-token `end`; a deterministic token cycle is charged the full token
limit. A deadline request is admitted only when some future batch schedule can
finish it together with every already-accepted deadline stream. Ordinary
streams only consume an in-flight seat and need no future-slot reservation. If
a valid request has a free seat but the promise cannot be honoured, `submit`
raises `DeadlineInfeasible` and leaves the queue, occupancy and `next_slot`
unchanged.

Each `step()` selects `min(batch_size, in-flight)` distinct requests such that
a schedule meeting every deadline still exists afterwards. Among feasible
batches it maximises the number of ordinary streams, then takes the
lexicographically smallest batch by current queue position. Requests run and
return in queue order; unchosen requests keep their relative order and chosen
unfinished requests move to the tail in this round's order.

Feasibility is an exact compressed-interval maximum-flow problem, so its time
and memory depend only on the number of admitted streams, never on the empty
slot span or the repetition count of a token cycle. The deadline feature
supports `capacity` up to 64, a vocabulary of at most 256 tokens, and integer
deadline slots in `[0, 10**9]` (booleans rejected); out-of-envelope values
raise `ValueError`. Ordinary streams keep their original configuration.

## Run locally

Python 3.9 or newer, standard library only. The score table and prompts in the
demo are synthetic and run entirely offline.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
```

A third concurrent request is rejected. The short request emits `reply` and
ends via the EOS token. The other emits `repeat` three times and ends at its
request limit.

