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
