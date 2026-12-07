"""Bounded, incremental scheduling for a local bigram inference model."""
from collections import deque
from dataclasses import dataclass
from itertools import islice


class CapacityExceeded(RuntimeError):
    """The in-flight request budget is fully occupied."""


class BigramModel:
    """Deterministic greedy inference over a supplied table of token scores."""

    def __init__(self, tokens, scores, end_token):
        self.tokens = tuple(tokens)
        if not self.tokens or any(not isinstance(token, str) or not token for token in self.tokens):
            raise ValueError('expected nonempty string tokens')
        if len(set(self.tokens)) != len(self.tokens) or end_token not in self.tokens:
            raise ValueError('expected distinct tokens and a known end token')
        self.end_token = end_token
        self._indices = {token: index for index, token in enumerate(self.tokens)}
        self._scores = tuple(tuple(row) for row in scores)
        if len(self._scores) != len(self.tokens) or any(
            len(row) != len(self.tokens) or any(type(score) is not int for score in row)
            for row in self._scores
        ):
            raise ValueError('expected one square integer score matrix')

    def predict(self, previous_tokens):
        predictions = []
        for previous in previous_tokens:
            row = self._scores[self._indices[previous]]
            best_index = max(range(len(row)), key=row.__getitem__)
            predictions.append(self.tokens[best_index])
        return tuple(predictions)


@dataclass(frozen=True)
class Result:
    request_id: str
    token: str
    finish: str = ''


@dataclass
class _Request:
    request_id: str
    previous: str
    remaining: int


class Decoder:
    """A single driver advances bounded batches and streams tagged results."""

    def __init__(self, model, *, capacity, batch_size):
        if (type(capacity) is not int or type(batch_size) is not int
                or not 1 <= batch_size <= capacity):
            raise ValueError('batch size must be positive and within capacity')
        self._model = model
        self._capacity = capacity
        self._batch_size = batch_size
        self._queue = deque()
        self._active = set()

    def submit(self, request_id, prompt, max_new_tokens):
        if not isinstance(request_id, str) or not request_id or request_id in self._active:
            raise ValueError('request ID must be nonempty and unique among active requests')
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError('max_new_tokens must be a positive integer')
        if len(self._active) == self._capacity:
            raise CapacityExceeded('all request slots are occupied')
        if isinstance(prompt, (str, bytes)):
            raise ValueError('prompt must be a sequence of tokens')
        prompt = tuple(prompt)
        if not prompt or any(token == self._model.end_token or token not in self._model.tokens
                             for token in prompt):
            raise ValueError('prompt must contain known non-end tokens')
        self._queue.append(_Request(request_id, prompt[-1], max_new_tokens))
        self._active.add(request_id)

    def step(self):
        """Return up to one token or end marker per request in this batch."""
        batch = tuple(islice(self._queue, self._batch_size))
        predictions = self._model.predict(request.previous for request in batch)
        results = []
        for token in predictions:
            request = self._queue.popleft()
            request.remaining -= 1
            if token == self._model.end_token:
                result = Result(request.request_id, '', 'end')
            elif not request.remaining:
                result = Result(request.request_id, token, 'limit')
            else:
                result = Result(request.request_id, token)
                request.previous = token
                self._queue.append(request)
            if result.finish:
                self._active.remove(request.request_id)
            results.append(result)
        return tuple(results)
