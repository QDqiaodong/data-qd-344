"""Bounded, incremental scheduling for a local bigram inference model.

In addition to best-effort (ordinary) streams, the scheduler accepts
deadline-bearing streams that promise a finishing ``end`` event in a strictly
earlier slot than their absolute ``deadline_slot``.  Admission and per-slot
batch selection are guarded by an exact feasibility test expressed as a
compressed-interval maximum flow; the compression keeps both work and memory
independent of the number of empty slots and of the length of any token cycle.
"""
from collections import deque
from dataclasses import dataclass

# Tunables for the deadline feature (larger/longer configurations still work;
# these are the documented guaranteed envelope).
MAX_DEADLINE_CAPACITY = 64
MAX_DEADLINE_VOCAB = 256
MAX_DEADLINE_SLOT = 10 ** 9
_NO_DEADLINE = MAX_DEADLINE_SLOT + 1


class CapacityExceeded(RuntimeError):
    """The in-flight request budget is fully occupied."""


class DeadlineInfeasible(RuntimeError):
    """Admitting the request would make a promised deadline unachievable."""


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
    deadline: int = _NO_DEADLINE

    @property
    def is_deadline(self):
        return self.deadline <= MAX_DEADLINE_SLOT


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
        self._next_slot = 0

    # ------------------------------------------------------------------ API
    @property
    def next_slot(self):
        """Absolute slot number processed by the next :meth:`step` call."""
        return self._next_slot

    def submit(self, request_id, prompt, max_new_tokens, *, deadline_slot=None):
        if not isinstance(request_id, str) or not request_id or request_id in self._active:
            raise ValueError('request ID must be nonempty and unique among active requests')
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError('max_new_tokens must be a positive integer')
        if deadline_slot is not None:
            self._validate_deadline_config()
            # bool is a subclass of int: explicitly rejected.
            if type(deadline_slot) is not int or not 0 <= deadline_slot <= MAX_DEADLINE_SLOT:
                raise ValueError('deadline_slot must be an integer in [0, 10**9]')
        if len(self._active) == self._capacity:
            raise CapacityExceeded('all request slots are occupied')
        if isinstance(prompt, (str, bytes)):
            raise ValueError('prompt must be a sequence of tokens')
        prompt = tuple(prompt)
        if not prompt or any(token == self._model.end_token or token not in self._model.tokens
                             for token in prompt):
            raise ValueError('prompt must contain known non-end tokens')

        work = self._remaining_inferences(prompt[-1], max_new_tokens)
        deadline = _NO_DEADLINE if deadline_slot is None else deadline_slot

        # All validation above happens before any state change, so a rejected
        # admission leaves queue order, occupancy and next_slot untouched.
        if deadline_slot is not None:
            candidate = _Request(request_id, prompt[-1], work, deadline)
            if not self._admission_feasible(candidate):
                raise DeadlineInfeasible('no schedule meets the promised deadline')
            self._admit(candidate)
        else:
            self._admit(_Request(request_id, prompt[-1], work, deadline))

    def step(self):
        """Process the current slot (advancing ``next_slot`` even if empty)."""
        n = min(self._batch_size, len(self._queue))
        if not n:
            # An empty batch still consumes a slot.
            self._next_slot += 1
            return ()
        chosen_positions = self._select_batch(n)
        self._next_slot += 1
        chosen = [self._queue[index] for index in chosen_positions]
        predictions = self._model.predict(request.previous for request in chosen)
        chosen_set = set(chosen_positions)
        # Unchosen requests keep their relative order at the front.
        head = [request for index, request in enumerate(self._queue)
                if index not in chosen_set]
        tail = []
        results = []
        for request, token in zip(chosen, predictions):
            request.remaining -= 1
            if token == self._model.end_token:
                result = Result(request.request_id, '', 'end')
            elif not request.remaining:
                result = Result(request.request_id, token, 'limit')
            else:
                result = Result(request.request_id, token)
                request.previous = token
                tail.append(request)
            if result.finish:
                self._active.remove(request.request_id)
            results.append(result)
        self._queue = deque(head + tail)
        return tuple(results)

    # -------------------------------------------------------------- helpers
    def _validate_deadline_config(self):
        if self._capacity > MAX_DEADLINE_CAPACITY:
            raise ValueError('deadline streams require capacity <= 64')
        if len(self._model.tokens) > MAX_DEADLINE_VOCAB:
            raise ValueError('deadline streams require a vocabulary of at most 256 tokens')

    def _admit(self, request):
        self._queue.append(request)
        self._active.add(request.request_id)

    def _remaining_inferences(self, start_token, max_new_tokens):
        """Actual inferences from the current context to EOS or the limit.

        Follows the same greedy scores and token-order tie rule as the model.
        The inference that predicts EOS also occupies a slot (it emits the
        empty-token ``end`` result).  A deterministic bigram either reaches EOS
        or enters a token cycle, in which case the full token limit applies.
        Work and memory are bounded by the vocabulary size, never by the token
        limit: at most ``len(vocab) + 1`` distinct states can be visited.
        """
        remaining = max_new_tokens
        seen = {start_token}
        previous = start_token
        step = 0
        while remaining:
            row = self._model._scores[self._model._indices[previous]]
            token = self._model.tokens[max(range(len(row)), key=row.__getitem__)]
            step += 1
            remaining -= 1
            if token == self._model.end_token:
                return step
            if token in seen:
                # Deterministic cycle: EOS can never occur within the limit.
                return max_new_tokens
            seen.add(token)
            previous = token
        return max_new_tokens

    def _deadline_jobs(self, candidate=None):
        jobs = [(request.remaining, request.deadline)
                for request in self._queue if request.is_deadline]
        if candidate is not None:
            jobs.append((candidate.remaining, candidate.deadline))
        return jobs

    def _admission_feasible(self, candidate):
        jobs = self._deadline_jobs(candidate)
        for processing, deadline in jobs:
            if deadline - self._next_slot < processing:
                return False
        total = sum(demand for demand, _ in jobs)
        return _max_flow(jobs, self._next_slot, self._batch_size) == total

    def _select_batch(self, n):
        """Return queue positions of the batch under the documented ordering.

        The current slot is modelled as a flow interval of capacity ``n``:
        deadline jobs routed through it are the deadline streams selected for
        this slot.  Minimising that usage maximises the number of ordinary
        streams; a position-by-position "include whenever a feasible
        completion remains" greedy then yields the lexicographically smallest
        feasible batch of that composition.
        """
        queue = self._queue
        deadline_index = [index for index, request in enumerate(queue)
                          if request.is_deadline]
        if not deadline_index:
            return tuple(range(n))

        # Called before next_slot is advanced, so next_slot names the slot
        # currently being processed; future slots start at t0 + 1.
        t0 = self._next_slot
        m = self._batch_size
        jobs = [(queue[index].remaining, queue[index].deadline)
                for index in deadline_index]
        total_demand = sum(demand for demand, _ in jobs)

        # k_min is the smallest number of deadline units the current slot must
        # contain: the part of total demand that future slots (t0 + 1 onward)
        # cannot absorb alone.  The actual quota starts there and rises only if
        # too few ordinary streams are reachable to fill the remaining seats.
        future_flow = _max_flow(jobs, t0 + 1, m)
        k_min = total_demand - future_flow
        k_feasible = None
        for k in range(k_min, min(n, len(deadline_index)) + 1):
            if _max_flow(jobs, t0 + 1, m, current_cap=n,
                         current_allowed=set(range(len(jobs))),
                         min_current=k) == total_demand:
                k_feasible = k
                break
        if k_feasible is None:  # pragma: no cover - admission guarantees this
            raise DeadlineInfeasible('previously accepted deadline can no longer be met')

        total_deadline = len(deadline_index)
        total_ordinary = len(queue) - total_deadline

        def build_with_quota(quota):
            """Lexicographically smallest size-n batch with exactly ``quota``
            deadline streams, or None if no such feasible batch exists.

            A standard include-first scan over queue positions: a request is
            kept whenever the fixed deadline quota, the ordinary quota and the
            residual deadline flow can all still be satisfied afterwards.
            """
            forced_in = set()
            forced_out = set()
            ord_in = 0
            ordinary_left = total_ordinary
            quota_ordinary = n - quota

            def can_complete():
                open_deadline = total_deadline - len(forced_in) - len(forced_out)
                need_deadline = quota - len(forced_in)
                need_ordinary = quota_ordinary - ord_in
                if need_deadline < 0 or need_ordinary < 0:
                    return False
                if open_deadline < need_deadline or ordinary_left < need_ordinary:
                    return False
                seats_left = n - len(forced_in) - ord_in
                # The remaining seats must hold both the still-required
                # deadline units and the still-required ordinary units.
                if seats_left != need_deadline + need_ordinary:
                    return False
                # The open deadline positions must be able to supply exactly
                # need_deadline current-slot units without touching the seats
                # reserved for ordinary streams.
                if open_deadline < need_deadline:
                    return False
                adjusted = []
                allowed = set()
                for local, position in enumerate(deadline_index):
                    demand = jobs[local][0]
                    if position in forced_in:
                        demand -= 1
                    if demand:
                        adjusted.append((demand, jobs[local][1]))
                        if position not in forced_in and position not in forced_out:
                            allowed.add(len(adjusted) - 1)
                if not adjusted:
                    return True
                # Of the free seats, need_ordinary are promised to ordinary
                # streams, so deadline units may only use the rest in this slot.
                deadline_seats_now = seats_left - need_ordinary
                if deadline_seats_now < need_deadline:
                    return False
                return _max_flow(
                    adjusted, t0 + 1, m,
                    current_cap=deadline_seats_now,
                    current_allowed=allowed,
                    min_current=need_deadline,
                ) == sum(demand for demand, _ in adjusted)

            if not can_complete():
                return None
            for position, request in enumerate(queue):
                if request.is_deadline:
                    # Include-first lexicographic scan under the fixed quota:
                    # keep this deadline stream whenever the deadline quota,
                    # the ordinary quota and the residual flow remain
                    # completable; can_complete() rejects an inclusion that
                    # steals a seat needed by a later ordinary stream or leaves
                    # too few open deadline positions to reach the quota.
                    if len(forced_in) < quota:
                        forced_in.add(position)
                        if can_complete():
                            continue
                        forced_in.remove(position)
                    forced_out.add(position)
                    if not can_complete():
                        return None
                else:
                    ordinary_left -= 1
                    if ord_in < quota_ordinary:
                        ord_in += 1
                        if can_complete():
                            continue
                        ord_in -= 1
                    if not can_complete():
                        return None
            if len(forced_in) != quota or ord_in != quota_ordinary:
                return None
            selected = sorted(forced_in)
            for position, request in enumerate(queue):
                if len(selected) == n:
                    break
                if not request.is_deadline and position not in selected:
                    selected.append(position)
            selected.sort()
            return tuple(selected) if len(selected) == n else None

        # Smallest feasible deadline quota first (maximises ordinary streams);
        # the include-first scan inside guarantees lexicographic minimality.
        for quota in range(k_feasible, min(n, total_deadline) + 1):
            if total_ordinary < n - quota:
                continue  # not enough ordinary streams to fill the other seats
            chosen = build_with_quota(quota)
            if chosen is not None:
                return chosen
        # pragma: no cover - admission guarantees a feasible batch exists
        raise DeadlineInfeasible('previously accepted deadline can no longer be met')


# --------------------------------------------------------------------- flow
def _intervals_for(jobs, release):
    """Compressed constant-capacity intervals starting at ``release``."""
    distinct = sorted({deadline for _, deadline in jobs})
    intervals = []
    left = release
    for end in distinct:
        if end > left:
            intervals.append((end - left, end))
            left = end
    return intervals


def _max_flow(jobs, release, m, *, current_cap=None,
              current_allowed=None, min_current=0):
    """Maximum schedulable units for jobs with individual deadlines.

    Machines provide ``m`` identical slots per step; each job needs one unit
    per slot and may only use slots in ``[release, deadline)``.  The network
    is built over intervals compressed at the distinct deadline points, so its
    size is O(number of jobs) regardless of the slot spans.  Job -> interval
    edges are capped by the interval's slot count (rather than its total
    capacity) to enforce "at most one inference per request per slot".

    Optional current-slot modelling: ``current_cap`` exposes the single slot
    at ``release - 1`` as a dedicated interval (each allowed job may use at
    most one unit there), and ``min_current`` forces at least that many units
    through it by gating the total future flow.
    """
    jobs = [(demand, deadline) for demand, deadline in jobs if demand > 0]
    if not jobs:
        return 0
    total = sum(demand for demand, _ in jobs)
    intervals = _intervals_for(jobs, release)

    source = 0
    job_base = 1
    current_node = job_base + len(jobs)
    interval_base = current_node + (1 if current_cap is not None else 0)
    gate = interval_base + len(intervals)
    sink = gate + 1
    graph = [[] for _ in range(sink + 1)]

    def add_edge(frm, to, capacity):
        forward = [to, capacity, None]
        backward = [frm, 0, forward]
        forward[2] = backward
        graph[frm].append(forward)
        graph[to].append(backward)

    for j, (demand, _deadline) in enumerate(jobs):
        add_edge(source, job_base + j, demand)

    if current_cap is not None:
        add_edge(current_node, sink, current_cap)
        for j, (_demand, deadline) in enumerate(jobs):
            if current_allowed is None or j in current_allowed:
                # At most one inference per request in the current slot.
                add_edge(job_base + j, current_node, 1)

    for i, (length, end) in enumerate(intervals):
        add_edge(interval_base + i, gate, m * length)
        for j, (_demand, deadline) in enumerate(jobs):
            if end <= deadline:
                # One unit per request per slot within this interval.
                add_edge(job_base + j, interval_base + i, length)

    gate_capacity = total - min_current if current_cap is not None else total
    add_edge(gate, sink, gate_capacity)
    return _dinic(graph, source, sink)


def _dinic(graph, source, sink):
    """Dinic maximum flow. Edges are mutable ``[to, capacity, reverse]``."""
    flow = 0
    while True:
        level = [-1] * len(graph)
        level[source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for edge in graph[node]:
                to, capacity, _ = edge
                if capacity > 0 and level[to] < 0:
                    level[to] = level[node] + 1
                    queue.append(to)
        if level[sink] < 0:
            return flow
        iterator = [0] * len(graph)

        def augment(node, pushed):
            if node == sink:
                return pushed
            while iterator[node] < len(graph[node]):
                edge = graph[node][iterator[node]]
                to, capacity, reverse = edge
                if capacity > 0 and level[to] == level[node] + 1:
                    moved = augment(to, min(pushed, capacity))
                    if moved:
                        edge[1] -= moved
                        reverse[1] += moved
                        return moved
                iterator[node] += 1
            return 0

        while True:
            pushed = augment(source, 10 ** 18)
            if not pushed:
                break
            flow += pushed
