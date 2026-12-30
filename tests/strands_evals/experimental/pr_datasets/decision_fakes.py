import re

from strands.decisions import DecisionMetadata, DecisionModel, DecisionResult


class Decider(DecisionModel):
    """Answers each ``ask`` with the next of ``replies`` (question ID -> answer); a question left out is False.

    Records ``(state, question IDs)`` for every call.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    async def _ask(self, state, questions, **kwargs):
        self.calls.append((state, list(questions)))
        reply = self.replies.pop(0)
        return DecisionResult(
            answers={q: reply.get(q, False) for q in questions}, metadata=DecisionMetadata(latency_ms=1)
        )


class ItemLabeler(DecisionModel):
    """Answers an issue's or requirement's labels (an ask with a ``process`` question) from ``labels[item ID]``, a
    question left out being False, and passes every other ask to ``rest``.

    Labels are asked concurrently, so they are found by the item in the state, not by call order. Records
    ``(state, question IDs)`` for every labeling call.
    """

    def __init__(self, labels, rest=None):
        self.labels = labels
        self.rest = rest
        self.calls = []

    async def _ask(self, state, questions, **kwargs):
        if "process" not in questions:
            return await self.rest._ask(state, questions, **kwargs)
        self.calls.append((state, list(questions)))
        item = re.search(r"<(?:reviewer_issue|requirement) id='([^']*)'>", state).group(1)
        reply = self.labels.get(item, {})
        return DecisionResult(
            answers={q: reply.get(q, False) for q in questions}, metadata=DecisionMetadata(latency_ms=1)
        )
