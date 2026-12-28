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
