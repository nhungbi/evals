import pytest
from strands.types.exceptions import StructuredOutputException

from strands_evals import Experiment
from strands_evals.experimental.pr_datasets import evaluators as ev
from strands_evals.experimental.pr_datasets import review_cases as rv
from strands_evals.experimental.pr_datasets.address_review import AddressCase
from strands_evals.experimental.pr_datasets.fix_cases import FixCase
from strands_evals.experimental.pr_datasets.review_cases import ReviewCase
from strands_evals.types.evaluation import EvaluationData
from tests.strands_evals.experimental.pr_datasets.decision_fakes import Decider
from tests.strands_evals.experimental.pr_datasets.test_address_review import _case as address_case
from tests.strands_evals.experimental.pr_datasets.test_address_review import _comment, _judgments, _req
from tests.strands_evals.experimental.pr_datasets.test_fix_cases import FakeRuntime, _junit
from tests.strands_evals.experimental.pr_datasets.test_fix_cases import _case as fix_case
from tests.strands_evals.experimental.pr_datasets.test_review_cases import Scripted, _issue, _raises, _ref
from tests.strands_evals.experimental.pr_datasets.test_review_cases import _case as review_case

PATCH = "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-old\n+new\n"
REVIEW = [{"body": "g1", "path": "a.py", "line": 1}, {"body": "g2"}]


def _data(case, output):
    """What ``Experiment`` hands an evaluator for ``case`` and the agent's ``output``."""
    as_case = case.to_case()
    return EvaluationData(
        input=as_case.input,
        actual_output=output,
        expected_output=as_case.expected_output,
        name=as_case.name,
        metadata=as_case.metadata,
    )


def _two_issues():
    return review_case([_ref("c1"), _ref("c2")], issues=[_issue("R1", ["c1"]), _issue("R2", ["c2"])])


def test_every_case_round_trips_through_a_strands_case_and_the_agent_sees_only_its_view():
    fix = fix_case()
    review = review_case([_ref("c1")], issues=[_issue("R1", ["c1"])])
    resolved = _comment("c1").model_copy(update={"link_status": "resolved"})
    address = address_case(comments=[resolved], requirements=[_req("Q1", ["c1"])])

    for case, kind in ((fix, FixCase), (review, ReviewCase), (address, AddressCase)):
        as_case = case.to_case()
        assert as_case.name == case.case_id and as_case.input == case.agent_view()
        assert kind.from_case(as_case) == case and kind.from_case(_data(case, None)) == case

    assert fix.to_case().expected_output == fix.source_patch, "the reference fix, for the grader only"
    assert "diff" not in review.to_case().metadata, "the review diff is in the input already"
    assert set(address.to_case().input["comments"][0]) == {"id", "body", "kind", "path", "line", "diff_hunk", "thread"}


def test_fix_tests_evaluator_scores_partial_credit_and_passes_only_when_every_test_passes():
    runtime = FakeRuntime([_junit(f1="passed", f2="failed", p1="passed", p2="passed")])

    (output,) = ev.FixTestsEvaluator(runtime).evaluate(_data(fix_case(), PATCH))

    assert (output.score, output.test_pass) == (0.5, False)
    assert output.reason == "1/2 fail-to-pass and 2/2 pass-to-pass tests pass"
    assert output.metadata["fail_to_pass_passed"] == 1, "the whole grade, for reports"
    (wrong,) = ev.FixTestsEvaluator(FakeRuntime([])).evaluate(_data(fix_case(), {"patch": PATCH}))
    assert (wrong.score, wrong.test_pass, wrong.reason) == (0.0, False, "the output isn't a patch")


def test_review_evaluator_scores_the_measure_it_was_made_for():
    def matcher():
        return Decider(*[_raises(R1=["G1"])] * 3)

    recall = ev.ReviewEvaluator(matcher()).evaluate(_data(_two_issues(), REVIEW))[0]
    precision = ev.ReviewEvaluator(matcher(), "precision").evaluate(_data(_two_issues(), REVIEW))[0]
    correct = ev.ReviewEvaluator(matcher(), "correct").evaluate(_data(_two_issues(), REVIEW))[0]

    assert (recall.score, recall.test_pass, recall.reason) == (0.5, False, "1 of 2 issues raised by 2 comments")
    assert (precision.score, correct.score) == (0.5, 0.0)
    assert ev.ReviewEvaluator(matcher(), "precision").get_name() == "review_precision", "a name per measure"
    (wrong,) = ev.ReviewEvaluator(Decider()).evaluate(_data(_two_issues(), "LGTM"))
    assert (wrong.score, wrong.reason) == (0.0, "the output isn't a list of review comments")
    with pytest.raises(ValueError, match="judged_precision needs"):
        ev.ReviewEvaluator(Decider(), "judged_precision")


def test_judged_precision_checks_out_the_head_for_the_right_or_wrong_judge(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("def parse(x):\n    return int(x)\n")
    checkouts = []
    monkeypatch.setattr(ev, "checkout", lambda case, clones, dest: checkouts.append((clones, dest)) or tmp_path)
    case = review_case([_ref("c1")], issues=[_issue("R1", ["c1"])])
    investigator = Scripted(_Findings=[{"findings": "parse returns int(x) on line 2"}])
    judge = rv.CommentJudge(investigator=investigator, decider=Decider({"trustworthy": True}))
    evaluator = ev.ReviewEvaluator(
        Decider(*[_raises(R1=["G1"])] * 3), "judged_precision", judge=judge, work=tmp_path / "w"
    )

    (output,) = evaluator.evaluate(_data(case, REVIEW))

    assert (output.score, output.test_pass) == (1.0, True), "g2 matches nothing, and the judge accepts it"
    assert checkouts == [(tmp_path / "w" / "clones", tmp_path / "w" / "checkouts" / case.case_id)]


def test_address_evaluator_scores_rsr_and_push_back():
    case = address_case(requirements=[_req("Q1", ["c1"]), _req("Q2", ["c1"])])
    response = {"patch": "diff --git a/a.py b/a.py\n+x\n", "reply": "done"}

    (output,) = ev.AddressEvaluator(Decider(*[_judgments({"Q1"})] * 3)).evaluate(_data(case, response))

    assert (output.score, output.test_pass, output.reason) == (0.5, False, "0 of 1 comments resolved")
    pushed = address_case(push_back=True, original_comment="`x` is not checked")
    (kept, changed) = (
        ev.AddressEvaluator(Decider({"pushes_back": True})).evaluate(_data(pushed, {"reply": "`x` is not checked"}))[0],
        ev.AddressEvaluator(Decider()).evaluate(_data(pushed, response))[0],
    )
    assert (kept.score, kept.test_pass) == (1.0, True)
    assert (changed.score, changed.reason) == (0.0, "changed the code for a wrong comment")


def test_a_judge_that_keeps_answering_badly_raises_so_the_output_is_judged_again():
    class Broken(Decider):
        async def _ask(self, state, questions, **kwargs):
            self.calls.append((state, list(questions)))
            raise StructuredOutputException("bad answer")

    case = address_case(requirements=[_req("Q1", ["c1"])])
    with pytest.raises(RuntimeError, match="stayed malformed: bad answer"):
        ev.AddressEvaluator(Broken()).evaluate(_data(case, {"patch": "diff --git a/a.py b/a.py\n+x\n"}))


def test_an_experiment_scores_review_cases_on_two_measures_at_once():
    experiment = Experiment(
        cases=[_two_issues().to_case()],
        evaluators=[
            ev.ReviewEvaluator(Decider(*[_raises(R1=["G1"])] * 3)),
            ev.ReviewEvaluator(Decider(*[_raises(R1=["G1"], R2=["G2"])] * 3), "precision"),
        ],
    )

    report = experiment.run_evaluations(lambda case: REVIEW)

    scores = {row["evaluator"]: score for row, score in zip(report.cases, report.scores, strict=True)}
    assert scores == {"review_recall": 0.5, "review_precision": 1.0}
