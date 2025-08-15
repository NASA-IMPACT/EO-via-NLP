import dspy

from esa.signatures import DateConsistency, RelaxedDateConsistency


date_verifier = dspy.ChainOfThought(DateConsistency)
date_verifier_relaxed = dspy.ChainOfThought(RelaxedDateConsistency)


# TODO retest w.r.t. hf data set loading
def verify_the_verifier(verifier, nexamples=None, nthreads=1):
    """
    Assumes the ground truth is self-consistent and evaluates whether the verifier agrees.
    """
    from dspy.evaluate import Evaluate
    from data_utils import load_examples_for_consistency

    def date_consistency(example, prediction, trace=None):
        truncated_result = prediction.consistent.splitlines()[0].lower()
        return truncated_result in ("true", "1", "yes")

    ground_truth = load_examples_for_consistency()
    if nexamples == None:
        nexamples = len(ground_truth)
    evaluator = Evaluate(
        devset=ground_truth[:nexamples], num_threads=nthreads, display_progress=True
    )

    return evaluator(
        verifier, date_consistency, return_all_scores=True, return_outputs=True
    )
