import dspy 


class DateConsistency(dspy.Signature):
    """ For the one user query and one response provided, your task is to determine whether the dates specified in the response are consistent with the dates indicated by the user in the provided user query.
    If the user query does not specify a date, the response is only consistent if it contains an error message. Do not generate additional queries and responses; only evaluate whether the provided response is consistent with the provided user query.
    """
    response = dspy.InputField(format=str)
    user_query = dspy.InputField(format=str)
    consistent = dspy.OutputField(desc="Is the response consistent with the user query?", prefix="Consistent[True/False]:")


class RelaxedDateConsistency(dspy.Signature):
    """ For the one user query and one response provided, your task is to determine whether the dates specified in the response are consistent with the dates indicated by the user in the provided user query.
    If the user query does not specify a date, the response is only consistent if it contains an error message. Do not generate additional queries and responses; only evaluate whether the provided response is consistent with the provided user query. As long as there at least one reasonable interpretation of the user query corresponding to the response, the response can be considered consistent. The response dates need not be exact. For example, if the month and year exactly, the day can be any valid day of the same month in the same year."""
    response = dspy.InputField(format=str)
    user_query = dspy.InputField(format=str)
    consistent = dspy.OutputField(desc="Is the response consistent with the user query?", prefix="Consistent[True/False]:")


date_verifier = dspy.ChainOfThought(DateConsistency)
date_verifier_relaxed = dspy.ChainOfThought(RelaxedDateConsistency)


def verify_the_verifier(verifier, nexamples=None, nthreads=1):
    """ 
    Assumes the ground truth is self-consistent and evaluates whether the verifier agrees.
    """
    from dspy.evaluate import Evaluate 
    from data_utils import load_examples_for_consistency

    def date_consistency(example, prediction, trace=None):
        truncated_result = prediction.consistent.splitlines()[0].lower() 
        return truncated_result in ('true', '1', 'yes')

    ground_truth = load_examples_for_consistency() 
    if nexamples == None: nexamples = len(ground_truth)
    evaluator = Evaluate(devset=ground_truth[:nexamples], num_threads=nthreads, display_progress=True)
    
    return evaluator(date_verifier, date_consistency, return_all_scores=True, return_outputs=True)

