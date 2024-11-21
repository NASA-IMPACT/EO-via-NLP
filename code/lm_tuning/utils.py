from dspy import Prediction


def wrap_prediction(raw_prediction : str) -> Prediction:
    """
    Convenience wrapper enabling use of DSPy Evaluate with predictions generated in a 
    DSPy-independent manner e.g. from a LangChain chain.
    """
    return Prediction.from_completions({'json_mapping':[raw_prediction]})


########################
# Usage Related Utils  #
########################

def ext_tokens_total(response):
    """
    DSPy 2.5 compatible utility that returns the total number of tokens (input and output) from the response dictionary.
    """
    return response['usage']['total_tokens']


def ext_tokens_in(response):
    """
    DSPy 2.5 compatible utility that returns the number of prompt tokens from the response dictionary.
    """
    return response['usage']['prompt_tokens']


def ext_tokens_out(response):
    """
    DSPy 2.5 compatible utility that returns the number of generated completion tokens from the response dictionary.
    """
    return response['usage']['completion_tokens']


def token_usage(history : list) -> tuple:
    """
    Output: A tuple containing 3 lists, input token counts, output token counts, and total token counts
    Example unpacking: 

        tks_in, tks_out, tks_tot = token_usage(history)
    """
    tin = [ext_tokens_in(r) for r in history]
    tout = [ext_tokens_out(r) for r in history]
    ttot = [ext_tokens_total(r) for r in history]
    return (tin, tout, ttot)


########################
# Model Related Utils  #
########################

def set_max_tokens(lm, max):
    # Assisted by WCA@IBM
    # Latest GenAI contribution: ibm/granite-8b-code-instruct
    """
    This function sets the maximum number of tokens that the language model can generate.

    Parameters:

    lm: The language model object.
    max: The maximum number of tokens to set.
    Returns: None
    """
    # End assistance by WCA@IBM
    lm.kwargs['max_tokens']=max
