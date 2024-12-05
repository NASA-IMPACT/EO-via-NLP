import csv

from dspy import Prediction


def wrap_prediction(raw_prediction : str) -> Prediction:
    """
    Convenience wrapper enabling use of DSPy Evaluate with predictions generated in a 
    DSPy-independent manner e.g. from a LangChain chain.
    """
    return Prediction.from_completions({'json_mapping':[raw_prediction]})


##############################
# Model Usage Related Utils  #
##############################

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

def get_max_tokens(lm):
    return lm.kwargs['max_tokens']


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

###############
#  I/O Utils  #
###############

# Assisted by WCA@IBM
# Latest GenAI contribution: ibm/granite-8b-code-instruct

def write_dict_to_csv(dictionary, filename):
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = list(dictionary.keys())
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerow(dictionary)


def write_dicts_to_csv(dicts, filename):

    fieldnames = list(dicts[0].keys())
    write_header : bool = False

    try:
        with open(filename, 'r', newline='') as csvfile:
            reader = csv.reader(csvfile)
            existing_header = next(reader, None)  # Read the first row as header
            print(f"Existing header: {existing_header}")
            print(f"New header: {fieldnames}")
            write_header = (existing_header != fieldnames)
    except FileNotFoundError:
        write_header = True

    with open(filename, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

        if write_header: 
            writer.writeheader()

        for d in dicts:
            writer.writerow(d)
        
        csvfile.close()

# End Assisted by WCA@IBM
