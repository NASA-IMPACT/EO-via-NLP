import dspy

import signatures
from parsing import extract_json, truncate

###
# Utils
###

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


class Map(dspy.Module):

    def __init__(self):
        super().__init__()
        self.map = dspy.ChainOfThought(signatures.query_to_json)
    
    def forward(self, user_query):
        return self.map(user_query=user_query)


#TODO add format step (layer)?
#TODO generalize 1 -> n step reflection
class MapReflectFormat(dspy.Module):

    def __init__(self):
        super().__init__()
        self.map = dspy.ChainOfThought(signatures.query_to_json)
        self.reflect = dspy.ChainOfThought(signatures.ReflectAndRefine)

    def forward(self, user_query):
        initial_response = self.map(user_query=user_query)
        initial_json = extract_json(initial_response.json_mapping)
        #TODO may need better extraction before the next module
        refined_response = self.reflect(user_query=user_query, response=initial_json)
        return refined_response


class SplitGenerateSynthesize(dspy.Module):

    def __init__(self, lms=None): 
        super().__init__()
        #lm = "meta-llama/Meta-Llama-3.1-405B-Instruct-FP8"
        #lm = "meta-llama/Meta-Llama-3.1-8B-Instruct"
        if not lms:
            lm = dspy.LM("watsonx/meta-llama/llama-3-1-8b-instruct")
            self.lms = [lm] * 3
        else:
            assert(len(lms) >= 3), "The current implementation requires a list of at least three LM references"
            self.lms = lms
        
        self.date_technique = dspy.ChainOfThought
        #self.understand_date = self.date_technique(signatures.UnderstandDateInQuery)

        self.area_event_technique = dspy.ChainOfThought
        #self.understand_remaining = self.area_event_technique(signatures.UnderstandAreaEventInQuery)
        
        self.synthesize_technique = dspy.ChainOfThought
        #self.synthesize = self.synthesize_technique(signatures.SynthesizeFinalJson)

    @property
    def understand_date(self):
        return self.date_technique(signatures.UnderstandDateInQuery)

    # @understand_date.setter
    # def understand_date(self, technique : dspy.Module):
    #     self.understand_date = technique(signatures.UnderstandDateInQuery)

    @property
    def understand_remaining(self):
        return self.area_event_technique(signatures.UnderstandAreaEventInQuery)

    @property
    def synthesize(self):
        return self.synthesize_technique(signatures.SynthesizeFinalJson)
    
    def _update_token_budget(self, index : int, lms : list, budgets : list):
        """
        Has no effect if the index is out of range of the LM list or budget list.
        """
        if budgets:
            if len(budgets) > index and len(lms) > index:
                set_max_tokens(lms[index], budgets[index])
                

    def forward(self, user_query, lms=None, max_tokens=None):
        if not lms:
            lms = self.lms
        assert(len(lms) >= 3), "The current implementation requires a list of at least three LM references"
        
        with dspy.context(lms[0]):
            self._update_token_budget(0, lms, max_tokens)
            date = self.understand_date(user_query=user_query)
        with dspy.context(lms[1]):
            self._update_token_budget(1, lms, max_tokens)
            remaining = self.understand_remaining(user_query=user_query)
        with dspy.context(lms[2]):
            self._update_token_budget(2, lms, max_tokens)
            synthesis = self.synthesize(user_query=user_query, 
                                        generated_date=truncate(date.date), 
                                        generated_area=truncate(remaining.area),
                                        generated_event=truncate(remaining.event_type))
        return synthesis
