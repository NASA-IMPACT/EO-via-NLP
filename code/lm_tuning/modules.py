import dspy

import signatures
from parsing import extract_json, truncate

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

    def __init__(self):
        super().__init__()
        #lm = "meta-llama/Meta-Llama-3.1-405B-Instruct-FP8"
        lm = "meta-llama/Meta-Llama-3.1-8B-Instruct"
        self.understand_date = dspy.ChainOfThought(signatures.UnderstandDateInQuery, model=lm)
        lm = "meta-llama/Meta-Llama-3.1-8B-Instruct"
        self.understand_remaining = dspy.ChainOfThought(signatures.UnderstandAreaEventInQuery, model=lm)
        lm = "meta-llama/Meta-Llama-3.1-8B-Instruct"
        self.synthesize = dspy.ChainOfThought(signatures.SynthesizeFinalJson, model=lm)

    def forward(self, user_query):
        date = self.understand_date(user_query=user_query)
        remaining = self.understand_remaining(user_query=user_query)
        #TODO we probably can't feed the raw response to the synthesizer...
        synthesis = self.synthesize(user_query=user_query, 
                                    generated_date=truncate(date.date), 
                                    generated_area=truncate(remaining.area),
                                    generated_event=truncate(remaining.event_type))
        return synthesis
