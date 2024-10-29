import dspy

import signatures
import parsing

#TODO add format step (layer)?
#TODO generalize 1 -> n step reflection
class MapReflectFormat(dspy.Module):

    def __init__(self):
        super().__init__()
        self.map = dspy.ChainOfThought(signatures.query_to_json)
        self.reflect = dspy.ChainOfThought(signatures.ReflectAndRefine)

    def forward(self, user_query):
        initial_response = self.map(user_query=user_query)
        initial_json = parsing.extract_json(initial_response.json_mapping)
        #TODO may need better extraction before the next module
        refined_response = self.reflect(user_query=user_query, response=initial_json)
        return refined_response