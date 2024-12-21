import dspy
from modules import Map as BestProgram

class OnlineTranslator():
    def __init__(self, lm_name):
        self.model = dspy.LM(lm_name)
        # Best prompt is loaded by the program logic
        self.program = BestProgram(self.model)
    
    def translate(self, query):
        #TODO answer extraction ... 
        return self.program(query)