# Title
Earth Science Agent prompt refinement pipeline built DSPy [1]. 

## Installation and Usage

```
git clone https://github.com/NASA-IMPACT/hls-foundation-agent
cd hls-foundation-agent/
pip install -e .
```

### Deployment Integration

Use the best-performing combination of instructions and prompting techniques discovered thus far to ... 
```
from hls_foundation_agent import OnlineTranslator

# Setup
# Make sure keys are in .env 
from dotenv import load_dotenv
load_dotenv(".env")
# Alternatively make sure keys are in the environment
# Specify the model name e.g. for WatsonX
model_name = "watsonx/meta-llama/llama-3-1-8b-instruct"
# e.g. for OpenAI (WARN needs testing)
# model_name = "meta-llama/llama-3-1-8b-instruct"


# Initialize 
translator = OnlineTranslator()

# Use with real queries
translator.translate("March 22, 2023, highlight flooding events in southern France.")
# {"area": "southern France", "date": "2023-03-22","event_type":"flood"},

```


### Optimize

```
# Pulls the data

```


## Organization

code/ <!--  -->
|---- signatures.py <!-- Application-specific prompt components encapsulated in DSPy Signatures for use with the techniques in modules.py -->
|---- modules.py <!-- variety of prompting approaches encapsulated in dspy Module subclasses and auxilliary data structures -->
|---- parsing.py <!-- utilities for extracting generated text -->
|---- constants.py <!-- TODO: proper configuration -->
|---- data_utils/
|    |---- README.md
|    |---- data_utils.py
|---- baseline.py <!-- TODO: move to e.g. research or evaluation -->
|---- demo.py <!-- TODO: reorganize -->
test/
|---- test.py
notebooks/
docs/
|---- design-proposals/

<!-- TODO think through reorg
cycle: [ new data | modify | reconfigure ] -> optimize -> evaluate -> recommend -> repeat
|---- evaluation
|    |---- metrics.py
|    |---- baseline.py
|    |---- verifiers.py
-->

## References
[1] DSPy #TODO