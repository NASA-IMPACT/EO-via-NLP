from os import path
from enum import StrEnum, auto
# https://docs.python.org/3/library/enum.html

#TODO better to put these in a config.ini or something
LOADABLE_PROMPTS_DIR=f"{path.dirname(__file__)}/../prompts"
MAP_PROMPT=f"{LOADABLE_PROMPTS_DIR}/map/best.json"
HF_DATA_REPO='nasa-impact/Earth-Observer-NER'
HF_DATA_FILES='dataset.json'
HF_REQUIRE_TOKEN=True # While the repository is private


class EventTypes(StrEnum):
    FLOOD = auto()
    BURN_SCARS = auto() 
    CROPS = auto()
    

class ApiKeyNames(StrEnum):
    AREA = auto()
    DATE = auto()
    EVENT_TYPE = auto()
    ERROR = auto()


ALL_EVENT_TYPES = [str(k) for k in EventTypes]
ALL_API_KEY_NAMES = [str(k) for k in ApiKeyNames]
API_KEYS_REQUIRED = [ApiKeyNames.AREA, 
                     ApiKeyNames.DATE,
                     ApiKeyNames.EVENT_TYPE]

