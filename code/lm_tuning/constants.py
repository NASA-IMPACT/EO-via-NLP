from enum import StrEnum, auto
# https://docs.python.org/3/library/enum.html


class EventTyeps(StrEnum):
    FLOOD = auto()
    BURN_SCARS = auto() 
    CROPS = auto()
    

class ApiKeyNames(StrEnum):
    AREA = auto()
    DATE = auto()
    EVENT_TYPE = auto()
    ERROR = auto()
    

API_KEYS_REQUIRED = [ApiKeyNames.AREA, 
                     ApiKeyNames.DATE,
                     ApiKeyNames.EVENT_TYPE]

