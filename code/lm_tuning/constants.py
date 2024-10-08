from enum import StrEnum, auto
# https://docs.python.org/3/library/enum.html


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

