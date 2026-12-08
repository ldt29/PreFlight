"""Remove age-only cues from model memory while preserving the logged history."""
import copy

def visible_memory(snapshot):
    if not isinstance(snapshot,dict):raise ValueError('invalid memory')
    result=copy.deepcopy(snapshot)
    def strip(value):
        if isinstance(value,dict):
            for key in list(value):
                if key in ('age_steps','observed_step','last_seen_step','age_seconds'):
                    del value[key]
                else:strip(value[key])
        elif isinstance(value,list):
            for item in value:strip(item)
    strip(result)
    return result
