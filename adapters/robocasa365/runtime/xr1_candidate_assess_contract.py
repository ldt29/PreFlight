"""Validation of a descriptive, uncertain candidate-path judgement."""
def valid_assessment(value):
 return isinstance(value,dict) and set(value)=={'direction','evidence'} and value['direction'] in ('toward','away','stationary','uncertain') and isinstance(value['evidence'],str) and bool(value['evidence'].strip()) and len(value['evidence'])<=600
