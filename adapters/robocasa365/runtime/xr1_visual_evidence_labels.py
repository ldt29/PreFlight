"""Map explicit visibility labels without turning unknown into negative evidence."""

def parse(value):
    keys={'same_object_status','holding_status','off_support_status','rationale'}
    if not isinstance(value,dict) or set(value)!=keys or not isinstance(value['rationale'],str):raise ValueError('invalid visual evidence schema')
    mapping={'visibly_yes':True,'visibly_no':False,'not_visible':None}
    names={'same_object_status':'same_object','holding_status':'held_by_gripper','off_support_status':'off_support'}
    result={}
    for source,target in names.items():
        x=value[source]
        if not isinstance(x,str) or x not in mapping:raise ValueError('invalid visual evidence label')
        result[target]=mapping[x]
    result['rationale']=value['rationale']
    return result
