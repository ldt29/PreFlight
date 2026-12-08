"""Experimental short-prefix contract, not a reachability or safety check."""
def request(context, steps):
 if not isinstance(context,dict) or context.get("kind")!="agent_waypoints":return context
 out=dict(context);out["execution_horizon"]=min(steps,4);return out

def executed_steps(context, metadata, steps):
 if not isinstance(context,dict) or context.get("kind")!="agent_waypoints":return steps
 guide=metadata.get("guide",{}) if isinstance(metadata,dict) else {}
 if not guide.get("active"):return steps
 requested=context["execution_horizon"]
 if type(requested) is not int or not 1<=requested<=steps or guide.get("execution_horizon")!=requested:raise ValueError("execution_horizon_contract")
 return requested
