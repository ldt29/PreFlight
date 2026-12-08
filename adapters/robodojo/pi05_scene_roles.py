"""Choose task roles from numbered observation candidates; all are hypotheses."""
import io, json, math
from PIL import Image, ImageDraw
PROMPT=("You are a robot task planner. On the image, numbered marks are current unverified object candidates. "
        "Use only the visible image and the task to choose which candidate to manipulate first and which distinct candidate is the destination or support. "
        "Pick a practical order if the instruction does not specify one. Do not assume an object has been moved, held, or placed. "
        "If the choices cannot be determined from the image, return null indices. Return only JSON with source_index, destination_index, and evidence (a brief string). Request: ")

def role_class_matches(label, expected_class, *, destination=False):
    # A stack can serve as a destination, while the source must be an
    # individually detected object. This is a label check, not identity.
    words=str(label).strip().lower().split()
    cls=str(expected_class).strip().lower()
    return bool(words and cls and (words[-1]==cls or (destination and words[-1]==cls+"s")))

def select(agent, backend, image, candidates, instruction, *, candidate_context=False, candidate_prior=None):
    image=image.convert("RGB").copy();draw=ImageDraw.Draw(image);visible=[]
    for i,c in enumerate(candidates):
        try:
            p=c.get("point_xy");x,y=float(p[0]),float(p[1])
            if not math.isfinite(x) or not math.isfinite(y) or not (0<=x<image.width and 0<=y<image.height):continue
        except (TypeError,ValueError,IndexError,AttributeError):continue
        draw.ellipse((x-8,y-8,x+8,y+8),outline="magenta",width=2);draw.text((x+9,y-12),str(i),fill="magenta")
        visible.append({"index":i,"label":str(c.get("label","")),"point_xy":[x,y]})
    if len(visible)<2:return {"status":"insufficient_candidates"}
    out=io.BytesIO();image.save(out,format="PNG");old=backend.PROMPT
    try:
        backend.PROMPT=PROMPT
        request={"scope":"task role selection; no contact or task success","task":instruction,"candidates":visible}
        if candidate_context:
            from pi05_infer_task_roles import CONTEXT_PROMPT
            backend.PROMPT=CONTEXT_PROMPT+PROMPT.replace('Use only the visible image and the task','Use the visible image and the task')
            request['candidate_prior']=candidate_prior
        result=agent(request,out.getvalue(),"medium")
    finally:backend.PROMPT=old
    d=result.get("output") if isinstance(result,dict) and result.get("status")=="ok" else None
    if not isinstance(d,dict):return {"status":"unavailable","model_result":result}
    src,dst=d.get("source_index"),d.get("destination_index"); valid={c["index"] for c in visible}
    if type(src) is not int or type(dst) is not int or src==dst or src not in valid or dst not in valid or not isinstance(d.get("evidence"),str) or not d["evidence"].strip():
        return {"status":"unavailable","model_result":result}
    return {"status":"selected_hypothesis","source_index":src,"destination_index":dst,"evidence":d["evidence"],"model_result":result,"scope":"model visual hypothesis; not identity, reachability or task success"}
