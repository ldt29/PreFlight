"""Request and verify a distinct alternative object hypothesis, not object truth."""
import base64,io,json,math,re
from PIL import Image
from pi05_multiobject_memory import choose_unique_source


def parse_proposal(response, *, width, height, destination, excluded):
    try:
        raw=re.sub(r'^```(?:json)?\s*|\s*```$','',response.strip(),flags=re.I)
        result=json.loads(raw);label=result.get('label');point=result.get('point_xy')
        if not isinstance(label,str) or not label.strip() or len(label)>80: return None
        if not isinstance(point,(list,tuple)) or len(point)!=2 or any(type(v) not in (float,int) or not math.isfinite(v) for v in point):return None
        if not (0<=point[0]<width and 0<=point[1]<height):return None
        candidate={'label':label,'point_xy':list(map(float,point)),'is_target':True}
        if choose_unique_source([candidate],destination,excluded) is None:return None
        return candidate
    except (AttributeError,TypeError,ValueError,json.JSONDecodeError):return None


def agree(proposal,candidates,*,destination,excluded,max_pixel_distance=50.):
    if not isinstance(proposal,dict) or not isinstance(candidates,list):return None
    name=choose_unique_source(candidates,destination,excluded)
    if not name or name.strip().lower()!=proposal['label'].strip().lower():return None
    selected=[x for x in candidates if isinstance(x,dict) and x.get('is_target') is True and str(x.get('label','')).strip().lower()==name.strip().lower()]
    if len(selected)!=1:return None
    point=selected[0].get('point_xy')
    if not isinstance(point,(tuple,list)) or len(point)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in point):return None
    if math.dist(point,proposal['point_xy'])>max_pixel_distance:return None
    return name


def propose_with_codex(image, instruction, destination, excluded, *, binary):
    from pi05_codex_visual_review import review_content
    buf=io.BytesIO();image.convert('RGB').save(buf,format='JPEG',quality=90)
    text=('Task: '+instruction+' Identify a single clearly visible movable source object outside the destination '+destination+'. '
          'Do not select these unresolved or completed labels: '+', '.join(sorted(excluded))+'. '
          f'The image is {image.width} by {image.height}; return only JSON label and point_xy in this image, '
          'or nulls if uncertain. Do not infer grasp, orientation, safety or task success.')
    raw=review_content([{'type':'input_text','text':text},{'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()}],binary=binary)
    return parse_proposal(raw,width=image.width,height=image.height,destination=destination,excluded=excluded)


def same_frame_point_agrees(reference,hits,*,max_pixel_distance=50.):
    """Check downstream detector still points near the cross-checked proposal."""
    try:
        if not isinstance(reference,(tuple,list)) or len(reference)!=2 or not isinstance(hits,list) or len(hits)!=1:return False
        p=hits[0].get('point_xy')
        if not isinstance(p,(tuple,list)) or len(p)!=2:return False
        if any(type(v) not in (float,int) or not math.isfinite(v) for v in [*reference,*p]):return False
        return math.dist(reference,p)<=max_pixel_distance
    except (AttributeError,TypeError,ValueError):return False
