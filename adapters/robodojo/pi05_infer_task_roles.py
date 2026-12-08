"""Infer semantic roles from task text and policy-visible image; no simulator state."""
import io,re
from PIL import Image
from pi05_task_roles import validate_roles

PROMPT=('Read the robot task and current image. Identify the object to manipulate and its destination or support, '
        'using short visible-object descriptions. For multiple sources, name one concrete visibly distinguishable destination or support, using a short noun phrase without punctuation; do not use an unresolved choice such as one of the objects. The destination must name a physical object or support, not only a relation such as "one another". If source or destination is unclear, return null for both. '
        'Do not assume a grasp, placement, motion or success. Return JSON with exactly source_role, destination_role, '
        'multiple_sources (boolean or null), and evidence (short string). Request: ')

CONTEXT_PROMPT=('If a candidate prior is supplied, its nominal head-image paths describe unexecuted frozen VLA motion, not observed future motion or object identity. '
                'Use both arms as uncertain context for which source is currently being approached and which destination or support fits that subtask. '
                'Do not reserve an object as the destination merely because an arbitrary manipulation order was chosen independently of the visible candidate. '
                'Distinguish the candidate path start from its endpoint and the intervening approach: an object near the current TCP or path start is not evidence that it is held or is the intended source. '
                'Use the visible object approached by the moving arm as evidence for the current source hypothesis; do not treat that approached object as the destination merely because another object is near the path start. '
                'If an eligible source collection is appropriate, describe it without excluding the visibly approached eligible member. Explain the start-versus-approach evidence in evidence; if the image and candidate do not distinguish roles, return null. '
                'Task requirements, any explicit object order, and current visible identity take precedence over the candidate. '
                'A null prior supplies no candidate information; do not invent it. Candidate context does not confirm a grasp, placement, contact or safety. ')

def infer(agent,backend,instruction,image,*,candidate_context=False,candidate_prior=None):
 if not isinstance(instruction,str) or not instruction.strip():return {'status':'unavailable','reason':'missing_instruction'}
 out=io.BytesIO();Image.fromarray(image).convert('RGB').save(out,format='PNG');old=backend.PROMPT
 try:
  backend.PROMPT=PROMPT if not candidate_context else CONTEXT_PROMPT+PROMPT
  request={'scope':'task semantic roles; no contact or task success','task':instruction}
  if candidate_context:request['candidate_prior']=candidate_prior
  result=agent(request,out.getvalue(),'low')
 finally:backend.PROMPT=old
 d=result.get('output') if isinstance(result,dict) and result.get('status')=='ok' else None
 if not isinstance(d,dict) or set(d)!={'source_role','destination_role','multiple_sources','evidence'} or type(d.get('multiple_sources')) is not bool or not isinstance(d.get('evidence'),str) or not d['evidence'].strip():return {'status':'unavailable','reason':'uncertain_or_invalid_roles','model_result':result}
 try:source,dest=validate_roles(d['source_role'],d['destination_role'])
 except (ValueError,TypeError):return {'status':'unavailable','reason':'invalid_roles','model_result':result}
 if re.match(r'^(?:the\s+)?(?:one another|each other)\b',dest) or re.fullmatch(r'(?:the\s+)?(?:other|same|it|them|those|these)',dest):return {'status':'unavailable','reason':'destination_not_physical_object','model_result':result}
 if d['multiple_sources']:
  from pi05_multiobject_memory import _label
  try:_label(dest)
  except ValueError:return {'status':'unavailable','reason':'destination_requires_concrete_label','model_result':result}
  if re.match(r'^(?:the\s+)?(?:one|any|either|some)\s+of\b',dest):return {'status':'unavailable','reason':'destination_requires_concrete_label','model_result':result}
 return {'status':'selected_hypothesis','source_role':source,'destination_role':dest,'multiple_sources':d['multiple_sources'],'evidence':d['evidence'],'model_result':result,'scope':'semantic visual hypothesis; not identity, contact or success'}
