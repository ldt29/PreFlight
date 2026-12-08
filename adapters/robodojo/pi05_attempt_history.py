"""Bounded record of agent decisions, not inferred physical success."""
class AttemptHistory:
    def __init__(self,limit=8):
        if type(limit) is not int or not 1<=limit<=32:raise ValueError("invalid limit")
        self.limit=limit
        self.rows=[]
    def record(self,report):
        role=report.get("target_role")
        if not isinstance(role,str) or not role.strip():return
        role=role.strip()
        d=((report.get("decision") or {}).get("output") or {})
        if not isinstance(d,dict):d={}
        self.rows.append({"chunk":report.get("chunk"),"target_role":role,
            "admission":report.get("admission"),"phase":d.get("phase"),
            "reason":str(d.get("reason") or "")[:240],
            "grasp_confirmed":report.get("grasp_confirmed") is True})
        self.rows=self.rows[-self.limit:]
    def snapshot(self,role):
        rows=[r.copy() for r in self.rows if r["target_role"]==role]
        return {"target_role":role,"recent_decisions":rows,
            "scope":"decision history only; not proof of grasp, stall, motion, contact, or task success",
            "instruction":"Use repeated attempts only as a prompt to inspect visual feedback and reconsider grasp point or intervention. Do not infer failure, grasp or object motion from count alone."}
