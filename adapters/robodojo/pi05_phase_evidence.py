"""Conservative evidence gate for visual grasp hypotheses; simulation only."""
class GraspEvidenceGate:
    def __init__(self):
        self.consecutive=0
        self.confirmed=False
    def update(self, observation):
        if not isinstance(observation,dict):
            self.consecutive=0;self.confirmed=False
            return False
        required=("key_visible","gripper_visible","key_moves_with_gripper","key_above_surface")
        valid=all(observation.get(k) is True for k in required)
        evidence=observation.get("visual_evidence")
        valid=valid and isinstance(evidence,str) and bool(evidence.strip()) and observation.get("drop_suspected") is False
        if not valid:
            self.consecutive=0;self.confirmed=False
            return False
        self.consecutive+=1
        self.confirmed=self.consecutive>=2
        return self.confirmed
