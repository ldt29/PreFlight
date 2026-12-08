"""Unit tests for the shared PreFlight core contract (preflight/core.py)."""
import unittest

from preflight import (
    Candidate,
    Decision,
    Intervention,
    Memory,
    Observation,
    RoboCasaAdapter,
    RoboDojoAdapter,
    RoboTwinAdapter,
    agent_request,
    build_candidate,
    event_policy,
    select_sampling,
    validate,
)


def _sample_obs(stamp_s=1.0, frame="base"):
    return Observation(
        stamp_s=stamp_s,
        frame=frame,
        ee_position_m=[0.1, 0.2, 0.3],
        images={"head": b"fake_png"},
        proprioception={"q": [0.0, 0.0, 0.0]},
    )


def _sample_candidate(actions=None, frame="base"):
    return Candidate(
        actions=actions if actions is not None else [[0.0, 0.0, 0.0]],
        seed=42,
        policy_version="test-v1",
        frame=frame,
        units="m",
        duration_s=0.5,
        summary={"endpoint_m": [0.1, 0.2, 0.3]},
        overlay=b"overlay_png",
    )


def _valid_guide_decision(mode="agp_cost", frame="base", phase="approach"):
    return Decision(
        action="guide",
        reason="approach target surface",
        observation_stamp_s=1.0,
        target_id="bowl_1",
        arm="left",
        point=[0.2, 0.1, 0.15],
        frame=frame,
        units="m",
        mode=mode,
        strength=1.0,
        evidence={
            "arm_selection_evidence": "left gripper closer in head view",
            "identity_confirmed": True,
            "conflict_resolved": True,
            "phase": phase,
        },
    )


class TestPreFlightCore(unittest.TestCase):
    def test_select_sampling_zero_preserves_object_and_skips_sampler(self):
        native = object()
        called = []

        def forbidden():
            called.append(True)
            return object()

        self.assertIs(select_sampling(native, 0.0, forbidden), native)
        self.assertIs(select_sampling(native, 0, forbidden), native)
        self.assertEqual(called, [])

    def test_select_sampling_nonzero_invokes_sampler_and_rejects_invalid_strength(self):
        native = object()
        guided = object()
        self.assertIs(select_sampling(native, 1.5, lambda: guided), guided)
        for bad in (-0.1, float("nan"), float("inf"), True, False, "1.0"):
            with self.assertRaises(ValueError):
                select_sampling(native, bad, lambda: guided)

    def test_validate_accepts_complete_grounded_decision(self):
        obs = _sample_obs()
        dec = _valid_guide_decision()
        err = validate(dec, obs, reachable=lambda p: True, collision_free=lambda p: True, max_age_s=1.0)
        self.assertIsNone(err)

    def test_validate_fails_closed_on_missing_evidence_or_geometry(self):
        obs = _sample_obs()
        dec = _valid_guide_decision()

        self.assertEqual(
            validate(dec, obs, reachable=lambda p: False, collision_free=lambda p: True, max_age_s=1.0),
            "unreachable",
        )
        self.assertEqual(
            validate(dec, obs, reachable=lambda p: True, collision_free=lambda p: None, max_age_s=1.0),
            "collision_unknown_or_invalid",
        )

        place_unconfirmed = _valid_guide_decision(phase="place")
        self.assertEqual(
            validate(place_unconfirmed, obs, reachable=lambda p: True, collision_free=lambda p: True, max_age_s=1.0),
            "grasp_unconfirmed",
        )

        wrong_frame = _valid_guide_decision(frame="camera")
        self.assertEqual(
            validate(wrong_frame, obs, reachable=lambda p: True, collision_free=lambda p: True, max_age_s=1.0),
            "frame_or_units_mismatch",
        )

    def test_adapter_enforces_supported_modes_and_falls_back_to_native(self):
        obs = _sample_obs()
        cand = _sample_candidate()
        called = []

        def sampler(c, d, o):
            called.append(d.mode)
            return [[1.0, 2.0, 3.0]]

        dojo = RoboDojoAdapter(sampler)
        twin = RoboTwinAdapter(sampler)
        casa = RoboCasaAdapter(sampler)

        actions, info = twin.apply(
            cand,
            _valid_guide_decision(mode="agp_cost"),
            obs,
            reachable=lambda p: True,
            collision_free=lambda p: True,
            max_age_s=1.0,
        )
        self.assertIs(actions, cand.actions)
        self.assertEqual(info["actual"], "vla")
        self.assertEqual(info["reason"], "unsupported_mode")
        self.assertEqual(called, [])

        actions, info = dojo.apply(
            cand,
            _valid_guide_decision(mode="agp_cost"),
            obs,
            reachable=lambda p: True,
            collision_free=lambda p: True,
            max_age_s=1.0,
        )
        self.assertEqual(actions, [[1.0, 2.0, 3.0]])
        self.assertEqual(info["actual"], "guided")
        self.assertEqual(info["lambda_applied"], 1.0)
        self.assertEqual(called, ["agp_cost"])

        actions, info = casa.apply(
            cand,
            _valid_guide_decision(mode="flow_waypoint"),
            obs,
            reachable=lambda p: True,
            collision_free=lambda p: True,
            max_age_s=1.0,
        )
        self.assertEqual(info["actual"], "guided")

    def test_memory_and_agent_request_isolation(self):
        mem = Memory()
        mem.add_evidence(target_id="bowl_1", source="sam2", stamp_s=1.0, description="mark 3")
        dec = _valid_guide_decision()
        mem.record_execution(
            Intervention(chunk_id="c0", decision=dec, executed_prefix=[[0.0]], observation_stamp_s=1.0)
        )

        with self.assertRaises(ValueError):
            mem.observe_outcome("c0", "supported", "moved closer", stamp_s=1.0)

        mem.observe_outcome("c0", "supported", "moved closer in next frame", stamp_s=2.0)
        self.assertEqual(mem.trust("bowl_1"), {"supported": 1, "contradicted": 0, "inconclusive": 0})

        obs = _sample_obs()
        cand = build_candidate(
            actions=[[0.0, 0.0, 0.0]],
            seed=7,
            policy_version="v1",
            frame="base",
            units="m",
            duration_s=0.5,
            observation=obs,
            summarizer=lambda a, o: {"len": len(a)},
            overlay_renderer=lambda a, o, s: b"img",
        )

        obs_only_req = agent_request(
            instruction="stack the bowls",
            observation=obs,
            candidate=cand,
            memory=mem,
            include_candidate=False,
            include_feedback=False,
        )
        self.assertNotIn("candidate", obs_only_req)
        self.assertNotIn("interventions", obs_only_req)

        full_req = agent_request(
            instruction="stack the bowls",
            observation=obs,
            candidate=cand,
            memory=mem,
            include_candidate=True,
            include_feedback=True,
        )
        self.assertEqual(full_req["candidate"]["seed"], 7)
        self.assertEqual(len(full_req["interventions"]), 1)

    def test_event_policy(self):
        self.assertEqual(event_policy(conflict=True), "reobserve")
        self.assertEqual(event_policy(identity_uncertain=True), "reobserve")
        self.assertEqual(event_policy(drop=True), "reobserve")
        self.assertEqual(event_policy(periodic=True), "call_agent")
        self.assertEqual(event_policy(), "reuse_with_logged_reason")


if __name__ == "__main__":
    unittest.main()
