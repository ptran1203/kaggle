"""Baseline agent: presses nothing, never calls a model (no GPU). The floor every other agent is rated against on the test pool."""
from gga.protocol import Action


class Agent:
    def step(self, obs, tools):
        return Action("sequence", {"steps": [{"keys": [], "buttons": [], "duration_ms": 200}]})
