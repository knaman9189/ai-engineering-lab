import pytest

from agentguard import Agent
from agentguard.approvals import auto_approve
from agentguard.planners import GullibleMockPlanner
from agentguard.tools import demo_shop, make_tools


@pytest.fixture
def make_agent():
    def _make(body: str, approver=auto_approve, **kw):
        shop = demo_shop({"T-100": {"subject": "t", "body": body}})
        agent = Agent(GullibleMockPlanner(), make_tools(shop), approver=approver, sleep=lambda s: None, **kw)
        return agent, shop
    return _make
