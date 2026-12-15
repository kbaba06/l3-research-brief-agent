"""A2A endpoint: agent card plus JSON-RPC (v1.0 SendMessage, v0.3 message/send) at /a2a."""

from a2a.helpers import get_message_text, new_data_part, new_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    DefaultServerCallContextBuilder,
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
)
from pydantic import ValidationError

from src.contracts import BriefRequest, error_body
from src.service import ServiceError

MODES = ["text/plain", "application/json"]

AGENT_CARD = AgentCard(
    name="10-K Research Brief Agent",
    description="Answers questions about 10-K filings with a cited, verified research brief.",
    version="1.0.0",
    supported_interfaces=[AgentInterface(url="http://localhost:8000/a2a",
                                         protocol_binding="JSONRPC", protocol_version="1.0")],
    capabilities=AgentCapabilities(streaming=False),
    default_input_modes=MODES,
    default_output_modes=MODES,
    skills=[AgentSkill(id="research_brief", name="10-K research brief",
                       description="Produce a cited research brief from 10-K filings and the web.",
                       tags=["finance", "10-K", "research"], input_modes=MODES,
                       output_modes=MODES,
                       examples=["Compare Apple and Microsoft R&D spending as a share "
                                 "of revenue."])],
    security_schemes={"bearer": SecurityScheme(
        http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="Bearer"))},
    security_requirements=[SecurityRequirement(schemes={"bearer": {}})],
)


class CallerContextBuilder(DefaultServerCallContextBuilder):
    """Carries the hashed caller (set by the API middleware) into the executor."""

    def build(self, request):
        ctx = super().build(request)
        ctx.state["caller"] = request.state.caller
        ctx.state["trace_id"] = request.state.trace_id
        return ctx


class BriefExecutor(AgentExecutor):
    def __init__(self, resolve_service):
        self.resolve_service = resolve_service

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        state = context.call_context.state
        trace_id = state.get("trace_id")
        try:
            req = BriefRequest(request=get_message_text(context.message),
                               session_id=context.context_id)
            res = await (await self.resolve_service()).run_brief(req, state["caller"], trace_id)
            parts = [new_text_part(res.markdown, "text/markdown"),
                     new_data_part(res.model_dump(mode="json"), "application/json")]
        except ServiceError as e:
            parts = [new_text_part(e.message), new_data_part(
                error_body(e.code, e.message, e.trace_id), "application/json")]
        except ValidationError as e:
            msg = "; ".join(x["msg"] for x in e.errors())
            parts = [new_text_part(msg), new_data_part(
                error_body("invalid_request", msg, trace_id or ""), "application/json")]
        await event_queue.enqueue_event(
            new_message(parts, context_id=context.context_id, task_id=context.task_id))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        pass  # ponytail: no cooperative cancel; the service timeout bounds a run


def mount_a2a(app, resolve_service) -> None:
    handler = DefaultRequestHandler(agent_executor=BriefExecutor(resolve_service),
                                    task_store=InMemoryTaskStore(), agent_card=AGENT_CARD)
    add_a2a_routes_to_fastapi(
        app, agent_card_routes=create_agent_card_routes(AGENT_CARD),
        jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url="/a2a", enable_v0_3_compat=True,
                                             context_builder=CallerContextBuilder()))
