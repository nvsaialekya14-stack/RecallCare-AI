import logging
import time
from typing import Any
from pydantic import BaseModel, Field, ValidationError
from extensions import db
from models import (
    Complaint,
    Conversation,
    Notification,
    SolutionAttempt,
    SupportTicket,
    TicketStatusHistory,
    ToolExecutionLog,
    User,
    utcnow,
)
from .hindsight_service import HindsightMemoryService
from .intelligence import (
    analyze_sentiment,
    classify_complaint,
    detect_recurring_complaint,
    get_failed_solutions,
)
from .rag_service import HybridRAGService
from .security import sanitize_sensitive_data

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Pydantic Argument Schemas (Tool Argument Validation)
# ------------------------------------------------------------------------------
class RecallMemoryArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    limit: int = Field(default=6, ge=1, le=15)


class RetainMemoryArgs(BaseModel):
    content: str = Field(..., min_length=3, max_length=1500)
    category: str = Field(default='support_summary')
    summary: str = Field(default='', max_length=250)


class ReflectHistoryArgs(BaseModel):
    query: str = Field(default='Summarize recurring complaints, preferences, and failed solutions.', max_length=500)


class SearchKBArgs(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    category: str | None = None
    top_k: int = Field(default=4, ge=1, le=8)


class DetectRecurringArgs(BaseModel):
    title: str = Field(default='', max_length=255)
    description: str = Field(..., min_length=2, max_length=2000)


class EmptyArgs(BaseModel):
    pass


class GetTicketStatusArgs(BaseModel):
    ticket_id: str | None = Field(default=None, max_length=32)


class CreateTicketArgs(BaseModel):
    title: str = Field(..., min_length=3, max_length=255)
    description: str = Field(..., min_length=5, max_length=3000)
    category: str = Field(default='AUTO')
    priority: str = Field(default='AUTO')
    customer_authorized: bool = Field(default=True)


class EscalateArgs(BaseModel):
    reason: str = Field(..., min_length=3, max_length=500)
    priority: str = Field(default='High')


class RecordFeedbackArgs(BaseModel):
    solution_title: str = Field(..., min_length=2, max_length=200)
    worked: bool
    notes: str = Field(default='', max_length=1000)
    attempt_id: int | None = None
    complaint_id: int | None = None


TOOL_DECLARATIONS = [
    {
        'name': 'recall_customer_memory',
        'description': 'Retrieve relevant memories strictly from the authenticated customer Hindsight bank.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'query': {'type': 'STRING', 'description': 'Search query for customer memory recall'},
                'limit': {'type': 'INTEGER', 'description': 'Max memories to retrieve (1-15)'},
            },
            'required': ['query'],
        },
    },
    {
        'name': 'retain_customer_memory',
        'description': 'Store important sanitized customer facts, preferences, or outcomes in Hindsight.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'content': {'type': 'STRING', 'description': 'Sanitized memory content to retain'},
                'category': {'type': 'STRING', 'description': 'preference, complaint, product_issue, attempted_solution, successful_solution, unsuccessful_solution, feedback, support_summary'},
                'summary': {'type': 'STRING', 'description': 'Short summary line'},
            },
            'required': ['content'],
        },
    },
    {
        'name': 'reflect_on_customer_history',
        'description': 'Use Hindsight reflect reasoning to summarize recurring patterns, failed fixes, and customer preferences.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'query': {'type': 'STRING', 'description': 'Analytical reasoning query over customer history'},
            },
            'required': ['query'],
        },
    },
    {
        'name': 'search_knowledge_base',
        'description': 'Search indexed ChromaDB company policy and troubleshooting documents with role-based access control.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'query': {'type': 'STRING', 'description': 'Semantic search query'},
                'category': {'type': 'STRING', 'description': 'Optional document category'},
                'top_k': {'type': 'INTEGER', 'description': 'Number of chunks (1-8)'},
            },
            'required': ['query'],
        },
    },
    {
        'name': 'detect_recurring_complaints',
        'description': 'Check whether the customer issue resembles previous historical complaints.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'title': {'type': 'STRING', 'description': 'Issue summary title'},
                'description': {'type': 'STRING', 'description': 'Issue description'},
            },
            'required': ['description'],
        },
    },
    {
        'name': 'check_failed_solutions',
        'description': 'List troubleshooting steps that previously failed for this customer so they are not repeated.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {},
        },
    },
    {
        'name': 'get_ticket_status',
        'description': 'Look up support ticket status and history owned by the authenticated customer.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'ticket_id': {'type': 'STRING', 'description': 'Optional Ticket ID such as RC-2026-XXXXXX'},
            },
        },
    },
    {
        'name': 'create_support_ticket',
        'description': 'Create an authorized internal support ticket in SQLite and retain it in Hindsight.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'title': {'type': 'STRING', 'description': 'Ticket title'},
                'description': {'type': 'STRING', 'description': 'Ticket details'},
                'category': {'type': 'STRING', 'description': 'Complaint category or AUTO'},
                'priority': {'type': 'STRING', 'description': 'Low, Medium, High, Urgent, or AUTO'},
                'customer_authorized': {'type': 'BOOLEAN', 'description': 'Whether customer authorized creating a ticket'},
            },
            'required': ['title', 'description'],
        },
    },
    {
        'name': 'escalate_to_human',
        'description': 'Escalate the conversation and create/update an Escalated ticket for a human support specialist.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'reason': {'type': 'STRING', 'description': 'Reason human specialist attention is required'},
                'priority': {'type': 'STRING', 'description': 'High or Urgent'},
            },
            'required': ['reason'],
        },
    },
    {
        'name': 'record_solution_feedback',
        'description': 'Record customer-confirmed troubleshooting outcome (worked or failed) in SQLite and Hindsight.',
        'parameters': {
            'type': 'OBJECT',
            'properties': {
                'solution_title': {'type': 'STRING', 'description': 'Troubleshooting step title'},
                'worked': {'type': 'BOOLEAN', 'description': 'True if customer confirmed it worked, False if still failing'},
                'notes': {'type': 'STRING', 'description': 'Outcome details'},
            },
            'required': ['solution_title', 'worked'],
        },
    },
]


class AgentToolRegistry:
    """
    Authorized, schema-validated tool execution engine for RecallCare AI.
    Logs every tool invocation into `ToolExecutionLog`.
    """

    def __init__(self, customer: User, conversation: Conversation | None = None, hindsight_enabled: bool = True, rag_enabled: bool = True):
        self.customer = customer
        self.conversation = conversation
        self._user_id = customer.id if customer else None
        self._conv_id = conversation.id if conversation else None
        self.hindsight_enabled = hindsight_enabled
        self.rag_enabled = rag_enabled
        self.memory_svc = HindsightMemoryService()
        self.rag_svc = HybridRAGService()
        self.executed_events: list[dict[str, Any]] = []

    def _log(self, tool_name: str, args: dict, status: str, summary: str, error: str = '', latency_ms: int = 0):
        try:
            row = ToolExecutionLog(
                user_id=self._user_id,
                conversation_id=self._conv_id,
                tool_name=tool_name,
                arguments_json=args,
                result_summary=summary[:500],
                status=status,
                error_message=error[:500],
                latency_ms=latency_ms,
            )
            db.session.add(row)
            db.session.commit()
        except Exception as log_exc:
            db.session.rollback()
            logger.warning("ToolExecutionLog write skipped for %s: %s", tool_name, log_exc)
        self.executed_events.append({
            'tool': tool_name,
            'status': status,
            'summary': summary[:200],
            'latency_ms': latency_ms,
        })

    def execute(self, tool_name: str, raw_args: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not isinstance(raw_args, dict):
            ms = int((time.perf_counter() - t0) * 1000)
            self._log(tool_name, {'raw': str(raw_args)[:200]}, 'malformed', 'Malformed non-dict tool arguments', 'Arguments must be a JSON object', ms)
            return {'ok': False, 'error': 'Malformed tool arguments: expected JSON object.'}

        schema_map = {
            'recall_customer_memory': RecallMemoryArgs,
            'retain_customer_memory': RetainMemoryArgs,
            'reflect_on_customer_history': ReflectHistoryArgs,
            'search_knowledge_base': SearchKBArgs,
            'detect_recurring_complaints': DetectRecurringArgs,
            'check_failed_solutions': EmptyArgs,
            'get_ticket_status': GetTicketStatusArgs,
            'create_support_ticket': CreateTicketArgs,
            'escalate_to_human': EscalateArgs,
            'record_solution_feedback': RecordFeedbackArgs,
        }
        schema = schema_map.get(tool_name)
        if not schema:
            ms = int((time.perf_counter() - t0) * 1000)
            self._log(tool_name, raw_args, 'malformed', f'Unknown tool: {tool_name}', 'Tool not registered', ms)
            return {'ok': False, 'error': f"Unknown or unauthorized tool '{tool_name}'."}

        try:
            validated = schema(**raw_args)
        except ValidationError as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            self._log(tool_name, raw_args, 'malformed', 'Argument validation failed', str(exc), ms)
            return {'ok': False, 'error': f"Malformed arguments for '{tool_name}': {exc.errors()[0]['msg']}"}

        try:
            result = self._dispatch(tool_name, validated)
            ms = int((time.perf_counter() - t0) * 1000)
            status = result.get('_log_status', 'success' if result.get('ok', True) else 'failed')
            summary = result.get('summary', f"Executed {tool_name}")
            self._log(tool_name, validated.model_dump(), status, summary, result.get('error', ''), ms)
            return result
        except Exception as exc:
            db.session.rollback()
            ms = int((time.perf_counter() - t0) * 1000)
            logger.exception("Tool execution error in %s", tool_name)
            self._log(tool_name, raw_args, 'failed', f'Execution error in {tool_name}', str(exc), ms)
            return {'ok': False, 'error': f"Tool '{tool_name}' encountered an error: {exc.__class__.__name__}"}

    def _dispatch(self, tool_name: str, args: BaseModel) -> dict[str, Any]:
        if tool_name == 'recall_customer_memory':
            if not self.hindsight_enabled:
                return {'ok': True, 'memories': [], 'summary': 'Hindsight disabled in comparison mode (0 recalled).'}
            res = self.memory_svc.recall_memories(self.customer, args.query, limit=args.limit)
            return {
                'ok': True,
                'memories': res['memories'],
                'status_message': res['status_message'],
                'hindsight_live': res.get('hindsight_live', False),
                'summary': f"Recalled {len(res['memories'])} memory item(s).",
            }

        if tool_name == 'retain_customer_memory':
            if not self.hindsight_enabled:
                return {'ok': False, 'summary': 'Hindsight disabled; memory not retained.'}
            res = self.memory_svc.retain_memory(
                customer=self.customer,
                content=args.content,
                category=args.category,
                summary=args.summary,
                conversation_id=self.conversation.id if self.conversation else None,
            )
            return {
                'ok': res.get('retained', False),
                'result': res,
                'summary': f"Retained memory ({args.category}).",
            }

        if tool_name == 'reflect_on_customer_history':
            if not self.hindsight_enabled:
                return {'ok': True, 'reflection': {'reflection_text': 'Hindsight disabled.'}, 'summary': 'Hindsight disabled.'}
            ref = self.memory_svc.reflect_on_customer(self.customer, args.query)
            return {
                'ok': True,
                'reflection': ref,
                'summary': f"Reflected over {len(ref.get('open_complaints', []))} open complaint(s) and {len(ref.get('failed_solutions', []))} failed fix(es).",
            }

        if tool_name == 'search_knowledge_base':
            if not self.rag_enabled:
                return {'ok': True, 'chunks': [], 'citations': [], 'summary': 'RAG disabled in comparison mode.'}
            res = self.rag_svc.retrieve(
                query=args.query,
                user_role=self.customer.role,
                top_k=args.top_k,
                min_similarity=0.18,
                category_filter=args.category,
            )
            return {
                'ok': True,
                'chunks': res['chunks'],
                'citations': res['citations'],
                'top_similarity': res['top_similarity'],
                'summary': f"Retrieved {len(res['chunks'])} knowledge chunk(s), {len(res['citations'])} citation(s).",
            }

        if tool_name == 'detect_recurring_complaints':
            is_rec, matched, conf = detect_recurring_complaint(self.customer, args.title, args.description)
            return {
                'ok': True,
                'is_recurring': is_rec,
                'matched_complaint_id': matched.id if matched else None,
                'matched_title': matched.title if matched else '',
                'confidence': conf,
                'summary': f"Recurring={is_rec} (confidence={conf}).",
            }

        if tool_name == 'check_failed_solutions':
            failed = get_failed_solutions(self.customer)
            return {
                'ok': True,
                'failed_solutions': failed,
                'summary': f"Found {len(failed)} previously failed troubleshooting step(s).",
            }

        if tool_name == 'get_ticket_status':
            if args.ticket_id:
                q = SupportTicket.query.filter_by(ticket_id=args.ticket_id.strip().upper())
                if not self.customer.is_staff_member:
                    q = q.filter_by(customer_id=self.customer.id)
                ticket = q.first()
                if not ticket:
                    return {'ok': False, '_log_status': 'unauthorized', 'error': 'Ticket not found or access not authorized.', 'summary': 'Unauthorized or missing ticket.'}
                return {
                    'ok': True,
                    'tickets': [{
                        'ticket_id': ticket.ticket_id,
                        'title': ticket.title,
                        'status': ticket.status,
                        'priority': ticket.priority,
                        'category': ticket.category,
                        'resolution_notes': ticket.resolution_notes,
                    }],
                    'summary': f"Ticket {ticket.ticket_id} is {ticket.status} ({ticket.priority}).",
                }
            tickets = SupportTicket.query.filter_by(customer_id=self.customer.id).order_by(SupportTicket.created_at.desc()).limit(5).all()
            return {
                'ok': True,
                'tickets': [{'ticket_id': t.ticket_id, 'title': t.title, 'status': t.status, 'priority': t.priority} for t in tickets],
                'summary': f"Retrieved {len(tickets)} customer ticket(s).",
            }

        if tool_name == 'create_support_ticket':
            if not args.customer_authorized:
                return {'ok': False, '_log_status': 'unauthorized', 'error': 'Customer authorization required to create a ticket.', 'summary': 'Ticket creation awaiting customer authorization.'}
            title = sanitize_sensitive_data(args.title).strip()
            desc = sanitize_sensitive_data(args.description).strip()
            ai_cat, ai_prio = classify_complaint(title, desc)
            cat = ai_cat if args.category == 'AUTO' else args.category
            prio = ai_prio if args.priority == 'AUTO' else args.priority
            sent_label, _ = analyze_sentiment(desc)
            is_rec, matched, conf = detect_recurring_complaint(self.customer, title, desc)
            if is_rec and prio in ('Low', 'Medium'):
                prio = 'High'

            comp = Complaint(
                customer_id=self.customer.id,
                conversation_id=self.conversation.id if self.conversation else None,
                title=title,
                description=desc,
                category=cat,
                ai_suggested_category=ai_cat,
                priority=prio,
                ai_suggested_priority=ai_prio,
                sentiment=sent_label,
                is_recurring=is_rec,
                recurring_reference_id=matched.id if matched else None,
                duplicate_confidence=conf,
                status='Open',
            )
            db.session.add(comp)
            db.session.flush()
            ticket = SupportTicket(
                ticket_id=SupportTicket.generate_ticket_id(),
                customer_id=self.customer.id,
                complaint_id=comp.id,
                title=title,
                description=desc,
                category=cat,
                priority=prio,
                status='Open',
            )
            db.session.add(ticket)
            db.session.flush()
            db.session.add(TicketStatusHistory(
                ticket_id=ticket.id,
                old_status='',
                new_status='Open',
                changed_by_id=self.customer.id,
                note='Created by RecallCare AI Agent with customer authorization.',
            ))
            db.session.add(Notification(
                recipient_id=self.customer.id,
                title=f"Support Ticket {ticket.ticket_id} Created",
                message=f"Ticket created for '{title}' ({cat}, Priority: {prio}).",
                notification_type='ticket_created',
                link=f"/portal/tickets/{ticket.ticket_id}/",
            ))
            db.session.commit()
            if self.hindsight_enabled:
                self.memory_svc.retain_memory(
                    customer=self.customer,
                    content=f"Support Ticket {ticket.ticket_id} created ({cat}, {prio}): {title}. {desc[:250]}",
                    category='complaint',
                    summary=f"Ticket {ticket.ticket_id}: {title[:110]}",
                    conversation_id=self.conversation.id if self.conversation else None,
                )
            return {
                'ok': True,
                'ticket_id': ticket.ticket_id,
                'category': cat,
                'priority': prio,
                'is_recurring': is_rec,
                'summary': f"Created ticket {ticket.ticket_id} ({cat}, {prio}).",
            }

        if tool_name == 'escalate_to_human':
            prio = args.priority if args.priority in ('High', 'Urgent') else 'High'
            title = f"Escalated: {self.conversation.title[:170]}" if self.conversation else 'Escalated Support Request'
            desc = sanitize_sensitive_data(args.reason)
            cat, _ = classify_complaint(title, desc)
            comp = Complaint(
                customer_id=self.customer.id,
                conversation_id=self.conversation.id if self.conversation else None,
                title=title,
                description=desc,
                category=cat,
                ai_suggested_category=cat,
                priority=prio,
                ai_suggested_priority=prio,
                status='Escalated',
                sentiment='frustrated',
            )
            db.session.add(comp)
            db.session.flush()
            ticket = SupportTicket(
                ticket_id=SupportTicket.generate_ticket_id(),
                customer_id=self.customer.id,
                complaint_id=comp.id,
                title=title,
                description=desc,
                category=cat,
                priority=prio,
                status='Escalated',
            )
            db.session.add(ticket)
            db.session.flush()
            db.session.add(TicketStatusHistory(
                ticket_id=ticket.id,
                old_status='Open',
                new_status='Escalated',
                changed_by_id=self.customer.id,
                note=f"Escalated by AI Agent: {desc[:200]}",
            ))
            if self.conversation:
                self.conversation.status = 'escalated'
                self.conversation.escalated_at = utcnow()
            staff = User.query.filter(User.role.in_([User.ROLE_ADMIN, User.ROLE_AGENT]), User.is_active_account.is_(True)).limit(3).all()
            for adm in staff:
                db.session.add(Notification(
                    recipient_id=adm.id,
                    title=f"Agent Escalation: {ticket.ticket_id}",
                    message=f"{self.customer.display_name} escalated: {desc[:120]}",
                    notification_type='escalation',
                    link=f"/admin-portal/tickets/{ticket.ticket_id}/",
                ))
            db.session.commit()
            if self.hindsight_enabled:
                self.memory_svc.retain_memory(
                    customer=self.customer,
                    content=f"Escalated to human specialist ({ticket.ticket_id}): {desc}",
                    category='support_summary',
                    summary=f"Escalated {ticket.ticket_id}: {desc[:100]}",
                    conversation_id=self.conversation.id if self.conversation else None,
                )
            return {
                'ok': True,
                'ticket_id': ticket.ticket_id,
                'priority': prio,
                'summary': f"Escalated to human support with ticket {ticket.ticket_id}.",
            }

        if tool_name == 'record_solution_feedback':
            outcome = 'successful' if args.worked else 'unsuccessful'
            attempt = None
            if args.attempt_id:
                attempt = SolutionAttempt.query.filter_by(id=args.attempt_id, customer_id=self.customer.id).first()
            if not attempt:
                attempt = SolutionAttempt.query.filter_by(
                    customer_id=self.customer.id,
                    solution_title=args.solution_title[:200],
                ).order_by(SolutionAttempt.created_at.desc()).first()
            if not attempt:
                attempt = SolutionAttempt(
                    customer_id=self.customer.id,
                    conversation_id=self.conversation.id if self.conversation else None,
                    complaint_id=args.complaint_id,
                    solution_title=args.solution_title[:200],
                )
                db.session.add(attempt)

            attempt.outcome = outcome
            attempt.confirmed_by_customer = True
            attempt.notes = sanitize_sensitive_data(args.notes) or f"Customer confirmed: {'Worked' if args.worked else 'Still facing issue'}"

            # Update open complaint/ticket priority or resolution based on confirmed customer outcome
            open_comp = (
                Complaint.query.filter_by(customer_id=self.customer.id)
                .filter(~Complaint.status.in_(['Resolved', 'Closed']))
                .order_by(Complaint.updated_at.desc())
                .first()
            )
            ticket_updated = None
            if open_comp:
                if args.worked:
                    open_comp.status = 'Resolved'
                    if open_comp.ticket:
                        old_s = open_comp.ticket.status
                        open_comp.ticket.status = 'Resolved'
                        open_comp.ticket.resolution_notes = f"Customer confirmed '{attempt.solution_title}' resolved the issue."
                        db.session.add(TicketStatusHistory(
                            ticket_id=open_comp.ticket.id,
                            old_status=old_s,
                            new_status='Resolved',
                            changed_by_id=self.customer.id,
                            note='Customer confirmed troubleshooting step resolved the issue.',
                        ))
                        ticket_updated = open_comp.ticket.ticket_id
                else:
                    if open_comp.priority in ('Low', 'Medium'):
                        open_comp.priority = 'High'
                        if open_comp.ticket:
                            open_comp.ticket.priority = 'High'
                            ticket_updated = open_comp.ticket.ticket_id

            db.session.commit()
            if self.hindsight_enabled:
                cat = 'successful_solution' if args.worked else 'unsuccessful_solution'
                self.memory_svc.retain_memory(
                    customer=self.customer,
                    content=f"Customer-confirmed {outcome} solution for {self.customer.display_name}: {attempt.solution_title}. {attempt.notes}",
                    category=cat,
                    summary=f"{'Successful' if args.worked else 'Failed'} fix: {attempt.solution_title}",
                    conversation_id=self.conversation.id if self.conversation else None,
                )
            return {
                'ok': True,
                'attempt_id': attempt.id,
                'outcome': outcome,
                'confirmed_by_customer': True,
                'ticket_updated': ticket_updated,
                'summary': f"Recorded customer-confirmed {outcome} outcome for '{attempt.solution_title}'.",
            }

        return {'ok': False, 'error': 'Unhandled tool'}
