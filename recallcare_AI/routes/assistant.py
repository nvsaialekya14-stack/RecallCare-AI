import os
import uuid
from flask import Blueprint, current_app, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from sqlalchemy import or_
from werkzeug.utils import secure_filename
from extensions import db
from models import (
    Complaint,
    Conversation,
    CustomerFeedback,
    MemoryReference,
    Message,
    Notification,
    SolutionAttempt,
    SupportTicket,
    SystemSettings,
    TicketStatusHistory,
    User,
    utcnow,
)
from services.agent_tools import AgentToolRegistry
from services.hindsight_service import HindsightMemoryService
from services.intelligence import classify_complaint, evaluate_escalation, get_failed_solutions, recommend_solutions
from services.orchestrator import HybridRAGOrchestrator
from services.security import check_rate_limit, extract_chat_attachment_preview, log_audit, validate_chat_upload

assistant_bp = Blueprint('assistant', __name__, url_prefix='/assistant')


@assistant_bp.route('/')
@assistant_bp.route('/c/<conversation_id>/')
@login_required
def chat(conversation_id=None):
    profile = HindsightMemoryService.ensure_profile(current_user)
    conversations = Conversation.query.filter_by(customer_id=current_user.id).order_by(Conversation.updated_at.desc()).all()

    if conversation_id:
        active_conv = Conversation.query.filter_by(id=conversation_id, customer_id=current_user.id).first_or_404()
    elif request.args.get('new') == '1':
        req_mode = request.args.get('mode', 'support')
        if req_mode not in ('support', 'general'):
            req_mode = 'support'
        active_conv = Conversation(
            customer_id=current_user.id,
            title='New General AI Chat' if req_mode == 'general' else 'New Support Conversation',
            assistant_mode=req_mode,
            language=profile.preferred_language,
        )
        db.session.add(active_conv)
        db.session.commit()
        return redirect(url_for('assistant.chat', conversation_id=active_conv.id))
    else:
        active_conv = conversations[0] if conversations else None
        if not active_conv:
            active_conv = Conversation(
                customer_id=current_user.id,
                title='New Support Conversation',
                assistant_mode='support',
                language=profile.preferred_language,
            )
            db.session.add(active_conv)
            db.session.commit()
            conversations = [active_conv]

    chat_messages = active_conv.messages
    support_questions = [
        'My internet connection keeps disconnecting.',
        'The same problem happened again.',
        'What is your refund and SLA policy?',
        'Can you check my open support ticket status?',
    ]
    general_questions = [
        'Write a Python binary search function with time complexity.',
        'Solve 2x^2 - 7x + 3 = 0 step by step.',
        'Explain how attention works in Transformer models.',
        'Compare REST API vs GraphQL with examples.',
    ]
    cur_mode = getattr(active_conv, 'assistant_mode', 'support') or 'support'
    suggested_questions = general_questions if cur_mode == 'general' else support_questions
    return render_template(
        'ai_assistant/chat.html',
        conversations=conversations[:20],
        active_conv=active_conv,
        chat_messages=chat_messages,
        suggested_questions=suggested_questions,
        support_questions=support_questions,
        general_questions=general_questions,
        profile=profile,
    )


@assistant_bp.route('/new/')
@login_required
def new_conversation():
    profile = HindsightMemoryService.ensure_profile(current_user)
    req_mode = request.args.get('mode', 'support')
    if req_mode not in ('support', 'general'):
        req_mode = 'support'
    conv = Conversation(
        customer_id=current_user.id,
        title='New General AI Chat' if req_mode == 'general' else 'New Support Conversation',
        assistant_mode=req_mode,
        language=profile.preferred_language,
    )
    db.session.add(conv)
    db.session.commit()
    return redirect(url_for('assistant.chat', conversation_id=conv.id))


@assistant_bp.route('/history/')
@login_required
def history():
    q = request.args.get('q', '').strip()
    status_f = request.args.get('status', '').strip()
    query = Conversation.query.filter_by(customer_id=current_user.id)
    if q:
        pat = f"%{q}%"
        query = query.filter(or_(Conversation.title.ilike(pat), Conversation.summary.ilike(pat)))
    if status_f:
        query = query.filter_by(status=status_f)

    return render_template(
        'ai_assistant/history.html',
        conversations=query.order_by(Conversation.updated_at.desc()).all(),
        q=q,
        status_f=status_f,
    )


@assistant_bp.route('/api/c/<conversation_id>/send/', methods=['POST'])
@login_required
def send_message_api(conversation_id):
    conv = db.session.get(Conversation, conversation_id)
    if conv and conv.customer_id != current_user.id:
        return jsonify({'error': 'Unauthorized access to conversation.'}), 403
    if not conv:
        # Recover gracefully if open chat tab points to a conversation deleted during clear/reset
        conv = Conversation.query.filter_by(customer_id=current_user.id).order_by(Conversation.updated_at.desc()).first()
        if not conv:
            prof = HindsightMemoryService.ensure_profile(current_user)
            conv = Conversation(customer_id=current_user.id, title='New Support Conversation', language=prof.preferred_language)
            db.session.add(conv)
            db.session.commit()
    sys_cfg = SystemSettings.get_solo()

    allowed, retry_after = check_rate_limit(current_user.id, sys_cfg.rate_limit_per_minute)
    if not allowed:
        return jsonify({'error': f'Rate limit reached. Wait {retry_after}s before sending another message.'}), 429

    message_text = ''
    language = conv.language
    attachment_path = ''
    attachment_name = ''
    attachment_preview = ''

    if request.content_type and 'multipart/form-data' in request.content_type:
        message_text = request.form.get('message', '').strip()
        language = request.form.get('language', conv.language)
        mem_override = request.form.get('memory_enabled')
        provider_override = (request.form.get('llm_provider') or '').strip().lower()
        mode_override = (request.form.get('assistant_mode') or conv.assistant_mode or 'support').strip().lower()
        attachment = request.files.get('attachment')
        if attachment and attachment.filename:
            try:
                validate_chat_upload(attachment)
                attachment_preview = extract_chat_attachment_preview(attachment)
                cdir = os.path.join(current_app.config['UPLOAD_FOLDER'], 'chat_attachments')
                os.makedirs(cdir, exist_ok=True)
                safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(attachment.filename)}"
                attachment.save(os.path.join(cdir, safe_name))
                attachment_path = f"chat_attachments/{safe_name}"
                attachment_name = attachment.filename
            except Exception as exc:
                return jsonify({'error': str(exc)}), 400
    else:
        body = request.get_json(silent=True) or {}
        message_text = (body.get('message') or '').strip()
        language = body.get('language', conv.language)
        mem_override = body.get('memory_enabled')
        provider_override = (body.get('llm_provider') or '').strip().lower()
        mode_override = (body.get('assistant_mode') or conv.assistant_mode or 'support').strip().lower()

    if mode_override not in ('support', 'general'):
        mode_override = 'support'
    conv.assistant_mode = mode_override
    db.session.commit()

    if not message_text and not attachment_name:
        return jsonify({'error': 'Please enter a message or attach a supported file.'}), 400
    if not message_text and attachment_name:
        message_text = f"Please review my attached file: {attachment_name}"
    if language not in ('en', 'te'):
        language = 'en'

    profile = HindsightMemoryService.ensure_profile(current_user)
    use_hindsight = bool(profile.persistent_memory_enabled)
    if mem_override is not None:
        use_hindsight = mem_override is True or str(mem_override).lower() in ('true', '1', 'yes', 'on')

    orchestrator = HybridRAGOrchestrator()
    if mode_override == 'general':
        result = orchestrator.process_general_ai_message(
            customer=current_user,
            conversation=conv,
            user_message=message_text,
            language=language,
            attachment_path=attachment_path,
            attachment_name=attachment_name,
            attachment_preview=attachment_preview,
            persist_chat=True,
            llm_provider_override=provider_override if provider_override in ('gemini', 'groq') else None,
        )
        cust_msg = result['customer_message']
        asst_msg = result['assistant_message']
        pipeline_events = [
            {'stage': 'Conversation Mode', 'status': 'done', 'detail': 'General AI Mode (Isolated from support data)'},
            {'stage': 'Hindsight Recall Started', 'status': 'skipped', 'detail': 'Skipped — general conversations never pull support history'},
            {'stage': 'RAG Document Search Completed', 'status': 'skipped', 'detail': 'Skipped — company policy docs excluded'},
            {'stage': 'Response Generated', 'status': 'done' if not asst_msg.is_demo_mode else 'skipped', 'detail': f"Provider: {result['provider_used']} ({asst_msg.response_time_ms}ms)"},
            {'stage': 'Hindsight Retain Completed', 'status': 'skipped', 'detail': 'Skipped — kept separate from customer support memories'},
        ]
    else:
        result = orchestrator.process_customer_message(
            customer=current_user,
            conversation=conv,
            user_message=message_text,
            language=language,
            attachment_path=attachment_path,
            attachment_name=attachment_name,
            attachment_preview=attachment_preview,
            use_rag=True,
            use_hindsight=use_hindsight,
            persist_chat=True,
            llm_provider_override=provider_override if provider_override in ('gemini', 'groq') else None,
        )
        cust_msg = result['customer_message']
        asst_msg = result['assistant_message']
        pipeline_events = [
            {'stage': 'Customer Identified', 'status': 'done', 'detail': f"{current_user.display_name} ({profile.hindsight_bank_id})"},
            {'stage': 'Hindsight Recall Started', 'status': 'done' if use_hindsight else 'skipped', 'detail': result['memory_status']},
            {'stage': 'Relevant Memories Retrieved', 'status': 'done' if use_hindsight else 'skipped', 'detail': f"{len(asst_msg.memory_items_json or [])} item(s) recalled"},
            {'stage': 'Previous Failed Solutions Identified', 'status': 'done' if use_hindsight else 'skipped', 'detail': f"{len(result['failed_solutions'])} failed solution(s) checked"},
            {'stage': 'RAG Document Search Completed', 'status': 'done', 'detail': f"{len(asst_msg.citations_json or [])} source citation(s) in {asst_msg.rag_latency_ms}ms"},
            {'stage': 'Agent Tool Selected', 'status': 'done' if asst_msg.tool_calls_json else 'skipped', 'detail': asst_msg.decision_summary or 'Direct grounded orchestration'},
            {'stage': 'Response Generated', 'status': 'done', 'detail': f"Provider: {result['provider_used']} ({asst_msg.response_time_ms}ms)"},
            {'stage': 'Hindsight Retain Completed', 'status': 'done' if use_hindsight else 'skipped', 'detail': 'Sanitized interaction retained to isolated bank' if use_hindsight else 'Retain skipped (Memory OFF)'},
        ]

    return jsonify({
        'ok': True,
        'conversation_id': conv.id,
        'conversation_title': conv.title,
        'assistant_mode': mode_override,
        'recommended_mode': result.get('recommended_mode', mode_override),
        'mode_recommendation_reason': result.get('mode_recommendation_reason', ''),
        'provider_used': result['provider_used'],
        'use_hindsight': use_hindsight if mode_override == 'support' else False,
        'pipeline_events': pipeline_events,
        'customer_message': {
            'id': cust_msg.id,
            'content': cust_msg.content,
            'attachment_name': cust_msg.attachment_name,
            'sentiment_label': cust_msg.sentiment_label,
            'intent_label': cust_msg.intent_label,
            'created_at': cust_msg.created_at.strftime('%H:%M'),
        },
        'assistant_message': {
            'id': asst_msg.id,
            'content': asst_msg.content,
            'intent_label': asst_msg.intent_label,
            'citations': asst_msg.citations_json,
            'rag_chunks': asst_msg.rag_chunks_json,
            'related_articles': result['related_articles'],
            'memory_used_summary': asst_msg.memory_used_summary,
            'recalled_memories': asst_msg.memory_items_json,
            'recommended_solutions': asst_msg.recommended_solutions_json,
            'failed_solutions': result['failed_solutions'],
            'tool_calls': asst_msg.tool_calls_json,
            'decision_summary': asst_msg.decision_summary,
            'hindsight_contributed': asst_msg.hindsight_contributed,
            'solution_suggested': asst_msg.solution_suggested,
            'solution_attempt_id': asst_msg.solution_attempt_id,
            'sufficient_knowledge': asst_msg.sufficient_knowledge,
            'escalation_recommended': asst_msg.escalation_recommended,
            'escalation_reason': result['escalation_reason'],
            'memory_available': asst_msg.memory_available,
            'hindsight_live': result['hindsight_live'],
            'is_demo_mode': asst_msg.is_demo_mode,
            'rag_latency_ms': asst_msg.rag_latency_ms,
            'response_time_ms': asst_msg.response_time_ms,
            'created_at': asst_msg.created_at.strftime('%H:%M'),
        },
        'is_recurring': result['is_recurring'],
        'memory_status': result['memory_status'],
    })


@assistant_bp.route('/api/c/<conversation_id>/mode/', methods=['POST'])
@login_required
def set_conversation_mode_api(conversation_id):
    conv = Conversation.query.filter_by(id=conversation_id, customer_id=current_user.id).first_or_404()
    data = request.get_json(silent=True) or {}
    mode = (data.get('assistant_mode') or 'support').strip().lower()
    if mode not in ('support', 'general'):
        return jsonify({'error': 'Invalid mode'}), 400
    conv.assistant_mode = mode
    db.session.commit()
    return jsonify({'ok': True, 'assistant_mode': mode})


@assistant_bp.route('/api/toggle-memory/', methods=['POST'])
@login_required
def toggle_memory_api():
    profile = HindsightMemoryService.ensure_profile(current_user)
    data = request.get_json(silent=True) or {}
    if 'enabled' in data:
        profile.persistent_memory_enabled = bool(data.get('enabled'))
    else:
        profile.persistent_memory_enabled = not bool(profile.persistent_memory_enabled)
    db.session.commit()
    log_audit(current_user, 'memory_toggled_chat', 'CustomerProfile', profile.id, f"enabled={profile.persistent_memory_enabled}")
    return jsonify({'ok': True, 'enabled': bool(profile.persistent_memory_enabled), 'bank_id': profile.hindsight_bank_id})


@assistant_bp.route('/api/solution-outcome/', methods=['POST'])
@login_required
def solution_outcome_api():
    """
    Self-Improving Feedback Loop endpoint:
    Records customer-confirmed 'Yes, it worked' or 'No, still facing issue',
    stores the outcome in Hindsight, updates complaint/ticket status/priority,
    and returns an alternative solution when the step failed.
    """
    data = request.get_json(silent=True) or request.form
    solution_title = (data.get('solution_title') or 'Recommended troubleshooting step').strip()
    worked_raw = data.get('worked')
    worked = worked_raw is True or str(worked_raw).lower() in ('true', '1', 'yes')
    attempt_id = data.get('attempt_id')
    conversation_id = data.get('conversation_id')

    conv = None
    if conversation_id:
        conv = Conversation.query.filter_by(id=conversation_id, customer_id=current_user.id).first()

    registry = AgentToolRegistry(customer=current_user, conversation=conv, hindsight_enabled=True, rag_enabled=True)
    res = registry.execute('record_solution_feedback', {
        'solution_title': solution_title,
        'worked': worked,
        'attempt_id': int(attempt_id) if attempt_id else None,
        'notes': 'Customer confirmed via feedback button in AI Chat.',
    })

    alt_guidance = ''
    alt_citations = []
    if not worked:
        rag_res = registry.execute('search_knowledge_base', {
            'query': f"alternative troubleshooting steps when {solution_title} failed",
            'top_k': 3,
        })
        alt_citations = rag_res.get('citations', [])
        if alt_citations:
            alt_guidance = (
                f"Recorded '{solution_title}' as unsuccessful in Hindsight memory and increased issue priority. "
                f"Alternative guidance from '{alt_citations[0]['title']}': {alt_citations[0]['excerpt']}"
            )
        else:
            alt_guidance = (
                f"Recorded '{solution_title}' as unsuccessful in Hindsight memory so it won't be repeated. "
                "Let's escalate to a human technical specialist or try line signal diagnostics."
            )
    else:
        alt_guidance = f"Great! Marked '{solution_title}' as successful in Hindsight memory and updated your open issue status."

    return jsonify({
        'ok': True,
        'worked': worked,
        'outcome': res.get('outcome'),
        'ticket_updated': res.get('ticket_updated'),
        'message': alt_guidance,
        'citations': alt_citations,
    })


@assistant_bp.route('/api/c/<conversation_id>/regenerate/', methods=['POST'])
@login_required
def regenerate_api(conversation_id):
    conv = Conversation.query.filter_by(id=conversation_id, customer_id=current_user.id).first_or_404()
    last_cust = (
        Message.query.filter_by(conversation_id=conv.id, sender_type='customer')
        .order_by(Message.created_at.desc())
        .first()
    )
    if not last_cust:
        return jsonify({'error': 'No customer message found to regenerate.'}), 400

    last_asst = (
        Message.query.filter(
            Message.conversation_id == conv.id,
            Message.sender_type == 'assistant',
            Message.created_at >= last_cust.created_at,
        )
        .order_by(Message.created_at.desc())
        .first()
    )
    if last_asst:
        db.session.delete(last_asst)
        db.session.commit()

    profile = HindsightMemoryService.ensure_profile(current_user)
    orch = HybridRAGOrchestrator()
    if (conv.assistant_mode or 'support') == 'general':
        res = orch.process_general_ai_message(
            customer=current_user,
            conversation=conv,
            user_message=last_cust.content,
            language=conv.language,
            persist_chat=False,
        )
    else:
        res = orch.process_customer_message(
            customer=current_user,
            conversation=conv,
            user_message=last_cust.content,
            language=conv.language,
            use_rag=True,
            use_hindsight=bool(profile.persistent_memory_enabled),
            persist_chat=False,
        )
    new_msg = Message(
        conversation_id=conv.id,
        sender_type='assistant',
        content=res['reply_text'],
        intent_label=res['intent'],
        citations_json=res['citations'],
        rag_chunks_json=[{k: v for k, v in c.items() if k != 'content'} for c in res['rag_chunks']],
        memory_used_summary=f"Regenerated using {len(res['citations'])} RAG source(s) & {len(res['recalled_memories'])} memory item(s).",
        memory_items_json=res['recalled_memories'],
        recommended_solutions_json=res['recommended_solutions'],
        tool_calls_json=res['tool_calls'],
        decision_summary=res['decision_summary'],
        hindsight_contributed=res['hindsight_contributed'],
        solution_suggested=res['solution_suggested'],
        sufficient_knowledge=res['sufficient_knowledge'],
        escalation_recommended=res['escalation_recommended'],
        memory_available=res['memory_available'],
        is_demo_mode=res['is_demo_mode'],
        rag_latency_ms=res['rag_latency_ms'],
        response_time_ms=res['total_latency_ms'],
    )
    db.session.add(new_msg)
    db.session.commit()

    return jsonify({
        'ok': True,
        'assistant_message': {
            'id': new_msg.id,
            'content': new_msg.content,
            'intent_label': new_msg.intent_label,
            'citations': new_msg.citations_json,
            'rag_chunks': new_msg.rag_chunks_json,
            'related_articles': res['related_articles'],
            'memory_used_summary': new_msg.memory_used_summary,
            'recalled_memories': new_msg.memory_items_json,
            'recommended_solutions': new_msg.recommended_solutions_json,
            'failed_solutions': res['failed_solutions'],
            'tool_calls': new_msg.tool_calls_json,
            'decision_summary': new_msg.decision_summary,
            'hindsight_contributed': new_msg.hindsight_contributed,
            'solution_suggested': new_msg.solution_suggested,
            'is_demo_mode': new_msg.is_demo_mode,
            'rag_latency_ms': new_msg.rag_latency_ms,
            'created_at': new_msg.created_at.strftime('%H:%M'),
        },
    })


@assistant_bp.route('/api/feedback/<int:message_id>/', methods=['POST'])
@login_required
def feedback_api(message_id):
    msg = Message.query.join(Conversation).filter(
        Message.id == message_id, Conversation.customer_id == current_user.id
    ).first_or_404()
    payload = request.get_json(silent=True) or request.form
    rating = payload.get('rating')
    comment = (payload.get('comment') or '').strip()
    if rating not in ('like', 'dislike'):
        return jsonify({'error': 'Invalid rating'}), 400

    fb = CustomerFeedback.query.filter_by(message_id=msg.id, customer_id=current_user.id).first()
    if fb:
        fb.rating = rating
        fb.comment = comment
    else:
        fb = CustomerFeedback(
            message_id=msg.id,
            customer_id=current_user.id,
            conversation_id=msg.conversation_id,
            rating=rating,
            comment=comment,
        )
        db.session.add(fb)
    db.session.commit()

    HindsightMemoryService().retain_memory(
        customer=current_user,
        content=f"Customer rated assistant response '{msg.content[:120]}' as {rating}. {comment}",
        category='feedback',
        summary=f"Response feedback: {rating}",
        conversation_id=msg.conversation_id,
    )
    return jsonify({'ok': True, 'rating': fb.rating})


@assistant_bp.route('/api/c/<conversation_id>/escalate/', methods=['POST'])
@login_required
def escalate_api(conversation_id):
    conv = Conversation.query.filter_by(id=conversation_id, customer_id=current_user.id).first_or_404()
    last_user = (
        Message.query.filter_by(conversation_id=conv.id, sender_type='customer')
        .order_by(Message.created_at.desc())
        .first()
    )
    reason = last_user.content if last_user else conv.title
    res = AgentToolRegistry(customer=current_user, conversation=conv).execute('escalate_to_human', {
        'reason': reason,
        'priority': 'High',
    })
    tid = res.get('ticket_id', '')
    db.session.add(Message(
        conversation_id=conv.id,
        sender_type='system',
        content=f"Conversation escalated to Human Support. Ticket {tid} has been created.",
    ))
    db.session.add(Notification(
        recipient_id=current_user.id,
        title=f"Escalated to Human Support ({tid})",
        message='A human specialist has been notified with your conversation summary and memory history.',
        notification_type='escalation',
        link=f"/portal/tickets/{tid}/",
    ))
    db.session.commit()
    log_audit(current_user, 'conversation_escalated', 'SupportTicket', tid, f"Conversation {conv.id}")
    return jsonify({'ok': True, 'ticket_id': tid, 'ticket_url': f"/portal/tickets/{tid}/"})


@assistant_bp.route('/api/c/<conversation_id>/clear/', methods=['POST'])
@login_required
def clear_api(conversation_id):
    conv = Conversation.query.filter_by(id=conversation_id, customer_id=current_user.id).first_or_404()
    Message.query.filter_by(conversation_id=conv.id).delete()
    conv.title = 'New Support Conversation'
    conv.summary = ''
    db.session.commit()
    return jsonify({'ok': True})


# ==============================================================================
# Memory Comparison Dashboard (Hackathon Demo Star Feature)
# ==============================================================================
@assistant_bp.route('/memory-comparison/')
@login_required
def memory_comparison():
    profile = HindsightMemoryService.ensure_profile(current_user)
    customers = User.query.filter_by(role=User.ROLE_CUSTOMER).order_by(User.id.asc()).all() if current_user.is_staff_member else [current_user]
    return render_template(
        'ai_assistant/memory_comparison.html',
        profile=profile,
        customers=customers,
    )


@assistant_bp.route('/api/memory-comparison/run/', methods=['POST'])
@login_required
def memory_comparison_run_api():
    data = request.get_json(silent=True) or {}
    query = (data.get('query') or '').strip()
    mode = data.get('mode', 'all')
    memory_toggle = data.get('memory_enabled', True)
    target_cust_id = data.get('customer_id')

    if not query:
        return jsonify({'error': 'Please enter a customer query to compare.'}), 400

    target_customer = current_user
    if target_cust_id and current_user.is_staff_member:
        found = db.session.get(User, int(target_cust_id))
        if found:
            target_customer = found

    orchestrator = HybridRAGOrchestrator()
    mode_configs = {
        'rag_only': {'label': 'Gemini + RAG (Without Hindsight)', 'use_rag': True, 'use_hindsight': False},
        'hindsight_only': {'label': 'Gemini + Hindsight (Without RAG)', 'use_rag': False, 'use_hindsight': bool(memory_toggle)},
        'hybrid': {'label': 'Gemini + RAG + Hindsight (Full Hybrid)', 'use_rag': True, 'use_hindsight': bool(memory_toggle)},
    }

    selected_keys = ['rag_only', 'hindsight_only', 'hybrid'] if mode == 'all' else ([mode] if mode in mode_configs else ['hybrid'])
    outputs = []

    for key in selected_keys:
        cfg = mode_configs[key]
        res = orchestrator.process_customer_message(
            customer=target_customer,
            conversation=None,
            user_message=query,
            language='en',
            use_rag=cfg['use_rag'],
            use_hindsight=cfg['use_hindsight'],
            persist_chat=False,
        )
        outputs.append({
            'mode_key': key,
            'label': cfg['label'],
            'use_rag': cfg['use_rag'],
            'use_hindsight': cfg['use_hindsight'],
            'reply': res['reply_text'],
            'provider_used': res['provider_used'],
            'recalled_memories': res['recalled_memories'],
            'rag_chunks': [{k: v for k, v in c.items() if k != 'content'} for c in res['rag_chunks']],
            'citations': res['citations'],
            'failed_solutions': res['failed_solutions'],
            'tool_calls': res['tool_calls'],
            'decision_summary': res['decision_summary'],
            'memory_status': res['memory_status'],
            'hindsight_contributed': res['hindsight_contributed'],
            'latency_ms': res['total_latency_ms'],
            'rag_latency_ms': res['rag_latency_ms'],
            'hindsight_latency_ms': res['hindsight_latency_ms'],
        })

    return jsonify({'ok': True, 'query': query, 'customer_name': target_customer.display_name, 'results': outputs})


# ==============================================================================
# Customer Memory Centre & Chronological Memory Timeline
# ==============================================================================
@assistant_bp.route('/memory-centre/', methods=['GET', 'POST'])
@login_required
def memory_centre():
    profile = HindsightMemoryService.ensure_profile(current_user)
    memory_svc = HindsightMemoryService()

    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'toggle_memory':
            profile.persistent_memory_enabled = not profile.persistent_memory_enabled
            db.session.commit()
            log_audit(current_user, 'memory_toggled', 'CustomerProfile', profile.id, f"enabled={profile.persistent_memory_enabled}")
            flash('Persistent AI memory enabled.' if profile.persistent_memory_enabled else 'Persistent AI memory paused.', 'success')
            return redirect(url_for('assistant.memory_centre'))

        if action == 'edit_memory':
            mem_id = request.form.get('memory_id')
            summary = request.form.get('summary', '').strip()
            content = request.form.get('content', '').strip()
            category = request.form.get('category', 'support_summary')
            if mem_id and summary and content:
                memory_svc.update_memory(current_user, int(mem_id), summary, content, category)
                log_audit(current_user, 'memory_corrected', 'MemoryReference', mem_id, 'Customer updated remembered fact')
                flash('Memory entry updated.', 'success')
            return redirect(url_for('assistant.memory_centre'))

        if action == 'delete_memory':
            mem_id = request.form.get('memory_id')
            if mem_id and memory_svc.delete_memory(current_user, int(mem_id)):
                log_audit(current_user, 'memory_deleted', 'MemoryReference', mem_id, 'Customer deleted single memory')
                flash('Memory entry deleted.', 'success')
            return redirect(url_for('assistant.memory_centre'))

        if action == 'delete_all':
            res = memory_svc.clear_all_memories(current_user)
            log_audit(current_user, 'memory_cleared_all', 'CustomerProfile', profile.id, f"Deleted {res['deleted_count']} entries")
            flash(f"All {res['deleted_count']} personal memory entries have been deleted.", 'success')
            return redirect(url_for('assistant.memory_centre'))

    search_q = request.args.get('q', '').strip()
    cat_filter = request.args.get('category', '').strip()
    mems_q = MemoryReference.query.filter_by(customer_id=current_user.id, is_active=True)
    if search_q:
        pat = f"%{search_q}%"
        mems_q = mems_q.filter(or_(MemoryReference.summary.ilike(pat), MemoryReference.content.ilike(pat)))
    if cat_filter:
        mems_q = mems_q.filter_by(category=cat_filter)

    memories_list = mems_q.order_by(MemoryReference.created_at.desc()).all()
    reflection = memory_svc.reflect_on_customer(current_user, 'Summarize recurring issues, solutions, and preferences')
    recurring_complaints = Complaint.query.filter_by(customer_id=current_user.id, is_recurring=True).all()
    all_complaints = Complaint.query.filter_by(customer_id=current_user.id).order_by(Complaint.created_at.desc()).all()
    successful_solutions = SolutionAttempt.query.filter_by(customer_id=current_user.id, outcome='successful').order_by(SolutionAttempt.updated_at.desc()).all()
    failed_solutions = SolutionAttempt.query.filter_by(customer_id=current_user.id, outcome='unsuccessful').order_by(SolutionAttempt.updated_at.desc()).all()
    learned_preferences = MemoryReference.query.filter_by(customer_id=current_user.id, category='preference', is_active=True).all()

    return render_template(
        'ai_assistant/memory_centre.html',
        profile=profile,
        memories=memories_list,
        category_choices=MemoryReference.CATEGORY_CHOICES,
        search_q=search_q,
        cat_filter=cat_filter,
        reflection=reflection,
        recurring_complaints=recurring_complaints,
        all_complaints=all_complaints,
        successful_solutions=successful_solutions,
        failed_solutions=failed_solutions,
        learned_preferences=learned_preferences,
    )
