import csv
import io
import json
import os
import re
import uuid
from datetime import timedelta
from functools import wraps
from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    Response,
    url_for,
)
from flask_login import current_user, login_required
import openpyxl
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import func, or_
from werkzeug.utils import secure_filename
from extensions import db
from models import (
    AuditLog,
    Complaint,
    ContactRequest,
    Conversation,
    CustomerFeedback,
    CustomerProfile,
    DocumentChunk,
    EvaluationRun,
    FAQ,
    KnowledgeBaseArticle,
    KnowledgeDocument,
    MemoryReference,
    Message,
    Notification,
    RAGRetrievalLog,
    SolutionAttempt,
    SupportTicket,
    SystemSettings,
    TicketStatusHistory,
    ToolExecutionLog,
    User,
    utcnow,
)
from services.evaluation_service import check_api_health, run_repeatable_evaluation
from services.hindsight_service import HindsightMemoryService
from services.rag_service import HybridRAGService, get_chroma_collection
from services.security import log_audit, validate_kb_upload

admin_bp = Blueprint('admin_bp', __name__, url_prefix='/admin-portal')


def staff_required(view_func):
    @wraps(view_func)
    @login_required
    def _wrapped(*args, **kwargs):
        if not current_user.is_staff_member:
            abort(403)
        return view_func(*args, **kwargs)
    return _wrapped


def _date_cutoff(range_key: str):
    now = utcnow()
    if range_key == '7d':
        return now - timedelta(days=7), 7
    if range_key == '90d':
        return now - timedelta(days=90), 30
    if range_key == 'all':
        return None, 30
    return now - timedelta(days=30), 14


def _slugify(text: str) -> str:
    base = re.sub(r'[^a-z0-9]+', '-', (text or '').lower()).strip('-')[:180] or 'article'
    slug = base
    n = 1
    while KnowledgeBaseArticle.query.filter_by(slug=slug).first():
        slug = f"{base}-{n}"
        n += 1
    return slug


@admin_bp.route('/')
@staff_required
def dashboard():
    range_key = request.args.get('range', '30d')
    cutoff, trend_days = _date_cutoff(range_key)

    conv_q = Conversation.query
    comp_q = Complaint.query
    ticket_q = SupportTicket.query
    msg_q = Message.query
    fb_q = CustomerFeedback.query
    rag_q = RAGRetrievalLog.query

    if cutoff:
        conv_q = conv_q.filter(Conversation.created_at >= cutoff)
        comp_q = comp_q.filter(Complaint.created_at >= cutoff)
        ticket_q = ticket_q.filter(SupportTicket.created_at >= cutoff)
        msg_q = msg_q.filter(Message.created_at >= cutoff)
        fb_q = fb_q.filter(CustomerFeedback.created_at >= cutoff)
        rag_q = rag_q.filter(RAGRetrievalLog.created_at >= cutoff)

    total_customers = User.query.filter_by(role=User.ROLE_CUSTOMER).count()
    total_conversations = conv_q.count()
    all_comps = comp_q.all()
    active_complaints = sum(1 for c in all_comps if c.status not in ('Resolved', 'Closed'))
    resolved_complaints = sum(1 for c in all_comps if c.status in ('Resolved', 'Closed'))
    recurring_complaints = sum(1 for c in all_comps if c.is_recurring)

    all_tickets = ticket_q.all()
    pending_tickets = sum(1 for t in all_tickets if t.status in ('Open', 'In Progress', 'Pending'))
    escalated_tickets = sum(1 for t in all_tickets if t.status == 'Escalated')

    avg_resp_ms = int(
        db.session.query(func.avg(Message.response_time_ms))
        .filter(Message.sender_type == 'assistant', Message.response_time_ms > 0)
        .scalar() or 0
    )

    total_fb = fb_q.count()
    likes = fb_q.filter_by(rating='like').count()
    feedback_score = round((likes / total_fb) * 100, 1) if total_fb else 100.0

    asst_msgs = msg_q.filter_by(sender_type='assistant').all()
    total_asst = len(asst_msgs)
    mem_ok = sum(1 for m in asst_msgs if m.memory_available)
    memory_success_rate = round((mem_ok / total_asst) * 100, 1) if total_asst else 100.0

    indexed_docs_count = KnowledgeDocument.query.filter_by(status='indexed').count()
    total_chunks_count = DocumentChunk.query.count()

    today = utcnow().date()
    day_labels, conv_series, recurring_series, resp_time_series = [], [], [], []
    for offset in range(trend_days - 1, -1, -1):
        d = today - timedelta(days=offset)
        day_labels.append(d.strftime('%b %d'))
        d0 = utcnow().replace(year=d.year, month=d.month, day=d.day, hour=0, minute=0, second=0, microsecond=0)
        d1 = d0 + timedelta(days=1)
        conv_series.append(Conversation.query.filter(Conversation.created_at >= d0, Conversation.created_at < d1).count())
        recurring_series.append(Complaint.query.filter(Complaint.created_at >= d0, Complaint.created_at < d1, Complaint.is_recurring.is_(True)).count())
        day_avg = (
            db.session.query(func.avg(Message.response_time_ms))
            .filter(Message.sender_type == 'assistant', Message.created_at >= d0, Message.created_at < d1, Message.response_time_ms > 0)
            .scalar() or 0
        )
        resp_time_series.append(round(day_avg))

    cat_map = {}
    for c in all_comps:
        cat_map[c.category] = cat_map.get(c.category, 0) + 1
    cat_labels = list(cat_map.keys()) or ['No Data']
    cat_values = list(cat_map.values()) or [0]

    cust_msgs = msg_q.filter_by(sender_type='customer').all()
    sent_labels = ['Positive', 'Neutral', 'Negative', 'Frustrated']
    sent_values = [
        sum(1 for m in cust_msgs if m.sentiment_label == 'positive'),
        sum(1 for m in cust_msgs if m.sentiment_label == 'neutral'),
        sum(1 for m in cust_msgs if m.sentiment_label == 'negative'),
        sum(1 for m in cust_msgs if m.sentiment_label == 'frustrated'),
    ]

    prio_labels = ['Low', 'Medium', 'High', 'Urgent']
    prio_values = [sum(1 for t in all_tickets if t.priority == p) for p in prio_labels]

    recent_tickets = SupportTicket.query.order_by(SupportTicket.created_at.desc()).limit(6).all()
    recent_audits = AuditLog.query.order_by(AuditLog.created_at.desc()).limit(6).all()

    return render_template(
        'admin_portal/dashboard.html',
        range_key=range_key,
        total_customers=total_customers,
        total_conversations=total_conversations,
        active_complaints=active_complaints,
        resolved_complaints=resolved_complaints,
        pending_tickets=pending_tickets,
        escalated_tickets=escalated_tickets,
        recurring_complaints=recurring_complaints,
        avg_resp_ms=avg_resp_ms,
        feedback_score=feedback_score,
        memory_success_rate=memory_success_rate,
        indexed_docs_count=indexed_docs_count,
        total_chunks_count=total_chunks_count,
        recent_tickets=recent_tickets,
        recent_audits=recent_audits,
        day_labels_json=json.dumps(day_labels),
        conv_series_json=json.dumps(conv_series),
        recurring_series_json=json.dumps(recurring_series),
        resp_time_series_json=json.dumps(resp_time_series),
        cat_labels_json=json.dumps(cat_labels),
        cat_values_json=json.dumps(cat_values),
        sent_labels_json=json.dumps(sent_labels),
        sent_values_json=json.dumps(sent_values),
        prio_labels_json=json.dumps(prio_labels),
        prio_values_json=json.dumps(prio_values),
        res_labels_json=json.dumps(['Resolved / Closed', 'Active / Open']),
        res_values_json=json.dumps([resolved_complaints, active_complaints]),
    )


# ==============================================================================
# RAG Knowledge Base Management Dashboard (Upload, Preview, Index, Search, Monitor)
# ==============================================================================
@admin_bp.route('/rag-knowledge-base/', methods=['GET', 'POST'])
@staff_required
def rag_knowledge_base():
    rag_svc = HybridRAGService()

    if request.method == 'POST':
        file_obj = request.files.get('document')
        title = request.form.get('title', '').strip()
        category = request.form.get('category', 'General Knowledge').strip()
        access_level = request.form.get('access_level', 'public').strip()

        try:
            file_type = validate_kb_upload(file_obj)
            kb_dir = current_app.config['KB_UPLOAD_FOLDER']
            os.makedirs(kb_dir, exist_ok=True)
            safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(file_obj.filename)}"
            save_path = os.path.join(kb_dir, safe_name)
            file_obj.save(save_path)

            doc = KnowledgeDocument(
                title=title or os.path.splitext(file_obj.filename)[0],
                filename=file_obj.filename,
                file_path=save_path,
                file_type=file_type,
                category=category,
                access_level=access_level if access_level in ('public', 'customer', 'internal') else 'public',
                status='pending',
                embedding_status='Queued for Indexing',
                uploaded_by_id=current_user.id,
            )
            db.session.add(doc)
            db.session.commit()

            res = rag_svc.index_document(doc)
            if res['ok']:
                log_audit(current_user, 'rag_document_indexed', 'KnowledgeDocument', doc.id, f"{doc.filename} ({res['chunk_count']} chunks)")
                flash(f"Document '{doc.title}' indexed into ChromaDB ({res['chunk_count']} chunks).", 'success')
            else:
                flash(f"Document saved, but indexing failed: {res.get('error')}", 'danger')
        except Exception as exc:
            flash(str(exc), 'danger')
        return redirect(url_for('admin_bp.rag_knowledge_base'))

    docs = KnowledgeDocument.query.order_by(KnowledgeDocument.updated_at.desc()).all()
    total_docs = len(docs)
    indexed_docs = sum(1 for d in docs if d.status == 'indexed')
    total_chunks = DocumentChunk.query.count()
    chroma_count = get_chroma_collection(current_app.config['CHROMA_PERSIST_DIR']).count()

    # RAG & Hindsight monitoring metrics
    rag_logs = RAGRetrievalLog.query.order_by(RAGRetrievalLog.created_at.desc()).limit(25).all()
    avg_rag_ms = int(db.session.query(func.avg(RAGRetrievalLog.rag_latency_ms)).scalar() or 0)
    avg_hs_ms = int(db.session.query(func.avg(RAGRetrievalLog.hindsight_latency_ms)).scalar() or 0)
    avg_sim = round(float(db.session.query(func.avg(RAGRetrievalLog.top_similarity_score)).scalar() or 0.0), 3)
    sufficient_rate = round(
        (sum(1 for l in rag_logs if l.sufficient_context) / len(rag_logs)) * 100, 1
    ) if rag_logs else 100.0
    total_memories = MemoryReference.query.filter_by(is_active=True).count()
    synced_memories = MemoryReference.query.filter_by(is_active=True, synced_to_hindsight=True).count()

    return render_template(
        'admin_portal/rag_knowledge_base.html',
        docs=docs,
        category_choices=KnowledgeDocument.CATEGORY_CHOICES,
        access_choices=KnowledgeDocument.ACCESS_CHOICES,
        total_docs=total_docs,
        indexed_docs=indexed_docs,
        total_chunks=total_chunks,
        chroma_count=chroma_count,
        rag_logs=rag_logs[:12],
        avg_rag_ms=avg_rag_ms,
        avg_hs_ms=avg_hs_ms,
        avg_sim=avg_sim,
        sufficient_rate=sufficient_rate,
        total_memories=total_memories,
        synced_memories=synced_memories,
    )


@admin_bp.route('/rag-knowledge-base/<int:doc_id>/preview/')
@staff_required
def rag_document_preview(doc_id):
    doc = KnowledgeDocument.query.get_or_404(doc_id)
    chunks = doc.chunks.order_by(DocumentChunk.chunk_index.asc()).all()
    return render_template(
        'admin_portal/rag_doc_preview.html',
        doc=doc,
        chunks=chunks,
        category_choices=KnowledgeDocument.CATEGORY_CHOICES,
        access_choices=KnowledgeDocument.ACCESS_CHOICES,
    )


@admin_bp.route('/rag-knowledge-base/<int:doc_id>/update/', methods=['POST'])
@staff_required
def rag_document_update(doc_id):
    doc = KnowledgeDocument.query.get_or_404(doc_id)
    doc.title = request.form.get('title', doc.title).strip() or doc.title
    doc.category = request.form.get('category', doc.category)
    doc.access_level = request.form.get('access_level', doc.access_level)

    replacement_file = request.files.get('document')
    if replacement_file and replacement_file.filename:
        try:
            ftype = validate_kb_upload(replacement_file)
            if doc.file_path and os.path.exists(doc.file_path):
                try:
                    os.remove(doc.file_path)
                except OSError:
                    pass
            kb_dir = current_app.config['KB_UPLOAD_FOLDER']
            os.makedirs(kb_dir, exist_ok=True)
            safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(replacement_file.filename)}"
            save_path = os.path.join(kb_dir, safe_name)
            replacement_file.save(save_path)
            doc.filename = replacement_file.filename
            doc.file_path = save_path
            doc.file_type = ftype
        except Exception as exc:
            flash(str(exc), 'danger')
            return redirect(url_for('admin_bp.rag_document_preview', doc_id=doc.id))

    db.session.commit()
    res = HybridRAGService().index_document(doc)
    log_audit(current_user, 'rag_document_updated', 'KnowledgeDocument', doc.id, f"Re-indexed={res.get('ok')}")
    flash(f"Document '{doc.title}' updated and re-indexed in ChromaDB.", 'success')
    return redirect(url_for('admin_bp.rag_document_preview', doc_id=doc.id))


@admin_bp.route('/rag-knowledge-base/<int:doc_id>/reindex/', methods=['POST'])
@staff_required
def rag_document_reindex(doc_id):
    doc = KnowledgeDocument.query.get_or_404(doc_id)
    res = HybridRAGService().index_document(doc)
    log_audit(current_user, 'rag_document_reindexed', 'KnowledgeDocument', doc.id, f"chunks={res.get('chunk_count', 0)}")
    flash(
        f"Re-indexed '{doc.title}' ({res.get('chunk_count', 0)} chunks)." if res['ok'] else f"Re-index failed: {res.get('error')}",
        'success' if res['ok'] else 'danger',
    )
    return redirect(request.referrer or url_for('admin_bp.rag_knowledge_base'))


@admin_bp.route('/rag-knowledge-base/<int:doc_id>/delete/', methods=['POST'])
@staff_required
def rag_document_delete(doc_id):
    doc = KnowledgeDocument.query.get_or_404(doc_id)
    title = doc.title
    HybridRAGService().delete_document(doc)
    log_audit(current_user, 'rag_document_deleted', 'KnowledgeDocument', doc_id, f"Deleted {title} and its ChromaDB embeddings")
    flash(f"Deleted document '{title}' and removed all vector embeddings from ChromaDB.", 'success')
    return redirect(url_for('admin_bp.rag_knowledge_base'))


@admin_bp.route('/rag-knowledge-base/test-search/', methods=['POST'])
@staff_required
def rag_semantic_search_api():
    data = request.get_json(silent=True) or request.form
    query = (data.get('query') or '').strip()
    role_scope = data.get('role_scope', 'customer')
    cat = (data.get('category') or '').strip() or None
    if not query:
        return jsonify({'error': 'Enter a semantic test query.'}), 400
    res = HybridRAGService().retrieve(
        query=query,
        user_role=role_scope,
        top_k=5,
        min_similarity=0.10,
        category_filter=cat,
    )
    return jsonify({
        'ok': True,
        'query': query,
        'latency_ms': res['latency_ms'],
        'top_similarity': res['top_similarity'],
        'chunks': res['chunks'],
        'citations': res['citations'],
    })


# ==============================================================================
# Customer, Conversation, Complaint, Ticket, Analytics & Export Views
# ==============================================================================
@admin_bp.route('/customers/')
@staff_required
def customers():
    q = request.args.get('q', '').strip()
    status_f = request.args.get('status', '').strip()
    query = User.query.filter_by(role=User.ROLE_CUSTOMER)
    if q:
        pat = f"%{q}%"
        query = query.filter(or_(User.username.ilike(pat), User.email.ilike(pat), User.full_name.ilike(pat), User.phone_number.ilike(pat)))
    if status_f == 'active':
        query = query.filter_by(is_active_account=True)
    elif status_f == 'inactive':
        query = query.filter_by(is_active_account=False)
    return render_template('admin_portal/customers.html', customers=query.order_by(User.date_joined.desc()).all(), q=q, status_f=status_f)


@admin_bp.route('/customers/<int:user_id>/', methods=['GET', 'POST'])
@staff_required
def customer_detail(user_id):
    customer = User.query.filter_by(id=user_id, role=User.ROLE_CUSTOMER).first_or_404()
    prof = HindsightMemoryService.ensure_profile(customer)
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'edit_customer':
            customer.full_name = request.form.get('full_name', customer.full_name).strip()
            customer.email = request.form.get('email', customer.email).strip().lower()
            customer.phone_number = request.form.get('phone_number', customer.phone_number).strip()
            prof.company_name = request.form.get('company_name', prof.company_name).strip()
            prof.preferred_language = request.form.get('preferred_language', prof.preferred_language)
            db.session.commit()
            log_audit(current_user, 'admin_edited_customer', 'User', customer.id, f"Edited {customer.username}")
            flash('Customer details updated.', 'success')
            return redirect(url_for('admin_bp.customer_detail', user_id=customer.id))
        if action == 'toggle_active':
            customer.is_active_account = not customer.is_active_account
            db.session.commit()
            log_audit(current_user, 'admin_toggled_customer_status', 'User', customer.id, f"is_active={customer.is_active_account}")
            flash(f"Customer account {'activated' if customer.is_active_account else 'deactivated'}.", 'success')
            return redirect(url_for('admin_bp.customer_detail', user_id=customer.id))
        if action == 'delete_customer':
            uname = customer.username
            db.session.delete(customer)
            db.session.commit()
            log_audit(current_user, 'admin_deleted_customer', 'User', user_id, f"Deleted {uname}")
            flash(f"Customer account '{uname}' deleted.", 'success')
            return redirect(url_for('admin_bp.customers'))

    convs = Conversation.query.filter_by(customer_id=customer.id).order_by(Conversation.updated_at.desc()).limit(10).all()
    comps = Complaint.query.filter_by(customer_id=customer.id).order_by(Complaint.created_at.desc()).limit(10).all()
    mems = MemoryReference.query.filter_by(customer_id=customer.id, is_active=True).order_by(MemoryReference.updated_at.desc()).limit(20).all()
    return render_template('admin_portal/customer_detail.html', customer=customer, profile=prof, conversations=convs, complaints=comps, memories=mems)


@admin_bp.route('/conversations/')
@staff_required
def conversations():
    q = request.args.get('q', '').strip()
    status_f = request.args.get('status', '').strip()
    query = Conversation.query.join(User, Conversation.customer_id == User.id)
    if q:
        pat = f"%{q}%"
        query = query.filter(or_(Conversation.title.ilike(pat), Conversation.summary.ilike(pat), User.username.ilike(pat), User.full_name.ilike(pat)))
    if status_f:
        query = query.filter(Conversation.status == status_f)
    return render_template('admin_portal/conversations.html', conversations=query.order_by(Conversation.updated_at.desc()).all(), q=q, status_f=status_f)


@admin_bp.route('/conversations/<conversation_id>/', methods=['GET', 'POST'])
@staff_required
def conversation_detail(conversation_id):
    conv = Conversation.query.get_or_404(conversation_id)
    staff_users = User.query.filter(User.role.in_([User.ROLE_ADMIN, User.ROLE_AGENT]), User.is_active_account.is_(True)).all()
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'assign_agent':
            agent_id = request.form.get('assigned_agent')
            conv.assigned_agent_id = int(agent_id) if agent_id else None
            conv.status = request.form.get('status', conv.status)
            db.session.commit()
            log_audit(current_user, 'admin_updated_conversation', 'Conversation', conv.id, f"status={conv.status}")
            flash('Conversation assignment & status updated.', 'success')
        elif action == 'agent_reply':
            reply_text = request.form.get('reply_text', '').strip()
            if reply_text:
                db.session.add(Message(conversation_id=conv.id, sender_type='agent', content=reply_text))
                db.session.add(Notification(
                    recipient_id=conv.customer_id,
                    title='Human Specialist Replied',
                    message=f"A specialist responded to '{conv.title[:60]}'.",
                    notification_type='admin_response',
                    link=f"/assistant/c/{conv.id}/",
                ))
                db.session.commit()
                log_audit(current_user, 'agent_replied', 'Conversation', conv.id, 'Human specialist sent reply')
                flash('Response sent to customer conversation.', 'success')
        return redirect(url_for('admin_bp.conversation_detail', conversation_id=conv.id))

    feedbacks = CustomerFeedback.query.filter_by(conversation_id=conv.id).all()
    return render_template('admin_portal/conversation_detail.html', conv=conv, chat_messages=conv.messages, feedbacks=feedbacks, staff_users=staff_users)


@admin_bp.route('/complaints/')
@staff_required
def complaints():
    status_f = request.args.get('status', '').strip()
    cat_f = request.args.get('category', '').strip()
    recurring_only = request.args.get('recurring') == '1'
    q = Complaint.query
    if status_f:
        q = q.filter_by(status=status_f)
    if cat_f:
        q = q.filter_by(category=cat_f)
    if recurring_only:
        q = q.filter_by(is_recurring=True)
    return render_template(
        'admin_portal/complaints.html',
        complaints=q.order_by(Complaint.created_at.desc()).all(),
        status_f=status_f,
        cat_f=cat_f,
        recurring_only=recurring_only,
        status_choices=Complaint.STATUS_CHOICES,
        category_choices=Complaint.CATEGORY_CHOICES,
    )


@admin_bp.route('/complaints/<int:complaint_id>/update/', methods=['POST'])
@staff_required
def complaint_update(complaint_id):
    comp = Complaint.query.get_or_404(complaint_id)
    comp.category = request.form.get('category', comp.category)
    comp.priority = request.form.get('priority', comp.priority)
    comp.status = request.form.get('status', comp.status)
    comp.category_confirmed_by_admin = True
    if comp.ticket:
        old = comp.ticket.status
        comp.ticket.category = comp.category
        comp.ticket.priority = comp.priority
        comp.ticket.status = comp.status
        if old != comp.status:
            db.session.add(TicketStatusHistory(
                ticket_id=comp.ticket.id,
                old_status=old,
                new_status=comp.status,
                changed_by_id=current_user.id,
                note='Updated via Complaint Management.',
            ))
    db.session.commit()
    log_audit(current_user, 'admin_confirmed_complaint', 'Complaint', comp.id, f"cat={comp.category}, status={comp.status}")
    flash(f"Complaint #{comp.id} updated and AI classification confirmed.", 'success')
    return redirect(url_for('admin_bp.complaints'))


@admin_bp.route('/tickets/')
@staff_required
def tickets():
    status_f = request.args.get('status', '').strip()
    prio_f = request.args.get('priority', '').strip()
    q = request.args.get('q', '').strip()
    query = SupportTicket.query.join(User, SupportTicket.customer_id == User.id)
    if status_f:
        query = query.filter(SupportTicket.status == status_f)
    if prio_f:
        query = query.filter(SupportTicket.priority == prio_f)
    if q:
        pat = f"%{q}%"
        query = query.filter(or_(SupportTicket.ticket_id.ilike(pat), SupportTicket.title.ilike(pat), User.username.ilike(pat)))
    return render_template(
        'admin_portal/tickets.html',
        tickets=query.order_by(SupportTicket.created_at.desc()).all(),
        status_f=status_f,
        prio_f=prio_f,
        q=q,
        status_choices=Complaint.STATUS_CHOICES,
        priority_choices=Complaint.PRIORITY_CHOICES,
    )


@admin_bp.route('/tickets/<ticket_id>/', methods=['GET', 'POST'])
@staff_required
def ticket_detail(ticket_id):
    ticket = SupportTicket.query.filter_by(ticket_id=ticket_id).first_or_404()
    staff_users = User.query.filter(User.role.in_([User.ROLE_ADMIN, User.ROLE_AGENT]), User.is_active_account.is_(True)).all()
    if request.method == 'POST':
        old_status = ticket.status
        new_status = request.form.get('status', ticket.status)
        new_prio = request.form.get('priority', ticket.priority)
        new_cat = request.form.get('category', ticket.category)
        agent_id = request.form.get('assigned_agent')
        res_notes = request.form.get('resolution_notes', ticket.resolution_notes).strip()
        note = request.form.get('status_note', '').strip() or f"Status updated by {current_user.display_name}."

        ticket.status = new_status
        ticket.priority = new_prio
        ticket.category = new_cat
        ticket.assigned_agent_id = int(agent_id) if agent_id else None
        ticket.resolution_notes = res_notes
        if ticket.complaint:
            ticket.complaint.status = new_status
            ticket.complaint.priority = new_prio
            ticket.complaint.category = new_cat
            ticket.complaint.category_confirmed_by_admin = True

        if old_status != new_status or note:
            db.session.add(TicketStatusHistory(
                ticket_id=ticket.id,
                old_status=old_status,
                new_status=new_status,
                changed_by_id=current_user.id,
                note=note,
            ))
        db.session.add(Notification(
            recipient_id=ticket.customer_id,
            title=f"Ticket {ticket.ticket_id} Updated: {new_status}",
            message=note,
            notification_type='ticket_resolved' if new_status in ('Resolved', 'Closed') else 'status_update',
            link=f"/portal/tickets/{ticket.ticket_id}/",
        ))
        db.session.commit()
        log_audit(current_user, 'admin_updated_ticket', 'SupportTicket', ticket.ticket_id, f"{old_status} -> {new_status}")
        flash(f"Ticket {ticket.ticket_id} updated.", 'success')
        return redirect(url_for('admin_bp.ticket_detail', ticket_id=ticket.ticket_id))

    return render_template(
        'admin_portal/ticket_detail.html',
        ticket=ticket,
        history=ticket.status_history,
        staff_users=staff_users,
        status_choices=Complaint.STATUS_CHOICES,
        priority_choices=Complaint.PRIORITY_CHOICES,
        category_choices=Complaint.CATEGORY_CHOICES,
    )


@admin_bp.route('/memories/')
@staff_required
def memories():
    q = request.args.get('q', '').strip()
    cat_f = request.args.get('category', '').strip()
    query = MemoryReference.query.join(User, MemoryReference.customer_id == User.id)
    if q:
        pat = f"%{q}%"
        query = query.filter(or_(MemoryReference.summary.ilike(pat), MemoryReference.content.ilike(pat), User.username.ilike(pat)))
    if cat_f:
        query = query.filter(MemoryReference.category == cat_f)
    return render_template(
        'admin_portal/memories.html',
        memories=query.order_by(MemoryReference.updated_at.desc()).limit(100).all(),
        q=q,
        cat_f=cat_f,
        category_choices=MemoryReference.CATEGORY_CHOICES,
    )


@admin_bp.route('/recurring-issues/')
@staff_required
def recurring_issues():
    recurring = Complaint.query.filter_by(is_recurring=True).order_by(Complaint.created_at.desc()).all()
    failed = SolutionAttempt.query.filter_by(outcome='unsuccessful').order_by(SolutionAttempt.created_at.desc()).limit(40).all()
    return render_template('admin_portal/recurring_issues.html', recurring_complaints=recurring, failed_solutions=failed)


@admin_bp.route('/sentiment/')
@staff_required
def sentiment():
    cust_msgs = Message.query.filter_by(sender_type='customer').all()
    counts = {
        'positive': sum(1 for m in cust_msgs if m.sentiment_label == 'positive'),
        'neutral': sum(1 for m in cust_msgs if m.sentiment_label == 'neutral'),
        'negative': sum(1 for m in cust_msgs if m.sentiment_label == 'negative'),
        'frustrated': sum(1 for m in cust_msgs if m.sentiment_label == 'frustrated'),
    }
    frustrated_msgs = (
        Message.query.filter(Message.sender_type == 'customer', Message.sentiment_label.in_(['frustrated', 'negative']))
        .order_by(Message.created_at.desc())
        .limit(25)
        .all()
    )
    return render_template('admin_portal/sentiment.html', counts=counts, counts_json=json.dumps(list(counts.values())), frustrated_msgs=frustrated_msgs)


@admin_bp.route('/ai-performance/')
@staff_required
def ai_performance():
    asst_msgs = Message.query.filter_by(sender_type='assistant').all()
    total_replies = len(asst_msgs)
    latencies = [m.response_time_ms for m in asst_msgs if m.response_time_ms > 0]
    avg_latency = int(sum(latencies) / len(latencies)) if latencies else 0
    demo_count = sum(1 for m in asst_msgs if m.is_demo_mode)
    live_count = total_replies - demo_count
    mem_ok = sum(1 for m in asst_msgs if m.memory_available)
    mem_rate = round((mem_ok / total_replies) * 100, 1) if total_replies else 100.0
    likes = CustomerFeedback.query.filter_by(rating='like').count()
    dislikes = CustomerFeedback.query.filter_by(rating='dislike').count()
    avg_rag_ms = int(db.session.query(func.avg(RAGRetrievalLog.rag_latency_ms)).scalar() or 0)
    avg_sim = round(float(db.session.query(func.avg(RAGRetrievalLog.top_similarity_score)).scalar() or 0.0), 3)

    sol_success = SolutionAttempt.query.filter_by(outcome='successful').count()
    sol_failed = SolutionAttempt.query.filter_by(outcome='unsuccessful').count()
    sol_attempted = SolutionAttempt.query.filter_by(outcome='attempted').count()
    api_health = check_api_health()

    return render_template(
        'admin_portal/ai_performance.html',
        total_replies=total_replies,
        avg_latency=avg_latency,
        avg_rag_ms=avg_rag_ms,
        avg_sim=avg_sim,
        demo_count=demo_count,
        live_count=live_count,
        mem_rate=mem_rate,
        likes=likes,
        dislikes=dislikes,
        sol_success=sol_success,
        sol_failed=sol_failed,
        sol_attempted=sol_attempted,
        api_health=api_health,
        llm_configured=bool(current_app.config.get('LLM_API_KEY')),
        hindsight_configured=bool(current_app.config.get('HINDSIGHT_BASE_URL')),
    )


@admin_bp.route('/api-health/', methods=['GET', 'POST'])
@staff_required
def api_health_dashboard():
    cfg = SystemSettings.get_solo()
    if request.method == 'POST':
        new_prov = request.form.get('llm_provider', cfg.llm_provider).strip().lower()
        if new_prov in ('gemini', 'groq'):
            cfg.llm_provider = new_prov
            current_app.config['LLM_PROVIDER'] = new_prov
            db.session.commit()
            log_audit(current_user, 'llm_provider_switched', 'SystemSettings', cfg.id, f"active_provider={new_prov}")
            flash(f"Primary LLM provider switched to {new_prov.upper()}.", 'success')
        return redirect(url_for('admin_bp.api_health_dashboard'))

    api_health = check_api_health()
    return render_template(
        'admin_portal/api_health.html',
        api_health=api_health,
        cfg=cfg,
    )


@admin_bp.route('/api/health/')
@staff_required
def api_health_json():
    return jsonify({'ok': True, 'health': check_api_health(), 'active_provider': SystemSettings.get_solo().llm_provider})


@admin_bp.route('/tool-logs/')
@staff_required
def tool_logs():
    tool_filter = request.args.get('tool', '').strip()
    status_filter = request.args.get('status', '').strip()
    q = ToolExecutionLog.query
    if tool_filter:
        q = q.filter_by(tool_name=tool_filter)
    if status_filter:
        q = q.filter_by(status=status_filter)
    logs = q.order_by(ToolExecutionLog.created_at.desc()).limit(100).all()
    all_names = [r[0] for r in db.session.query(ToolExecutionLog.tool_name).distinct().all()]
    total_count = ToolExecutionLog.query.count()
    success_count = ToolExecutionLog.query.filter_by(status='success').count()
    return render_template(
        'admin_portal/tool_logs.html',
        logs=logs,
        tool_filter=tool_filter,
        status_filter=status_filter,
        all_names=all_names,
        total_count=total_count,
        success_count=success_count,
    )


def _build_activity_events(cat_filter: str = ''):
    tool_category_map = {
        'recall_customer_memory': ('Memory Recall', 'fa-brain', 'info'),
        'retain_customer_memory': ('Memory Retain', 'fa-cloud-arrow-up', 'primary'),
        'reflect_on_customer_history': ('Memory Reflect', 'fa-wand-magic-sparkles', 'info'),
        'search_knowledge_base': ('Knowledge Search', 'fa-layer-group', 'success'),
        'detect_recurring_complaints': ('Complaint Analysis', 'fa-magnifying-glass-chart', 'warning'),
        'check_failed_solutions': ('Solution Recommendation', 'fa-ban', 'danger'),
        'record_solution_feedback': ('Solution Recommendation', 'fa-screwdriver-wrench', 'success'),
        'create_support_ticket': ('Ticket Creation', 'fa-ticket', 'primary'),
        'get_ticket_status': ('Ticket Creation', 'fa-clipboard-check', 'info'),
        'escalate_to_human': ('Human Escalation', 'fa-headset', 'warning'),
    }
    events = []
    for log in ToolExecutionLog.query.order_by(ToolExecutionLog.created_at.desc()).limit(120).all():
        op_name, icon, tone = tool_category_map.get(log.tool_name, (log.tool_name.replace('_', ' ').title(), 'fa-wrench', 'secondary'))
        if cat_filter and op_name != cat_filter:
            continue
        events.append({
            'id': log.id,
            'operation': op_name,
            'tool_name': log.tool_name,
            'icon': icon,
            'tone': tone,
            'actor': log.user.display_name if log.user else 'System',
            'status': log.status,
            'latency_ms': log.latency_ms,
            'summary': log.result_summary,
            'arguments': log.arguments_json or {},
            'error': log.error_message or '',
            'timestamp': log.created_at.strftime('%Y-%m-%d %H:%M:%S'),
        })
    return events


@admin_bp.route('/activity-centre/')
@staff_required
def activity_centre():
    cat_filter = request.args.get('op', '').strip()
    events = _build_activity_events(cat_filter)
    op_choices = [
        'Memory Recall', 'Memory Retain', 'Memory Reflect', 'Knowledge Search',
        'Complaint Analysis', 'Solution Recommendation', 'Ticket Creation', 'Human Escalation',
    ]
    counts_by_op = {op: 0 for op in op_choices}
    for ev in _build_activity_events(''):
        if ev['operation'] in counts_by_op:
            counts_by_op[ev['operation']] += 1
    return render_template(
        'admin_portal/activity_centre.html',
        events=events,
        cat_filter=cat_filter,
        op_choices=op_choices,
        counts_by_op=counts_by_op,
    )


@admin_bp.route('/api/activity-centre/')
@staff_required
def activity_centre_api():
    cat_filter = request.args.get('op', '').strip()
    return jsonify({'ok': True, 'events': _build_activity_events(cat_filter)[:50]})


@admin_bp.route('/evaluation/', methods=['GET', 'POST'])
@staff_required
def evaluation_dashboard():
    if request.method == 'POST':
        run_repeatable_evaluation(actor=current_user)
        log_audit(current_user, 'evaluation_run_executed', 'EvaluationRun', 'latest', 'Executed live system evaluation')
        flash('Evaluation suite executed against live application records.', 'success')
        return redirect(url_for('admin_bp.evaluation_dashboard'))

    latest = EvaluationRun.query.order_by(EvaluationRun.created_at.desc()).first()
    if not latest:
        res = run_repeatable_evaluation(actor=current_user)
        latest = res['run']
    history = EvaluationRun.query.order_by(EvaluationRun.created_at.desc()).limit(10).all()
    return render_template(
        'admin_portal/evaluation.html',
        latest=latest,
        metrics=latest.metrics_json,
        test_cases=latest.test_cases_json,
        history=history,
    )


@admin_bp.route('/knowledge-base/', methods=['GET', 'POST'])
@staff_required
def knowledge_base():
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'create_article':
            title = request.form.get('title', '').strip()
            cat = request.form.get('category', 'Getting Started')
            summary = request.form.get('summary', '').strip()
            content = request.form.get('content', '').strip()
            steps = [s.strip() for s in request.form.get('steps', '').splitlines() if s.strip()]
            is_pub = request.form.get('is_published') == 'on'
            if title and summary and content:
                db.session.add(KnowledgeBaseArticle(
                    title=title, slug=_slugify(title), category=cat, summary=summary,
                    content=content, steps_json=steps, is_published=is_pub, author_id=current_user.id,
                ))
                db.session.commit()
                log_audit(current_user, 'kb_article_created', 'KnowledgeBaseArticle', title, '')
                flash('Knowledge base article created.', 'success')
        elif action == 'toggle_publish':
            art = KnowledgeBaseArticle.query.get_or_404(int(request.form.get('article_id')))
            art.is_published = not art.is_published
            db.session.commit()
            flash(f"Article '{art.title}' {'published' if art.is_published else 'unpublished'}.", 'success')
        elif action == 'delete_article':
            art = KnowledgeBaseArticle.query.get_or_404(int(request.form.get('article_id')))
            db.session.delete(art)
            db.session.commit()
            flash('Article deleted.', 'success')
        return redirect(url_for('admin_bp.knowledge_base'))

    return render_template(
        'admin_portal/knowledge_base.html',
        articles=KnowledgeBaseArticle.query.order_by(KnowledgeBaseArticle.updated_at.desc()).all(),
        category_choices=KnowledgeBaseArticle.CATEGORY_CHOICES,
    )


@admin_bp.route('/help-centre/', methods=['GET', 'POST'])
@staff_required
def help_centre():
    if request.method == 'POST':
        action = request.form.get('action')
        if action == 'create_faq':
            q_txt = request.form.get('question', '').strip()
            a_txt = request.form.get('answer', '').strip()
            cat = request.form.get('category', 'Frequently Asked Questions')
            if q_txt and a_txt:
                db.session.add(FAQ(question=q_txt, answer=a_txt, category=cat, is_published=True))
                db.session.commit()
                flash('FAQ added.', 'success')
        elif action == 'toggle_faq':
            faq = FAQ.query.get_or_404(int(request.form.get('faq_id')))
            faq.is_published = not faq.is_published
            db.session.commit()
            flash('FAQ visibility updated.', 'success')
        elif action == 'delete_faq':
            FAQ.query.filter_by(id=int(request.form.get('faq_id'))).delete()
            db.session.commit()
            flash('FAQ deleted.', 'success')
        elif action == 'update_contact_status':
            creq = ContactRequest.query.get_or_404(int(request.form.get('contact_id')))
            creq.status = request.form.get('status', creq.status)
            db.session.commit()
            flash('Contact request status updated.', 'success')
        return redirect(url_for('admin_bp.help_centre'))

    return render_template(
        'admin_portal/help_centre_manage.html',
        faqs=FAQ.query.order_by(FAQ.order.asc()).all(),
        contacts=ContactRequest.query.order_by(ContactRequest.created_at.desc()).limit(30).all(),
        category_choices=KnowledgeBaseArticle.CATEGORY_CHOICES,
    )


@admin_bp.route('/reports/')
@staff_required
def reports():
    return render_template(
        'admin_portal/reports.html',
        tickets_count=SupportTicket.query.count(),
        resolved_count=SupportTicket.query.filter(SupportTicket.status.in_(['Resolved', 'Closed'])).count(),
        recurring_count=Complaint.query.filter_by(is_recurring=True).count(),
    )


@admin_bp.route('/reports/export/<fmt>/')
@staff_required
def export_report(fmt):
    tickets_list = SupportTicket.query.order_by(SupportTicket.created_at.desc()).limit(500).all()
    log_audit(current_user, 'report_exported', 'Report', fmt.upper(), f"Exported {len(tickets_list)} tickets")

    headers = ['Ticket ID', 'Customer', 'Title', 'Category', 'Priority', 'Status', 'Recurring', 'Assigned Agent', 'Created', 'Resolution Notes']
    rows = []
    for t in tickets_list:
        is_rec = 'Yes' if (t.complaint and t.complaint.is_recurring) else 'No'
        agent = t.assigned_agent.display_name if t.assigned_agent else 'Unassigned'
        rows.append([
            t.ticket_id, t.customer.display_name, t.title, t.category, t.priority,
            t.status, is_rec, agent, t.created_at.strftime('%Y-%m-%d %H:%M'), t.resolution_notes or '',
        ])

    if fmt == 'csv':
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(headers)
        writer.writerows(rows)
        return Response(
            buf.getvalue(),
            mimetype='text/csv',
            headers={'Content-Disposition': 'attachment; filename="recallcare_support_report.csv"'},
        )

    if fmt == 'excel':
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = 'RecallCare Support Report'
        ws.append(headers)
        for r in rows:
            ws.append(r)
        buf = io.BytesIO()
        wb.save(buf)
        buf.seek(0)
        return Response(
            buf.getvalue(),
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            headers={'Content-Disposition': 'attachment; filename="recallcare_support_report.xlsx"'},
        )

    if fmt == 'pdf':
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=letter)
        styles = getSampleStyleSheet()
        elements = [
            Paragraph('RecallCare AI - Customer Support & Resolution Report', styles['Title']),
            Paragraph(f"Generated on {utcnow():%Y-%m-%d %H:%M UTC} | Total Records: {len(rows)}", styles['Normal']),
            Spacer(1, 14),
        ]
        pdf_data = [['Ticket ID', 'Customer', 'Title', 'Category', 'Priority', 'Status', 'Recurring']]
        for r in rows[:60]:
            pdf_data.append([r[0], r[1][:18], r[2][:28], r[3][:16], r[4], r[5], r[6]])
        table = Table(pdf_data, repeatRows=1)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.4, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
        ]))
        elements.append(table)
        doc.build(elements)
        buf.seek(0)
        return Response(
            buf.getvalue(),
            mimetype='application/pdf',
            headers={'Content-Disposition': 'attachment; filename="recallcare_support_report.pdf"'},
        )

    abort(400)


@admin_bp.route('/notifications/')
@staff_required
def notifications():
    items = Notification.query.filter_by(recipient_id=current_user.id).order_by(Notification.created_at.desc()).all()
    return render_template('admin_portal/notifications.html', notifications=items)


@admin_bp.route('/settings/', methods=['GET', 'POST'])
@staff_required
def settings():
    cfg = SystemSettings.get_solo()
    if request.method == 'POST':
        cfg.llm_provider = request.form.get('llm_provider', cfg.llm_provider)
        cfg.llm_model = request.form.get('llm_model', cfg.llm_model).strip()
        cfg.groq_model = request.form.get('groq_model', cfg.groq_model).strip() or 'openai/gpt-oss-120b'
        cfg.enable_groq_fallback = request.form.get('enable_groq_fallback') == 'on'
        cfg.hindsight_enabled = request.form.get('hindsight_enabled') == 'on'
        cfg.hindsight_base_url = request.form.get('hindsight_base_url', cfg.hindsight_base_url).strip()
        cfg.auto_categorize_complaints = request.form.get('auto_categorize_complaints') == 'on'
        try:
            cfg.rate_limit_per_minute = max(5, int(request.form.get('rate_limit_per_minute', cfg.rate_limit_per_minute)))
            cfg.rag_top_k = max(1, min(10, int(request.form.get('rag_top_k', cfg.rag_top_k))))
            cfg.rag_min_similarity = max(0.05, min(0.9, float(request.form.get('rag_min_similarity', cfg.rag_min_similarity))))
        except ValueError:
            pass

        new_llm_key = request.form.get('llm_api_key', '').strip()
        new_groq_key = request.form.get('groq_api_key', '').strip()
        new_hs_key = request.form.get('hindsight_api_key', '').strip()
        if new_llm_key:
            current_app.config['LLM_API_KEY'] = new_llm_key
            os.environ['LLM_API_KEY'] = new_llm_key
        if new_groq_key:
            current_app.config['GROQ_API_KEY'] = new_groq_key
            os.environ['GROQ_API_KEY'] = new_groq_key
        if new_hs_key:
            current_app.config['HINDSIGHT_API_KEY'] = new_hs_key
            os.environ['HINDSIGHT_API_KEY'] = new_hs_key

        current_app.config['LLM_MODEL'] = cfg.llm_model
        current_app.config['GROQ_MODEL'] = cfg.groq_model
        current_app.config['HINDSIGHT_BASE_URL'] = cfg.hindsight_base_url

        if new_llm_key or new_groq_key or new_hs_key or cfg.llm_model or cfg.hindsight_base_url:
            env_path = os.path.join(str(current_app.config['BASE_DIR']), '.env')
            if os.path.exists(env_path):
                with open(env_path, 'r', encoding='utf-8') as f:
                    lines = f.read().splitlines()
                updates = {
                    'LLM_MODEL': cfg.llm_model,
                    'GROQ_MODEL': cfg.groq_model,
                    'HINDSIGHT_BASE_URL': cfg.hindsight_base_url,
                }
                if new_llm_key:
                    updates['LLM_API_KEY'] = new_llm_key
                if new_groq_key:
                    updates['GROQ_API_KEY'] = new_groq_key
                if new_hs_key:
                    updates['HINDSIGHT_API_KEY'] = new_hs_key
                new_lines = []
                seen = set()
                for line in lines:
                    if '=' in line and not line.strip().startswith('#'):
                        k = line.split('=', 1)[0].strip()
                        if k in updates:
                            new_lines.append(f"{k}={updates[k]}")
                            seen.add(k)
                            continue
                    new_lines.append(line)
                for k, v in updates.items():
                    if k not in seen:
                        new_lines.append(f"{k}={v}")
                with open(env_path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(new_lines) + '\n')

        cfg.updated_by_id = current_user.id
        db.session.commit()
        log_audit(current_user, 'system_settings_updated', 'SystemSettings', cfg.id, f"provider={cfg.llm_provider}")
        flash('System settings and API configuration saved.', 'success')
        return redirect(url_for('admin_bp.settings'))

    audits = AuditLog.query.order_by(AuditLog.created_at.desc()).limit(30).all()
    return render_template(
        'admin_portal/settings.html',
        cfg=cfg,
        audits=audits,
        llm_api_key_set=bool(current_app.config.get('LLM_API_KEY')),
        hindsight_api_key_set=bool(current_app.config.get('HINDSIGHT_API_KEY')),
        smtp_configured=bool(current_app.config.get('EMAIL_HOST') and current_app.config.get('EMAIL_HOST_USER')),
    )
