import json
import os
import uuid
from datetime import timedelta
from flask import Blueprint, current_app, flash, jsonify, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from sqlalchemy import or_
from werkzeug.utils import secure_filename
from extensions import db
from models import (
    Complaint,
    Conversation,
    CustomerProfile,
    KnowledgeDocument,
    MemoryReference,
    Message,
    Notification,
    SupportTicket,
    TicketStatusHistory,
    User,
    utcnow,
)
from services.hindsight_service import HindsightMemoryService
from services.intelligence import (
    analyze_sentiment,
    classify_complaint,
    detect_recurring_complaint,
    recommend_solutions,
)
from services.security import log_audit, sanitize_sensitive_data, validate_chat_upload

customer_bp = Blueprint('customer', __name__, url_prefix='/portal')


@customer_bp.route('/dashboard/')
@login_required
def dashboard():
    if current_user.is_admin_user:
        return redirect(url_for('admin_bp.dashboard'))

    conversations = Conversation.query.filter_by(customer_id=current_user.id).order_by(Conversation.updated_at.desc()).all()
    complaints = Complaint.query.filter_by(customer_id=current_user.id).order_by(Complaint.created_at.desc()).all()
    tickets = SupportTicket.query.filter_by(customer_id=current_user.id).order_by(SupportTicket.created_at.desc()).all()

    total_conversations = len(conversations)
    active_complaints = sum(1 for c in complaints if c.status not in ('Resolved', 'Closed'))
    resolved_complaints = sum(1 for c in complaints if c.status in ('Resolved', 'Closed'))
    pending_tickets = sum(1 for t in tickets if t.status in ('Open', 'In Progress', 'Pending', 'Escalated'))

    timeline_events = (
        TicketStatusHistory.query.join(SupportTicket)
        .filter(SupportTicket.customer_id == current_user.id)
        .order_by(TicketStatusHistory.created_at.desc())
        .limit(6)
        .all()
    )

    latest_comp = complaints[0] if complaints else None
    query_seed = latest_comp.title if latest_comp else 'support memory'
    recommended_solutions = recommend_solutions(
        current_user, query_seed, category=latest_comp.category if latest_comp else None
    )
    active_memories_count = MemoryReference.query.filter_by(customer_id=current_user.id, is_active=True).count()
    recurring_alerts_count = sum(1 for c in complaints if c.is_recurring and c.status not in ('Resolved', 'Closed'))
    indexed_docs_count = KnowledgeDocument.query.filter_by(status='indexed').filter(
        KnowledgeDocument.access_level.in_(['public', 'customer'])
    ).count()

    today = utcnow().date()
    day_labels, msg_counts = [], []
    for offset in range(6, -1, -1):
        d = today - timedelta(days=offset)
        day_labels.append(d.strftime('%b %d'))
        day_start = utcnow().replace(year=d.year, month=d.month, day=d.day, hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        cnt = (
            Message.query.join(Conversation)
            .filter(Conversation.customer_id == current_user.id, Message.created_at >= day_start, Message.created_at < day_end)
            .count()
        )
        msg_counts.append(cnt)

    status_counts = {
        'Open': sum(1 for t in tickets if t.status == 'Open'),
        'In Progress': sum(1 for t in tickets if t.status == 'In Progress'),
        'Escalated': sum(1 for t in tickets if t.status == 'Escalated'),
        'Resolved': sum(1 for t in tickets if t.status in ('Resolved', 'Closed')),
    }

    return render_template(
        'user_portal/dashboard.html',
        total_conversations=total_conversations,
        active_complaints=active_complaints,
        resolved_complaints=resolved_complaints,
        pending_tickets=pending_tickets,
        active_memories_count=active_memories_count,
        recurring_alerts_count=recurring_alerts_count,
        indexed_docs_count=indexed_docs_count,
        recent_conversations=conversations[:4],
        recent_tickets=tickets[:5],
        timeline_events=timeline_events,
        recommended_solutions=recommended_solutions,
        chart_day_labels_json=json.dumps(day_labels),
        chart_msg_counts_json=json.dumps(msg_counts),
        chart_status_values_json=json.dumps(list(status_counts.values())),
        chart_status_labels_json=json.dumps(list(status_counts.keys())),
    )


@customer_bp.route('/complaints/')
@login_required
def complaints():
    status_filter = request.args.get('status', '').strip()
    category_filter = request.args.get('category', '').strip()
    search_q = request.args.get('q', '').strip()

    q = Complaint.query.filter_by(customer_id=current_user.id)
    if status_filter:
        q = q.filter_by(status=status_filter)
    if category_filter:
        q = q.filter_by(category=category_filter)
    if search_q:
        pat = f"%{search_q}%"
        q = q.filter(or_(Complaint.title.ilike(pat), Complaint.description.ilike(pat)))

    return render_template(
        'user_portal/complaints.html',
        complaints=q.order_by(Complaint.created_at.desc()).all(),
        status_filter=status_filter,
        category_filter=category_filter,
        search_q=search_q,
        status_choices=Complaint.STATUS_CHOICES,
        category_choices=Complaint.CATEGORY_CHOICES,
    )


@customer_bp.route('/tickets/new/', methods=['GET', 'POST'])
@login_required
def raise_ticket():
    if request.method == 'POST':
        title = sanitize_sensitive_data(request.form.get('title', '')).strip()
        description = sanitize_sensitive_data(request.form.get('description', '')).strip()
        raw_cat = request.form.get('category', 'AUTO')
        raw_prio = request.form.get('priority', 'AUTO')
        attachment = request.files.get('attachment')

        if not title or not description:
            flash('Please provide both a complaint title and description.', 'danger')
        else:
            try:
                att_path = ''
                if attachment and attachment.filename:
                    validate_chat_upload(attachment)
                    tdir = os.path.join(current_app.config['UPLOAD_FOLDER'], 'ticket_attachments')
                    os.makedirs(tdir, exist_ok=True)
                    safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(attachment.filename)}"
                    attachment.save(os.path.join(tdir, safe_name))
                    att_path = f"ticket_attachments/{safe_name}"

                ai_cat, ai_prio = classify_complaint(title, description)
                chosen_cat = ai_cat if raw_cat == 'AUTO' else raw_cat
                chosen_prio = ai_prio if raw_prio == 'AUTO' else raw_prio
                sentiment_label, _ = analyze_sentiment(description)
                is_recurring, matched_comp, dup_conf = detect_recurring_complaint(current_user, title, description)

                comp = Complaint(
                    customer_id=current_user.id,
                    title=title,
                    description=description,
                    category=chosen_cat,
                    ai_suggested_category=ai_cat,
                    priority=chosen_prio,
                    ai_suggested_priority=ai_prio,
                    sentiment=sentiment_label,
                    is_recurring=is_recurring,
                    recurring_reference_id=matched_comp.id if matched_comp else None,
                    duplicate_confidence=dup_conf,
                    status='Open',
                )
                db.session.add(comp)
                db.session.flush()

                ticket = SupportTicket(
                    ticket_id=SupportTicket.generate_ticket_id(),
                    customer_id=current_user.id,
                    complaint_id=comp.id,
                    title=title,
                    description=description,
                    category=chosen_cat,
                    priority=chosen_prio,
                    status='Open',
                    attachment_path=att_path,
                )
                db.session.add(ticket)
                db.session.flush()

                db.session.add(TicketStatusHistory(
                    ticket_id=ticket.id,
                    old_status='',
                    new_status='Open',
                    changed_by_id=current_user.id,
                    note=f"Ticket created. AI suggested category: {ai_cat}, priority: {ai_prio}.",
                ))
                db.session.add(Notification(
                    recipient_id=current_user.id,
                    title=f"Ticket {ticket.ticket_id} Created",
                    message=f"Your complaint '{title}' has been logged under {chosen_cat}.",
                    notification_type='ticket_created',
                    link=f"/portal/tickets/{ticket.ticket_id}/",
                ))
                if is_recurring:
                    db.session.add(Notification(
                        recipient_id=current_user.id,
                        title='Recurring Issue Alert',
                        message=f"RecallCare AI noticed '{title}' resembles a previous complaint.",
                        notification_type='recurring_issue',
                        link=f"/portal/tickets/{ticket.ticket_id}/",
                    ))
                staff = User.query.filter(User.role.in_([User.ROLE_ADMIN, User.ROLE_AGENT]), User.is_active_account.is_(True)).limit(3).all()
                for admin_user in staff:
                    db.session.add(Notification(
                        recipient_id=admin_user.id,
                        title=f"New Ticket {ticket.ticket_id} ({chosen_prio})",
                        message=f"{current_user.display_name} raised '{title}' ({chosen_cat})." + (' [RECURRING]' if is_recurring else ''),
                        notification_type='recurring_issue' if is_recurring else 'ticket_created',
                        link=f"/admin-portal/tickets/{ticket.ticket_id}/",
                    ))
                db.session.commit()

                HindsightMemoryService().retain_memory(
                    customer=current_user,
                    content=f"Support Ticket {ticket.ticket_id} ({chosen_cat}, Priority: {chosen_prio}): {title} - {description[:350]}",
                    category='complaint',
                    summary=f"Ticket {ticket.ticket_id}: {title[:120]}",
                )
                log_audit(current_user, 'ticket_created', 'SupportTicket', ticket.ticket_id, f"Category={chosen_cat}, Recurring={is_recurring}")
                flash(f"Support ticket {ticket.ticket_id} created successfully!", 'success')
                return redirect(url_for('customer.ticket_detail', ticket_id=ticket.ticket_id))
            except Exception as exc:
                flash(str(exc), 'danger')

    return render_template(
        'user_portal/raise_ticket.html',
        category_choices=Complaint.CATEGORY_CHOICES,
        priority_choices=Complaint.PRIORITY_CHOICES,
    )


@customer_bp.route('/tickets/<ticket_id>/')
@login_required
def ticket_detail(ticket_id):
    if current_user.is_staff_member:
        ticket = SupportTicket.query.filter_by(ticket_id=ticket_id).first_or_404()
    else:
        ticket = SupportTicket.query.filter_by(ticket_id=ticket_id, customer_id=current_user.id).first_or_404()

    history = ticket.status_history
    recommendations = recommend_solutions(ticket.customer, f"{ticket.title} {ticket.description}", category=ticket.category)
    return render_template('user_portal/ticket_detail.html', ticket=ticket, history=history, recommendations=recommendations)


@customer_bp.route('/notifications/')
@login_required
def notifications():
    items = Notification.query.filter_by(recipient_id=current_user.id).order_by(Notification.created_at.desc()).all()
    return render_template('user_portal/notifications.html', notifications=items)


@customer_bp.route('/notifications/<int:pk>/read/', methods=['POST'])
@login_required
def mark_notification_read(pk):
    notif = Notification.query.filter_by(id=pk, recipient_id=current_user.id).first_or_404()
    notif.is_read = True
    db.session.commit()
    return redirect(notif.link or url_for('customer.notifications'))


@customer_bp.route('/notifications/read-all/', methods=['POST'])
@login_required
def mark_all_read():
    Notification.query.filter_by(recipient_id=current_user.id, is_read=False).update({'is_read': True})
    db.session.commit()
    flash('All notifications marked as read.', 'success')
    return redirect(request.referrer or url_for('customer.notifications'))


@customer_bp.route('/profile/', methods=['GET', 'POST'])
@login_required
def profile():
    prof = HindsightMemoryService.ensure_profile(current_user)
    if request.method == 'POST':
        current_user.full_name = request.form.get('full_name', current_user.full_name).strip()
        current_user.email = request.form.get('email', current_user.email).strip().lower()
        current_user.phone_number = request.form.get('phone_number', current_user.phone_number).strip()
        prof.preferred_language = request.form.get('preferred_language', prof.preferred_language)
        prof.company_name = request.form.get('company_name', prof.company_name).strip()
        prof.bio = request.form.get('bio', prof.bio).strip()
        db.session.commit()
        log_audit(current_user, 'profile_updated', 'User', current_user.id, 'Updated profile info')
        flash('Profile updated successfully.', 'success')
        return redirect(url_for('customer.profile'))
    return render_template('user_portal/profile.html', profile=prof)


@customer_bp.route('/settings/', methods=['GET', 'POST'])
@login_required
def settings():
    prof = HindsightMemoryService.ensure_profile(current_user)
    if request.method == 'POST':
        prof.persistent_memory_enabled = request.form.get('persistent_memory_enabled') == 'on'
        prof.voice_assistant_enabled = request.form.get('voice_assistant_enabled') == 'on'
        prof.email_notifications_enabled = request.form.get('email_notifications_enabled') == 'on'
        lang = request.form.get('preferred_language', 'en')
        if lang in ('en', 'te'):
            prof.preferred_language = lang
        theme = request.form.get('theme_preference', 'dark')
        if theme in ('light', 'dark'):
            prof.theme_preference = theme
        db.session.commit()
        log_audit(current_user, 'settings_updated', 'CustomerProfile', prof.id, f"memory={prof.persistent_memory_enabled}")
        flash('Preferences saved successfully.', 'success')
        return redirect(url_for('customer.settings'))
    return render_template('user_portal/settings.html', profile=prof)


@customer_bp.route('/api/theme/', methods=['POST'])
@login_required
def sync_theme_api():
    data = request.get_json(silent=True) or {}
    theme = data.get('theme')
    if theme in ('light', 'dark'):
        prof = HindsightMemoryService.ensure_profile(current_user)
        prof.theme_preference = theme
        db.session.commit()
        return jsonify({'ok': True, 'theme': theme})
    return jsonify({'ok': False}), 400
