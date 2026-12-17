import os
import re
import uuid
from flask import (
    Blueprint,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from flask_login import current_user, login_required, login_user, logout_user
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from sqlalchemy import or_
from werkzeug.utils import secure_filename
from extensions import db
from models import (
    ContactRequest,
    CustomerProfile,
    FAQ,
    KnowledgeBaseArticle,
    Notification,
    User,
    utcnow,
)
from services.security import log_audit, validate_chat_upload

public_bp = Blueprint('public', __name__)

HELP_CATEGORIES = [
    ('Getting Started', 'fa-rocket', 'Set up your RecallCare AI account and start your first conversation.'),
    ('Account and Login', 'fa-user-shield', 'Manage login credentials, password resets, and profile security.'),
    ('AI Assistant', 'fa-robot', 'Use voice input, Telugu/English mode, attachments, citations, and escalation.'),
    ('Memory and Privacy', 'fa-brain', 'Understand Hindsight memory, edit remembered facts, or clear your bank.'),
    ('Complaint Management', 'fa-clipboard-list', 'Learn how AI categorizes complaints and detects recurring issues.'),
    ('Support Tickets', 'fa-ticket', 'Create, track, and resolve support tickets with live status timelines.'),
    ('Billing and Payments', 'fa-credit-card', 'Invoices, subscription questions, and refund escalation workflows.'),
    ('Technical Support', 'fa-screwdriver-wrench', 'Connectivity, browser compatibility, and troubleshooting guides.'),
    ('Frequently Asked Questions', 'fa-circle-question', 'Quick answers to common questions about RecallCare AI.'),
]


@public_bp.route('/media/<path:filename>')
def serve_media(filename):
    return send_from_directory(current_app.config['UPLOAD_FOLDER'], filename)


@public_bp.route('/', methods=['GET', 'POST'])
def landing():
    if request.method == 'POST' and request.form.get('form_type') == 'landing_contact':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        subject = request.form.get('subject', '').strip() or 'Landing Page Enquiry'
        category = request.form.get('category', 'General Enquiries').strip()
        msg_body = request.form.get('message', '').strip()
        if name and email and msg_body:
            db.session.add(ContactRequest(
                user_id=current_user.id if current_user.is_authenticated else None,
                name=name,
                email=email,
                subject=subject,
                category=category,
                message=msg_body,
            ))
            db.session.commit()
            flash('Thank you! Your message has been received by our support team.', 'success')
            return redirect(url_for('public.landing') + '#contact')
        flash('Please fill in your name, email, and message.', 'danger')

    faqs = FAQ.query.filter_by(is_published=True).order_by(FAQ.order.asc()).limit(6).all()
    features = [
        ('Hybrid RAG Knowledge Retrieval', 'fa-layer-group', 'Combines ChromaDB semantic search + Sentence Transformers with LangChain orchestration for grounded answers and source citations.'),
        ('Persistent Customer Memory', 'fa-brain', 'Retains customer context, preferences, and issue history across separate sessions using isolated Hindsight banks.'),
        ('Intelligent Gemini Conversations', 'fa-comments', 'Context-aware multi-turn conversations powered by Google Gemini API with citation validation.'),
        ('Complaint Tracking', 'fa-clipboard-check', 'Automatic complaint categorization, suggested priorities, and end-to-end ticket timelines.'),
        ('Recurring Issue Detection', 'fa-rotate', 'Compares new tickets against historical complaints and memory to surface recurring issue alerts.'),
        ('Smart Solution Recommendations', 'fa-lightbulb', 'Recommends KB-backed fixes while actively avoiding troubleshooting steps that previously failed.'),
        ('Human Agent Escalation', 'fa-headset', 'Seamless escalation to human specialists when troubleshooting fails or authorized actions are needed.'),
        ('Customer Sentiment Analysis', 'fa-face-smile', 'Estimates positive, neutral, negative, and frustrated sentiment trends across conversations.'),
        ('Real-Time RAG & Admin Analytics', 'fa-chart-line', 'Interactive Chart.js dashboards tracking vector chunks, retrieval similarity, latency, and resolution rates.'),
        ('Multilingual Support', 'fa-language', 'Supports English and Telugu conversations with voice input and text-to-speech playback.'),
    ]
    from models import MemoryReference, SupportTicket, SystemSettings
    sys_cfg = SystemSettings.get_solo()
    demo_u = User.query.filter_by(username='demo_customer').first()
    demo_memories = []
    demo_tickets = []
    if demo_u:
        demo_memories = MemoryReference.query.filter_by(customer_id=demo_u.id, is_active=True).order_by(MemoryReference.created_at.desc()).limit(5).all()
        demo_tickets = SupportTicket.query.filter_by(customer_id=demo_u.id).order_by(SupportTicket.created_at.desc()).limit(3).all()

    return render_template(
        'landing.html',
        faqs=faqs,
        features=features,
        active_provider=sys_cfg.llm_provider,
        active_model=sys_cfg.groq_model if sys_cfg.llm_provider == 'groq' else sys_cfg.llm_model,
        gemini_configured=bool(current_app.config.get('LLM_API_KEY')),
        groq_configured=bool(current_app.config.get('GROQ_API_KEY')),
        hindsight_inference_configured=bool(current_app.config.get('HINDSIGHT_API_KEY')),
        hindsight_base_url=current_app.config.get('HINDSIGHT_BASE_URL', ''),
        demo_memories=demo_memories,
        demo_tickets=demo_tickets,
    )


@public_bp.route('/auth/register/', methods=['GET', 'POST'])
def customer_register():
    errors = {}
    form_data = {}
    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip().lower()
        phone = request.form.get('phone_number', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')
        accept_terms = request.form.get('accept_terms') == 'on' or request.form.get('accept_terms') == 'y'
        form_data = {'full_name': full_name, 'username': username, 'email': email, 'phone_number': phone}

        if not full_name:
            errors['full_name'] = 'Full name is required.'
        if not username:
            errors['username'] = 'Username is required.'
        elif User.query.filter(User.username.ilike(username)).first():
            errors['username'] = 'This username is already taken.'
        if not email or '@' not in email:
            errors['email'] = 'Valid email address is required.'
        elif User.query.filter(User.email.ilike(email)).first():
            errors['email'] = 'An account with this email already exists.'
        if len(password) < 8:
            errors['password'] = 'Password must be at least 8 characters long.'
        if password != confirm_password:
            errors['confirm_password'] = 'Passwords do not match.'
        if not accept_terms:
            errors['accept_terms'] = 'You must agree to the Terms and Conditions.'

        if not errors:
            if current_user.is_authenticated:
                logout_user()
            user = User(
                username=username,
                email=email,
                full_name=full_name,
                phone_number=phone,
                role=User.ROLE_CUSTOMER,
            )
            user.set_password(password)
            db.session.add(user)
            db.session.flush()

            profile = CustomerProfile(
                user_id=user.id,
                hindsight_bank_id=CustomerProfile.generate_bank_id(user.id),
            )
            db.session.add(profile)
            db.session.add(Notification(
                recipient_id=user.id,
                title='Welcome to RecallCare AI',
                message='Your isolated Hindsight memory bank has been created. Start a conversation anytime!',
                notification_type='security',
                link='/assistant/',
            ))
            db.session.commit()
            log_audit(user, 'customer_registered', 'User', user.id, f"Registered {username}")
            login_user(user, remember=False)
            flash(f"Welcome to RecallCare AI, {user.display_name}! Your account is ready.", 'success')
            return redirect(url_for('customer.dashboard'))

    return render_template('auth/register.html', errors=errors, form_data=form_data)


def _find_user_by_identifier(identifier: str):
    ident = (identifier or '').strip()
    return User.query.filter(or_(User.username.ilike(ident), User.email.ilike(ident))).first()


@public_bp.route('/auth/login/', methods=['GET', 'POST'])
def customer_login():
    if request.method == 'POST':
        identifier = request.form.get('identifier', '').strip()
        password = request.form.get('password', '')
        remember_me = request.form.get('remember_me') in ('on', 'y', 'true', '1')

        user = _find_user_by_identifier(identifier)
        if not user or not user.check_password(password):
            flash('Invalid username/email or password.', 'danger')
        elif not user.is_active:
            flash('This account has been deactivated. Please contact support.', 'danger')
        elif user.is_admin_user:
            flash('Administrator accounts must sign in through the Administrator Login page.', 'warning')
            return redirect(url_for('public.admin_login'))
        else:
            if current_user.is_authenticated:
                logout_user()
            login_user(user, remember=remember_me)
            if user.customer_profile:
                user.customer_profile.last_active_at = utcnow()
                db.session.commit()
            log_audit(user, 'customer_login', 'User', user.id, 'Customer logged in')
            flash(f"Welcome back, {user.display_name}!", 'success')
            next_url = request.args.get('next', '')
            if next_url.startswith('/') and not next_url.startswith('//'):
                return redirect(next_url)
            return redirect(url_for('customer.dashboard'))

    return render_template('auth/login.html', debug_mode=current_app.debug)


@public_bp.route('/auth/admin-login/', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        identifier = request.form.get('identifier', '').strip()
        password = request.form.get('password', '')
        remember_me = request.form.get('remember_me') in ('on', 'y', 'true', '1')

        user = _find_user_by_identifier(identifier)
        if not user or not user.check_password(password):
            log_audit(None, 'admin_login_failed', 'User', identifier, 'Invalid credentials')
            flash('Invalid administrator credentials.', 'danger')
        elif not user.is_active:
            flash('This administrator account is disabled.', 'danger')
        elif not user.is_staff_member:
            log_audit(user, 'unauthorized_admin_login_attempt', 'User', user.id, 'Customer attempted admin login')
            flash('Access denied. This portal is restricted to authorized administrators.', 'danger')
        else:
            if current_user.is_authenticated:
                logout_user()
            login_user(user, remember=remember_me)
            log_audit(user, 'admin_login', 'User', user.id, 'Administrator signed in')
            flash(f"Signed in to Administrator Portal as {user.display_name}.", 'success')
            return redirect(url_for('admin_bp.dashboard'))

    return render_template('auth/admin_login.html', debug_mode=current_app.debug)


@public_bp.route('/auth/logout/')
def user_logout():
    if current_user.is_authenticated:
        log_audit(current_user, 'user_logout', 'User', current_user.id, 'User signed out')
    logout_user()
    session.clear()
    flash('You have been securely logged out.', 'info')
    return redirect(url_for('public.landing'))


@public_bp.route('/auth/change-password/', methods=['GET', 'POST'])
@login_required
def change_password():
    if request.method == 'POST':
        old_pw = request.form.get('old_password', '')
        new_pw1 = request.form.get('new_password1', '')
        new_pw2 = request.form.get('new_password2', '')
        if not current_user.check_password(old_pw):
            flash('Current password is incorrect.', 'danger')
        elif len(new_pw1) < 8:
            flash('New password must be at least 8 characters.', 'danger')
        elif new_pw1 != new_pw2:
            flash('New passwords do not match.', 'danger')
        else:
            current_user.set_password(new_pw1)
            db.session.add(Notification(
                recipient_id=current_user.id,
                title='Password Changed Successfully',
                message='Your RecallCare AI account password was updated.',
                notification_type='security',
                link='/portal/settings/',
            ))
            db.session.commit()
            log_audit(current_user, 'password_changed', 'User', current_user.id, 'User changed password')
            flash('Your password has been updated securely.', 'success')
            return redirect(url_for('admin_bp.dashboard' if current_user.is_staff_member else 'customer.settings'))

    base_tpl = 'admin_base.html' if current_user.is_staff_member else 'portal_base.html'
    return render_template('auth/change_password.html', base_template=base_tpl)


@public_bp.route('/auth/password-reset/', methods=['GET', 'POST'])
def password_reset():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        user = User.query.filter(User.email.ilike(email)).first()
        if user:
            s = URLSafeTimedSerializer(current_app.config['SECRET_KEY'])
            token = s.dumps(user.email, salt='recallcare-pw-reset')
            reset_link = url_for('public.password_reset_confirm', token=token, _external=True)
            current_app.logger.info("Password reset link for %s: %s", email, reset_link)
        return redirect(url_for('public.password_reset_done'))
    return render_template('auth/password_reset.html')


@public_bp.route('/auth/password-reset/done/')
def password_reset_done():
    return render_template('auth/password_reset_done.html')


@public_bp.route('/auth/reset/<token>/', methods=['GET', 'POST'])
def password_reset_confirm(token):
    s = URLSafeTimedSerializer(current_app.config['SECRET_KEY'])
    validlink = False
    user = None
    try:
        email = s.loads(token, salt='recallcare-pw-reset', max_age=3600)
        user = User.query.filter(User.email.ilike(email)).first()
        validlink = user is not None
    except (BadSignature, SignatureExpired):
        validlink = False

    if request.method == 'POST' and validlink:
        pw1 = request.form.get('new_password1', '')
        pw2 = request.form.get('new_password2', '')
        if len(pw1) >= 8 and pw1 == pw2:
            user.set_password(pw1)
            db.session.commit()
            return redirect(url_for('public.password_reset_complete'))
        flash('Passwords must match and be at least 8 characters.', 'danger')

    return render_template('auth/password_reset_confirm.html', validlink=validlink)


@public_bp.route('/auth/reset/done/')
def password_reset_complete():
    return render_template('auth/password_reset_complete.html')


# Help Centre
@public_bp.route('/help-centre/')
def help_home():
    query = request.args.get('q', '').strip()
    selected_category = request.args.get('category', '').strip()

    art_q = KnowledgeBaseArticle.query.filter_by(is_published=True)
    faq_q = FAQ.query.filter_by(is_published=True)

    if query:
        like_pat = f"%{query}%"
        art_q = art_q.filter(
            or_(
                KnowledgeBaseArticle.title.ilike(like_pat),
                KnowledgeBaseArticle.summary.ilike(like_pat),
                KnowledgeBaseArticle.content.ilike(like_pat),
                KnowledgeBaseArticle.category.ilike(like_pat),
            )
        )
        faq_q = faq_q.filter(or_(FAQ.question.ilike(like_pat), FAQ.answer.ilike(like_pat)))

    if selected_category:
        art_q = art_q.filter_by(category=selected_category)
        faq_q = faq_q.filter_by(category=selected_category)

    articles = art_q.order_by(KnowledgeBaseArticle.updated_at.desc()).limit(18).all()
    popular = KnowledgeBaseArticle.query.filter_by(is_published=True).order_by(
        KnowledgeBaseArticle.views_count.desc(), KnowledgeBaseArticle.helpful_yes.desc()
    ).limit(6).all()
    faqs = faq_q.order_by(FAQ.order.asc()).limit(12).all()

    category_cards = []
    for name, icon, desc in HELP_CATEGORIES:
        count = KnowledgeBaseArticle.query.filter_by(is_published=True, category=name).count()
        category_cards.append({'name': name, 'icon': icon, 'description': desc, 'count': count})

    return render_template(
        'help_centre/home.html',
        query=query,
        selected_category=selected_category,
        articles=articles,
        popular_articles=popular,
        faqs=faqs,
        category_cards=category_cards,
    )


@public_bp.route('/help-centre/article/<slug>/')
def article_detail(slug):
    article = KnowledgeBaseArticle.query.filter_by(slug=slug).first_or_404()
    if not article.is_published and not (current_user.is_authenticated and current_user.is_staff_member):
        return redirect(url_for('public.help_home'))

    article.views_count += 1
    db.session.commit()

    related = (
        KnowledgeBaseArticle.query.filter(
            KnowledgeBaseArticle.is_published.is_(True),
            KnowledgeBaseArticle.category == article.category,
            KnowledgeBaseArticle.id != article.id,
        )
        .limit(4)
        .all()
    )
    return render_template('help_centre/article_detail.html', article=article, related_articles=related)


@public_bp.route('/help-centre/article/<slug>/feedback/', methods=['POST'])
def article_feedback(slug):
    article = KnowledgeBaseArticle.query.filter_by(slug=slug, is_published=True).first_or_404()
    vote = request.form.get('vote')
    if vote == 'yes':
        article.helpful_yes += 1
    elif vote == 'no':
        article.helpful_no += 1
    db.session.commit()
    return jsonify({'helpful_yes': article.helpful_yes, 'helpful_no': article.helpful_no})


@public_bp.route('/help-centre/contact/', methods=['GET', 'POST'])
def contact_support():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        subject = request.form.get('subject', '').strip()
        category = request.form.get('category', 'General Enquiries').strip()
        message_text = request.form.get('message', '').strip()
        attachment = request.files.get('attachment')

        if not (name and email and subject and message_text):
            flash('Please complete all required fields.', 'danger')
        else:
            try:
                att_rel_path = ''
                if attachment and attachment.filename:
                    validate_chat_upload(attachment)
                    sub_dir = os.path.join(current_app.config['UPLOAD_FOLDER'], 'contact_attachments')
                    os.makedirs(sub_dir, exist_ok=True)
                    safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(attachment.filename)}"
                    attachment.save(os.path.join(sub_dir, safe_name))
                    att_rel_path = f"contact_attachments/{safe_name}"

                req = ContactRequest(
                    user_id=current_user.id if current_user.is_authenticated else None,
                    name=name,
                    email=email,
                    subject=subject,
                    category=category,
                    message=message_text,
                    attachment_path=att_rel_path,
                )
                db.session.add(req)
                db.session.flush()

                staff = User.query.filter(User.role.in_([User.ROLE_ADMIN, User.ROLE_AGENT]), User.is_active_account.is_(True)).limit(3).all()
                for admin_user in staff:
                    db.session.add(Notification(
                        recipient_id=admin_user.id,
                        title=f"New Contact Request: {subject[:60]}",
                        message=f"From {name} ({email}) in {category}.",
                        notification_type='admin_response',
                        link='/admin-portal/help-centre/',
                    ))
                db.session.commit()
                flash(f"Your support request (#{req.id}) has been submitted. Our team will respond shortly.", 'success')
                return redirect(url_for('public.contact_support'))
            except Exception as exc:
                flash(str(exc), 'danger')

    initial_name = current_user.display_name if current_user.is_authenticated else ''
    initial_email = current_user.email if current_user.is_authenticated else ''
    return render_template('help_centre/contact.html', initial_name=initial_name, initial_email=initial_email)


@public_bp.route('/how-it-works/')
def how_it_works():
    from models import SystemSettings
    sys_cfg = SystemSettings.get_solo()
    return render_template(
        'how_it_works.html',
        active_provider=sys_cfg.llm_provider,
        active_model=sys_cfg.groq_model if sys_cfg.llm_provider == 'groq' else sys_cfg.llm_model,
        gemini_configured=bool(current_app.config.get('LLM_API_KEY')),
        groq_configured=bool(current_app.config.get('GROQ_API_KEY')),
        hindsight_inference_configured=bool(current_app.config.get('HINDSIGHT_API_KEY')),
        hindsight_base_url=current_app.config.get('HINDSIGHT_BASE_URL', ''),
    )


@public_bp.route('/demo/compare-memory/', methods=['POST'])
def demo_compare_memory():
    """Live comparison endpoint for Landing Page 'Experience the Power of Memory' section."""
    from models import Complaint
    from services.orchestrator import HybridRAGOrchestrator

    demo_user = User.query.filter_by(username='demo_customer').first()
    if not demo_user:
        return jsonify({'ok': False, 'error': 'Synthetic demo account demo_customer not found.'}), 404

    body = request.get_json(silent=True) or {}
    query = (body.get('query') or 'My internet connection is disconnecting again.').strip()
    memory_enabled = body.get('memory_enabled', True)
    use_hs = memory_enabled is True or str(memory_enabled).lower() in ('true', '1', 'yes')

    res = HybridRAGOrchestrator().process_customer_message(
        customer=demo_user,
        conversation=None,
        user_message=query,
        language='en',
        use_rag=True,
        use_hindsight=use_hs,
        persist_chat=False,
    )

    prev_comp = None
    if use_hs:
        latest_c = Complaint.query.filter_by(customer_id=demo_user.id).order_by(Complaint.created_at.desc()).first()
        if latest_c:
            prev_comp = {'title': latest_c.title, 'status': latest_c.status, 'category': latest_c.category}

    return jsonify({
        'ok': True,
        'query': query,
        'memory_enabled': use_hs,
        'reply': res['reply_text'],
        'provider_used': res['provider_used'],
        'is_demo_mode': res['is_demo_mode'],
        'previous_complaint': prev_comp,
        'recalled_memories': res['recalled_memories'],
        'failed_solutions': res['failed_solutions'],
        'citations': res['citations'],
        'memory_status': res['memory_status'],
        'hindsight_contributed': res['hindsight_contributed'],
        'latency_ms': res['total_latency_ms'],
        'rag_latency_ms': res['rag_latency_ms'],
        'tool_calls': res['tool_calls'],
    })


@public_bp.route('/demo/live-pipeline/', methods=['POST'])
def demo_live_pipeline():
    """Live execution trace endpoint for 'Watch Pipeline in Action -> Live Execution'."""
    from models import Conversation
    from services.orchestrator import HybridRAGOrchestrator

    demo_user = User.query.filter_by(username='demo_customer').first()
    if not demo_user:
        return jsonify({'ok': False, 'error': 'Synthetic demo account demo_customer not found.'}), 404

    body = request.get_json(silent=True) or {}
    query = (body.get('query') or 'My internet connection is disconnecting again.').strip()

    conv = Conversation(customer_id=demo_user.id, title='[Live Pipeline Run] ISP Disconnection', language='en')
    db.session.add(conv)
    db.session.commit()

    res = HybridRAGOrchestrator().process_customer_message(
        customer=demo_user,
        conversation=conv,
        user_message=query,
        language='en',
        use_rag=True,
        use_hindsight=True,
        persist_chat=True,
    )

    events = [
        {'stage': '1. Intent detected', 'status': 'success', 'duration_ms': 2, 'detail': f"Intent: {res['intent']} | Est. Sentiment: {res.get('sentiment_label', 'neutral')}"},
        {'stage': '2. Hindsight Recall started', 'status': 'success' if res['memory_available'] else 'fallback', 'duration_ms': res['hindsight_latency_ms'], 'detail': res['memory_status']},
        {'stage': '3. Relevant memories retrieved', 'status': 'success' if res['recalled_memories'] else 'empty', 'duration_ms': res['hindsight_latency_ms'], 'detail': f"{len(res['recalled_memories'])} memory item(s) retrieved"},
        {'stage': '4. RAG documents retrieved', 'status': 'success' if res['citations'] else 'empty', 'duration_ms': res['rag_latency_ms'], 'detail': ', '.join(c['title'] for c in res['citations']) or 'No matching docs'},
        {'stage': '5. Failed solution identified', 'status': 'success' if res['failed_solutions'] else 'empty', 'duration_ms': 1, 'detail': ', '.join(f['title'] for f in res['failed_solutions']) or 'None flagged'},
        {'stage': '6. Context prepared', 'status': 'success', 'duration_ms': 2, 'detail': f"Fused query + {len(res['rag_chunks'])} RAG chunks + {len(res['recalled_memories'])} memories"},
        {'stage': '7. Gemini or Groq response generated', 'status': 'fallback' if res['is_demo_mode'] else 'success', 'duration_ms': res['total_latency_ms'], 'detail': f"Provider: {res['provider_used']}"},
        {'stage': '8. Agent action completed', 'status': 'success' if res['tool_calls'] else 'skipped', 'duration_ms': sum(t.get('latency_ms', 0) for t in res['tool_calls']), 'detail': res['decision_summary'] or f"{len(res['tool_calls'])} tool call(s)"},
        {'stage': '9. Hindsight Retain completed', 'status': 'success', 'duration_ms': 3, 'detail': 'Sanitized interaction retained to customer bank'},
        {'stage': '10. SQLite record saved', 'status': 'success', 'duration_ms': 2, 'detail': f"Conversation {conv.id[:8]}... & telemetry committed"},
    ]

    return jsonify({
        'ok': True,
        'conversation_id': conv.id,
        'provider_used': res['provider_used'],
        'total_latency_ms': res['total_latency_ms'],
        'reply': res['reply_text'],
        'citations': res['citations'],
        'recalled_memories': res['recalled_memories'],
        'failed_solutions': res['failed_solutions'],
        'events': events,
    })


@public_bp.route('/demo/feedback/', methods=['POST'])
def demo_feedback():
    """Stage 6 customer feedback endpoint for synthetic demo customer."""
    from services.agent_tools import AgentToolRegistry

    demo_user = User.query.filter_by(username='demo_customer').first()
    if not demo_user:
        return jsonify({'ok': False, 'error': 'Synthetic demo account demo_customer not found.'}), 404

    body = request.get_json(silent=True) or {}
    worked = bool(body.get('worked'))
    sol = (body.get('solution_title') or 'Inspect upstream SNR & Ethernet link').strip()
    reg = AgentToolRegistry(customer=demo_user, conversation=None, hindsight_enabled=True, rag_enabled=True)
    res = reg.execute('record_solution_feedback', {
        'solution_title': sol,
        'worked': worked,
        'notes': 'Recorded from interactive architecture Stage 6 feedback.',
    })
    return jsonify({
        'ok': bool(res.get('ok')),
        'worked': worked,
        'outcome': res.get('outcome'),
        'summary': res.get('summary', ''),
    })


@public_bp.route('/demo/')
def demo_mode():
    from models import Complaint, Conversation, MemoryReference, SolutionAttempt, SupportTicket
    demo_user = User.query.filter_by(username='demo_customer').first()
    memories = []
    attempts = []
    tickets = []
    conversations = []
    if demo_user:
        memories = MemoryReference.query.filter_by(customer_id=demo_user.id, is_active=True).order_by(MemoryReference.created_at.desc()).limit(12).all()
        attempts = SolutionAttempt.query.filter_by(customer_id=demo_user.id).order_by(SolutionAttempt.updated_at.desc()).limit(8).all()
        tickets = SupportTicket.query.filter_by(customer_id=demo_user.id).order_by(SupportTicket.created_at.desc()).limit(6).all()
        conversations = Conversation.query.filter_by(customer_id=demo_user.id).order_by(Conversation.updated_at.desc()).limit(6).all()
    return render_template(
        'demo_mode.html',
        demo_user=demo_user,
        memories=memories,
        attempts=attempts,
        tickets=tickets,
        conversations=conversations,
    )


@public_bp.route('/demo/reset/', methods=['POST'])
def demo_reset():
    from models import Complaint, Conversation, MemoryReference, SolutionAttempt, SupportTicket, ToolExecutionLog
    from services.hindsight_service import HindsightMemoryService

    demo_user = User.query.filter_by(username='demo_customer').first()
    if not demo_user:
        return jsonify({'ok': False, 'error': 'Synthetic demo account demo_customer not found.'}), 404

    # Strictly scoped ONLY to the synthetic demo account (`demo_customer`)
    mode = (request.get_json(silent=True) or {}).get('mode', 'blank')
    ToolExecutionLog.query.filter_by(user_id=demo_user.id).delete()
    SolutionAttempt.query.filter_by(customer_id=demo_user.id).delete()
    SupportTicket.query.filter_by(customer_id=demo_user.id).delete()
    Complaint.query.filter_by(customer_id=demo_user.id).delete()
    Conversation.query.filter_by(customer_id=demo_user.id).delete()
    MemoryReference.query.filter_by(customer_id=demo_user.id).delete()
    db.session.commit()

    hindsight_svc = HindsightMemoryService()
    if mode == 'blank':
        hindsight_svc.retain_memory(
            demo_user,
            content='Product & technical environment: FiberMax 300 Mbps plan with RG-8820AX dual-band router in Hyderabad.',
            category='product_issue',
            summary='Customer uses FiberMax 300 Mbps with RG-8820AX router.',
        )
        msg = 'Synthetic demo account (Aarav Sharma) reset to clean Step 1 starting state.'
    else:
        hindsight_svc.retain_memory(
            demo_user,
            content='Unsuccessful troubleshooting outcome (customer-confirmed): Restarting the RG-8820AX router did not resolve evening disconnections.',
            category='unsuccessful_solution',
            summary='FAILED SOLUTION: Restarting RG-8820AX router failed.',
        )
        db.session.add(SolutionAttempt(
            customer_id=demo_user.id,
            solution_title='Restart the RG-8820AX router and power cycle ONT',
            outcome='unsuccessful',
            confirmed_by_customer=True,
            notes='Synthetic demo baseline state.',
        ))
        db.session.commit()
        msg = 'Synthetic demo account seeded with prior failed router restart for Session 3 recall.'

    return jsonify({'ok': True, 'message': msg})


@public_bp.route('/demo/step/', methods=['POST'])
def demo_step():
    from models import Conversation
    from services.agent_tools import AgentToolRegistry
    from services.orchestrator import HybridRAGOrchestrator

    demo_user = User.query.filter_by(username='demo_customer').first()
    if not demo_user:
        return jsonify({'ok': False, 'error': 'Synthetic demo account demo_customer not found.'}), 404

    body = request.get_json(silent=True) or {}
    step = int(body.get('step', 1))
    conv_id = body.get('conversation_id')
    orchestrator = HybridRAGOrchestrator()

    def get_or_create_conv(title_default):
        c = db.session.get(Conversation, conv_id) if conv_id else None
        if not c or c.customer_id != demo_user.id:
            c = Conversation.query.filter_by(customer_id=demo_user.id).order_by(Conversation.updated_at.desc()).first()
        if not c:
            c = Conversation(customer_id=demo_user.id, title=title_default, language='en')
            db.session.add(c)
            db.session.commit()
        return c

    if step in (1, 2):
        conv = Conversation(customer_id=demo_user.id, title='[Demo Session 1] Evening Wi-Fi Drops', language='en')
        db.session.add(conv)
        db.session.commit()
        res = orchestrator.process_customer_message(
            customer=demo_user,
            conversation=conv,
            user_message='My internet connection keeps disconnecting every evening on my RG-8820AX router.',
            language='en',
            use_rag=True,
            use_hindsight=True,
            persist_chat=True,
        )
        return jsonify({
            'ok': True,
            'step': step,
            'conversation_id': conv.id,
            'title': 'Steps 1–2: Session 1 Report & Initial Troubleshooting Recommendation',
            'reply': res['reply_text'],
            'provider_used': res['provider_used'],
            'recalled_memories': res['recalled_memories'],
            'citations': res['citations'],
            'failed_solutions': res['failed_solutions'],
            'tool_calls': res['tool_calls'],
            'solution_suggested': res['solution_suggested'],
            'latency_ms': res['total_latency_ms'],
        })

    if step in (3, 4):
        conv = get_or_create_conv('[Demo Session 1] Evening Wi-Fi Drops')
        registry = AgentToolRegistry(customer=demo_user, conversation=conv, hindsight_enabled=True, rag_enabled=True)
        fb = registry.execute('record_solution_feedback', {
            'solution_title': 'Restart the router for 30 seconds and check cables',
            'worked': False,
            'notes': 'Demo Step 3-4: Customer confirmed restarting the router failed to stop evening disconnections.',
        })
        return jsonify({
            'ok': True,
            'step': step,
            'conversation_id': conv.id,
            'title': 'Steps 3–4: Customer Confirms Solution Failed & Hindsight Retains Outcome',
            'reply': fb.get('summary', 'Retained unsuccessful troubleshooting step in isolated Hindsight memory.'),
            'provider_used': 'hindsight_tool',
            'recalled_memories': [],
            'citations': [],
            'failed_solutions': [{'title': 'Restart the router for 30 seconds and check cables'}],
            'tool_calls': registry.executed_events,
            'latency_ms': 0,
        })

    if step == 5:
        new_conv = Conversation(customer_id=demo_user.id, title='[Demo Session 2] New Login Session', language='en')
        db.session.add(new_conv)
        db.session.commit()
        return jsonify({
            'ok': True,
            'step': 5,
            'conversation_id': new_conv.id,
            'title': 'Step 5: Simulated Logout & Fresh Login Session Started',
            'reply': f"Started brand-new conversation ({new_conv.id[:8]}...) for Aarav Sharma (@demo_customer) with zero message history in this chat window — only isolated Hindsight memory persists.",
            'provider_used': 'session_boundary',
            'recalled_memories': [],
            'citations': [],
            'failed_solutions': [],
            'tool_calls': [],
            'latency_ms': 0,
        })

    if step in (6, 7, 8):
        conv = get_or_create_conv('[Demo Session 2] New Login Session')
        res = orchestrator.process_customer_message(
            customer=demo_user,
            conversation=conv,
            user_message='The same problem happened again.',
            language='en',
            use_rag=True,
            use_hindsight=True,
            persist_chat=True,
        )
        return jsonify({
            'ok': True,
            'step': step,
            'conversation_id': conv.id,
            'title': 'Steps 6–8: Cross-Session Hindsight Recall + RAG Alternative Solution (No Repeat)',
            'reply': res['reply_text'],
            'provider_used': res['provider_used'],
            'recalled_memories': res['recalled_memories'],
            'citations': res['citations'],
            'failed_solutions': res['failed_solutions'],
            'tool_calls': res['tool_calls'],
            'latency_ms': res['total_latency_ms'],
        })

    if step == 9:
        conv = get_or_create_conv('[Demo Session 2] New Login Session')
        registry = AgentToolRegistry(customer=demo_user, conversation=conv, hindsight_enabled=True, rag_enabled=True)
        tkt = registry.execute('create_support_ticket', {
            'title': 'Recurring RG-8820AX Evening Disconnections (Router Restart Failed)',
            'description': 'Authorized demo ticket created after cross-session Hindsight recall confirmed router restart failed; requesting optical SNR & field inspection.',
            'category': 'Technical Issues',
            'priority': 'High',
            'customer_authorized': True,
        })
        return jsonify({
            'ok': True,
            'step': 9,
            'conversation_id': conv.id,
            'title': f"Step 9: Authorized Support Ticket Created ({tkt.get('ticket_id', '')})",
            'reply': tkt.get('summary', 'Support ticket created with full recalled history.'),
            'provider_used': 'agent_tool',
            'recalled_memories': [],
            'citations': [],
            'failed_solutions': [],
            'tool_calls': registry.executed_events,
            'ticket_id': tkt.get('ticket_id', ''),
            'latency_ms': 0,
        })

    # Step 10: Customer feedback confirms Level 2 optical/Ethernet solution resolved issue
    conv = get_or_create_conv('[Demo Session 2] New Login Session')
    registry = AgentToolRegistry(customer=demo_user, conversation=conv, hindsight_enabled=True, rag_enabled=True)
    fb_ok = registry.execute('record_solution_feedback', {
        'solution_title': 'Replace damaged fiber patch cable & inspect upstream SNR',
        'worked': True,
        'notes': 'Demo Step 10: Customer confirmed Level 2 alternative solution resolved the evening drops.',
    })
    return jsonify({
        'ok': True,
        'step': 10,
        'conversation_id': conv.id,
        'title': 'Step 10: Customer Feedback Updates Persistent Hindsight Memory',
        'reply': fb_ok.get('summary', 'Marked Level 2 diagnostic fix as successful in Hindsight memory.'),
        'provider_used': 'hindsight_tool',
        'recalled_memories': [],
        'citations': [],
        'failed_solutions': [],
        'tool_calls': registry.executed_events,
        'latency_ms': 0,
    })
