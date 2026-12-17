import uuid
from datetime import datetime, timezone
from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash
from extensions import db


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(UserMixin, db.Model):
    __tablename__ = 'users'

    ROLE_CUSTOMER = 'customer'
    ROLE_AGENT = 'agent'
    ROLE_ADMIN = 'admin'

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(100), unique=True, nullable=False, index=True)
    email = db.Column(db.String(150), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    full_name = db.Column(db.String(150), default='')
    phone_number = db.Column(db.String(30), default='')
    role = db.Column(db.String(20), default=ROLE_CUSTOMER, index=True)
    avatar_path = db.Column(db.String(255), default='')
    is_active_account = db.Column(db.Boolean, default=True, index=True)
    is_verified = db.Column(db.Boolean, default=True)
    date_joined = db.Column(db.DateTime, default=utcnow)

    customer_profile = db.relationship(
        'CustomerProfile', backref='user', uselist=False, cascade='all, delete-orphan'
    )

    @property
    def is_active(self):
        return bool(self.is_active_account)

    @property
    def is_admin_user(self):
        return self.role == self.ROLE_ADMIN

    @property
    def is_staff_member(self):
        return self.role in (self.ROLE_ADMIN, self.ROLE_AGENT)

    @property
    def display_name(self):
        return self.full_name or self.username

    def set_password(self, raw_password: str):
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    def get_role_display(self):
        return {'customer': 'Customer', 'agent': 'Support Agent', 'admin': 'Administrator'}.get(
            self.role, self.role.title()
        )


class CustomerProfile(db.Model):
    __tablename__ = 'customer_profiles'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), unique=True, nullable=False)
    hindsight_bank_id = db.Column(db.String(120), unique=True, nullable=False, index=True)
    preferred_language = db.Column(db.String(10), default='en')
    persistent_memory_enabled = db.Column(db.Boolean, default=True)
    theme_preference = db.Column(db.String(10), default='dark')
    voice_assistant_enabled = db.Column(db.Boolean, default=True)
    email_notifications_enabled = db.Column(db.Boolean, default=True)
    company_name = db.Column(db.String(120), default='')
    bio = db.Column(db.Text, default='')
    last_active_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    @staticmethod
    def generate_bank_id(user_id: int) -> str:
        return f"recallcare-user-{user_id}-{uuid.uuid4().hex[:6]}"


class KnowledgeDocument(db.Model):
    """Uploaded business knowledge documents indexed into ChromaDB for Hybrid RAG."""
    __tablename__ = 'knowledge_documents'

    CATEGORY_CHOICES = [
        'Product Policies',
        'Technical Troubleshooting',
        'Billing & Refunds',
        'Account & Security',
        'Shipping & Delivery',
        'General Knowledge',
    ]
    ACCESS_CHOICES = [
        ('public', 'Public (Customers & Staff)'),
        ('customer', 'Authenticated Customers & Staff'),
        ('internal', 'Internal Admin/Agent Only'),
    ]

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(220), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(400), nullable=False)
    file_type = db.Column(db.String(16), nullable=False)  # pdf, docx, txt, csv
    category = db.Column(db.String(80), default='General Knowledge', index=True)
    access_level = db.Column(db.String(20), default='public', index=True)
    status = db.Column(db.String(30), default='pending', index=True)  # pending, indexed, failed
    embedding_status = db.Column(db.String(60), default='Not Indexed')
    chunk_count = db.Column(db.Integer, default=0)
    char_count = db.Column(db.Integer, default=0)
    content_preview = db.Column(db.Text, default='')
    extracted_text = db.Column(db.Text, default='')
    error_message = db.Column(db.Text, default='')
    uploaded_by_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    last_indexed_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    chunks = db.relationship('DocumentChunk', backref='document', cascade='all, delete-orphan', lazy='dynamic')
    uploaded_by = db.relationship('User', foreign_keys=[uploaded_by_id])


class DocumentChunk(db.Model):
    __tablename__ = 'document_chunks'

    id = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(db.Integer, db.ForeignKey('knowledge_documents.id', ondelete='CASCADE'), nullable=False, index=True)
    chunk_index = db.Column(db.Integer, nullable=False)
    chroma_id = db.Column(db.String(120), unique=True, nullable=False, index=True)
    content = db.Column(db.Text, nullable=False)
    token_estimate = db.Column(db.Integer, default=0)
    retrieval_count = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=utcnow)


class RAGRetrievalLog(db.Model):
    __tablename__ = 'rag_retrieval_logs'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True, index=True)
    conversation_id = db.Column(db.String(36), nullable=True, index=True)
    query_text = db.Column(db.Text, nullable=False)
    intent = db.Column(db.String(60), default='General')
    chunks_retrieved = db.Column(db.Integer, default=0)
    memories_recalled = db.Column(db.Integer, default=0)
    top_similarity_score = db.Column(db.Float, default=0.0)
    avg_similarity_score = db.Column(db.Float, default=0.0)
    citations_json = db.Column(db.JSON, default=list)
    sufficient_context = db.Column(db.Boolean, default=False)
    rag_latency_ms = db.Column(db.Integer, default=0)
    hindsight_latency_ms = db.Column(db.Integer, default=0)
    total_latency_ms = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)


class Conversation(db.Model):
    __tablename__ = 'conversations'

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    customer_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True)
    title = db.Column(db.String(200), default='New Support Conversation')
    assistant_mode = db.Column(db.String(20), default='support', index=True)  # support, general
    language = db.Column(db.String(10), default='en')
    status = db.Column(db.String(20), default='active', index=True)
    summary = db.Column(db.Text, default='')
    assigned_agent_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    escalated_at = db.Column(db.DateTime, nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    customer = db.relationship('User', foreign_keys=[customer_id], backref='conversations')
    assigned_agent = db.relationship('User', foreign_keys=[assigned_agent_id])
    messages = db.relationship('Message', backref='conversation', cascade='all, delete-orphan', order_by='Message.created_at')


class Message(db.Model):
    __tablename__ = 'messages'

    id = db.Column(db.Integer, primary_key=True)
    conversation_id = db.Column(db.String(36), db.ForeignKey('conversations.id', ondelete='CASCADE'), nullable=False, index=True)
    sender_type = db.Column(db.String(20), nullable=False, index=True)  # customer, assistant, agent, system
    content = db.Column(db.Text, nullable=False)
    attachment_path = db.Column(db.String(300), default='')
    attachment_name = db.Column(db.String(255), default='')
    sentiment_label = db.Column(db.String(20), default='neutral', index=True)
    sentiment_score = db.Column(db.Float, default=0.0)
    intent_label = db.Column(db.String(60), default='')
    memory_used_summary = db.Column(db.Text, default='')
    memory_items_json = db.Column(db.JSON, default=list)
    citations_json = db.Column(db.JSON, default=list)
    rag_chunks_json = db.Column(db.JSON, default=list)
    recommended_solutions_json = db.Column(db.JSON, default=list)
    tool_calls_json = db.Column(db.JSON, default=list)
    decision_summary = db.Column(db.Text, default='')
    hindsight_contributed = db.Column(db.Boolean, default=False)
    solution_suggested = db.Column(db.String(255), default='')
    solution_attempt_id = db.Column(db.Integer, nullable=True)
    sufficient_knowledge = db.Column(db.Boolean, default=True)
    escalation_recommended = db.Column(db.Boolean, default=False)
    memory_available = db.Column(db.Boolean, default=True)
    is_demo_mode = db.Column(db.Boolean, default=False)
    rag_latency_ms = db.Column(db.Integer, default=0)
    response_time_ms = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)


class MemoryReference(db.Model):
    __tablename__ = 'memory_references'

    CATEGORY_CHOICES = [
        ('preference', 'Customer Preference'),
        ('complaint', 'Previous Complaint'),
        ('product_issue', 'Product Issue'),
        ('attempted_solution', 'Attempted Solution'),
        ('successful_solution', 'Successful Solution'),
        ('unsuccessful_solution', 'Unsuccessful Solution'),
        ('feedback', 'Customer Feedback'),
        ('support_summary', 'Conversation Summary'),
    ]

    id = db.Column(db.Integer, primary_key=True)
    customer_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True)
    conversation_id = db.Column(db.String(36), db.ForeignKey('conversations.id', ondelete='SET NULL'), nullable=True)
    hindsight_memory_id = db.Column(db.String(128), default='', index=True)
    bank_id = db.Column(db.String(120), nullable=False, index=True)
    category = db.Column(db.String(40), default='support_summary', index=True)
    summary = db.Column(db.String(255), nullable=False)
    content = db.Column(db.Text, nullable=False)
    is_active = db.Column(db.Boolean, default=True, index=True)
    synced_to_hindsight = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    customer = db.relationship('User', foreign_keys=[customer_id], backref='memory_references')

    def get_category_display(self):
        return dict(self.CATEGORY_CHOICES).get(self.category, self.category.replace('_', ' ').title())


class SolutionAttempt(db.Model):
    __tablename__ = 'solution_attempts'

    id = db.Column(db.Integer, primary_key=True)
    customer_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey('complaints.id', ondelete='SET NULL'), nullable=True)
    conversation_id = db.Column(db.String(36), db.ForeignKey('conversations.id', ondelete='SET NULL'), nullable=True)
    solution_title = db.Column(db.String(200), nullable=False)
    solution_steps = db.Column(db.Text, default='')
    outcome = db.Column(db.String(20), default='attempted', index=True)  # attempted, successful, unsuccessful
    confirmed_by_customer = db.Column(db.Boolean, default=False, index=True)
    notes = db.Column(db.Text, default='')
    created_at = db.Column(db.DateTime, default=utcnow)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    customer = db.relationship('User', foreign_keys=[customer_id])


class CustomerFeedback(db.Model):
    __tablename__ = 'customer_feedbacks'

    id = db.Column(db.Integer, primary_key=True)
    message_id = db.Column(db.Integer, db.ForeignKey('messages.id', ondelete='CASCADE'), nullable=False)
    customer_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    conversation_id = db.Column(db.String(36), db.ForeignKey('conversations.id', ondelete='CASCADE'), nullable=False)
    rating = db.Column(db.String(10), nullable=False)  # like, dislike
    comment = db.Column(db.Text, default='')
    created_at = db.Column(db.DateTime, default=utcnow)

    message = db.relationship('Message', foreign_keys=[message_id])

    __table_args__ = (db.UniqueConstraint('message_id', 'customer_id', name='uq_feedback_msg_cust'),)


class Complaint(db.Model):
    __tablename__ = 'complaints'

    CATEGORY_CHOICES = [
        'Technical Issues',
        'Product Issues',
        'Billing Issues',
        'Account Issues',
        'Delivery Issues',
        'Refund Requests',
        'General Enquiries',
    ]
    PRIORITY_CHOICES = ['Low', 'Medium', 'High', 'Urgent']
    STATUS_CHOICES = ['Open', 'In Progress', 'Pending', 'Escalated', 'Resolved', 'Closed']

    id = db.Column(db.Integer, primary_key=True)
    customer_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True)
    conversation_id = db.Column(db.String(36), db.ForeignKey('conversations.id', ondelete='SET NULL'), nullable=True)
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(50), default='General Enquiries', index=True)
    ai_suggested_category = db.Column(db.String(50), default='')
    category_confirmed_by_admin = db.Column(db.Boolean, default=False)
    priority = db.Column(db.String(20), default='Medium', index=True)
    ai_suggested_priority = db.Column(db.String(20), default='')
    status = db.Column(db.String(20), default='Open', index=True)
    sentiment = db.Column(db.String(20), default='neutral', index=True)
    is_recurring = db.Column(db.Boolean, default=False, index=True)
    recurring_reference_id = db.Column(db.Integer, db.ForeignKey('complaints.id', ondelete='SET NULL'), nullable=True)
    duplicate_confidence = db.Column(db.Float, default=0.0)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    customer = db.relationship('User', foreign_keys=[customer_id], backref='complaints')
    recurring_reference = db.relationship('Complaint', remote_side=[id])


class SupportTicket(db.Model):
    __tablename__ = 'support_tickets'

    id = db.Column(db.Integer, primary_key=True)
    ticket_id = db.Column(db.String(32), unique=True, nullable=False, index=True)
    customer_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True)
    complaint_id = db.Column(db.Integer, db.ForeignKey('complaints.id', ondelete='CASCADE'), unique=True, nullable=True)
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(50), default='General Enquiries')
    priority = db.Column(db.String(20), default='Medium')
    status = db.Column(db.String(20), default='Open', index=True)
    assigned_agent_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    attachment_path = db.Column(db.String(300), default='')
    resolution_notes = db.Column(db.Text, default='')
    created_at = db.Column(db.DateTime, default=utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    customer = db.relationship('User', foreign_keys=[customer_id], backref='tickets')
    complaint = db.relationship('Complaint', backref=db.backref('ticket', uselist=False))
    assigned_agent = db.relationship('User', foreign_keys=[assigned_agent_id])
    status_history = db.relationship('TicketStatusHistory', backref='ticket', cascade='all, delete-orphan', order_by='TicketStatusHistory.created_at')

    @staticmethod
    def generate_ticket_id() -> str:
        year = utcnow().year
        return f"RC-{year}-{uuid.uuid4().hex[:6].upper()}"


class TicketStatusHistory(db.Model):
    __tablename__ = 'ticket_status_histories'

    id = db.Column(db.Integer, primary_key=True)
    ticket_id = db.Column(db.Integer, db.ForeignKey('support_tickets.id', ondelete='CASCADE'), nullable=False)
    old_status = db.Column(db.String(20), default='')
    new_status = db.Column(db.String(20), nullable=False)
    changed_by_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    note = db.Column(db.Text, default='')
    created_at = db.Column(db.DateTime, default=utcnow)

    changed_by = db.relationship('User', foreign_keys=[changed_by_id])


class Notification(db.Model):
    __tablename__ = 'notifications'

    id = db.Column(db.Integer, primary_key=True)
    recipient_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False, index=True)
    title = db.Column(db.String(200), nullable=False)
    message = db.Column(db.Text, nullable=False)
    notification_type = db.Column(db.String(30), default='status_update')
    link = db.Column(db.String(255), default='')
    is_read = db.Column(db.Boolean, default=False, index=True)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)


class KnowledgeBaseArticle(db.Model):
    __tablename__ = 'knowledge_base_articles'

    CATEGORY_CHOICES = [
        'Getting Started',
        'Account and Login',
        'AI Assistant',
        'Memory and Privacy',
        'Complaint Management',
        'Support Tickets',
        'Billing and Payments',
        'Technical Support',
        'Frequently Asked Questions',
    ]

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    slug = db.Column(db.String(220), unique=True, nullable=False, index=True)
    category = db.Column(db.String(60), nullable=False, index=True)
    summary = db.Column(db.Text, nullable=False)
    content = db.Column(db.Text, nullable=False)
    steps_json = db.Column(db.JSON, default=list)
    image_name = db.Column(db.String(120), default='help_centre.png')
    is_published = db.Column(db.Boolean, default=True, index=True)
    helpful_yes = db.Column(db.Integer, default=0)
    helpful_no = db.Column(db.Integer, default=0)
    views_count = db.Column(db.Integer, default=0)
    author_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    created_at = db.Column(db.DateTime, default=utcnow)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)


class FAQ(db.Model):
    __tablename__ = 'faqs'

    id = db.Column(db.Integer, primary_key=True)
    question = db.Column(db.String(300), nullable=False)
    answer = db.Column(db.Text, nullable=False)
    category = db.Column(db.String(60), default='Frequently Asked Questions', index=True)
    order = db.Column(db.Integer, default=0)
    is_published = db.Column(db.Boolean, default=True, index=True)
    created_at = db.Column(db.DateTime, default=utcnow)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)


class ContactRequest(db.Model):
    __tablename__ = 'contact_requests'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    name = db.Column(db.String(150), nullable=False)
    email = db.Column(db.String(150), nullable=False)
    subject = db.Column(db.String(255), nullable=False)
    category = db.Column(db.String(80), default='General Enquiries')
    message = db.Column(db.Text, nullable=False)
    attachment_path = db.Column(db.String(300), default='')
    status = db.Column(db.String(20), default='new', index=True)
    created_at = db.Column(db.DateTime, default=utcnow)


class AuditLog(db.Model):
    __tablename__ = 'audit_logs'

    id = db.Column(db.Integer, primary_key=True)
    actor_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    action = db.Column(db.String(120), nullable=False, index=True)
    target_type = db.Column(db.String(80), default='')
    target_id = db.Column(db.String(120), default='')
    details = db.Column(db.Text, default='')
    ip_address = db.Column(db.String(64), default='')
    created_at = db.Column(db.DateTime, default=utcnow, index=True)

    actor = db.relationship('User', foreign_keys=[actor_id])


class SystemSettings(db.Model):
    __tablename__ = 'system_settings'

    id = db.Column(db.Integer, primary_key=True)
    singleton_key = db.Column(db.String(32), unique=True, default='default')
    llm_provider = db.Column(db.String(30), default='gemini')
    llm_model = db.Column(db.String(80), default='gemini-3.5-flash-lite')
    groq_model = db.Column(db.String(80), default='openai/gpt-oss-120b')
    enable_groq_fallback = db.Column(db.Boolean, default=True)
    hindsight_enabled = db.Column(db.Boolean, default=True)
    hindsight_base_url = db.Column(db.String(255), default='http://localhost:8888')
    auto_categorize_complaints = db.Column(db.Boolean, default=True)
    recurring_detection_threshold = db.Column(db.Float, default=0.28)
    rate_limit_per_minute = db.Column(db.Integer, default=30)
    enable_email_notifications = db.Column(db.Boolean, default=True)
    rag_top_k = db.Column(db.Integer, default=4)
    rag_min_similarity = db.Column(db.Float, default=0.22)
    updated_by_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    updated_at = db.Column(db.DateTime, default=utcnow, onupdate=utcnow)

    @classmethod
    def get_solo(cls):
        obj = cls.query.filter_by(singleton_key='default').first()
        if not obj:
            obj = cls(singleton_key='default')
            db.session.add(obj)
            db.session.commit()
        return obj


class ToolExecutionLog(db.Model):
    __tablename__ = 'tool_execution_logs'

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True, index=True)
    conversation_id = db.Column(db.String(36), nullable=True, index=True)
    tool_name = db.Column(db.String(80), nullable=False, index=True)
    arguments_json = db.Column(db.JSON, default=dict)
    result_summary = db.Column(db.Text, default='')
    status = db.Column(db.String(24), default='success', index=True)  # success, failed, unauthorized, malformed
    error_message = db.Column(db.Text, default='')
    latency_ms = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)

    user = db.relationship('User', foreign_keys=[user_id])


class EvaluationRun(db.Model):
    __tablename__ = 'evaluation_runs'

    id = db.Column(db.Integer, primary_key=True)
    run_by_id = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='SET NULL'), nullable=True)
    metrics_json = db.Column(db.JSON, default=dict)
    test_cases_json = db.Column(db.JSON, default=list)
    overall_score = db.Column(db.Float, default=0.0)
    created_at = db.Column(db.DateTime, default=utcnow, index=True)
