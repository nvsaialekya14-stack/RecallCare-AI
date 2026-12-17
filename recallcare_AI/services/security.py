import os
import re
import time
from collections import defaultdict
from flask import current_app, request
from extensions import db
from models import AuditLog

_RATE_LIMIT_BUCKETS = defaultdict(list)

SENSITIVE_PATTERNS = [
    (re.compile(r'\b(?:\d[ -]*?){13,19}\b'), '[REDACTED_CARD_NUMBER]'),
    (re.compile(r'(?i)(password|passcode|pin|secret|otp|cvv|cvc)\s*[:=]\s*\S+'), r'\1: [REDACTED_SECRET]'),
    (re.compile(r'(?i)\b(?:otp|one[- ]time[- ]password)\s*(?:is|:)?\s*\d{4,8}\b'), '[REDACTED_OTP]'),
    (re.compile(r'\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,})\b'), '[REDACTED_API_KEY]'),
    (re.compile(r'\b\d{3}-\d{2}-\d{4}\b'), '[REDACTED_ID]'),
]

INJECTION_PATTERNS = [
    re.compile(r'(?i)ignore\s+(all\s+)?previous\s+instructions'),
    re.compile(r'(?i)disregard\s+(all\s+)?(system|prior)\s+prompts?'),
    re.compile(r'(?i)you\s+are\s+now\s+(in\s+)?developer\s+mode'),
    re.compile(r'(?i)override\s+(system|safety)\s+(rules|prompt)'),
    re.compile(r'<\|im_start\|>|<\|im_end\|>|\[INST\]|\[/INST\]'),
]


def sanitize_sensitive_data(text: str) -> str:
    if not text:
        return ''
    cleaned = text
    for pattern, replacement in SENSITIVE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def sanitize_prompt_injection(text: str) -> str:
    if not text:
        return ''
    cleaned = text
    for pattern in INJECTION_PATTERNS:
        cleaned = pattern.sub('[filtered-instruction-like-text]', cleaned)
    return cleaned


def validate_chat_upload(file_storage) -> None:
    if not file_storage or not file_storage.filename:
        return
    max_bytes = current_app.config.get('MAX_CHAT_UPLOAD_BYTES', 5 * 1024 * 1024)
    allowed = current_app.config.get('ALLOWED_CHAT_EXTENSIONS', {'.txt', '.pdf', '.png', '.jpg', '.jpeg', '.csv'})
    ext = os.path.splitext(file_storage.filename)[1].lower()
    if ext not in allowed:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed))}")
    file_storage.stream.seek(0, os.SEEK_END)
    size = file_storage.stream.tell()
    file_storage.stream.seek(0)
    if size > max_bytes:
        raise ValueError(f"File exceeds {max_bytes // (1024 * 1024)} MB limit.")


def validate_kb_upload(file_storage) -> str:
    if not file_storage or not file_storage.filename:
        raise ValueError('Please select a document file to upload.')
    allowed = current_app.config.get('ALLOWED_KB_EXTENSIONS', {'.pdf', '.docx', '.txt', '.csv'})
    ext = os.path.splitext(file_storage.filename)[1].lower()
    if ext not in allowed:
        raise ValueError(f"Unsupported document format '{ext}'. Supported formats: PDF, DOCX, TXT, CSV.")
    file_storage.stream.seek(0, os.SEEK_END)
    size = file_storage.stream.tell()
    file_storage.stream.seek(0)
    if size == 0:
        raise ValueError('Uploaded document is empty.')
    if size > 12 * 1024 * 1024:
        raise ValueError('Knowledge document exceeds 12 MB size limit.')
    return ext.lstrip('.')


def extract_chat_attachment_preview(file_storage) -> str:
    if not file_storage or not file_storage.filename:
        return ''
    ext = os.path.splitext(file_storage.filename)[1].lower()
    if ext in {'.txt', '.csv', '.log', '.json'}:
        try:
            pos = file_storage.stream.tell()
            raw = file_storage.stream.read(4000)
            file_storage.stream.seek(pos)
            txt = raw.decode('utf-8', errors='replace')
            return sanitize_sensitive_data(sanitize_prompt_injection(txt))[:1500]
        except Exception:
            return ''
    return f"[Attached file: {file_storage.filename}]"


def check_rate_limit(user_id: int, limit_per_minute: int = 30) -> tuple[bool, int]:
    now = time.time()
    window_start = now - 60.0
    bucket = [t for t in _RATE_LIMIT_BUCKETS[user_id] if t >= window_start]
    _RATE_LIMIT_BUCKETS[user_id] = bucket
    if len(bucket) >= limit_per_minute:
        retry_after = max(1, int(60 - (now - bucket[0])))
        return False, retry_after
    bucket.append(now)
    return True, 0


def log_audit(actor, action: str, target_type: str = '', target_id: str = '', details: str = ''):
    ip = ''
    try:
        xff = request.headers.get('X-Forwarded-For', '')
        ip = xff.split(',')[0].strip() if xff else (request.remote_addr or '')
    except RuntimeError:
        ip = ''
    entry = AuditLog(
        actor_id=actor.id if (actor and getattr(actor, 'is_authenticated', False)) else None,
        action=action,
        target_type=target_type,
        target_id=str(target_id),
        details=details,
        ip_address=ip,
    )
    db.session.add(entry)
    db.session.commit()
