import re
from difflib import SequenceMatcher
from models import Complaint, KnowledgeBaseArticle, MemoryReference, SolutionAttempt

CATEGORY_KEYWORDS = {
    'Technical Issues': [
        'internet', 'router', 'wifi', 'wi-fi', 'disconnect', 'disconnecting', 'network', 'signal',
        'cable', 'crash', 'bug', 'error', 'slow', 'latency', 'server', 'app', 'sync', 'connect',
    ],
    'Product Issues': [
        'broken', 'defect', 'defective', 'damaged', 'hardware', 'battery', 'screen', 'device', 'quality',
        'malfunction', 'warranty', 'missing part',
    ],
    'Billing Issues': [
        'invoice', 'charge', 'charged', 'billing', 'payment', 'card', 'subscription', 'renewal',
        'double charge', 'overcharged', 'receipt', 'tax',
    ],
    'Account Issues': [
        'login', 'password', 'account', 'locked', '2fa', 'verification', 'profile', 'email change',
        'access', 'unauthorized', 'suspended',
    ],
    'Delivery Issues': [
        'delivery', 'shipping', 'courier', 'package', 'delayed', 'tracking', 'shipment', 'lost parcel',
        'arrived', 'dispatch',
    ],
    'Refund Requests': [
        'refund', 'money back', 'reimburse', 'reimbursement', 'cancel order', 'return', 'credit back',
    ],
}

URGENT_KEYWORDS = {'urgent', 'immediately', 'emergency', 'outage', 'down', 'cannot work', 'fraud', 'unauthorized', 'stolen'}
HIGH_KEYWORDS = {'again', 'repeatedly', 'keeps', 'still broken', 'failed', 'third time', 'second time', 'escalate', 'angry'}


def detect_intent(text: str) -> str:
    lowered = (text or '').lower()
    if any(w in lowered for w in ['human', 'agent', 'representative', 'escalate', 'talk to someone']):
        return 'Escalation Request'
    if any(w in lowered for w in ['refund', 'invoice', 'charge', 'billing', 'payment', 'cancel']):
        return 'Billing & Refund Enquiry'
    if any(w in lowered for w in ['policy', 'sla', 'warranty', 'coverage', 'hours', 'terms', 'plan', 'eligibility', 'guide', 'how does']):
        return 'Policy & Knowledge Enquiry'
    if any(w in lowered for w in ['login', 'password', 'account', '2fa', 'reset']):
        return 'Account & Security'
    if any(w in lowered for w in ['internet', 'router', 'disconnect', 'error', 'issue', 'broken', 'not working', 'problem', 'same problem']):
        return 'Technical Troubleshooting'
    return 'General Support'


def detect_recommended_mode(text: str) -> tuple[str, str]:
    """
    Recommend 'general' or 'support' based on message intent cues without forcing a switch.
    """
    lowered = (text or '').lower()
    support_cues = [
        'internet', 'router', 'wifi', 'wi-fi', 'disconnect', 'disconnecting', 'fibermax', 'ont',
        'billing', 'invoice', 'charge', 'refund', 'ticket', 'complaint', 'warranty', 'sla',
        'password', 'login', 'account', 'escalate', 'human agent', 'human support', 'same problem',
        'delivery', 'shipment', 'order', 'my connection', 'my plan', 'check my ticket',
    ]
    general_cues = [
        'python', 'javascript', 'typescript', 'java ', 'c++', 'sql query', 'algorithm', 'leetcode',
        'write a function', 'write code', 'binary search', 'fibonacci', 'calculus', 'derivative',
        'integral', 'quadratic', 'equation', 'solve for x', 'matrix', 'probability', 'physics',
        'chemistry', 'biology', 'photosynthesis', 'history of', 'who invented', 'explain ',
        'what is a ', 'difference between ', 'translate ', 'essay', 'poem', 'sort array',
        'transformer architecture', 'big o', 'time complexity', 'recursion',
    ]
    support_hits = sum(1 for c in support_cues if c in lowered)
    general_hits = sum(1 for c in general_cues if c in lowered)

    # Pure arithmetic expression heuristic (e.g., "2x^2 + 5x - 3 = 0" or "calculate 15 * 24")
    if re.search(r'\b(solve|calculate|compute|derivative|integral)\b', lowered) or re.search(r'\d+\s*[\+\-\*\/\^]\s*\d+', lowered):
        general_hits += 2

    if general_hits > 0 and support_hits == 0:
        return 'general', 'Detected a general knowledge, programming, or math query — General AI Mode avoids loading support memories or company docs.'
    if support_hits > 0 and support_hits >= general_hits:
        return 'support', 'Detected a customer support, troubleshooting, billing, or ticket request — Customer Support Mode uses Hindsight memory and RAG.'
    return 'support', ''


def analyze_sentiment(text: str) -> tuple[str, float]:
    """Estimate message sentiment across positive, neutral, negative, frustrated (estimate only)."""
    lowered = (text or '').lower()
    frustrated_cues = [
        'frustrated', 'unacceptable', 'useless', 'terrible', 'horrible', 'waste of time',
        'still not working', 'same problem', 'again!', 'fed up', 'ridiculous', 'awful', 'worst',
    ]
    negative_cues = [
        'not working', 'broken', 'failed', 'issue', 'problem', 'error', 'disconnect', 'disconnecting',
        'slow', 'delayed', 'charged twice', 'bad', 'disappointed', 'unable', "can't", 'cannot',
    ]
    positive_cues = [
        'thank', 'thanks', 'worked', 'fixed', 'resolved', 'great', 'awesome', 'helpful', 'appreciate',
        'perfect', 'good job', 'happy',
    ]
    frust_hits = sum(1 for c in frustrated_cues if c in lowered)
    neg_hits = sum(1 for c in negative_cues if c in lowered)
    pos_hits = sum(1 for c in positive_cues if c in lowered)

    if frust_hits >= 1 or (neg_hits >= 2 and ('!' in text or 'again' in lowered)):
        return 'frustrated', -0.8
    if neg_hits > pos_hits:
        return 'negative', -0.4
    if pos_hits > neg_hits:
        return 'positive', 0.75
    return 'neutral', 0.0


def classify_complaint(title: str, description: str) -> tuple[str, str]:
    combined = f"{title} {description}".lower()
    best_cat = 'General Enquiries'
    best_score = 0
    for category, keywords in CATEGORY_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in combined)
        if score > best_score:
            best_score = score
            best_cat = category

    priority = 'Medium'
    if any(kw in combined for kw in URGENT_KEYWORDS):
        priority = 'Urgent'
    elif any(kw in combined for kw in HIGH_KEYWORDS) or best_cat in ('Billing Issues', 'Account Issues'):
        priority = 'High'
    elif best_cat == 'General Enquiries':
        priority = 'Low'

    return best_cat, priority


def _token_similarity(text_a: str, text_b: str) -> float:
    tokens_a = set(re.findall(r'[a-z0-9]{3,}', (text_a or '').lower()))
    tokens_b = set(re.findall(r'[a-z0-9]{3,}', (text_b or '').lower()))
    if not tokens_a or not tokens_b:
        return 0.0
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    seq = SequenceMatcher(None, (text_a or '').lower()[:300], (text_b or '').lower()[:300]).ratio()
    return round(max(jaccard, seq * 0.85), 3)


def detect_recurring_complaint(customer, title: str, description: str, threshold: float = 0.28):
    new_text = f"{title} {description}".strip()
    lowered = new_text.lower()
    explicit_repeat = any(
        p in lowered for p in ['same problem', 'same issue', 'happened again', 'keeps happening', 'came back', 'returned', 'again']
    )

    past = Complaint.query.filter_by(customer_id=customer.id).order_by(Complaint.created_at.desc()).limit(25).all()
    best_match = None
    best_score = 0.0
    for comp in past:
        score = _token_similarity(new_text, f"{comp.title} {comp.description}")
        if explicit_repeat and comp.status != 'Closed':
            score = max(score, 0.55)
        if score > best_score:
            best_score = score
            best_match = comp

    if best_match and best_score >= threshold:
        return True, best_match, best_score

    past_mems = MemoryReference.query.filter(
        MemoryReference.customer_id == customer.id,
        MemoryReference.category.in_(['complaint', 'product_issue']),
        MemoryReference.is_active.is_(True),
    ).limit(20).all()
    for mem in past_mems:
        score = _token_similarity(new_text, f"{mem.summary} {mem.content}")
        if explicit_repeat:
            score = max(score, 0.55)
        if score >= threshold:
            return True, best_match, max(best_score, score)

    return False, None, best_score


def get_failed_solutions(customer) -> list[dict]:
    attempts = SolutionAttempt.query.filter_by(
        customer_id=customer.id, outcome='unsuccessful'
    ).order_by(SolutionAttempt.created_at.desc()).limit(8).all()
    failed = [{'title': a.solution_title, 'notes': a.notes} for a in attempts]
    failed_mems = MemoryReference.query.filter_by(
        customer_id=customer.id, category='unsuccessful_solution', is_active=True
    ).limit(5).all()
    seen = {f['title'].lower() for f in failed}
    for m in failed_mems:
        if m.summary.lower() not in seen:
            failed.append({'title': m.summary, 'notes': m.content})
    return failed


def recommend_solutions(customer, query_text: str, category: str | None = None) -> list[dict]:
    failed_titles = {f['title'].lower() for f in get_failed_solutions(customer)}
    recommendations = []

    successes = SolutionAttempt.query.filter_by(
        customer_id=customer.id, outcome='successful'
    ).order_by(SolutionAttempt.updated_at.desc()).limit(5).all()
    for s in successes:
        if s.solution_title.lower() not in failed_titles:
            recommendations.append({
                'title': s.solution_title,
                'source': 'Previously Successful Fix',
                'steps': s.solution_steps or s.notes,
            })

    articles = KnowledgeBaseArticle.query.filter_by(is_published=True).all()
    query_tokens = set(re.findall(r'[a-z0-9]{3,}', (query_text or '').lower()))
    scored = []
    for art in articles:
        art_tokens = set(re.findall(r'[a-z0-9]{3,}', f"{art.title} {art.summary} {art.content} {art.category}".lower()))
        score = len(query_tokens & art_tokens) * 2
        if category and category.lower() in art.category.lower():
            score += 2
        if score > 0:
            scored.append((score, art))
    scored.sort(key=lambda x: x[0], reverse=True)

    for _, art in scored[:3]:
        if art.title.lower() not in failed_titles:
            recommendations.append({
                'title': art.title,
                'source': f'Help Centre ({art.category})',
                'steps': art.summary,
                'slug': art.slug,
            })
    return recommendations[:4]


def evaluate_escalation(customer, message_text: str, sentiment_label: str, recalled_memories: list[dict]) -> tuple[bool, str]:
    lowered = (message_text or '').lower()
    if any(p in lowered for p in ['human', 'agent', 'representative', 'talk to someone', 'escalate', 'manager', 'person']):
        return True, 'Customer explicitly requested human assistance.'
    if any(p in lowered for p in ['refund', 'chargeback', 'credit card', 'delete account', 'waive fee', 'manual adjustment']):
        return True, 'Issue may require authorized billing or account action by a human specialist.'
    failed = get_failed_solutions(customer)
    if len(failed) >= 2:
        return True, f'Multiple prior troubleshooting attempts failed ({len(failed)} recorded).'
    if any(p in lowered for p in ['same problem', 'happened again', 'returned', 'still not working']) and recalled_memories:
        return True, 'Recurring issue after previously attempted troubleshooting.'
    if sentiment_label == 'frustrated' and len(recalled_memories) >= 2:
        return True, 'High customer frustration detected alongside prior unresolved history.'
    return False, ''
