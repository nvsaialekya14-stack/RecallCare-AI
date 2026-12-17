import csv
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch
from docx import Document as DocxDocument
from PIL import Image
import pytest
from reportlab.pdfgen import canvas

from app import create_app
from config import Config
from extensions import db
from models import (
    Complaint,
    Conversation,
    DocumentChunk,
    EvaluationRun,
    KnowledgeDocument,
    MemoryReference,
    RAGRetrievalLog,
    SolutionAttempt,
    SupportTicket,
    ToolExecutionLog,
    User,
)
from services.agent_tools import AgentToolRegistry
from services.hindsight_service import HindsightMemoryService
from services.orchestrator import HybridRAGOrchestrator
from services.rag_service import HybridRAGService, get_chroma_collection
from services.security import sanitize_sensitive_data


@pytest.fixture()
def test_env(tmp_path):
    class TestConfig(Config):
        TESTING = True
        WTF_CSRF_ENABLED = False
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
        UPLOAD_FOLDER = str(tmp_path / 'media')
        KB_UPLOAD_FOLDER = str(tmp_path / 'media' / 'kb_documents')
        CHROMA_PERSIST_DIR = str(tmp_path / 'chroma_db')
        LLM_API_KEY = ''  # Test grounded Demo Mode deterministically
        GROQ_API_KEY = ''
        HINDSIGHT_BASE_URL = ''
        HINDSIGHT_API_KEY = ''

    app = create_app(TestConfig)
    with app.app_context():
        db.create_all()
        admin = User(username='admin', email='admin@recallcare.ai', full_name='Admin User', role=User.ROLE_ADMIN)
        admin.set_password('Admin@12345')
        cust1 = User(username='cust1', email='cust1@recallcare.ai', full_name='Aarav Sharma', role=User.ROLE_CUSTOMER)
        cust1.set_password('Cust@12345')
        cust2 = User(username='cust2', email='cust2@recallcare.ai', full_name='Priya Nair', role=User.ROLE_CUSTOMER)
        cust2.set_password('Cust@12345')
        db.session.add_all([admin, cust1, cust2])
        db.session.commit()
        HindsightMemoryService.ensure_profile(cust1)
        HindsightMemoryService.ensure_profile(cust2)
        yield app, admin, cust1, cust2
        db.session.remove()


def _make_pdf_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(72, 720, text)
    c.save()
    buf.seek(0)
    return buf.getvalue()


def _make_docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    d = DocxDocument()
    d.add_paragraph(text)
    d.save(buf)
    buf.seek(0)
    return buf.getvalue()


def test_local_images_intact():
    expected = [
        'hero_ai_support.png', 'support_team.png', 'chatbot_conversation.png',
        'ai_memory_brain.png', 'complaint_resolution.png', 'support_rep_headset.png',
        'help_centre.png', 'secure_auth.png', 'analytics_dashboard.png', 'human_ai_collab.png',
    ]
    img_dir = Path(Config.BASE_DIR) / 'static' / 'images'
    for name in expected:
        p = img_dir / name
        assert p.exists(), f"Missing {name}"
        with Image.open(p) as im:
            assert im.width > 100 and im.height > 100


def test_rag_document_ingestion_all_formats_search_update_delete_and_role_isolation(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    # Login as admin
    client.post('/auth/admin-login/', data={'identifier': 'admin', 'password': 'Admin@12345'})

    # 1. Upload TXT (public policy)
    txt_resp = client.post('/admin-portal/rag-knowledge-base/', data={
        'title': 'Warranty & Refund Policy',
        'category': 'Billing & Refunds',
        'access_level': 'public',
        'document': (io.BytesIO(b'Customers receive a 30-day warranty refund window for hardware defects. Duplicate charges are escalated.'), 'warranty.txt'),
    }, content_type='multipart/form-data')
    assert txt_resp.status_code == 302

    # 2. Upload PDF
    pdf_bytes = _make_pdf_bytes('Broadband fiber optical signal strength should exceed minus 25 dBm. Escalate if SNR is low.')
    pdf_resp = client.post('/admin-portal/rag-knowledge-base/', data={
        'title': 'Fiber Diagnostics PDF',
        'category': 'Technical Troubleshooting',
        'access_level': 'customer',
        'document': (io.BytesIO(pdf_bytes), 'fiber_guide.pdf'),
    }, content_type='multipart/form-data')
    assert pdf_resp.status_code == 302

    # 3. Upload DOCX
    docx_bytes = _make_docx_bytes('Account two-factor authentication recovery requires identity ticket review by support agents.')
    docx_resp = client.post('/admin-portal/rag-knowledge-base/', data={
        'title': 'Account Recovery DOCX',
        'category': 'Account & Security',
        'access_level': 'public',
        'document': (io.BytesIO(docx_bytes), 'account_2fa.docx'),
    }, content_type='multipart/form-data')
    assert docx_resp.status_code == 302

    # 4. Upload CSV (internal admin-only secret runbook)
    csv_bytes = b'code,rule\nRC-SECRET-99,Internal fraud escalation threshold is 5000 USD.\n'
    csv_resp = client.post('/admin-portal/rag-knowledge-base/', data={
        'title': 'Internal Fraud Runbook',
        'category': 'Account & Security',
        'access_level': 'internal',
        'document': (io.BytesIO(csv_bytes), 'fraud_internal.csv'),
    }, content_type='multipart/form-data')
    assert csv_resp.status_code == 302

    with app.app_context():
        assert KnowledgeDocument.query.filter_by(status='indexed').count() == 4
        assert DocumentChunk.query.count() >= 4
        rag = HybridRAGService()

        # Semantic search as customer: finds warranty policy
        cust_res = rag.retrieve('What is the hardware warranty refund window?', user_role='customer', top_k=4, min_similarity=0.15)
        assert len(cust_res['citations']) >= 1
        assert any('Warranty' in c['title'] for c in cust_res['citations'])

        # Role-based access check: customer MUST NOT retrieve internal fraud doc
        sec_res = rag.retrieve('What is RC-SECRET-99 internal fraud escalation threshold?', user_role='customer', top_k=5, min_similarity=0.10)
        assert not any('Internal Fraud Runbook' in c['title'] for c in sec_res['chunks'])

        # Admin scope CAN retrieve internal doc
        adm_res = rag.retrieve('RC-SECRET-99 internal fraud escalation threshold', user_role='admin', top_k=5, min_similarity=0.10)
        assert any('Internal Fraud Runbook' in c['title'] for c in adm_res['chunks'])

        # Test document update + re-index removes outdated vectors
        warranty_doc = KnowledgeDocument.query.filter_by(title='Warranty & Refund Policy').first()
        old_chroma_ids = {c.chroma_id for c in warranty_doc.chunks}
        assert len(old_chroma_ids) >= 1

        # Update via route with new TXT content
        client.post(f'/admin-portal/rag-knowledge-base/{warranty_doc.id}/update/', data={
            'title': 'Updated 45-Day Warranty Policy',
            'category': 'Billing & Refunds',
            'access_level': 'public',
            'document': (io.BytesIO(b'Updated policy: Customers receive a 45-day extended warranty refund window.'), 'warranty_v2.txt'),
        }, content_type='multipart/form-data')

        db.session.refresh(warranty_doc)
        assert warranty_doc.title == 'Updated 45-Day Warranty Policy'
        new_res = rag.retrieve('extended warranty refund window', user_role='customer', top_k=3, min_similarity=0.15)
        assert any('45-day' in c['content'].lower() for c in new_res['chunks'])

        # Delete document -> removes embeddings from ChromaDB
        doc_id_to_del = warranty_doc.id
        client.post(f'/admin-portal/rag-knowledge-base/{doc_id_to_del}/delete/')
        assert db.session.get(KnowledgeDocument, doc_id_to_del) is None
        col = get_chroma_collection(app.config['CHROMA_PERSIST_DIR'])
        remaining = col.get(where={'document_id': doc_id_to_del})
        assert len(remaining['ids']) == 0


def test_hybrid_rag_citations_insufficient_info_and_cross_session_hindsight(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    # Index a public policy document
    client.post('/auth/admin-login/', data={'identifier': 'admin', 'password': 'Admin@12345'})
    client.post('/admin-portal/rag-knowledge-base/', data={
        'title': 'RecallCare Refund Policy',
        'category': 'Billing & Refunds',
        'access_level': 'public',
        'document': (io.BytesIO(b'Approved refunds take 5 to 7 business days after Billing Specialist confirmation.'), 'refund_policy.txt'),
    }, content_type='multipart/form-data')
    client.get('/auth/logout/')

    # Customer 1 Session 1: Ask policy question + report router disconnection
    client.post('/auth/login/', data={'identifier': 'cust1', 'password': 'Cust@12345'})
    with app.app_context():
        conv1 = Conversation(customer_id=cust1.id, title='New Support Conversation')
        db.session.add(conv1)
        db.session.commit()
        conv1_id = conv1.id

    # Query 1: Policy citation test
    r_policy = client.post(
        f'/assistant/api/c/{conv1_id}/send/',
        data=json.dumps({'message': 'How many days do approved refunds take?', 'language': 'en'}),
        content_type='application/json',
    )
    assert r_policy.status_code == 200
    d_policy = r_policy.get_json()
    assert d_policy['ok']
    assert len(d_policy['assistant_message']['citations']) >= 1
    assert 'RecallCare Refund Policy' in [c['title'] for c in d_policy['assistant_message']['citations']]
    assert '5 to 7 business days' in d_policy['assistant_message']['content']

    # Query 2: Insufficient info test (unrelated unknown policy)
    r_unknown = client.post(
        f'/assistant/api/c/{conv1_id}/send/',
        data=json.dumps({'message': 'What is your Mars orbital shipping surcharge rate?', 'language': 'en'}),
        content_type='application/json',
    )
    d_unknown = r_unknown.get_json()
    assert 'insufficient' in d_unknown['assistant_message']['content'].lower() or not d_unknown['assistant_message']['sufficient_knowledge']

    # Query 3: Report internet disconnection
    r1 = client.post(
        f'/assistant/api/c/{conv1_id}/send/',
        data=json.dumps({'message': 'My internet connection keeps disconnecting.', 'language': 'en'}),
        content_type='application/json',
    )
    assert 'router' in r1.get_json()['assistant_message']['content'].lower()
    client.get('/auth/logout/')

    # Customer 1 Session 2 (new login, new conversation)
    client.post('/auth/login/', data={'identifier': 'cust1', 'password': 'Cust@12345'})
    with app.app_context():
        conv2 = Conversation(customer_id=cust1.id, title='New Support Conversation')
        db.session.add(conv2)
        db.session.commit()
        conv2_id = conv2.id

    r2 = client.post(
        f'/assistant/api/c/{conv2_id}/send/',
        data=json.dumps({'message': 'The same problem happened again.', 'language': 'en'}),
        content_type='application/json',
    )
    d2 = r2.get_json()
    reply2 = d2['assistant_message']['content'].lower()
    assert len(d2['assistant_message']['recalled_memories']) >= 1
    assert 'router' in reply2
    assert ('signal strength' in reply2 or 'escalate' in reply2)

    with app.app_context():
        assert SolutionAttempt.query.filter_by(customer_id=cust1.id, outcome='unsuccessful').count() >= 1
        assert RAGRetrievalLog.query.count() >= 4

    # Customer 2 Isolation Check
    client.get('/auth/logout/')
    client.post('/auth/login/', data={'identifier': 'cust2', 'password': 'Cust@12345'})
    with app.app_context():
        c2_recall = HindsightMemoryService().recall_memories(cust2, 'internet disconnecting router')
        assert c2_recall['memories'] == []


def test_sensitive_data_redaction_tickets_and_exports(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    cleaned = sanitize_sensitive_data('password=Secret99 card 4532-1111-2222-3333 OTP: 987654')
    assert 'Secret99' not in cleaned and '4532' not in cleaned and '987654' not in cleaned

    # Customer cannot access admin portal
    client.post('/auth/login/', data={'identifier': 'cust1', 'password': 'Cust@12345'})
    assert client.get('/admin-portal/').status_code == 403

    # Raise ticket & recurring detection
    client.post('/portal/tickets/new/', data={
        'title': 'Wi-Fi router keeps disconnecting',
        'category': 'AUTO',
        'priority': 'AUTO',
        'description': 'Internet disconnects every night.',
    })
    client.post('/portal/tickets/new/', data={
        'title': 'Same Wi-Fi router disconnecting again',
        'category': 'AUTO',
        'priority': 'AUTO',
        'description': 'The same Wi-Fi router keeps disconnecting again today.',
    })
    with app.app_context():
        assert Complaint.query.filter_by(customer_id=cust1.id, is_recurring=True).count() >= 1
        t = SupportTicket.query.filter_by(customer_id=cust1.id).first()
        tid = t.ticket_id

    client.get('/auth/logout/')
    client.post('/auth/admin-login/', data={'identifier': 'admin', 'password': 'Admin@12345'})
    assert client.get('/admin-portal/rag-knowledge-base/').status_code == 200
    assert client.get('/admin-portal/reports/export/csv/').status_code == 200
    assert client.get('/admin-portal/reports/export/excel/').status_code == 200
    pdf_r = client.get('/admin-portal/reports/export/pdf/')
    assert pdf_r.status_code == 200 and pdf_r.data.startswith(b'%PDF')
    assert tid.encode() in client.get('/admin-portal/reports/export/csv/').data


def test_agent_tools_registry_validation_authorization_and_logging(test_env):
    app, admin, cust1, cust2 = test_env
    with app.app_context():
        conv = Conversation(customer_id=cust1.id, title='Tool Validation Conv')
        db.session.add(conv)
        db.session.commit()

        reg1 = AgentToolRegistry(customer=cust1, conversation=conv, hindsight_enabled=True, rag_enabled=True)

        # 1. retain_customer_memory & recall_customer_memory
        r_ret = reg1.execute('retain_customer_memory', {
            'content': 'Customer uses FiberMax 300 Mbps gateway RG-8820AX.',
            'category': 'product_issue',
            'summary': 'FiberMax RG-8820AX gateway',
        })
        assert r_ret['ok'] is True

        r_rec = reg1.execute('recall_customer_memory', {'query': 'FiberMax gateway'})
        assert r_rec['ok'] is True and len(r_rec['memories']) >= 1

        # 2. reflect_on_customer_history
        r_ref = reg1.execute('reflect_on_customer_history', {'query': 'Summarize history'})
        assert r_ref['ok'] is True

        # 3. search_knowledge_base & detect_recurring_complaints & check_failed_solutions
        r_kb = reg1.execute('search_knowledge_base', {'query': 'router troubleshooting', 'top_k': 2})
        assert r_kb['ok'] is True
        r_rec_comp = reg1.execute('detect_recurring_complaints', {'description': 'Router disconnecting again'})
        assert r_rec_comp['ok'] is True
        r_fail = reg1.execute('check_failed_solutions', {})
        assert r_fail['ok'] is True

        # 4. create_support_ticket & get_ticket_status & escalate_to_human & record_solution_feedback
        r_tkt = reg1.execute('create_support_ticket', {
            'title': 'ONT blinking red LOS',
            'description': 'Optical signal dropped completely.',
            'category': 'Technical Issues',
            'priority': 'High',
        })
        assert r_tkt['ok'] is True
        tid = r_tkt['ticket_id']

        r_status = reg1.execute('get_ticket_status', {'ticket_id': tid})
        assert r_status['ok'] is True and r_status['tickets'][0]['ticket_id'] == tid

        r_fb = reg1.execute('record_solution_feedback', {
            'solution_title': 'Restart router RG-8820AX',
            'worked': False,
            'notes': 'Confirmed failed.',
        })
        assert r_fb['ok'] is True and r_fb['outcome'] == 'unsuccessful'

        r_esc = reg1.execute('escalate_to_human', {'reason': 'Persistent optical loss', 'priority': 'High'})
        assert r_esc['ok'] is True and r_esc['ticket_id']

        # Malformed argument handling
        r_bad = reg1.execute('create_support_ticket', {'title': 'hi'})  # description missing + too short
        assert r_bad['ok'] is False

        # Authorization check: cust2 cannot look up cust1's ticket
        reg2 = AgentToolRegistry(customer=cust2, conversation=None)
        r_unauth = reg2.execute('get_ticket_status', {'ticket_id': tid})
        assert r_unauth['ok'] is False

        assert ToolExecutionLog.query.filter_by(user_id=cust1.id, status='success').count() >= 10
        assert ToolExecutionLog.query.filter_by(status='malformed').count() >= 1
        assert ToolExecutionLog.query.filter_by(status='unauthorized').count() >= 1


def test_self_improving_solution_outcome_feedback_loop(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    client.post('/auth/login/', data={'identifier': 'cust1', 'password': 'Cust@12345'})
    with app.app_context():
        conv = Conversation(customer_id=cust1.id, title='Feedback Loop Test')
        db.session.add(conv)
        db.session.commit()
        conv_id = conv.id

    # Mark router restart as failed ("No, still facing issue")
    res_fail = client.post(
        '/assistant/api/solution-outcome/',
        data=json.dumps({
            'conversation_id': conv_id,
            'solution_title': 'Power cycle router for 30 seconds',
            'worked': False,
        }),
        content_type='application/json',
    )
    assert res_fail.status_code == 200
    d_fail = res_fail.get_json()
    assert d_fail['ok'] and d_fail['outcome'] == 'unsuccessful'

    # Mark Cat6 cable swap as worked ("Yes, it worked")
    res_ok = client.post(
        '/assistant/api/solution-outcome/',
        data=json.dumps({
            'conversation_id': conv_id,
            'solution_title': 'Replace damaged Cat6 patch cable',
            'worked': True,
        }),
        content_type='application/json',
    )
    assert res_ok.status_code == 200
    d_ok = res_ok.get_json()
    assert d_ok['ok'] and d_ok['outcome'] == 'successful'

    with app.app_context():
        failed = SolutionAttempt.query.filter_by(customer_id=cust1.id, outcome='unsuccessful', confirmed_by_customer=True).all()
        succeeded = SolutionAttempt.query.filter_by(customer_id=cust1.id, outcome='successful', confirmed_by_customer=True).all()
        assert len(failed) >= 1 and len(succeeded) >= 1
        assert MemoryReference.query.filter_by(customer_id=cust1.id, category='unsuccessful_solution').count() >= 1
        assert MemoryReference.query.filter_by(customer_id=cust1.id, category='successful_solution').count() >= 1


def test_memory_comparison_dashboard_and_isolation(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    with app.app_context():
        HindsightMemoryService().retain_memory(
            cust1,
            content='Customer reported RG-8820AX router disconnections and confirmed restart failed.',
            category='unsuccessful_solution',
            summary='Router restart failed for Aarav',
        )
        HindsightMemoryService().retain_memory(
            cust2,
            content='Priya billing invoice secret code PRIYA-99.',
            category='complaint',
            summary='Priya private billing note',
        )

    client.post('/auth/login/', data={'identifier': 'cust1', 'password': 'Cust@12345'})
    assert client.get('/assistant/memory-comparison/').status_code == 200
    assert client.get('/assistant/memory-centre/').status_code == 200

    # Compare all 3 modes with memory ON, attempting cross-customer ID override
    resp = client.post(
        '/assistant/api/memory-comparison/run/',
        data=json.dumps({
            'query': 'My router keeps disconnecting again.',
            'mode': 'all',
            'memory_enabled': True,
            'customer_id': cust2.id,  # Non-staff customer MUST NOT read cust2 memories
        }),
        content_type='application/json',
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload['ok'] and len(payload['results']) == 3

    by_mode = {r['mode_key']: r for r in payload['results']}
    assert by_mode['rag_only']['recalled_memories'] == []
    assert by_mode['rag_only']['hindsight_contributed'] is False
    assert len(by_mode['hybrid']['recalled_memories']) >= 1
    assert 'PRIYA-99' not in by_mode['hybrid']['reply']

    # Memory OFF toggle disables Hindsight even in hybrid mode
    resp_off = client.post(
        '/assistant/api/memory-comparison/run/',
        data=json.dumps({
            'query': 'My router keeps disconnecting again.',
            'mode': 'hybrid',
            'memory_enabled': False,
        }),
        content_type='application/json',
    )
    off_res = resp_off.get_json()['results'][0]
    assert off_res['recalled_memories'] == [] and off_res['hindsight_contributed'] is False


def test_admin_tool_logs_evaluation_and_api_health(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    # Ensure customer cannot view admin tool logs or evaluation
    client.post('/auth/login/', data={'identifier': 'cust1', 'password': 'Cust@12345'})
    assert client.get('/admin-portal/tool-logs/').status_code == 403
    assert client.get('/admin-portal/evaluation/').status_code == 403
    client.get('/auth/logout/')

    # Login as admin and verify tool logs, API health, and live evaluation run
    client.post('/auth/admin-login/', data={'identifier': 'admin', 'password': 'Admin@12345'})
    assert client.get('/admin-portal/tool-logs/').status_code == 200
    assert client.get('/admin-portal/ai-performance/').status_code == 200
    eval_post = client.post('/admin-portal/evaluation/', follow_redirects=True)
    assert eval_post.status_code == 200

    with app.app_context():
        latest = EvaluationRun.query.order_by(EvaluationRun.created_at.desc()).first()
        assert latest is not None
        assert 'cross_customer_isolation_rate' in latest.metrics_json
        assert len(latest.test_cases_json) >= 4


def test_optional_groq_fallback_orchestration(test_env):
    app, admin, cust1, cust2 = test_env
    app.config['LLM_API_KEY'] = ''
    app.config['GROQ_API_KEY'] = 'mock-groq-key'

    class FakeGroqResponse:
        status_code = 200

        def json(self):
            return {
                'choices': [{
                    'message': {
                        'content': 'Based on your FiberMax history, please inspect your upstream SNR levels and run a wired Ethernet test.'
                    }
                }]
            }

    with app.app_context():
        conv = Conversation(customer_id=cust1.id, title='Groq Fallback Test')
        db.session.add(conv)
        db.session.commit()

        with patch('requests.post', return_value=FakeGroqResponse()):
            res = HybridRAGOrchestrator().process_customer_message(
                customer=cust1,
                conversation=conv,
                user_message='My internet keeps disconnecting.',
                persist_chat=False,
            )
            assert res['provider_used'].startswith('groq')
            assert not res['is_demo_mode']
            assert 'snr' in res['reply_text'].lower()


def test_hindsight_inference_rerank_integration(test_env):
    app, admin, cust1, cust2 = test_env
    app.config['HINDSIGHT_API_KEY'] = 'hsk_mock_inference_key'
    app.config['HINDSIGHT_INFERENCE_URL'] = 'https://inference.hindsight.ai'

    class FakeRerankResponse:
        status_code = 200

        def json(self):
            return {
                'results': [
                    {'index': 1, 'relevance_score': 0.91},
                    {'index': 0, 'relevance_score': 0.14},
                ]
            }

    with app.app_context():
        svc = HindsightMemoryService()
        svc.retain_memory(cust1, content='Prefers email notifications', category='preference', summary='Email alerts')
        svc.retain_memory(cust1, content='Router RG-8820AX restart failed twice', category='unsuccessful_solution', summary='Router restart failed')
        with patch('requests.post', return_value=FakeRerankResponse()):
            res = svc.recall_memories(cust1, 'router restart failed')
            assert res['source'] == 'hindsight_inference_rerank'
            assert any(m.get('inference_reranked') for m in res['memories'])


def test_ui_upgrade_routes_demo_mode_and_activity_centre(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    # Public routes render cleanly
    assert client.get('/').status_code == 200
    assert client.get('/how-it-works/').status_code == 200
    assert client.get('/help-centre/').status_code == 200

    # Create synthetic demo_customer in isolated test DB & verify 10-step live Demo Mode + Reset
    with app.app_context():
        demo_u = User(username='demo_customer', email='demo@recallcare.ai', full_name='Aarav Sharma', role=User.ROLE_CUSTOMER)
        demo_u.set_password('Customer@12345')
        db.session.add(demo_u)
        db.session.commit()
        HindsightMemoryService.ensure_profile(demo_u)

    assert client.get('/demo/').status_code == 200
    assert client.post('/demo/reset/', data=json.dumps({'mode': 'blank'}), content_type='application/json').get_json()['ok']

    s1 = client.post('/demo/step/', data=json.dumps({'step': 1}), content_type='application/json').get_json()
    assert s1['ok'] and s1['conversation_id']
    cid = s1['conversation_id']

    s3 = client.post('/demo/step/', data=json.dumps({'step': 3, 'conversation_id': cid}), content_type='application/json').get_json()
    assert s3['ok']

    s5 = client.post('/demo/step/', data=json.dumps({'step': 5}), content_type='application/json').get_json()
    assert s5['ok'] and s5['conversation_id'] != cid

    s6 = client.post('/demo/step/', data=json.dumps({'step': 6, 'conversation_id': s5['conversation_id']}), content_type='application/json').get_json()
    assert s6['ok'] and len(s6['recalled_memories']) >= 1

    s9 = client.post('/demo/step/', data=json.dumps({'step': 9, 'conversation_id': s5['conversation_id']}), content_type='application/json').get_json()
    assert s9['ok'] and s9.get('ticket_id')

    s10 = client.post('/demo/step/', data=json.dumps({'step': 10, 'conversation_id': s5['conversation_id']}), content_type='application/json').get_json()
    assert s10['ok']

    # Customer chat memory toggle + stale conversation recovery + User Portal cleanup
    client.post('/auth/login/', data={'identifier': 'cust1', 'password': 'Cust@12345'})
    dash_html = client.get('/portal/dashboard/').data
    assert b'Hackathon Live Demo' not in dash_html
    assert client.get('/assistant/').status_code == 200
    stale_send = client.post(
        '/assistant/api/c/00000000-0000-0000-0000-000000000000/send/',
        data=json.dumps({'message': 'My internet keeps disconnecting.', 'language': 'en'}),
        content_type='application/json',
    )
    assert stale_send.status_code == 200 and stale_send.get_json()['ok'] is True
    tog_off = client.post('/assistant/api/toggle-memory/', data=json.dumps({'enabled': False}), content_type='application/json').get_json()
    assert tog_off['ok'] and tog_off['enabled'] is False
    tog_on = client.post('/assistant/api/toggle-memory/', data=json.dumps({'enabled': True}), content_type='application/json').get_json()
    assert tog_on['ok'] and tog_on['enabled'] is True
    client.get('/auth/logout/')

    # Admin AI Agent Activity Centre & JSON feed
    client.post('/auth/admin-login/', data={'identifier': 'admin', 'password': 'Admin@12345'})
    assert client.get('/admin-portal/activity-centre/').status_code == 200
    act_json = client.get('/admin-portal/api/activity-centre/').get_json()
    assert act_json['ok'] and isinstance(act_json['events'], list)


def test_provider_switching_and_api_health_dashboard(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    # Verify functional switching between Gemini and Groq when both keys exist
    app.config['LLM_API_KEY'] = 'mock-gemini-key'
    app.config['GROQ_API_KEY'] = 'mock-groq-key'

    class FakeResp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    def fake_post(url, **kwargs):
        if 'api.groq.com' in url:
            return FakeResp({'choices': [{'message': {'content': 'Groq switched reply OK.'}}]})
        return FakeResp({'candidates': [{'content': {'parts': [{'text': 'Gemini primary reply OK.'}]}}]})

    with app.app_context():
        conv = Conversation(customer_id=cust1.id, title='Provider Switch Conv')
        db.session.add(conv)
        db.session.commit()

        with patch('requests.post', side_effect=fake_post):
            res_gem = HybridRAGOrchestrator().process_customer_message(
                customer=cust1, conversation=conv, user_message='Check refund SLA', persist_chat=False, llm_provider_override='gemini'
            )
            assert res_gem['provider_used'].startswith('gemini')

            res_groq = HybridRAGOrchestrator().process_customer_message(
                customer=cust1, conversation=conv, user_message='Check refund SLA', persist_chat=False, llm_provider_override='groq'
            )
            assert res_groq['provider_used'].startswith('groq')

    # Verify Admin API Health Dashboard & provider switch POST
    app.config['LLM_API_KEY'] = ''
    app.config['GROQ_API_KEY'] = ''
    client.post('/auth/admin-login/', data={'identifier': 'admin', 'password': 'Admin@12345'})
    assert client.get('/admin-portal/api-health/').status_code == 200
    sw = client.post('/admin-portal/api-health/', data={'llm_provider': 'groq'}, follow_redirects=True)
    assert sw.status_code == 200
    h_json = client.get('/admin-portal/api/health/').get_json()
    assert h_json['ok'] and h_json['active_provider'] == 'groq'
    assert 'hindsight_cloud_bank' in h_json['health'] and 'gemini' in h_json['health'] and 'groq' in h_json['health']


def test_landing_comparison_pipeline_and_feedback_endpoints(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    with app.app_context():
        demo_u = User(username='demo_customer', email='demo_l@recallcare.ai', full_name='Aarav Sharma', role=User.ROLE_CUSTOMER)
        demo_u.set_password('Customer@12345')
        db.session.add(demo_u)
        db.session.commit()
        HindsightMemoryService.ensure_profile(demo_u)
        HindsightMemoryService().retain_memory(
            demo_u, content='Router restart failed earlier on RG-8820AX', category='unsuccessful_solution', summary='Router restart failed'
        )
        db.session.add(SolutionAttempt(
            customer_id=demo_u.id, solution_title='Restart router', outcome='unsuccessful', confirmed_by_customer=True
        ))
        db.session.commit()

    landing_res = client.get('/')
    assert landing_res.status_code == 200
    assert b'Great Support Starts With' in landing_res.data
    assert b'Experience the Power of Memory' in landing_res.data
    assert b'How RecallCare AI Processes' in landing_res.data

    cmp_off = client.post('/demo/compare-memory/', data=json.dumps({'memory_enabled': False}), content_type='application/json').get_json()
    cmp_on = client.post('/demo/compare-memory/', data=json.dumps({'memory_enabled': True}), content_type='application/json').get_json()
    assert cmp_off['ok'] and cmp_off['recalled_memories'] == []
    assert cmp_on['ok'] and len(cmp_on['recalled_memories']) >= 1 and len(cmp_on['failed_solutions']) >= 1

    pipe = client.post('/demo/live-pipeline/', data=json.dumps({'query': 'My internet is disconnecting again.'}), content_type='application/json').get_json()
    assert pipe['ok'] and len(pipe['events']) == 10

    fb = client.post('/demo/feedback/', data=json.dumps({'worked': True, 'solution_title': 'Check optical SNR'}), content_type='application/json').get_json()
    assert fb['ok'] and fb['outcome'] == 'successful'


def test_dual_mode_assistant_isolation_and_intent_recommendation(test_env):
    app, admin, cust1, cust2 = test_env
    client = app.test_client()

    from services.intelligence import detect_recommended_mode
    assert detect_recommended_mode('Write a Python binary search function')[0] == 'general'
    assert detect_recommended_mode('Solve 2x^2 + 5x - 3 = 0')[0] == 'general'
    assert detect_recommended_mode('My FiberMax router keeps disconnecting and refund ticket')[0] == 'support'

    # Retain a support memory for cust1 to verify General AI Mode never pulls or pollutes it
    with app.app_context():
        HindsightMemoryService().retain_memory(
            cust1, content='Private support complaint: RG-8820AX outage.', category='complaint', summary='RG-8820AX outage'
        )
        initial_mem_count = MemoryReference.query.filter_by(customer_id=cust1.id).count()

    client.post('/auth/login/', data={'identifier': 'cust1', 'password': 'Cust@12345'})

    # Open new General AI conversation & verify default mode separation
    client.get('/assistant/new/?mode=general', follow_redirects=True)
    with app.app_context():
        gen_conv = Conversation.query.filter_by(customer_id=cust1.id, assistant_mode='general').first()
        assert gen_conv is not None
        gen_id = gen_conv.id

    # Verify offline/missing API key handling in General AI Mode does NOT fabricate answers
    offline_gen = client.post(
        f'/assistant/api/c/{gen_id}/send/',
        data=json.dumps({'message': 'Write a Python binary search function', 'assistant_mode': 'general', 'language': 'en'}),
        content_type='application/json',
    ).get_json()
    assert offline_gen['ok'] and offline_gen['assistant_mode'] == 'general'
    assert offline_gen['assistant_message']['recalled_memories'] == []
    assert offline_gen['assistant_message']['citations'] == []
    assert 'does not fabricate' in offline_gen['assistant_message']['content'].lower()

    # Mock live LLM call in General AI Mode & confirm zero support memories leaked or retained
    app.config['LLM_API_KEY'] = 'mock-gemini-key'

    class FakeGenResp:
        status_code = 200

        def json(self):
            return {
                'candidates': [{
                    'content': {
                        'parts': [{'text': '```python\ndef binary_search(arr, target):\n    return 0\n```'}]
                    }
                }]
            }

    with patch('requests.post', return_value=FakeGenResp()):
        live_gen = client.post(
            f'/assistant/api/c/{gen_id}/send/',
            data=json.dumps({'message': 'My internet keeps disconnecting.', 'assistant_mode': 'general', 'language': 'en'}),
            content_type='application/json',
        ).get_json()
        assert live_gen['ok'] and live_gen['recommended_mode'] == 'support'
        assert live_gen['assistant_message']['recalled_memories'] == []
        assert live_gen['assistant_message']['hindsight_contributed'] is False

    # Confirm customer support memories count remained completely untouched
    with app.app_context():
        assert MemoryReference.query.filter_by(customer_id=cust1.id).count() == initial_mem_count

    # Switch conversation mode back to 'support' via API
    sw = client.post(f'/assistant/api/c/{gen_id}/mode/', data=json.dumps({'assistant_mode': 'support'}), content_type='application/json').get_json()
    assert sw['ok'] and sw['assistant_mode'] == 'support'
