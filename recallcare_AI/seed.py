import os
from datetime import timedelta
from app import app
from extensions import db
from models import (
    Complaint,
    Conversation,
    CustomerFeedback,
    CustomerProfile,
    FAQ,
    KnowledgeBaseArticle,
    KnowledgeDocument,
    MemoryReference,
    Message,
    Notification,
    SolutionAttempt,
    SupportTicket,
    SystemSettings,
    TicketStatusHistory,
    ToolExecutionLog,
    User,
    utcnow,
)
from services.evaluation_service import run_repeatable_evaluation
from services.hindsight_service import HindsightMemoryService
from services.rag_service import HybridRAGService


def _ensure_customer(username, email, full_name, phone_number, company_name='', bio=''):
    user = User.query.filter_by(username=username).first()
    created = False
    if not user:
        user = User(
            username=username,
            email=email,
            full_name=full_name,
            phone_number=phone_number,
            role=User.ROLE_CUSTOMER,
        )
        user.set_password('Customer@12345')
        db.session.add(user)
        db.session.flush()
        db.session.add(CustomerProfile(
            user_id=user.id,
            hindsight_bank_id=CustomerProfile.generate_bank_id(user.id),
            company_name=company_name,
            bio=bio,
        ))
        db.session.add(Notification(
            recipient_id=user.id,
            title='Welcome to RecallCare AI',
            message='Your personal Hindsight memory bank and Hybrid RAG assistant are ready.',
            notification_type='security',
            link='/assistant/',
        ))
        created = True
    return user, created


def seed_database():
    with app.app_context():
        db.create_all()
        SystemSettings.get_solo()

        admin_user = User.query.filter_by(username='admin').first()
        if not admin_user:
            admin_user = User(
                username='admin',
                email='admin@recallcare.ai',
                full_name='RecallCare Administrator',
                role=User.ROLE_ADMIN,
            )
            admin_user.set_password('Admin@12345')
            db.session.add(admin_user)
            db.session.flush()

        cust, cust_created = _ensure_customer(
            username='demo_customer',
            email='customer@recallcare.ai',
            full_name='Aarav Sharma',
            phone_number='+91 98765 43210',
            company_name='FiberMax Residential (Synthetic Demo)',
            bio='Synthetic ISP Demo Customer — FiberMax 300 Mbps Plan, Gateway RG-8820AX, Hyderabad.',
        )
        priya, priya_created = _ensure_customer(
            username='priya_nair',
            email='priya.nair@recallcare.ai',
            full_name='Priya Nair',
            phone_number='+91 98450 22110',
            company_name='FiberMax Home Office (Synthetic Demo)',
            bio='Synthetic ISP Demo Customer — FiberMax 500 Mbps Plan, Prefers evening callbacks.',
        )
        rohan, rohan_created = _ensure_customer(
            username='rohan_verma',
            email='rohan.verma@recallcare.ai',
            full_name='Rohan Verma',
            phone_number='+91 98201 77889',
            company_name='FiberMax Pro (Synthetic Demo)',
            bio='Synthetic ISP Demo Customer — Billing & SLA escalation scenario.',
        )
        db.session.commit()

        # Help Centre Articles
        articles = [
            (
                'Getting Started with RecallCare AI Hybrid RAG Support',
                'getting-started-recallcare-ai',
                'Getting Started',
                'Learn how RecallCare AI combines ChromaDB RAG knowledge search with Hindsight persistent customer memory.',
                'RecallCare AI retrieves verified business policies via LangChain and ChromaDB while remembering your personal support context across sessions.',
                [
                    'Sign in to the Customer Portal.',
                    'Open AI Assistant and ask any product, policy, or troubleshooting question.',
                    'Inspect Source Citations and Memory Used in This Response beneath replies.',
                    'Visit Memory Centre anytime to review, edit, or clear stored memories.',
                ],
                'hero_ai_support.png',
            ),
            (
                'Managing Your Password and Account Security',
                'managing-password-account-security',
                'Account and Login',
                'Update your password, use Remember Me, or recover access via password reset.',
                'Your RecallCare AI account uses Werkzeug salted password hashing and role-based access control.',
                ['Open My Profile or Settings.', 'Click Change Password to update credentials.', 'Use Forgot Password on the login screen if locked out.'],
                'secure_auth.png',
            ),
            (
                'Using Voice Input, Attachments, and Telugu Mode',
                'voice-attachments-telugu-mode',
                'AI Assistant',
                'Interact with RecallCare AI using English or Telugu, microphone input, and file uploads.',
                'The AI Assistant supports browser Speech Recognition, Text-to-Speech, and validated diagnostic attachments.',
                ['Select English or Telugu in the chat header.', 'Click the microphone icon to dictate.', 'Attach logs or PDFs up to 5 MB.'],
                'chatbot_conversation.png',
            ),
            (
                'How Hindsight Memory & Privacy Controls Work',
                'hindsight-memory-privacy-controls',
                'Memory and Privacy',
                'Understand what RecallCare AI remembers, how banks are isolated, and how to delete memories.',
                'Each customer has an isolated Hindsight memory bank. Passwords, payment cards, OTPs, and API keys are automatically redacted.',
                ['Open Memory Centre from the sidebar.', 'Edit or delete individual memories.', 'Toggle Persistent Memory ON/OFF anytime.'],
                'ai_memory_brain.png',
            ),
            (
                'Troubleshooting Recurring Internet Disconnections',
                'troubleshooting-recurring-internet-disconnections',
                'Technical Support',
                'Step-by-step diagnostics when router restarts do not resolve frequent Wi-Fi or fiber drops.',
                'When a basic router restart fails, deeper line signal strength (SNR), cable integrity, and firmware checks are required.',
                ['Check fiber/coaxial wall jack cables.', 'Inspect upstream SNR and signal attenuation levels.', 'Test with a wired Ethernet cable.', 'Escalate to technical support if drops persist.'],
                'complaint_resolution.png',
            ),
            (
                'How Complaint Categorization & Recurring Alerts Work',
                'complaint-categorization-recurring-alerts',
                'Complaint Management',
                'Learn how RecallCare AI classifies tickets and flags repeat issues.',
                'New complaints are analyzed for category, priority, estimated sentiment, and similarity to historical complaints.',
                ['Raise a Support Ticket or chat with AI.', 'AI suggests category and priority automatically.', 'Repeat issues trigger Recurring Alerts.'],
                'complaint_resolution.png',
            ),
            (
                'Tracking Support Tickets and Escalations',
                'tracking-support-tickets-escalations',
                'Support Tickets',
                'Monitor live status timelines from Open to In Progress, Escalated, and Resolved.',
                'Every ticket carries a complete audit timeline showing agent assignment and resolution notes.',
                ['Open My Complaints.', 'Click Details next to any Ticket ID.', 'Click Escalate to Human inside AI Chat when specialist action is needed.'],
                'support_rep_headset.png',
            ),
            (
                'Billing Enquiries and Refund Escalation Policy',
                'billing-enquiries-refund-escalation',
                'Billing and Payments',
                'Understand how billing discrepancies and refund requests are safely escalated.',
                'For security, the AI Assistant never processes refunds directly; it cites refund policy rules and escalates to an authorized billing specialist.',
                ['Provide your invoice reference without sharing full card numbers.', 'Confirm escalation to create a Billing/Refund ticket.'],
                'human_ai_collab.png',
            ),
            (
                'RecallCare AI Quick Reference Guide',
                'recallcare-quick-reference',
                'Frequently Asked Questions',
                'Overview of key RecallCare AI workflows for customers and administrators.',
                'Find rapid answers about cross-session memory, RAG source citations, and human escalation.',
                ['Review Source Citations and Memory Used cards beneath AI replies.', 'Use Contact Support for direct enquiries.'],
                'help_centre.png',
            ),
        ]

        for title, slug, cat, summary, content, steps, img in articles:
            if not KnowledgeBaseArticle.query.filter_by(slug=slug).first():
                db.session.add(KnowledgeBaseArticle(
                    title=title, slug=slug, category=cat, summary=summary,
                    content=content, steps_json=steps, image_name=img,
                    is_published=True, author_id=admin_user.id,
                ))

        faqs = [
            ('How does Hybrid RAG improve RecallCare AI responses?', 'Hybrid RAG combines semantic retrieval from ChromaDB business documents (via Sentence Transformers and LangChain) with isolated Hindsight customer memory so answers are both policy-accurate and personally tailored.', 'AI Assistant', 1),
            ('Can other customers see my remembered support history?', 'No. Every customer is mapped to a unique, isolated Hindsight memory bank ID and strict backend ownership checks prevent cross-customer exposure.', 'Memory and Privacy', 2),
            ('Does RecallCare AI store my passwords or credit card numbers?', 'Never. Sensitive data scrubbing automatically redacts passwords, payment card numbers, OTPs, and API keys before retention.', 'Memory and Privacy', 3),
            ('Can internal admin documents be seen by customers?', 'No. ChromaDB retrieval enforces role-based access filtering so documents marked Internal Admin/Agent Only are excluded from customer queries.', 'Memory and Privacy', 4),
            ('What happens if a troubleshooting step already failed?', 'RecallCare AI tracks unsuccessful solution attempts and avoids repeating the same failed step, recommending deeper diagnostics or human escalation instead.', 'Technical Support', 5),
            ('How do I talk to a human support specialist?', 'Click "Escalate to Human" inside AI Chat or raise a Support Ticket. Your conversation summary and citations transfer automatically.', 'Support Tickets', 6),
        ]
        for q, a, cat, order in faqs:
            if not FAQ.query.filter_by(question=q).first():
                db.session.add(FAQ(question=q, answer=a, category=cat, order=order, is_published=True))
        db.session.commit()

        # Sample Knowledge Base Documents indexed into ChromaDB for real RAG retrieval
        kb_dir = app.config['KB_UPLOAD_FOLDER']
        os.makedirs(kb_dir, exist_ok=True)
        rag_svc = HybridRAGService()

        sample_docs = [
            (
                'RecallCare Refund & SLA Policy',
                'refund_sla_policy.txt',
                'txt',
                'Billing & Refunds',
                'public',
                (
                    "RecallCare Billing, Refund, and Service Level Agreement (SLA) Policy (Synthetic ISP Policy)\n\n"
                    "Section 1 - Refund Eligibility Window:\n"
                    "Hardware devices and FiberMax subscription plans purchased directly through RecallCare are eligible for a full refund within 30 calendar days of purchase if unresolved technical defects persist. "
                    "Duplicate billing charges are eligible for immediate reversal escalation regardless of the 30-day window.\n\n"
                    "Section 2 - Refund Processing Timeline:\n"
                    "Approved refunds are processed by an authorized Billing Specialist within 5 to 7 business days back to the original payment method. "
                    "The AI Assistant must escalate refund execution to a human Billing Specialist and never claim a refund has already been issued.\n\n"
                    "Section 3 - Support Response SLAs:\n"
                    "Urgent priority tickets receive initial specialist review within 2 hours. High priority tickets receive review within 4 hours. Standard tickets receive review within 24 hours."
                ),
            ),
            (
                'Broadband & Router Disconnection Troubleshooting Guide',
                'router_troubleshooting_guide.txt',
                'txt',
                'Technical Troubleshooting',
                'public',
                (
                    "RecallCare Broadband & Wi-Fi Disconnection Troubleshooting Guide (FiberMax RG-8820AX Manual)\n\n"
                    "Level 1 - Initial Connectivity Checks:\n"
                    "1. Power cycle the RG-8820AX router and ONT for 30 seconds and verify all coaxial or fiber patch cables are firmly seated.\n"
                    "2. Confirm whether the WAN/PON status LED remains solid green (blinking red indicates optical signal loss).\n\n"
                    "Level 2 - Escalated Diagnostics (When Router Restart Fails):\n"
                    "If restarting the router does not resolve recurring disconnections, do NOT repeat basic power cycling. Instead:\n"
                    "1. Check upstream Signal-to-Noise Ratio (SNR) and optical receive power (-14 dBm to -25 dBm target, SNR >= 12 dB) on the gateway diagnostics page.\n"
                    "2. Test connectivity directly over a wired Cat6 Ethernet cable to isolate Wi-Fi channel interference.\n"
                    "3. Verify RG-8820AX firmware is v3.4.2+ and run a 60-second packet-loss test.\n"
                    "4. If optical power is below -27 dBm or drops persist across Ethernet, escalate to Network Technical Support for a field splitter and wall-jack inspection."
                ),
            ),
            (
                'FiberMax Warranty, Outage Credit & Hardware Replacement Policy',
                'fibermax_warranty_policy.txt',
                'txt',
                'Product Policies',
                'public',
                (
                    "FiberMax Gateway Hardware Warranty & Outage Credit Policy (Synthetic Demo Policy)\n\n"
                    "1. Router & ONT Replacement Warranty:\n"
                    "Leased RG-8820AX dual-band routers carry a full replacement warranty during active service. "
                    "When Level 2 diagnostics confirm persistent WAN/PON drops after a failed router restart, field engineers replace defective ONT units at zero hardware fee.\n\n"
                    "2. Service Outage Credits:\n"
                    "Unplanned fiber outages exceeding 6 consecutive hours qualify for a pro-rated monthly bill credit upon ticket verification by Billing & Network Operations."
                ),
            ),
            (
                'Internal Escalation Matrix & Fraud Runbook',
                'internal_escalation_runbook.txt',
                'txt',
                'Account & Security',
                'internal',
                (
                    "CONFIDENTIAL INTERNAL STAFF RUNBOOK - DO NOT EXPOSE TO CUSTOMERS\n\n"
                    "Internal Escalation Code: RC-INTERNAL-991.\n"
                    "For suspected unauthorized account access or repeated chargeback disputes, Tier-2 Security Ops must freeze API tokens and verify KYC logs manually."
                ),
            ),
        ]

        for title, fname, ftype, cat, access, body in sample_docs:
            existing = KnowledgeDocument.query.filter_by(filename=fname).first()
            if not existing:
                fpath = os.path.join(kb_dir, fname)
                with open(fpath, 'w', encoding='utf-8') as f:
                    f.write(body)
                doc = KnowledgeDocument(
                    title=title,
                    filename=fname,
                    file_path=fpath,
                    file_type=ftype,
                    category=cat,
                    access_level=access,
                    status='pending',
                    embedding_status='Queued',
                    uploaded_by_id=admin_user.id,
                )
                db.session.add(doc)
                db.session.commit()
                rag_svc.index_document(doc)

        # Synthetic Hackathon ISP Scenario Seed Data (only when freshly created)
        hindsight_svc = HindsightMemoryService()
        now = utcnow()

        if cust_created and not Complaint.query.filter_by(customer_id=cust.id).first():
            conv1 = Conversation(
                customer_id=cust.id,
                title='Frequent evening router disconnections (Demo Sessions 1-2)',
                language='en',
                status='active',
                summary='[Synthetic Demo] Session 1: Aarav reported frequent evening Wi-Fi/fiber drops and tried restarting router RG-8820AX. Session 2: Customer confirmed restarting the router failed to fix the drops.',
                created_at=now - timedelta(days=2),
                updated_at=now - timedelta(days=1),
            )
            db.session.add(conv1)
            db.session.flush()

            c1 = Complaint(
                customer_id=cust.id,
                conversation_id=conv1.id,
                title='Frequent evening fiber internet disconnections on RG-8820AX',
                description='[Synthetic ISP Demo] Internet drops 4-5 times every evening between 8 PM and 11 PM on FiberMax 300 Mbps plan.',
                category='Technical Issues',
                ai_suggested_category='Technical Issues',
                category_confirmed_by_admin=True,
                priority='High',
                ai_suggested_priority='High',
                status='In Progress',
                sentiment='negative',
                is_recurring=False,
                created_at=now - timedelta(days=2),
            )
            db.session.add(c1)
            db.session.flush()

            sa_failed = SolutionAttempt(
                customer_id=cust.id,
                complaint_id=c1.id,
                conversation_id=conv1.id,
                solution_title='Restart the RG-8820AX router and power cycle ONT',
                solution_steps='Unplug router and ONT for 30 seconds, verify fiber patch cable, and reconnect.',
                outcome='unsuccessful',
                confirmed_by_customer=True,
                notes='Customer confirmed in Session 2 that restarting the router did not stop the evening disconnections.',
                created_at=now - timedelta(days=2),
                updated_at=now - timedelta(days=1),
            )
            db.session.add(sa_failed)
            db.session.flush()

            t1 = SupportTicket(
                ticket_id='RC-2026-ISP101',
                customer_id=cust.id,
                complaint_id=c1.id,
                title=c1.title,
                description=c1.description,
                category='Technical Issues',
                priority='High',
                status='In Progress',
                assigned_agent_id=admin_user.id,
                resolution_notes='Level 1 router restart confirmed unsuccessful. Ready for Level 2 optical SNR diagnostics.',
                created_at=now - timedelta(days=2),
            )
            db.session.add(t1)
            db.session.flush()
            db.session.add(TicketStatusHistory(
                ticket_id=t1.id,
                old_status='Open',
                new_status='In Progress',
                changed_by_id=admin_user.id,
                note='Initial ISP demo ticket opened after Session 1-2 troubleshooting.',
                created_at=now - timedelta(days=1),
            ))

            m1 = Message(
                conversation_id=conv1.id,
                sender_type='customer',
                content='My internet connection keeps disconnecting every evening on my RG-8820AX router.',
                sentiment_label='negative',
                sentiment_score=-0.45,
                intent_label='Technical Support',
                created_at=now - timedelta(days=2),
            )
            m2 = Message(
                conversation_id=conv1.id,
                sender_type='assistant',
                content='Please try power cycling your RG-8820AX router and ONT for 30 seconds, verify the fiber patch cable is seated firmly, and confirm if the WAN/PON LED stays solid green.',
                sentiment_label='neutral',
                intent_label='Technical Support',
                solution_suggested='Restart the RG-8820AX router and power cycle ONT',
                solution_attempt_id=sa_failed.id,
                tool_calls_json=[{'tool': 'search_knowledge_base', 'status': 'success', 'summary': 'Retrieved Level 1 checks from router_troubleshooting_guide.txt'}],
                decision_summary='Searched broadband troubleshooting manual and suggested Level 1 router power cycle.',
                created_at=now - timedelta(days=2, minutes=-1),
            )
            m3 = Message(
                conversation_id=conv1.id,
                sender_type='customer',
                content='I restarted the router twice for 30 seconds and checked the cables, but it did not work — still disconnecting.',
                sentiment_label='frustrated',
                sentiment_score=-0.65,
                intent_label='Technical Support',
                created_at=now - timedelta(days=1),
            )
            m4 = Message(
                conversation_id=conv1.id,
                sender_type='assistant',
                content='I have recorded that restarting your RG-8820AX router did not resolve the evening disconnections. Next, we should inspect upstream SNR (>= 12 dB) and optical signal levels or test over wired Ethernet instead of repeating router restarts.',
                sentiment_label='neutral',
                intent_label='Technical Support',
                hindsight_contributed=True,
                memory_used_summary='Retained unsuccessful router restart outcome and FiberMax RG-8820AX device context.',
                tool_calls_json=[
                    {'tool': 'record_solution_feedback', 'status': 'success', 'summary': 'Marked router restart as unsuccessful (customer-confirmed).'},
                    {'tool': 'retain_customer_memory', 'status': 'success', 'summary': 'Saved failed troubleshooting step to isolated Hindsight memory bank.'},
                ],
                decision_summary='Retained failed router restart so future sessions avoid repeating it and prioritize Level 2 SNR/Ethernet diagnostics.',
                created_at=now - timedelta(days=1, minutes=-1),
            )
            db.session.add_all([m1, m2, m3, m4])
            db.session.flush()
            db.session.add(CustomerFeedback(
                message_id=m4.id,
                customer_id=cust.id,
                conversation_id=conv1.id,
                rating='like',
                comment='Appreciated that you noted the router restart failed.',
            ))
            db.session.add_all([
                ToolExecutionLog(
                    user_id=cust.id, conversation_id=conv1.id,
                    tool_name='search_knowledge_base',
                    arguments_json={'query': 'RG-8820AX router keeps disconnecting'},
                    result_summary='Matched router_troubleshooting_guide.txt (2 chunks).',
                    status='success', latency_ms=42, created_at=now - timedelta(days=2),
                ),
                ToolExecutionLog(
                    user_id=cust.id, conversation_id=conv1.id,
                    tool_name='record_solution_feedback',
                    arguments_json={'solution_title': 'Restart the RG-8820AX router and power cycle ONT', 'outcome': 'unsuccessful'},
                    result_summary='Updated SolutionAttempt outcome=unsuccessful (confirmed_by_customer=True).',
                    status='success', latency_ms=19, created_at=now - timedelta(days=1),
                ),
            ])
            db.session.commit()

            # Retain Aarav's core ISP memories via HindsightMemoryService (syncs to Hindsight or local bank)
            aarav_memories = [
                ('product_issue', 'Customer uses FiberMax 300 Mbps plan with RG-8820AX dual-band router in Hyderabad.', 'Product & technical environment: FiberMax 300 Mbps residential fiber connection with RG-8820AX gateway.'),
                ('preference', 'Prefers concise step-by-step technical diagnostics in English and ticket alerts.', 'Learned preference: Customer prefers concise bulleted troubleshooting steps and in-app ticket status notifications.'),
                ('complaint', 'Recurring evening internet disconnections between 8 PM and 11 PM.', 'Complaint history: Frequent WAN/PON internet disconnections every evening between 8 PM and 11 PM on RG-8820AX.'),
                ('unsuccessful_solution', 'FAILED SOLUTION: Restarting the RG-8820AX router for 30 seconds did NOT fix the disconnections.', 'Unsuccessful troubleshooting outcome (customer-confirmed): Restarting the RG-8820AX router and checking patch cables failed to resolve evening disconnections; do not repeat.'),
            ]
            for cat, summary, content in aarav_memories:
                hindsight_svc.retain_memory(cust, content=content, category=cat, summary=summary, conversation_id=conv1.id)

        if priya_created and not Complaint.query.filter_by(customer_id=priya.id).first():
            conv_p = Conversation(
                customer_id=priya.id,
                title='Wired Ethernet packet loss resolved (Synthetic Demo)',
                language='en',
                status='resolved',
                summary='[Synthetic Demo] Priya experienced packet loss on port 2; resolved by replacing damaged Cat6 patch cable and setting Cloudflare 1.1.1.1 DNS.',
                created_at=now - timedelta(days=4),
            )
            db.session.add(conv_p)
            db.session.flush()
            c_p = Complaint(
                customer_id=priya.id,
                conversation_id=conv_p.id,
                title='High packet loss on wired Ethernet connection',
                description='[Synthetic ISP Demo] Experiencing 12% packet loss during daytime work calls.',
                category='Technical Issues',
                ai_suggested_category='Technical Issues',
                category_confirmed_by_admin=True,
                priority='Medium',
                ai_suggested_priority='Medium',
                status='Resolved',
                sentiment='positive',
                created_at=now - timedelta(days=4),
            )
            db.session.add(c_p)
            db.session.flush()
            db.session.add(SolutionAttempt(
                customer_id=priya.id,
                complaint_id=c_p.id,
                conversation_id=conv_p.id,
                solution_title='Replace damaged Cat6 patch cable and switch to 1.1.1.1 DNS',
                solution_steps='Swapped bent Cat6 cable to wall jack and configured primary DNS 1.1.1.1.',
                outcome='successful',
                confirmed_by_customer=True,
                notes='Customer confirmed zero packet loss after cable swap.',
                created_at=now - timedelta(days=3),
            ))
            t_p = SupportTicket(
                ticket_id='RC-2026-ISP102',
                customer_id=priya.id,
                complaint_id=c_p.id,
                title=c_p.title,
                description=c_p.description,
                category='Technical Issues',
                priority='Medium',
                status='Resolved',
                assigned_agent_id=admin_user.id,
                resolution_notes='Resolved via customer-confirmed Cat6 cable replacement.',
                created_at=now - timedelta(days=4),
            )
            db.session.add(t_p)
            db.session.commit()
            hindsight_svc.retain_memory(priya, 'Learned preference: Priya Nair prefers callback support after 6 PM IST and uses FiberMax 500 Mbps.', 'preference', 'Prefers evening callbacks after 6 PM IST', conv_p.id)
            hindsight_svc.retain_memory(priya, 'Successful solution: Replacing damaged Cat6 Ethernet cable and setting DNS 1.1.1.1 eliminated 12% packet loss.', 'successful_solution', 'Cat6 cable replacement + 1.1.1.1 DNS resolved packet loss', conv_p.id)

        if rohan_created and not Complaint.query.filter_by(customer_id=rohan.id).first():
            conv_r = Conversation(
                customer_id=rohan.id,
                title='Duplicate monthly FiberMax billing enquiry (Synthetic Demo)',
                language='en',
                status='escalated',
                summary='[Synthetic Demo] Rohan reported duplicate charge on invoice INV-4092; escalated to Billing Specialist per refund SLA policy.',
                created_at=now - timedelta(days=1),
            )
            db.session.add(conv_r)
            db.session.flush()
            c_r = Complaint(
                customer_id=rohan.id,
                conversation_id=conv_r.id,
                title='Duplicate monthly FiberMax charge on invoice INV-4092',
                description='[Synthetic ISP Demo] Billed twice for September cycle; requesting authorized billing reversal.',
                category='Billing Issues',
                ai_suggested_category='Billing Issues',
                category_confirmed_by_admin=True,
                priority='High',
                ai_suggested_priority='High',
                status='Escalated',
                sentiment='frustrated',
                created_at=now - timedelta(days=1),
            )
            db.session.add(c_r)
            db.session.flush()
            t_r = SupportTicket(
                ticket_id='RC-2026-ISP103',
                customer_id=rohan.id,
                complaint_id=c_r.id,
                title=c_r.title,
                description=c_r.description,
                category='Billing Issues',
                priority='High',
                status='Escalated',
                assigned_agent_id=admin_user.id,
                resolution_notes='Escalated to Billing Specialist (5-7 business days SLA reversal review).',
                created_at=now - timedelta(days=1),
            )
            db.session.add(t_r)
            db.session.commit()
            hindsight_svc.retain_memory(rohan, 'Billing escalation: Duplicate charge reported on invoice INV-4092; escalated to human Billing Specialist under RC-2026-ISP103.', 'complaint', 'Duplicate invoice INV-4092 escalated to Billing Specialist', conv_r.id)

        # Ensure an initial baseline EvaluationRun exists
        from models import EvaluationRun
        if not EvaluationRun.query.first():
            run_repeatable_evaluation(actor=admin_user)

        print("RecallCare AI Flask database, Hindsight demo memories & ChromaDB RAG vector store seeded successfully.")


if __name__ == '__main__':
    seed_database()
