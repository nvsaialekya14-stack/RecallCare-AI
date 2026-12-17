import logging
import re
import socket
from typing import Any
from urllib.parse import urlparse
from flask import current_app
from extensions import db
from models import Complaint, CustomerProfile, MemoryReference, SolutionAttempt, utcnow
from .security import sanitize_prompt_injection, sanitize_sensitive_data

logger = logging.getLogger(__name__)

try:
    from hindsight_client import Hindsight
    HINDSIGHT_SDK_INSTALLED = True
except ImportError:
    Hindsight = None
    HINDSIGHT_SDK_INSTALLED = False


class HindsightMemoryService:
    """
    Isolated per-customer persistent memory service powered by the official
    `hindsight-client` SDK (`create_bank`, `retain`, `recall`, `reflect`,
    `memory.update_memory`, `memory.clear_bank_memories`) with safe local mirror fallback.
    """

    def __init__(self, base_url: str | None = None, api_key: str | None = None, inference_url: str | None = None):
        if base_url is None:
            try:
                base_url = current_app.config.get('HINDSIGHT_BASE_URL', '').strip()
            except RuntimeError:
                base_url = ''
        if inference_url is None:
            try:
                inference_url = current_app.config.get('HINDSIGHT_INFERENCE_URL', 'https://inference.hindsight.ai').strip()
            except RuntimeError:
                inference_url = 'https://inference.hindsight.ai'
        if api_key is None:
            try:
                api_key = current_app.config.get('HINDSIGHT_API_KEY', '').strip() or None
            except RuntimeError:
                api_key = None
        self.base_url = (base_url or '').strip()
        self.inference_url = (inference_url or '').strip()
        self.api_key = api_key or None

    def rerank_memories_with_inference(self, query: str, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        """Use Hindsight Inference cross-encoder (`hs-rerank-1`) when an inference-capable key is configured."""
        if not self.api_key or not self.inference_url or not query or not items:
            return items, False
        try:
            import requests
            docs = [f"{it.get('summary', '')} — {it.get('content', '')}"[:1200] for it in items]
            resp = requests.post(
                f"{self.inference_url.rstrip('/')}/v1/rerank",
                headers={'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'},
                json={'model': 'hs-rerank-1', 'query': query[:800], 'documents': docs},
                timeout=4.0,
            )
            if resp.status_code != 200:
                return items, False
            results = resp.json().get('results') or []
            if not results:
                return items, False
            results_sorted = sorted(results, key=lambda r: float(r.get('relevance_score', 0.0)), reverse=True)
            reordered = []
            used_idx = set()
            for r in results_sorted:
                idx = r.get('index')
                if isinstance(idx, int) and 0 <= idx < len(items) and idx not in used_idx:
                    used_idx.add(idx)
                    item = dict(items[idx])
                    item['rerank_score'] = round(float(r.get('relevance_score', 0.0)), 4)
                    item['inference_reranked'] = True
                    reordered.append(item)
            for idx, it in enumerate(items):
                if idx not in used_idx:
                    reordered.append(it)
            return reordered, True
        except Exception as exc:
            logger.debug("Hindsight Inference rerank skipped: %s", exc)
            return items, False

    def check_inference_api(self) -> dict[str, Any]:
        """Verify Hindsight Inference API connectivity (`hs-rerank-1` / `hs-embed-1`)."""
        import time
        if not self.api_key:
            return {'ok': False, 'status_label': 'Missing Key', 'detail': 'HINDSIGHT_API_KEY not configured', 'latency_ms': 0, 'endpoint': self.inference_url or 'unset'}
        if not self.inference_url:
            return {'ok': False, 'status_label': 'Unconfigured', 'detail': 'HINDSIGHT_INFERENCE_URL not configured', 'latency_ms': 0, 'endpoint': 'unset'}
        t0 = time.perf_counter()
        try:
            import requests
            resp = requests.post(
                f"{self.inference_url.rstrip('/')}/v1/rerank",
                headers={'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'},
                json={'model': 'hs-rerank-1', 'query': 'health check', 'documents': ['RecallCare memory probe']},
                timeout=4.0,
            )
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                return {'ok': True, 'status_label': 'Connected', 'detail': f"Authenticated (hs-rerank-1 / hs-embed-1) at {self.inference_url}", 'latency_ms': ms, 'endpoint': self.inference_url}
            return {'ok': False, 'status_label': f"HTTP {resp.status_code}", 'detail': f"HTTP {resp.status_code} from {self.inference_url}", 'latency_ms': ms, 'endpoint': self.inference_url}
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            return {'ok': False, 'status_label': 'Unreachable', 'detail': f"Unreachable ({exc.__class__.__name__})", 'latency_ms': ms, 'endpoint': self.inference_url}

    def check_cloud_bank_api(self) -> dict[str, Any]:
        """Verify real Hindsight Memory Bank server / Hindsight Cloud Retain-Recall-Reflect connectivity."""
        import time
        t0 = time.perf_counter()
        local_ok = self._is_endpoint_reachable()
        if local_ok and self.base_url and 'vectorize.io' not in self.base_url and 'hindsight.ai' not in self.base_url:
            ms = int((time.perf_counter() - t0) * 1000)
            return {
                'ok': True,
                'status_label': 'Connected',
                'detail': f"Self-hosted Hindsight server reachable at {self.base_url}",
                'latency_ms': ms,
                'endpoint': self.base_url,
            }

        target_cloud = self.base_url if ('vectorize.io' in self.base_url or 'hindsight.ai' in self.base_url) else 'https://api.hindsight.vectorize.io'
        if not self.api_key:
            return {
                'ok': False,
                'status_label': 'Offline / Fallback',
                'detail': f"Local server offline at {self.base_url or 'unset'} & no Hindsight Cloud Bank key configured (isolated SQLite mirror active)",
                'latency_ms': 0,
                'endpoint': self.base_url or target_cloud,
            }
        try:
            import requests
            resp = requests.get(
                f"{target_cloud.rstrip('/')}/v1/default/banks",
                headers={'Authorization': f'Bearer {self.api_key}'},
                timeout=4.0,
            )
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                return {'ok': True, 'status_label': 'Connected', 'detail': f"Hindsight Cloud Bank API authenticated ({target_cloud})", 'latency_ms': ms, 'endpoint': target_cloud}
            detail_msg = ''
            try:
                detail_msg = resp.json().get('detail', '')
            except Exception:
                detail_msg = resp.text[:140]
            return {
                'ok': False,
                'status_label': f"HTTP {resp.status_code} (Scope/Auth)",
                'detail': f"{detail_msg or 'Cloud Bank API rejected key'} — local isolated bank active",
                'latency_ms': ms,
                'endpoint': target_cloud,
            }
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            return {'ok': False, 'status_label': 'Unreachable', 'detail': f"Cloud/local Hindsight unreachable ({exc.__class__.__name__}) — isolated mirror active", 'latency_ms': ms, 'endpoint': target_cloud}

    def _is_endpoint_reachable(self) -> bool:
        if not self.base_url:
            return False
        try:
            parsed = urlparse(self.base_url)
            host = parsed.hostname
            port = parsed.port or (443 if parsed.scheme == 'https' else 80)
            if not host:
                return False
            with socket.create_connection((host, port), timeout=0.6):
                return True
        except OSError:
            return False

    def _get_client(self):
        if not HINDSIGHT_SDK_INSTALLED or not self.base_url:
            return None
        if not self._is_endpoint_reachable():
            return None
        try:
            return Hindsight(base_url=self.base_url, api_key=self.api_key, timeout=4.0, max_attempts=1)
        except Exception as exc:
            logger.warning("Failed to initialize Hindsight client: %s", exc)
            return None

    @staticmethod
    def ensure_profile(customer) -> CustomerProfile:
        profile = CustomerProfile.query.filter_by(user_id=customer.id).first()
        if not profile:
            profile = CustomerProfile(
                user_id=customer.id,
                hindsight_bank_id=CustomerProfile.generate_bank_id(customer.id),
            )
            db.session.add(profile)
            db.session.commit()
        return profile

    def get_customer_bank_id(self, customer) -> str:
        return self.ensure_profile(customer).hindsight_bank_id

    def is_memory_enabled(self, customer) -> bool:
        return bool(self.ensure_profile(customer).persistent_memory_enabled)

    def ensure_customer_bank(self, customer) -> tuple[bool, str]:
        bank_id = self.get_customer_bank_id(customer)
        client = self._get_client()
        if not client:
            return False, 'Hindsight server unavailable'
        try:
            client.create_bank(
                bank_id=bank_id,
                name=f"RecallCare Customer {customer.id}",
                mission=(
                    "Store and organize customer support preferences, complaints, "
                    "troubleshooting steps, successful fixes, and failed solutions."
                ),
                disposition_empathy=4,
                enable_observations=True,
            )
            return True, 'Hindsight bank ready'
        except Exception as exc:
            logger.warning("Hindsight create_bank failed for %s: %s", bank_id, exc)
            return False, str(exc)
        finally:
            try:
                client.close()
            except Exception:
                pass

    def retain_memory(
        self,
        customer,
        content: str,
        category: str = 'support_summary',
        summary: str = '',
        conversation_id: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if not self.is_memory_enabled(customer):
            return {'retained': False, 'synced_to_hindsight': False, 'reason': 'Persistent memory disabled by customer.'}

        safe_content = sanitize_sensitive_data(sanitize_prompt_injection(content)).strip()
        if not safe_content:
            return {'retained': False, 'synced_to_hindsight': False, 'reason': 'Empty content.'}

        safe_summary = sanitize_sensitive_data(summary or safe_content[:200]).strip()[:250]
        bank_id = self.get_customer_bank_id(customer)

        hindsight_memory_id = ''
        synced_to_hindsight = False
        hindsight_error = ''

        client = self._get_client()
        if client:
            try:
                self.ensure_customer_bank(customer)
                meta = {'category': category, 'customer_id': str(customer.id)}
                if metadata:
                    meta.update({str(k): str(v) for k, v in metadata.items()})
                resp = client.retain(
                    bank_id=bank_id,
                    content=safe_content,
                    context=f"RecallCare AI support category: {category}",
                    metadata=meta,
                    tags=[category],
                )
                synced_to_hindsight = True
                if hasattr(resp, 'operation_id') and resp.operation_id:
                    hindsight_memory_id = str(resp.operation_id)
            except Exception as exc:
                hindsight_error = str(exc)
                logger.warning("Hindsight retain failed for bank %s: %s", bank_id, exc)
            finally:
                try:
                    client.close()
                except Exception:
                    pass

        existing = MemoryReference.query.filter_by(
            customer_id=customer.id, summary=safe_summary, category=category, is_active=True
        ).first()
        if existing:
            existing.content = safe_content
            existing.synced_to_hindsight = existing.synced_to_hindsight or synced_to_hindsight
            if hindsight_memory_id:
                existing.hindsight_memory_id = hindsight_memory_id
            existing.updated_at = utcnow()
            mem_ref = existing
        else:
            mem_ref = MemoryReference(
                customer_id=customer.id,
                conversation_id=conversation_id,
                hindsight_memory_id=hindsight_memory_id,
                bank_id=bank_id,
                category=category,
                summary=safe_summary,
                content=safe_content,
                synced_to_hindsight=synced_to_hindsight,
            )
            db.session.add(mem_ref)
        db.session.commit()

        return {
            'retained': True,
            'memory_id': mem_ref.id,
            'synced_to_hindsight': synced_to_hindsight,
            'hindsight_error': hindsight_error,
        }

    def recall_memories(self, customer, query: str, limit: int = 8) -> dict[str, Any]:
        if not self.is_memory_enabled(customer):
            return {
                'memories': [],
                'memory_available': False,
                'hindsight_live': False,
                'source': 'disabled',
                'status_message': 'Persistent memory is turned off by your privacy preference.',
            }

        bank_id = self.get_customer_bank_id(customer)
        recalled_items: list[dict[str, Any]] = []
        hindsight_available = False
        source = 'local_fallback'
        status_message = 'Hindsight server offline; using isolated local memory bank.'

        client = self._get_client()
        if client:
            try:
                resp = client.recall(bank_id=bank_id, query=query, max_tokens=2048, budget='mid')
                hindsight_available = True
                source = 'hindsight_api'
                status_message = 'Retrieved live memories from Hindsight memory bank.'
                for item in getattr(resp, 'results', []) or []:
                    text = getattr(item, 'text', '') or ''
                    if text:
                        recalled_items.append({
                            'source': 'Hindsight',
                            'category': getattr(item, 'type', 'experience') or 'experience',
                            'summary': text[:140],
                            'content': sanitize_prompt_injection(text),
                            'created_at': str(getattr(item, 'occurred_start', '') or ''),
                        })
            except Exception as exc:
                logger.warning("Hindsight recall failed for bank %s: %s", bank_id, exc)
                status_message = f"Hindsight API unavailable ({exc.__class__.__name__}); using isolated local memory bank."
            finally:
                try:
                    client.close()
                except Exception:
                    pass

        local_list = (
            MemoryReference.query.filter_by(customer_id=customer.id, is_active=True)
            .order_by(MemoryReference.updated_at.desc())
            .limit(80)
            .all()
        )
        query_tokens = set(re.findall(r'[a-z0-9]{3,}', (query or '').lower()))
        scored_local = []
        for mem in local_list:
            haystack = f"{mem.summary} {mem.content} {mem.category}".lower()
            mem_tokens = set(re.findall(r'[a-z0-9]{3,}', haystack))
            overlap = len(query_tokens & mem_tokens)
            boost = 2.0 if mem.category in ('complaint', 'unsuccessful_solution', 'attempted_solution', 'preference') else 0.5
            scored_local.append((overlap * 3.0 + boost, mem))
        scored_local.sort(key=lambda pair: pair[0], reverse=True)

        seen_texts = {item['content'][:80].lower() for item in recalled_items}
        for _, mem in scored_local[:limit]:
            key = mem.content[:80].lower()
            if key in seen_texts:
                continue
            seen_texts.add(key)
            recalled_items.append({
                'id': mem.id,
                'source': 'Hindsight' if mem.synced_to_hindsight else 'Local Memory Bank',
                'category': mem.get_category_display(),
                'raw_category': mem.category,
                'summary': mem.summary,
                'content': sanitize_prompt_injection(mem.content),
                'created_at': mem.created_at.strftime('%Y-%m-%d %H:%M'),
            })

        if recalled_items and self.api_key:
            reranked, rerank_ok = self.rerank_memories_with_inference(query, recalled_items)
            if rerank_ok:
                recalled_items = reranked
                if not hindsight_available:
                    source = 'hindsight_inference_rerank'
                    status_message = 'Retrieved & reranked memories via Hindsight Inference (hs-rerank-1).'

        return {
            'memories': recalled_items[:limit],
            'memory_available': hindsight_available or bool(recalled_items) or bool(local_list),
            'hindsight_live': hindsight_available,
            'source': source,
            'status_message': status_message,
        }

    def reflect_on_customer(self, customer, query: str) -> dict[str, Any]:
        if not self.is_memory_enabled(customer):
            return {
                'reflection_text': 'Persistent memory is disabled for this customer.',
                'open_complaints': [],
                'failed_solutions': [],
                'preferences': [],
                'hindsight_live': False,
            }

        bank_id = self.get_customer_bank_id(customer)
        client = self._get_client()
        reflection_text = ''
        hindsight_live = False

        if client:
            try:
                resp = client.reflect(bank_id=bank_id, query=query, budget='low', include_facts=True)
                reflection_text = getattr(resp, 'text', '') or ''
                hindsight_live = bool(reflection_text)
            except Exception as exc:
                logger.warning("Hindsight reflect failed for bank %s: %s", bank_id, exc)
            finally:
                try:
                    client.close()
                except Exception:
                    pass

        open_complaints = (
            Complaint.query.filter(
                Complaint.customer_id == customer.id,
                ~Complaint.status.in_(['Resolved', 'Closed']),
            )
            .order_by(Complaint.created_at.desc())
            .limit(5)
            .all()
        )
        failed_attempts = (
            SolutionAttempt.query.filter_by(customer_id=customer.id, outcome='unsuccessful')
            .order_by(SolutionAttempt.created_at.desc())
            .limit(5)
            .all()
        )
        prefs = MemoryReference.query.filter_by(
            customer_id=customer.id, category='preference', is_active=True
        ).limit(5).all()
        recurring = [c for c in open_complaints if c.is_recurring]

        if not reflection_text:
            parts = []
            if open_complaints:
                parts.append('Unresolved complaints: ' + '; '.join(f"{c.title} ({c.status})" for c in open_complaints) + '.')
            if failed_attempts:
                parts.append('Previously unsuccessful solutions to avoid: ' + '; '.join(a.solution_title for a in failed_attempts) + '.')
            if recurring:
                parts.append(f"Recurring complaint alerts detected ({len(recurring)} active).")
            if prefs:
                parts.append('Customer preferences: ' + '; '.join(p.summary for p in prefs) + '.')
            reflection_text = ' '.join(parts) or 'No prior support history recorded yet for this customer.'

        return {
            'reflection_text': reflection_text,
            'open_complaints': [
                {'id': c.id, 'title': c.title, 'status': c.status, 'category': c.category, 'is_recurring': c.is_recurring}
                for c in open_complaints
            ],
            'failed_solutions': [{'id': a.id, 'title': a.solution_title, 'notes': a.notes} for a in failed_attempts],
            'preferences': [p.summary for p in prefs],
            'hindsight_live': hindsight_live,
        }

    def update_memory(self, customer, memory_id: int, summary: str, content: str, category: str) -> MemoryReference:
        mem = MemoryReference.query.filter_by(id=memory_id, customer_id=customer.id).first_or_404()
        mem.summary = sanitize_sensitive_data(summary)[:250]
        mem.content = sanitize_sensitive_data(sanitize_prompt_injection(content))
        if category in dict(MemoryReference.CATEGORY_CHOICES):
            mem.category = category
        mem.updated_at = utcnow()
        db.session.commit()

        client = self._get_client()
        if client:
            try:
                if mem.hindsight_memory_id:
                    client.memory.update_memory(bank_id=mem.bank_id, memory_id=mem.hindsight_memory_id, content=mem.content)
                else:
                    client.retain(bank_id=mem.bank_id, content=mem.content, tags=[mem.category])
                mem.synced_to_hindsight = True
                db.session.commit()
            except Exception as exc:
                logger.warning("Hindsight update_memory fallback: %s", exc)
            finally:
                try:
                    client.close()
                except Exception:
                    pass
        return mem

    def delete_memory(self, customer, memory_id: int) -> bool:
        mem = MemoryReference.query.filter_by(id=memory_id, customer_id=customer.id).first()
        if not mem:
            return False
        db.session.delete(mem)
        db.session.commit()
        return True

    def clear_all_memories(self, customer) -> dict[str, Any]:
        bank_id = self.get_customer_bank_id(customer)
        hindsight_cleared = False
        client = self._get_client()
        if client:
            try:
                client.memory.clear_bank_memories(bank_id=bank_id)
                hindsight_cleared = True
            except Exception as exc:
                logger.warning("Hindsight clear_bank_memories failed: %s", exc)
            finally:
                try:
                    client.close()
                except Exception:
                    pass

        deleted_count = MemoryReference.query.filter_by(customer_id=customer.id).delete()
        db.session.commit()
        return {
            'deleted_count': deleted_count,
            'hindsight_cleared': hindsight_cleared,
            'cleared_at': utcnow().isoformat(),
        }
