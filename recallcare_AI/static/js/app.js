/**
 * RecallCare AI - Core UI Interactions, Theme Toggle, Counters, Markdown, Lucide & Sortable Tables
 */
(function () {
  'use strict';

  // 1. Theme Toggle (Light / Dark)
  const htmlEl = document.documentElement;
  const savedTheme = localStorage.getItem('recallcare_theme');
  if (savedTheme === 'light' || savedTheme === 'dark') {
    htmlEl.setAttribute('data-theme', savedTheme);
  }

  function updateThemeIcons(theme) {
    document.querySelectorAll('[data-theme-icon]').forEach((icon) => {
      icon.className = theme === 'dark' ? 'fa-solid fa-sun text-warning' : 'fa-solid fa-moon text-primary';
    });
  }

  updateThemeIcons(htmlEl.getAttribute('data-theme') || 'dark');

  document.addEventListener('click', (e) => {
    const btn = e.target.closest('[data-toggle-theme]');
    if (!btn) return;
    const current = htmlEl.getAttribute('data-theme') || 'dark';
    const next = current === 'dark' ? 'light' : 'dark';
    htmlEl.setAttribute('data-theme', next);
    localStorage.setItem('recallcare_theme', next);
    updateThemeIcons(next);
    if (window.RC_CSRF_TOKEN && window.RC_THEME_SYNC_URL) {
      fetch(window.RC_THEME_SYNC_URL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'X-CSRFToken': window.RC_CSRF_TOKEN,
        },
        body: JSON.stringify({ theme: next }),
      }).catch(() => {});
    }
  });

  // 2. Collapsible Sidebar & Mobile Drawer
  const sidebar = document.getElementById('rcSidebar');
  const mainContent = document.getElementById('rcMainContent');
  document.addEventListener('click', (e) => {
    if (e.target.closest('[data-toggle-sidebar]')) {
      if (window.innerWidth < 992 && sidebar) {
        sidebar.classList.toggle('mobile-open');
      } else if (sidebar && mainContent) {
        sidebar.classList.toggle('collapsed');
        mainContent.classList.toggle('sidebar-collapsed');
        localStorage.setItem('rc_sidebar_collapsed', sidebar.classList.contains('collapsed') ? '1' : '0');
      }
    }
  });

  if (sidebar && mainContent && window.innerWidth >= 992 && localStorage.getItem('rc_sidebar_collapsed') === '1') {
    sidebar.classList.add('collapsed');
    mainContent.classList.add('sidebar-collapsed');
  }

  // 3. Password Visibility Toggle
  document.addEventListener('click', (e) => {
    const toggle = e.target.closest('[data-toggle-password]');
    if (!toggle) return;
    const targetId = toggle.getAttribute('data-toggle-password');
    const input = document.getElementById(targetId);
    if (!input) return;
    const isPassword = input.type === 'password';
    input.type = isPassword ? 'text' : 'password';
    const icon = toggle.querySelector('i');
    if (icon) {
      icon.className = isPassword ? 'fa-regular fa-eye-slash' : 'fa-regular fa-eye';
    }
  });

  // 4. Animated Dashboard Counters
  const counters = document.querySelectorAll('[data-counter]');
  if (counters.length > 0 && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const el = entry.target;
        const target = parseFloat(el.getAttribute('data-counter')) || 0;
        const suffix = el.getAttribute('data-suffix') || '';
        const isFloat = String(el.getAttribute('data-counter')).includes('.');
        const duration = 700;
        const startTime = performance.now();

        function step(now) {
          const progress = Math.min((now - startTime) / duration, 1);
          const value = target * (1 - Math.pow(1 - progress, 3));
          el.textContent = (isFloat ? value.toFixed(1) : Math.round(value)) + suffix;
          if (progress < 1) requestAnimationFrame(step);
        }
        requestAnimationFrame(step);
        observer.unobserve(el);
      });
    }, { threshold: 0.2 });
    counters.forEach((c) => observer.observe(c));
  }

  // 5. Toast Notification Helper
  window.rcShowToast = function (message, type = 'info') {
    let container = document.getElementById('rcToastContainer');
    if (!container) {
      container = document.createElement('div');
      container.id = 'rcToastContainer';
      container.className = 'toast-container position-fixed bottom-0 end-0 p-3';
      container.style.zIndex = '1090';
      document.body.appendChild(container);
    }
    const bgMap = {
      success: 'text-bg-success',
      danger: 'text-bg-danger',
      warning: 'text-bg-warning',
      info: 'text-bg-primary',
    };
    const toastEl = document.createElement('div');
    toastEl.className = `toast align-items-center ${bgMap[type] || 'text-bg-primary'} border-0 show mb-2`;
    toastEl.setAttribute('role', 'alert');
    toastEl.innerHTML = `
      <div class="d-flex">
        <div class="toast-body fw-medium">${String(message).replace(/</g, '&lt;')}</div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
      </div>
    `;
    container.appendChild(toastEl);
    setTimeout(() => toastEl.remove(), 4200);
  };

  // 6. XSS-Safe Markdown + Fenced Code Block Renderer for AI Responses
  window.rcRenderMarkdown = function (raw) {
    if (!raw) return '';
    const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    const codeBlocks = [];
    const stripped = String(raw).replace(/```([a-zA-Z0-9_+-]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const safeLang = esc(lang || 'code');
      const safeCode = esc(code.replace(/\n$/, ''));
      codeBlocks.push(
        `<div class="rc-code-block my-2">` +
          `<div class="rc-code-header"><span>${safeLang}</span><button type="button" class="rc-copy-code-btn"><i class="fa-regular fa-copy me-1"></i>Copy code</button></div>` +
          `<pre class="mb-0 p-3"><code>${safeCode}</code></pre>` +
        `</div>`
      );
      return `\n__RC_CODE_BLOCK_${idx}__\n`;
    });

    let html = esc(stripped);

    // Inline code
    html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    // Headings
    html = html.replace(/^###\s+(.+)$/gm, '<h6 class="fw-bold mt-2 mb-1">$1</h6>');
    html = html.replace(/^##\s+(.+)$/gm, '<h5 class="fw-bold mt-2 mb-1">$1</h5>');
    // Bold and Italic
    html = html.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');

    // Convert bullet and numbered lines to lists
    const lines = html.split('\n');
    const out = [];
    let inUl = false;
    let inOl = false;
    for (const line of lines) {
      const codeMatch = line.trim().match(/^__RC_CODE_BLOCK_(\d+)__$/);
      if (codeMatch) {
        if (inUl) { out.push('</ul>'); inUl = false; }
        if (inOl) { out.push('</ol>'); inOl = false; }
        out.push(codeBlocks[parseInt(codeMatch[1], 10)]);
        continue;
      }
      const ulMatch = line.match(/^\s*[-*•]\s+(.+)$/);
      const olMatch = line.match(/^\s*\d+\.\s+(.+)$/);
      if (ulMatch) {
        if (inOl) { out.push('</ol>'); inOl = false; }
        if (!inUl) { out.push('<ul class="mb-2 ps-3">'); inUl = true; }
        out.push(`<li>${ulMatch[1]}</li>`);
      } else if (olMatch) {
        if (inUl) { out.push('</ul>'); inUl = false; }
        if (!inOl) { out.push('<ol class="mb-2 ps-3">'); inOl = true; }
        out.push(`<li>${olMatch[1]}</li>`);
      } else {
        if (inUl) { out.push('</ul>'); inUl = false; }
        if (inOl) { out.push('</ol>'); inOl = false; }
        if (line.trim() === '') out.push('<div style="height:0.35rem;"></div>');
        else if (line.startsWith('<h')) out.push(line);
        else out.push(`<p class="mb-1">${line}</p>`);
      }
    }
    if (inUl) out.push('</ul>');
    if (inOl) out.push('</ol>');
    return out.join('');
  };

  document.addEventListener('click', (e) => {
    const codeBtn = e.target.closest('.rc-copy-code-btn');
    if (!codeBtn) return;
    const pre = codeBtn.closest('.rc-code-block')?.querySelector('code');
    if (pre && navigator.clipboard) {
      navigator.clipboard.writeText(pre.innerText);
      window.rcShowToast('Code block copied to clipboard.', 'success');
    }
  });

  document.querySelectorAll('.rc-markdown-src').forEach((el) => {
    const raw = el.textContent || '';
    el.innerHTML = window.rcRenderMarkdown(raw);
    el.classList.add('rc-markdown');
  });

  // 7. Sortable Tables Support
  document.addEventListener('click', (e) => {
    const th = e.target.closest('th[data-sort]');
    if (!th) return;
    const table = th.closest('table');
    if (!table || !table.tBodies.length) return;
    const idx = Array.from(th.parentNode.children).indexOf(th);
    const dir = th.dataset.dir === 'asc' ? 'desc' : 'asc';
    th.dataset.dir = dir;
    const rows = Array.from(table.tBodies[0].rows);
    const isNum = th.dataset.sort === 'num';
    rows.sort((a, b) => {
      const av = (a.cells[idx]?.innerText || '').trim();
      const bv = (b.cells[idx]?.innerText || '').trim();
      if (isNum) {
        const na = parseFloat(av.replace(/[^0-9.-]/g, '')) || 0;
        const nb = parseFloat(bv.replace(/[^0-9.-]/g, '')) || 0;
        return dir === 'asc' ? na - nb : nb - na;
      }
      return dir === 'asc' ? av.localeCompare(bv) : bv.localeCompare(av);
    });
    rows.forEach((r) => table.tBodies[0].appendChild(r));
  });

  // 8. Expandable Floating AI Assistant Widget
  const floatLauncher = document.getElementById('rcFloatingLauncher');
  const floatWindow = document.getElementById('rcFloatingWindow');
  const floatMinBtn = document.getElementById('rcFloatingMinimize');
  const floatUnread = document.getElementById('rcFloatingUnread');

  if (floatLauncher && floatWindow) {
    floatLauncher.addEventListener('click', () => {
      floatWindow.classList.toggle('d-none');
      if (floatUnread) floatUnread.classList.add('d-none');
    });
  }
  if (floatMinBtn && floatWindow) {
    floatMinBtn.addEventListener('click', () => floatWindow.classList.add('d-none'));
  }

  // 9. Active Navbar Link Highlight
  const curPath = window.location.pathname;
  document.querySelectorAll('.rc-navbar .nav-link').forEach((lnk) => {
    try {
      const u = new URL(lnk.href, window.location.origin);
      if (u.pathname === curPath && (!u.hash || u.hash === '#home')) {
        lnk.classList.add('active');
      }
    } catch (e) {}
  });

  // 10. Lucide Icons + AOS Init
  window.rcRefreshIcons = function () {
    if (window.lucide && typeof window.lucide.createIcons === 'function') {
      window.lucide.createIcons();
    }
  };
  window.rcRefreshIcons();

  if (window.AOS) {
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.AOS.init({
      duration: reduceMotion ? 0 : 650,
      once: true,
      disable: reduceMotion,
    });
  }
})();
