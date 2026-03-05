(() => {
  const $ = (sel, el = document) => el.querySelector(sel);

  const widget = $('#chatWidget');
  const fab = $('#chatFab');
  const closeBtn = $('#chatClose');
  const form = $('#chatForm');
  const input = $('#chatInput');
  const list = $('#chatMessages');

  const API_URL = '/api/v1/chat';

  function scrollToBottom(smooth = true) {
    list.scrollTo({ top: list.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
  }

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([k, v]) => {
      if (k === 'class') node.className = v;
      else if (k === 'text') node.textContent = v;
      else node.setAttribute(k, v);
    });
    children.forEach((c) => node.appendChild(c));
    return node;
  }

  function addMessage(role, text, opts = {}) {
    // role: 'user' | 'bot'
    const msg = el('div', { class: `msg msg-${role} msg-enter` });
    const bubble = el('div', { class: 'msg-bubble' });

    const who = el('div', { class: 'msg-who', text: role === 'user' ? 'Вы' : 'Ассистент' });
    const body = el('div', { class: 'msg-text', text: text });

    bubble.appendChild(who);
    bubble.appendChild(body);

    if (opts.chips && opts.chips.length) {
      const chipsWrap = el('div', { class: 'chips' });
      opts.chips.forEach((label) => {
        const chip = el('button', { class: 'chip', type: 'button', text: label });
        chip.addEventListener('click', () => sendUserMessage(label));
        chipsWrap.appendChild(chip);
      });
      bubble.appendChild(chipsWrap);
    }

    if (opts.meta) {
      const meta = el('div', { class: 'msg-meta', text: opts.meta });
      bubble.appendChild(meta);
    }

    msg.appendChild(bubble);
    list.appendChild(msg);
    scrollToBottom();
    return msg;
  }

  function addTyping() {
    const msg = el('div', { class: 'msg msg-bot msg-enter' });
    const bubble = el('div', { class: 'msg-bubble typing' });

    const who = el('div', { class: 'msg-who', text: 'Ассистент' });
    const dots = el('div', { class: 'typing-dots' }, [
      el('span', { class: 'dot' }),
      el('span', { class: 'dot' }),
      el('span', { class: 'dot' }),
    ]);

    bubble.appendChild(who);
    bubble.appendChild(dots);
    msg.appendChild(bubble);
    list.appendChild(msg);
    scrollToBottom();
    return msg;
  }

  function setOpen(open) {
    if (open) {
      widget.classList.remove('hidden');
      fab.classList.remove('show');
      setTimeout(() => input.focus(), 0);
    } else {
      widget.classList.add('hidden');
      fab.classList.add('show');
    }
  }

  async function callApi(message) {
    const res = await fetch(API_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        detail = j.detail || j.error || detail;
      } catch {}
      throw new Error(detail);
    }
    return res.json();
  }

  async function sendUserMessage(text) {
    const trimmed = (text || '').trim();
    if (!trimmed) return;

    addMessage('user', trimmed);
    input.value = '';
    input.style.height = 'auto';

    // disable send while waiting
    const sendBtn = form.querySelector('button[type="submit"]');
    if (sendBtn) sendBtn.disabled = true;

    const typing = addTyping();

    try {
      const data = await callApi(trimmed);
      typing.remove();

      const answer = data?.answer ? String(data.answer) : 'Не удалось сформировать ответ.';

      if (data.match_type === 'no_answer' && Array.isArray(data.suggestions) && data.suggestions.length) {
        addMessage('bot', answer + '\n\nВозможно, вы имели в виду:', { chips: data.suggestions });
        return;
      }

      let meta = '';
      if (Array.isArray(data.sources) && data.sources.length) {
        meta =
          `Источники: ` +
          data.sources.map((s) => s.doc).filter(Boolean).slice(0, 3).join(', ') +
          (data.sources.length > 3 ? '…' : '');
      }

      addMessage('bot', answer, meta ? { meta } : undefined);
    } catch (e) {
      typing.remove();
      addMessage('bot', `Ошибка: ${e?.message || e}`);
    } finally {
      if (sendBtn) sendBtn.disabled = false;
      input.focus();
    }
  }

  // Auto-resize input (у тебя input type=text, но авто-высота всё равно ок, просто ограничим)
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 120) + 'px';
  });

  form.addEventListener('submit', (ev) => {
    ev.preventDefault();
    sendUserMessage(input.value);
  });

  closeBtn.addEventListener('click', () => setOpen(false));
  fab.addEventListener('click', () => setOpen(true));

  // Greeting
  addMessage(
    'bot',
    'Здравствуйте! Я виртуальный помощник Жилкомцентра.\nПодскажу, где на сайте найти нужную услугу, тариф, квитанции и формы.\n\nНапример: «как передать показания», «где посмотреть тарифы», «как оплатить».'
  );
  setOpen(true);
})();