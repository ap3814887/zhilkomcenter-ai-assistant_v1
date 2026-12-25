(() => {
  const $ = (sel, el = document) => el.querySelector(sel);

  const widget = $('#chatWidget');
  const fab = $('#chatFab');
  const closeBtn = $('#chatClose');
  const form = $('#chatForm');
  const input = $('#chatInput');
  const list = $('#chatMessages');

  const API_URL = widget.dataset.apiUrl || '/api/v1/chat';
  let busy = false;
  fetch(API_URL.replace(/\/chat$/, '/config'))
    .then((response) => response.ok ? response.json() : null)
    .then((config) => {
      if (Number.isInteger(config?.max_message_length) && config.max_message_length > 0) {
        input.maxLength = config.max_message_length;
      }
    }).catch(() => {});

  function scrollToBottom(smooth = true) {
    list.scrollTo({ top: list.scrollHeight, behavior: smooth ? 'smooth' : 'auto' });
  }

  function el(tag, attrs = {}, children = []) {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([k, v]) => {
      if (v === undefined || v === null) return;
      if (k === 'class') node.className = v;
      else if (k === 'text') node.textContent = v;
      else node.setAttribute(k, v);
    });
    children.forEach((c) => node.appendChild(c));
    return node;
  }

  function normalizeSuggestion(item) {
    if (typeof item === 'string') return { label: item, query: item, url: null };
    return {
      label: String(item?.label || item?.query || '').trim(),
      query: String(item?.query || item?.label || '').trim(),
      url: item?.url ? String(item.url) : null,
    };
  }

  function addSources(bubble, sources = []) {
    const items = (Array.isArray(sources) ? sources : [])
      .filter((s) => s && (s.title || s.doc || s.url))
      .slice(0, 4);

    if (!items.length) return;

    const wrap = el('div', { class: 'sources' });
    wrap.appendChild(el('div', { class: 'sources-title', text: 'Источники ответа:' }));

    items.forEach((s) => {
      const title = String(s.title || s.doc || 'Источник');
      const url = s.url && /^https:\/\/zkc-nk\.ru(?:\/|$)/i.test(String(s.url)) ? String(s.url) : null;
      const link = url
        ? el('a', { class: 'source-link', href: url, target: '_blank', rel: 'noreferrer', text: title })
        : el('span', { class: 'source-link source-link-disabled', text: title });
      wrap.appendChild(link);
    });

    bubble.appendChild(wrap);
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
      opts.chips.map(normalizeSuggestion).filter((x) => x.label && x.query).forEach((item) => {
        const chip = el('button', { class: 'chip', type: 'button', text: item.label });
        chip.addEventListener('click', () => sendUserMessage(item.query));
        chipsWrap.appendChild(chip);
      });
      bubble.appendChild(chipsWrap);
    }

    if (opts.sources && opts.sources.length) {
      addSources(bubble, opts.sources);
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
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 45000);
    try {
    const res = await fetch(API_URL, {
      signal: controller.signal,
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    });

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const j = await res.json();
        detail = Array.isArray(j.detail)
          ? 'Проверьте длину и содержимое сообщения.'
          : (j.detail || j.error || detail);
      } catch {}
      throw new Error(detail);
    }
    return await res.json();
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('Сервис не ответил вовремя. Попробуйте ещё раз.');
      throw error;
    } finally {
      clearTimeout(timeout);
    }
  }

  async function sendUserMessage(text) {
    const trimmed = (text || '').trim();
    if (!trimmed || busy) return;
    busy = true;
    input.disabled = true;
    list.setAttribute('aria-busy', 'true');
    document.querySelectorAll('.chip').forEach((chip) => { chip.disabled = true; });

    addMessage('user', trimmed);
    input.value = '';
    input.style.height = 'auto';

    const sendBtn = form.querySelector('button[type="submit"]');
    if (sendBtn) sendBtn.disabled = true;

    const typing = addTyping();

    try {
      const data = await callApi(trimmed);
      typing.remove();

      const answer = data?.answer ? String(data.answer) : 'Не удалось сформировать ответ.';
      const suggestions = Array.isArray(data.suggestions) ? data.suggestions : [];
      const sources = Array.isArray(data.sources) ? data.sources : [];

      if ((data.match_type === 'no_answer' || data.match_type === 'clarification') && suggestions.length) {
        addMessage('bot', answer + '\n\nВыберите подходящий вариант:', { chips: suggestions, sources });
        return;
      }

      if (suggestions.length) {
        addMessage('bot', answer, { chips: suggestions, sources });
        return;
      }

      addMessage('bot', answer, { sources });
    } catch (e) {
      typing.remove();
      addMessage('bot', `Ошибка: ${e?.message || e}`);
    } finally {
      busy = false;
      input.disabled = false;
      list.setAttribute('aria-busy', 'false');
      document.querySelectorAll('.chip').forEach((chip) => { chip.disabled = false; });
      if (sendBtn) sendBtn.disabled = false;
      input.focus();
    }
  }

  // Высота поля подстраивается под текст.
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

  // Greeting + быстрые кликабельные сценарии
  addMessage(
    'bot',
    'Здравствуйте! Я виртуальный помощник Жилкомцентра.\nПодскажу, где на сайте найти нужную услугу, тариф, квитанции и формы.\n\nНапример: «как передать показания», «где находятся офисы», «как оплатить».',
    {
      chips: [
        { label: 'Передать показания', query: 'Как передать показания?' },
        { label: 'Офисы обслуживания', query: 'Где находятся офисы обслуживания?' },
        { label: 'Квитанции', query: 'Где посмотреть квитанцию?' },
        { label: 'Оплата', query: 'Как оплатить услуги?' },
      ]
    }
  );
  setOpen(true);
})();
