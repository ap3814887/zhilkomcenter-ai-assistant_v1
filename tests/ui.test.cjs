const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

class Element {
  constructor(tag = 'div') {
    this.tag = tag; this.children = []; this.attrs = {}; this.events = {};
    this.style = {}; this.dataset = {}; this.value = ''; this.disabled = false;
    this.classList = {add() {}, remove() {}};
  }
  appendChild(node) { this.children.push(node); node.parent = this; return node; }
  setAttribute(key, value) { this.attrs[key] = value; }
  addEventListener(name, fn) { this.events[name] = fn; }
  remove() { this.parent.children = this.parent.children.filter((node) => node !== this); }
  scrollTo() {}
  focus() {}
  querySelector() { return this.submit; }
}

function setup() {
  const roots = Object.fromEntries(['chatWidget', 'chatFab', 'chatClose', 'chatForm', 'chatInput', 'chatMessages']
    .map((id) => [id, new Element()]));
  roots.chatForm.submit = new Element('button');
  const all = [];
  const requests = [];
  const timers = new Map();
  const document = {
    querySelector: (selector) => roots[selector.slice(1)],
    querySelectorAll: () => all.filter((node) => node.className === 'chip'),
    createElement: (tag) => { const node = new Element(tag); all.push(node); return node; },
  };
  const context = {
    document, AbortController,
    setTimeout: (fn, ms) => { const id = {}; timers.set(id, {fn, ms}); return id; },
    clearTimeout: (id) => timers.delete(id),
    fetch: (url, options) => {
      if (url.endsWith('/config')) return Promise.resolve({ok: true, json: async () => ({max_message_length: 500})});
      return new Promise((resolve, reject) => {
        requests.push({url, options, resolve, reject});
        options.signal.addEventListener('abort', () => reject(Object.assign(new Error('abort'), {name: 'AbortError'})));
      });
    },
  };
  vm.runInNewContext(fs.readFileSync('app/web/static/assistant.js', 'utf8'), context);
  const submit = (value) => { roots.chatInput.value = value; roots.chatForm.events.submit({preventDefault() {}}); };
  const answer = (payload, status = 200) => requests.at(-1).resolve({ok: status === 200, status, json: async () => payload});
  return {roots, all, requests, timers, submit, answer};
}
const tick = () => new Promise((resolve) => setImmediate(resolve));

test('rapid submit and chip clicks create one request', async () => {
  const ui = setup();
  ui.submit('вопрос');
  ui.submit('ещё вопрос');
  ui.all.find((node) => node.className === 'chip').events.click();
  assert.equal(ui.requests.length, 1);
  assert.equal(ui.roots.chatInput.disabled, true);
  ui.answer({answer: 'Ответ', sources: []}); await tick();
  assert.equal(ui.roots.chatInput.disabled, false);
  ui.submit('второй'); assert.equal(ui.requests.length, 2);
});

test('answer is assigned as text and source does not show a percentage', async () => {
  const ui = setup(); ui.submit('вопрос');
  ui.answer({answer: '<script>alert(1)</script>', sources: [{title: 'Источник', url: 'https://zkc-nk.ru/', score: .95}]});
  await tick();
  assert.ok(ui.all.some((node) => node.textContent === '<script>alert(1)</script>'));
  assert.ok(ui.all.some((node) => node.attrs.href === 'https://zkc-nk.ru/' && node.textContent === 'Источник'));
  assert.ok(!ui.all.some((node) => String(node.textContent).includes('95%')));
});

test('invalid source schemes are not clickable', async () => {
  const ui = setup(); ui.submit('вопрос');
  ui.answer({answer: 'Ответ', sources: [{title: 'Источник', url: 'javascript:alert(1)'}]}); await tick();
  assert.ok(!ui.all.some((node) => node.attrs.href === 'javascript:alert(1)'));
});

test('validation errors are readable and release the input', async () => {
  const ui = setup(); ui.submit('вопрос');
  ui.answer({detail: [{msg: 'too long'}]}, 422); await tick();
  assert.ok(ui.all.some((node) => String(node.textContent).includes('Проверьте длину')));
  assert.equal(ui.roots.chatInput.disabled, false);
});

test('timeout aborts fetch and releases the input', async () => {
  const ui = setup(); ui.submit('вопрос');
  [...ui.timers.values()].find((timer) => timer.ms === 45000).fn(); await tick();
  assert.equal(ui.requests[0].options.signal.aborted, true);
  assert.equal(ui.roots.chatInput.disabled, false);
  assert.ok(ui.all.some((node) => String(node.textContent).includes('не ответил вовремя')));
});

test('network failure releases the input', async () => {
  const ui = setup(); ui.submit('вопрос'); ui.requests[0].reject(new Error('network')); await tick();
  assert.equal(ui.roots.chatInput.disabled, false);
  assert.equal(ui.roots.chatForm.submit.disabled, false);
});
