'use strict';
const $ = id => document.getElementById(id);
const books = $('books'), input = $('question'), feed = $('feed'), form = document.querySelector('form');
const library = new Map(), chats = new Map();
let busy = false;
function add(parent, tag, value) {
  const el = document.createElement(tag);
  el.textContent = value;
  parent.append(el);
  return el;
}
async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Request failed. Check your input and try again.');
  return data;
}
function state(active, message = '') {
  busy = active;
  document.body.setAttribute('aria-busy', String(active));
  $('status').textContent = message;
  books.disabled = $('drop').disabled = busy;
  input.disabled = $('clear').disabled = busy || !books.value;
  $('send').disabled = input.disabled || input.value.trim().length < 2;
  for (const button of $('ideas').children) button.disabled = busy;
}
function register(doc) {
  if (!library.has(doc.topic_id)) {
    books.add(new Option(doc.filename, doc.topic_id));
    chats.set(doc.topic_id, []);
  }
  library.set(doc.topic_id, doc);
}
function render() {
  const doc = library.get(books.value), turns = chats.get(books.value) || [];
  $('title').textContent = doc?.filename || 'Study room';
  $('stats').textContent = doc ? doc.pages+' pages · '+doc.text_chunks+' chunks · '+doc.images+' diagrams' : '';
  $('intro').hidden = !!turns.length;
  $('ideas').replaceChildren();
  $('hint').textContent = doc ? 'Try a question from your textbook.' : 'Upload a textbook or choose one from your library to start.';
  if (doc) {
    const prompts = (doc.sections || []).map(s => 'Explain '+s+' in simple words.');
    if (!prompts.length) prompts.push('What are the main ideas in this text?','Which key terms should I know?');
    for (const prompt of prompts) add($('ideas'),'button',prompt).onclick = () => {
      input.value = prompt;
      state(false);
      input.focus();
    };
  }
  const log = $('messages');
  log.replaceChildren();
  for (const turn of turns) {
    add(log,'div',turn.question).className = 'user';
    if (!turn.reply) continue;
    const {answer,image,sources} = turn.reply;
    const box = add(log,'div',answer);
    box.className = 'tutor';
    if (image) {
      const img = add(box,'img','');
      img.alt = image.caption;
      img.onerror = () => img.replaceWith('Diagram unavailable');
      img.src = image.url;
      add(box,'span',image.caption+' · Page '+image.page);
    }
    if (sources.length) {
      const details = add(box,'details','');
      add(details,'summary','Textbook sources ('+sources.length+')');
      for (const s of sources) {
        add(details,'strong',s.section+' · p. '+s.pages.join(', '));
        add(details,'p',s.excerpt);
      }
    }
  }
  feed.scrollTop = feed.scrollHeight;
}
function select() {
  input.value = '';
  render();
  state(false);
}
books.onchange = select;
$('clear').onclick = () => { chats.set(books.value, []); select(); };
$('drop').onclick = () => $('file').click();
$('file').onchange = e => { upload(e.target.files[0]); e.target.value = ''; };
document.ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
document.ondragleave = () => $('drop').classList.remove('over');
document.ondrop = e => {
  e.preventDefault();
  document.ondragleave();
  upload(e.dataTransfer.files[0]);
};
async function upload(file) {
  if (!file || busy) return;
  if (!/\.pdf$/i.test(file.name) || file.size > 20971520) return state(false,'Choose a PDF up to 20 MB.');
  const body = new FormData();
  body.append('file', file);
  state(true,'Uploading and indexing '+file.name+'…');
  try {
    const doc = await request('/upload',{method:'POST',body});
    register(doc);
    books.value = doc.topic_id;
    select();
    state(false,doc.duplicate ? 'Opened existing textbook.' : 'Textbook ready.');
    input.focus();
  } catch (error) { state(false,error.message); }
}
input.oninput = () => state(false);
input.onkeydown = e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
};
form.onsubmit = async e => {
  e.preventDefault();
  if (busy || $('send').disabled) return;
  const turn = {question:input.value.trim()}, history = chats.get(books.value);
  history.push(turn);
  input.value = '';
  render();
  state(true,'Reading your textbook…');
  try {
    turn.reply = await request('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({topicId:books.value,question:turn.question})});
    state(false);
  } catch (error) {
    history.pop();
    input.value = turn.question;
    state(false,error.message);
  }
  render();
  input.focus();
};
state(true,'Opening library…');
request('/topics').then(docs => { docs.forEach(register); select(); }).catch(e => state(false,e.message));
