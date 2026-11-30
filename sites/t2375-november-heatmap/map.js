const groups = [
  {id:'new', tab:'Natural prompts', title:'Five natural prompts', note:'Select a token to inspect its score. A dashed outline marks the last input token.'},
  {id:'is-of', tab:'is vs of', title:'Does the last word explain the flip?', note:'The ordinal prompt flipped to December with either ending. Several election prompts kept November even when T2375 fired on “is”.'},
  {id:'ablation', tab:'Ablations', title:'Does Qwen still predict November?', note:'November stayed rank 1 in both prompts. Orange marks the tokens where we removed T2375’s contribution.'},
  {id:'reference', tab:'References', title:'Reference prompts', note:'Compare the ordinal prompt, the original Diwali sentence, and its full conversation prefix.'},
  {id:'control', tab:'October controls', title:'October controls', note:'Both prompts lead Qwen to predict October. Every input token has a zero gate.'},
  {id:'followup', tab:'Follow-ups', title:'Thanksgiving rephrasings', note:'Two shorter prompts tested after the initial five. Both omit the weekday phrase.'}
];
const titles = {diwali:'Diwali', thanksgiving:'U.S. Thanksgiving', election:'Presidential elections',
  october:'After October', december:'Before December', anchor:'The eleventh month',
  'dataset-sentence':'Diwali · original sentence', 'dataset-full':'Diwali · full conversation prefix',
  september:'After September', canada:'Canadian Thanksgiving',
  'us-in':'Thanksgiving · celebrated in', 'us-month':'Thanksgiving · month of'};
const maxGate = Math.max(...study.rows.flatMap(row=>row.tokens.map(t=>t.gate)));
const stops = [[255,219,173],[237,150,89],[204,92,51],[155,48,31]];
function tileColor(gate) {
  const z = Math.min(3,Math.max(0,3*(gate-study.threshold)/(maxGate-study.threshold)));
  const i = Math.min(2,Math.floor(z));
  return stops[i].map((channel,k)=>Math.round(channel+(z-i)*(stops[i+1][k]-channel)));
}
function element(tag,cls,words) {
  const node = document.createElement(tag);
  if (cls) node.className=cls;
  if (words!==undefined) node.textContent=words;
  return node;
}
function percent(p) {
  if (p>.9995 && p<1) return '>99.9%';
  return (100*p).toFixed(1)+'%';
}
function renderCard(row) {
  const card=element('article','card');
  card.dataset.id=row.id;
  const header=element('div','cardhead');
  const result=element('div','result');
  const next=element('span',null,'Next token ');
  next.append(element('b',null,row.top5[0].token.trim()));
  result.append(next,element('span','prob','P(November) '+percent(row.months.November.prob)));
  header.append(element('h3',null,titles[row.id]),result);
  card.append(header,...tokenMap(row.tokens));
  return card;
}
function tokenMap(tokens) {
  const sentence=element('div','sentence');
  const inspector=element('div','inspector');
  inspector.hidden=true;
  inspector.setAttribute('aria-live','polite');
  let word=null;
  let selected=null;
  tokens.forEach((t,i)=>{
    if (!word || /^\s/.test(t.token) || t.token.startsWith('<|')) {
      if (/^ /.test(t.token)) sentence.append(' ');
      word=element('span','word');
      sentence.append(word);
    }
    const visible=t.token.trim() || (t.token.includes('\n')?'↵':'␠');
    const button=element('button','tok');
    button.type='button';
    button.dataset.position=i;
    button.setAttribute('aria-pressed','false');
    const last=i===tokens.length-1;
    if(last) button.classList.add('final');
    if(t.token.startsWith('<|')) button.classList.add('special');
    if(t.gate>0){
      const rgb=tileColor(t.gate);
      button.classList.add('active');
      button.style.setProperty('--tile','rgb('+rgb.join(',')+')');
      const lum=rgb.map(n=>{const s=n/255;return s<=.04045?s/12.92:((s+.055)/1.055)**2.4});
      const luminance=.2126*lum[0]+.7152*lum[1]+.0722*lum[2];
      button.style.setProperty('--fg',luminance<.18?'#fff':'#201a15');
    }
    button.append(element('span','piece',visible),element('span','value',t.gate===0?'0':t.gate.toFixed(2)));
    const token=JSON.stringify(t.token);
    const rawText=t.raw===undefined?'':' · raw '+t.raw;
    const label='Position '+i+' · '+token+' · gate '+t.gate+rawText;
    button.title=label;
    button.setAttribute('aria-label',label+(last?' · final input token':''));
    button.addEventListener('click',()=>{
      if(selected) selected.setAttribute('aria-pressed','false');
      if(selected===button){selected=null;inspector.hidden=true;return;}
      selected=button;
      button.setAttribute('aria-pressed','true');
      inspector.replaceChildren(element('b',null,'Token '+i+' '+token),' · Gate '+t.gate+rawText+' · ID '+t.id+(last?' · Final input token':''));
      inspector.hidden=false;
    });
    word.append(button);
    if(t.token.includes('\n')){
      for(const ignored of t.token.match(/\n/g)) sentence.append(document.createElement('br'));
      word=null;
    }
  });
  return [sentence,inspector];
}
const nav=document.querySelector('#groups');
function showGroup(id) {
  const group=groups.find(g=>g.id===id)||groups[0];
  document.querySelector('#groupTitle').textContent=group.title;
  document.querySelector('#groupNote').textContent=group.note;
  const ablation = group.id==='ablation';
  document.querySelector('.switch').hidden = ablation;
  const cards = document.querySelector('#cases');
  if (group.id==='is-of') {
    showEndingStudy(cards);
  } else if (ablation) {
    cards.replaceChildren(document.querySelector('#ablation-panel').content.cloneNode(true));
  } else {
    cards.replaceChildren(...study.rows.filter(r=>r.group===group.id).map(renderCard));
  }
  for(const btn of nav.children) btn.setAttribute('aria-pressed',String(btn.dataset.group===group.id));
}
for(const g of groups){
  const button=element('button',null,g.tab);
  button.type='button';button.dataset.group=g.id;
  if(g.id!=='is-of') button.append(element('b',null,g.id==='ablation' ? document.querySelector('#ablation-panel').content.querySelectorAll('article').length : study.rows.filter(r=>r.group===g.id).length));
  button.addEventListener('click',()=>{location.hash=g.id; showGroup(g.id);});
  nav.append(button);
}
window.addEventListener('hashchange',()=>showGroup(location.hash.slice(1)));
document.querySelector('#values').addEventListener('change',e=>document.body.classList.toggle('numeric',e.target.checked));
showGroup(location.hash.slice(1));
