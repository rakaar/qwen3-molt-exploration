// Load the two saved runs only when their tab is opened.
let endingRun;
async function showEndingStudy(container) {
  const panel = element('div', 'endings');
  panel.textContent = 'Loading token measurements…';
  container.replaceChildren(panel);
  try {
    endingRun ??= Promise.all(['is-of.json', 'is-of-followup.json'].map(async file => {
      const response = await fetch('./' + file);
      if (!response.ok) throw new Error(file);
      return response.json();
    }));
    const [primary, followup] = await endingRun;
    if (!panel.isConnected) return;
    panel.replaceChildren();
    const rows = [...primary.cases, ...followup.cases];
    const byId = new Map(rows.map(r => [r.id, r]));
    function section(title, note, entries, labels, collapsible=false) {
      const block = element(collapsible ? 'details' : 'section', 'ending-section');
      block.append(element(collapsible ? 'summary' : 'h3', 'ending-heading', title));
      block.append(element('p', 'ending-note', note));
      const grid = element('div', 'ending-grid');
      entries.forEach((r, i) => grid.append(endingCard(r, labels?.[i] || (r.cue==='ordinal'?'Ordinal':'Election')+' · '+r.ending)));
      block.append(grid);
      panel.append(block);
    }
    section('What changes when the initial “the” is dropped?',
      'With “the”, ablating the final “is” flips November to December. Without “the”, December leads even before the edit. The gate fires in both versions.',
      ['ordinal-original','ordinal-no-article'].map(id=>byId.get(id)), ['With “the”','Without “the”']);
    section('Same cue, different ending',
      'Read each pair across. Both endings flip the ordinal answer. Both election statements keep November. An outline marks the only token targeted for ablation; colors show native gates.',
      primary.cases.filter(r=>r.group==='statement'));
    section('The original election prompt',
      'This is the “month of” prompt that prompted the comparison. Earlier active tokens kept their native contributions.',
      [byId.get('election-original')], ['Election · original wording']);
    section('Six more election prompts ending in “is”',
      'These exploratory phrasings were chosen after the matched election statement had a zero gate on “is”. Four have an active final gate. After ablation, three of those keep November and one predicts “the”.',
      followup.cases, followup.cases.map(r=>'Final gate '+r.sites[0].gate.toFixed(2)), true);
    section('Literal last-token swaps',
      'Only the last token changes in each original prefix. Both swaps produce awkward fragments and a zero final gate, so ablation has no effect.',
      primary.cases.filter(r=>r.group==='last-token substitution'), null, true);
    section('Question and answer frames',
      'Within each pair, the question stays fixed and the answer lead-in changes. The top token is ranked over the full vocabulary, including punctuation.',
      primary.cases.filter(r=>r.group==='question'), null, true);
    const method = element('div','method');
    method.append(element('p',null,'Each edit subtracts the native T2375 contribution at the final input position only. Earlier positions retain their native contributions. P(November) and P(December) sum the uppercase and lowercase spellings; top tokens retain their recorded case.'));
    const links=element('p');
    for(const [name,url] of [['Main measurements','is-of.json'],['Exploratory measurements','is-of-followup.json']]){
      if(links.childNodes.length) links.append(' · ');
      const a=element('a',null,name); a.href='./'+url; links.append(a);
    }
    method.append(links); panel.append(method);
  } catch (error) {
    endingRun=undefined;
    if (!panel.isConnected) return;
    const retry=element('button',null,'Try again');
    retry.type='button';retry.onclick=()=>showEndingStudy(container);
    panel.replaceChildren('Could not load the token measurements. ',retry);
  }
}

function endingCard(row, title) {
  const card=element('article','card edit-card ending-card');
  card.dataset.case=row.id;
  const site=row.sites[0];
  card.append(element('h4',null,title));
  const tokens=row.native_token_trace.map((t,i)=>({
    ...t, id:row.token_ids[i], raw:i===site.position?site.raw:undefined
  }));
  card.append(...tokenMap(tokens));
  card.append(element('p','positions','Final '+JSON.stringify(site.token.trim())+' · native gate '+site.gate.toFixed(3)));
  const table=document.createElement('table');
  const header=table.createTHead().insertRow();
  for(const label of ['Prediction','Native','Final gate off']){
    const th=element('th',null,label);th.scope='col';header.append(th);
  }
  const body=table.createTBody();
  const probability=n=>(100*n).toFixed(3)+'%';
  for(const [label,format] of [
    ['Top next token',s=>s.top5[0].token.trim()||JSON.stringify(s.top5[0].token)],
    ['P(November)',s=>probability(s.p_november)],
    ['P(December)',s=>probability(s.p_december)]
  ]){
    const tr=body.insertRow();
    const th=element('th',null,label);th.scope='row';tr.append(th);
    for(const condition of [row.native,row.ablated]) tr.insertCell().textContent=format(condition);
  }
  card.append(table);
  return card;
}
